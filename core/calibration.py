"""M2 Voice Studio 校准后端（生成样句 → 作者评级 → apply 新版本）。

流程与 v3 §7 / §11 / v3.1 §D 对齐：

1. `generate_calibration_samples`：用真正的 P2（`prompts/p2_turn.md`）为
   一个角色生成 3 条**通用情境**样句（不引入任何剧情事实），写进
   `profile.calibration_json["samples"]`，status → `calibrating`。
2. `rate_calibration_sample`：作者给单条样句打 `use/polish/reject`。
   - `polish` 必须提供 `edited_text`；
   - 允许覆盖已评分样本，但会写 `updated_at`（保留 `created_at`）。
3. `apply_calibration`：要求 3 条样本全部评分，复制 profile 并新建
   version=max+1、status=`active` 的 profile；旧 profile 标 `archived`，
   `project.active_voice_profile_id` 指向新版本。

约定：
- SQL 只在 `core/store.py`；本模块只调 Store 方法。
- 不联网：LLM 由调用方注入（测试用 fake）。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from core import config as config_module
from core import context as context_module
from core import rules
from core.models import Character, VoiceProfile, now_iso
from core.store import Store

PROMPT_FILENAME = "p2_turn.md"
PROMPT_PATH = config_module.REPO_ROOT / "prompts" / PROMPT_FILENAME
PROMPT_VARIABLES = context_module.PROMPT_VARIABLES

P2_SYSTEM = (
    "你是小说场景里的单轮执行器。每一轮只写一个人的一句话/一个动作/一个神态，"
    "只使用给定的事实，不编剧情、不写别人的内心、不写舞台指示。只输出 JSON。"
)

RATINGS = ("use", "polish", "reject")
CALIBRATION_STATUSES = ("draft", "calibrating")
SAMPLE_COUNT = 3

# 3 个通用情境：只考察说话方式，不引入任何剧情事实。
SITUATIONS: tuple[tuple[str, str], ...] = (
    ("s1", "有人当面拆穿你，你当场怎么回应。"),
    ("s2", "有人求你帮忙，但你不想答应，你怎么说。"),
    ("s3", "你面对一个你看不起的人，你怎么开口。"),
)


class CalibrationError(RuntimeError):
    """校准流程不满足前置条件，或样句未通过本地校验。"""

    def __init__(self, message: str, *, errors: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.errors = [str(item) for item in (errors or [])]


# ------------------------------------------------------------------ helpers
def _section(config: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    section = config.get(name)
    return section if isinstance(section, Mapping) else {}


def _int_setting(config: Mapping[str, Any] | None, name: str, default: int) -> int:
    value = _section(config, "voice").get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return default
    return value


def load_prompt(path: str | Path | None = None) -> str:
    target = Path(path).expanduser() if path is not None else PROMPT_PATH
    if not target.exists():
        raise CalibrationError(f"P2 提示词不存在: {target}")
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise CalibrationError(f"无法读取 P2 提示词 {target}: {exc}") from exc
    missing = [
        name for name in PROMPT_VARIABLES if "{" + name + "}" not in text
    ]
    if missing:
        raise CalibrationError(f"P2 提示词缺少变量: {', '.join(missing)}")
    return text


def _author_style(author: Mapping[str, Any]) -> dict[str, Any]:
    quotes = author.get("sample_quotes")
    quotes = [str(item) for item in quotes[:2]] if isinstance(quotes, list) else []
    return {
        "style_summary": author.get("style_summary", ""),
        "sentence_len": author.get("sentence_len", ""),
        "narration_density": author.get("narration_density", ""),
        "humor": author.get("humor", ""),
        "slang": author.get("slang", []),
        "sample_quotes": quotes,
    }


def _character_voice(
    voice: Mapping[str, Any],
    name: str,
    character: Character | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if character is not None:
        if character.role:
            payload["role"] = character.role
        if character.persona:
            payload["persona"] = character.persona
    for key, value in voice.items():
        if key == "secret":
            continue
        payload[key] = value
    return payload


def _sample_variables(
    *,
    situation: str,
    character_name: str,
    voice: Mapping[str, Any],
    author: Mapping[str, Any],
    character: Character | None,
    config: Mapping[str, Any] | None,
) -> dict[str, str]:
    voice_current = _character_voice(voice, character_name, character)
    scene = {
        "summary": situation,
        "present": [character_name],
        "speaker": character_name,
    }
    narration_density = str(author.get("narration_density") or "medium")
    return {
        "voice_current": json.dumps(voice_current, ensure_ascii=False, indent=2),
        "author_style": json.dumps(_author_style(author), ensure_ascii=False, indent=2),
        "scene": json.dumps(scene, ensure_ascii=False, indent=2),
        "goal": "表现这个角色的说话方式；不推进剧情、不引入任何剧情事实。",
        "known_facts": "[]",
        "last_turns": "[]",
        "forbid": json.dumps(["不得引入剧情事实"], ensure_ascii=False),
        "tone": "日常",
        "focus": character_name,
        "narration_density": narration_density,
        "line_max": str(_int_setting(config, "line_max", 50)),
        "narration_max": str(_int_setting(config, "narration_max", 100)),
    }


def _validate_output(
    payload: Any,
    *,
    speaker: Character,
    pov_character_id: int | None,
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """校验单条校准样句；拒绝 reveals、长度越界、非 POV thought。"""
    if not isinstance(payload, Mapping):
        raise CalibrationError("P2 输出必须是 JSON 对象")
    if payload.get("reveals"):
        raise CalibrationError("校准样句不得 reveals 任何剧情事实")
    try:
        output = rules.validate_turn_output(
            payload,
            speaker=speaker,
            pov_character_id=pov_character_id,
            present_names=[speaker.name],
            knowledge=[],
            silent_names=(),
            config=config,
        )
    except rules.RuleViolation as exc:
        raise CalibrationError(str(exc), errors=exc.errors) from exc
    if not any(output.get(field) for field in ("action", "line", "thought", "narration")):
        raise CalibrationError("样句 action/line/thought/narration 全为空")
    return output


def _pick_line_like(output: Mapping[str, Any]) -> str:
    """挑最像「一句台词」的文本：line > thought > action > narration。"""
    for key in ("line", "thought", "action", "narration"):
        value = output.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _append_unique(voice: dict[str, Any], key: str, text: str) -> None:
    if not text:
        return
    existing = voice.get(key)
    values = list(existing) if isinstance(existing, list) else []
    if text not in values:
        values.append(text)
    voice[key] = values


def _get_profile(store: Store, profile_id: int) -> VoiceProfile:
    profile = store.get_voice_profile(int(profile_id))
    if profile is None:
        raise CalibrationError(f"voice_profile 不存在: {profile_id}")
    return profile


# ------------------------------------------------------------------ generate
def generate_calibration_samples(
    store: Store,
    profile_id: int,
    character_name: str,
    llm: Any,
    config: Mapping[str, Any] | None,
    prompt_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """用 P2 生成 3 条通用情境样句，写回 calibration_json，status=calibrating。"""
    if not hasattr(llm, "complete_json"):
        raise CalibrationError("llm 缺少 complete_json(prompt, system=...) 方法")

    profile = _get_profile(store, profile_id)
    if profile.status not in CALIBRATION_STATUSES:
        raise CalibrationError(
            f"voice_profile {profile.id} 状态是 {profile.status}，"
            "只有 draft/calibrating 能校准"
        )

    characters = profile.profile.get("characters")
    characters = characters if isinstance(characters, Mapping) else {}
    if character_name not in characters:
        raise CalibrationError(
            f"character {character_name!r} 不在 voice_profile {profile.id} 里"
        )
    voice = characters[character_name]
    if not isinstance(voice, Mapping):
        raise CalibrationError(f"characters.{character_name} 不是对象")

    project = store.get_project(int(profile.project_id))  # type: ignore[arg-type]
    if project is None:
        raise CalibrationError(f"project 不存在: {profile.project_id}")
    character = store.get_character_by_name(
        int(profile.project_id), character_name  # type: ignore[arg-type]
    )
    speaker = character or Character(
        project_id=int(profile.project_id),  # type: ignore[arg-type]
        name=character_name,
    )

    author = profile.profile.get("author")
    author = author if isinstance(author, Mapping) else {}
    template = load_prompt(prompt_path)

    samples: list[dict[str, Any]] = []
    for sample_id, situation in SITUATIONS:
        variables = _sample_variables(
            situation=situation,
            character_name=character_name,
            voice=voice,
            author=author,
            character=character,
            config=config,
        )
        prompt = context_module.render_prompt(template, variables)

        output: dict[str, Any] | None = None
        last_error: CalibrationError | None = None
        for attempt in range(2):
            request = prompt
            if attempt == 1 and last_error is not None:
                request = (
                    prompt
                    + "\n\n上一次输出不合规："
                    + str(last_error)
                    + "。请修正后重新只输出 JSON。"
                )
            payload = llm.complete_json(request, system=P2_SYSTEM)
            try:
                output = _validate_output(
                    payload,
                    speaker=speaker,
                    pov_character_id=project.pov_character_id,
                    config=config,
                )
                break
            except CalibrationError as exc:
                last_error = exc
                output = None
        if output is None:
            raise CalibrationError(
                f"样句 {sample_id} 两次都不合规: {last_error}"
            )

        samples.append(
            {
                "id": sample_id,
                "character": character_name,
                "situation": situation,
                "prompt": prompt,
                "output": output,
                "rating": None,
                "note": "",
                "created_at": now_iso(),
            }
        )

    calibration = copy.deepcopy(profile.calibration or {})
    calibration["rounds"] = list(calibration.get("rounds") or [])
    calibration["ratings"] = {}
    calibration["notes"] = str(calibration.get("notes") or "")
    calibration["samples"] = samples
    calibration["generated_at"] = now_iso()

    with store.transaction():
        store.update_voice_profile(
            int(profile.id), calibration=calibration, status="calibrating"  # type: ignore[arg-type]
        )
    return samples


# ---------------------------------------------------------------------- rate
def rate_calibration_sample(
    store: Store,
    profile_id: int,
    sample_id: str,
    rating: str,
    note: str = "",
    edited_text: str | None = None,
) -> dict[str, Any]:
    """给单条样本评级；polish 必须带 edited_text。允许覆盖并记 updated_at。"""
    if rating not in RATINGS:
        raise CalibrationError(
            f"rating 非法: {rating!r}（只允许 {', '.join(RATINGS)}）"
        )
    if rating == "polish" and (
        not isinstance(edited_text, str) or not edited_text.strip()
    ):
        raise CalibrationError("rating=polish 必须提供非空 edited_text")

    profile = _get_profile(store, profile_id)
    if profile.status not in CALIBRATION_STATUSES:
        raise CalibrationError(
            f"voice_profile {profile.id} 状态是 {profile.status}，不能评级"
        )

    calibration = copy.deepcopy(profile.calibration or {})
    samples = calibration.get("samples")
    if not isinstance(samples, list):
        raise CalibrationError(f"voice_profile {profile.id} 还没有校准样句")
    sample = next(
        (item for item in samples if isinstance(item, dict) and item.get("id") == sample_id),
        None,
    )
    if sample is None:
        raise CalibrationError(
            f"样句不存在: {sample_id}（可选: "
            + ", ".join(str(item.get("id")) for item in samples if isinstance(item, dict))
            + "）"
        )

    sample["rating"] = rating
    sample["note"] = str(note or "")
    if isinstance(edited_text, str) and edited_text.strip():
        sample["edited_text"] = edited_text.strip()
    sample["updated_at"] = now_iso()

    ratings = calibration.get("ratings")
    ratings = dict(ratings) if isinstance(ratings, Mapping) else {}
    entry: dict[str, Any] = {
        "rating": rating,
        "note": sample["note"],
        "updated_at": sample["updated_at"],
    }
    if sample.get("edited_text"):
        entry["edited_text"] = sample["edited_text"]
    ratings[sample_id] = entry
    calibration["ratings"] = ratings

    with store.transaction():
        store.update_voice_profile(int(profile.id), calibration=calibration)  # type: ignore[arg-type]
    return sample


# --------------------------------------------------------------------- apply
def apply_calibration(store: Store, profile_id: int) -> VoiceProfile:
    """3 条样本全部评分后，生成新的 active profile 版本并归档旧版本。"""
    profile = _get_profile(store, profile_id)
    if profile.status != "calibrating":
        raise CalibrationError(
            f"voice_profile {profile.id} 状态是 {profile.status}，只有 calibrating 能 apply"
        )

    calibration = copy.deepcopy(profile.calibration or {})
    samples = calibration.get("samples")
    if not isinstance(samples, list) or len(samples) < SAMPLE_COUNT:
        raise CalibrationError(
            f"voice_profile {profile.id} 校准样句不足 {SAMPLE_COUNT} 条"
        )
    unrated = [
        str(item.get("id"))
        for item in samples
        if not isinstance(item, dict) or item.get("rating") not in RATINGS
    ]
    if unrated:
        raise CalibrationError(
            "校准样句未全部评分: " + ", ".join(unrated)
        )

    project = store.get_project(int(profile.project_id))  # type: ignore[arg-type]
    if project is None:
        raise CalibrationError(f"project 不存在: {profile.project_id}")

    new_profile_data = copy.deepcopy(profile.profile or {})
    characters = new_profile_data.get("characters")
    if not isinstance(characters, dict) or not characters:
        raise CalibrationError("voice_profile 缺少 characters，无法 apply")

    for sample in samples:
        if not isinstance(sample, dict):
            continue
        name = sample.get("character")
        voice = characters.get(name)
        if not isinstance(voice, dict):
            raise CalibrationError(
                f"样句角色不在 profile.characters: {name!r}"
            )
        rating = sample.get("rating")
        if rating == "use":
            _append_unique(voice, "calibrated_examples", _pick_line_like(sample.get("output") or {}))
        elif rating == "polish":
            _append_unique(voice, "calibrated_examples", str(sample.get("edited_text") or "").strip())
        elif rating == "reject":
            _append_unique(voice, "calibrated_rejections", _pick_line_like(sample.get("output") or {}))

    existing = store.list_voice_profiles(int(profile.project_id))  # type: ignore[arg-type]
    new_version = max((item.version for item in existing), default=0) + 1

    calibration["rounds"] = list(calibration.get("rounds") or [])
    calibration["rounds"].append(
        {
            "version": new_version,
            "applied_from": profile.id,
            "applied_at": now_iso(),
            "ratings": {
                str(item.get("id")): item.get("rating")
                for item in samples
                if isinstance(item, dict)
            },
            "notes": calibration.get("notes", ""),
        }
    )

    with store.transaction():
        created = store.create_voice_profile(
            VoiceProfile(
                project_id=int(profile.project_id),  # type: ignore[arg-type]
                version=new_version,
                profile=new_profile_data,
                source=copy.deepcopy(profile.source or {}),
                calibration=calibration,
                status="active",
            )
        )
        store.update_voice_profile(int(profile.id), status="archived")  # type: ignore[arg-type]
        # 保证一个项目只有一个 active：顺手归档其他 active 版本。
        for other in store.list_voice_profiles(int(profile.project_id)):  # type: ignore[arg-type]
            if other.id != created.id and other.status == "active":
                store.update_voice_profile(int(other.id), status="archived")  # type: ignore[arg-type]
        store.update_project(
            int(profile.project_id),  # type: ignore[arg-type]
            active_voice_profile_id=int(created.id),  # type: ignore[arg-type]
        )

    return store.get_voice_profile(int(created.id))  # type: ignore[return-value]


# ------------------------------------------------------------------ inspect
def calibration_counts(profile: VoiceProfile) -> dict[str, int]:
    """样本评级统计与角色例句数量（供 CLI 打印）。"""
    calibration = profile.calibration if isinstance(profile.calibration, Mapping) else {}
    samples = calibration.get("samples")
    samples = samples if isinstance(samples, list) else []
    counts = {name: 0 for name in RATINGS}
    for sample in samples:
        rating = sample.get("rating") if isinstance(sample, Mapping) else None
        if rating in counts:
            counts[rating] += 1
    characters = profile.profile.get("characters") if isinstance(profile.profile, Mapping) else {}
    characters = characters if isinstance(characters, Mapping) else {}
    examples = 0
    rejections = 0
    for voice in characters.values():
        if not isinstance(voice, Mapping):
            continue
        value = voice.get("calibrated_examples")
        examples += len(value) if isinstance(value, list) else 0
        value = voice.get("calibrated_rejections")
        rejections += len(value) if isinstance(value, list) else 0
    return {
        "use": counts["use"],
        "polish": counts["polish"],
        "reject": counts["reject"],
        "samples": len(samples),
        "calibrated_examples": examples,
        "calibrated_rejections": rejections,
    }
