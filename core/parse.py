"""P1 章纲解析（M3）。

流程：
1. 读 `prompts/p1_parse.md`，渲染 `{outline}` `{characters}`。
2. 调 LLM（`complete_json`）拿 `{"beats": [...]}`。
3. 本地校验（v3 §6 Beat + M3 追加规则）：数量 3–6、角色必须在项目角色卡中、
   focus/silent/tone/hard/info_gap/target_len/场景骨架。任一 beat 不合法 → 整批拒绝。
4. 校验通过后由 `apply_beats` 落库；默认项目已有 beat 时拒绝，`replace=True`
   在同一事务里删除旧 beats（级联 knowledge/takes）并插入新 beats。

SQL 仍只在 `core/store.py`；本模块不直接执行 SQL。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from core import config as config_module
from core.models import Beat, Character, TONES, ValidationError
from core.store import Store

PROMPT_FILENAME = "p1_parse.md"
PROMPT_PATH = config_module.REPO_ROOT / "prompts" / PROMPT_FILENAME
PROMPT_VARIABLES = ("{outline}", "{characters}")

MAX_OUTLINE_CHARS = 3000
MIN_BEATS = 3
MAX_BEATS = 6
TARGET_LEN_MIN = 600
TARGET_LEN_MAX = 3000

SCENE_KEYS = ("summary", "location", "time", "atmosphere")
SCENE_TEXT_LIMITS = {"summary": 200, "location": 40, "time": 40, "atmosphere": 40}
PRESENT_GOAL_MAX = 80
HARD_TEXT_MAX = 120
FACT_MAX = 80
FORBID_MAX = 80
EXIT_MAX = 60

P1_SYSTEM = (
    "你是 P1 分场导演。只依据用户给的章纲和角色卡拆 beat，"
    "不发明角色、不写正文、不补章纲之外的剧情；"
    "hard 必须可判定，info_gap 必须真的存在信息差。只输出 JSON。"
)


class P1ParseError(ValidationError):
    """P1 输出不合法；整批拒绝，不写库。"""

    def __init__(self, message: str, *, errors: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.errors = [str(item) for item in (errors or [])]


class BeatApplyError(RuntimeError):
    """落库冲突（已有 beat 且未 replace 等）。"""


# ------------------------------------------------------------------ prompt
def load_prompt(path: str | Path | None = None) -> str:
    target = Path(path).expanduser() if path is not None else PROMPT_PATH
    if not target.exists():
        raise P1ParseError(f"P1 提示词不存在: {target}")
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise P1ParseError(f"无法读取 P1 提示词 {target}: {exc}") from exc
    missing = [name for name in PROMPT_VARIABLES if name not in text]
    if missing:
        raise P1ParseError(f"P1 提示词缺少变量: {', '.join(missing)}（{target}）")
    return text


def render_prompt(
    template: str,
    outline: str,
    characters: Sequence[Mapping[str, Any]],
) -> str:
    blocks = json.dumps(list(characters), ensure_ascii=False, indent=2)
    return template.replace("{outline}", outline.strip()).replace(
        "{characters}", blocks
    )


# ------------------------------------------------------------------ 角色归一
def _character_record(item: Any) -> dict[str, Any]:
    if isinstance(item, Character):
        return {
            "name": item.name,
            "role": item.role,
            "persona": item.persona,
            "secret": item.secret,
        }
    if isinstance(item, str):
        return {"name": item, "role": "", "persona": "", "secret": ""}
    if isinstance(item, Mapping):
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise P1ParseError("角色卡缺少 name")
        return {
            "name": name.strip(),
            "role": str(item.get("role") or ""),
            "persona": str(item.get("persona") or ""),
            "secret": str(item.get("secret") or ""),
        }
    raise P1ParseError(f"无法识别的角色卡: {item!r}")


def normalize_characters(characters: Iterable[Any]) -> list[dict[str, Any]]:
    records = [_character_record(item) for item in characters]
    names = [record["name"] for record in records]
    if not records:
        raise P1ParseError("项目没有角色卡，无法解析章纲")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise P1ParseError(f"角色重名: {', '.join(duplicates)}")
    return records


# ------------------------------------------------------------------ 限制
def _limits(config: Mapping[str, Any] | None) -> dict[str, int]:
    """允许 config.parse 上调/下调；默认值按 v3。"""
    section = (config or {}).get("parse") if isinstance(config, Mapping) else None
    section = section if isinstance(section, Mapping) else {}

    def pick(key: str, default: int) -> int:
        value = section.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise P1ParseError(f"config.parse.{key} 必须是整数")
        return value

    limits = {
        "min_beats": pick("min_beats", MIN_BEATS),
        "max_beats": pick("max_beats", MAX_BEATS),
        "target_len_min": pick("target_len_min", TARGET_LEN_MIN),
        "target_len_max": pick("target_len_max", TARGET_LEN_MAX),
    }
    if limits["min_beats"] < 1 or limits["max_beats"] < limits["min_beats"]:
        raise P1ParseError("config.parse 的 beat 数量范围不合法")
    return limits


# ------------------------------------------------------------------ 校验
def _split_errors(exc: ValidationError) -> list[str]:
    return [part for part in str(exc).split("; ") if part]


def _prefix(seq: int, errors: Sequence[str]) -> list[str]:
    return [f"beat seq={seq}: {error}" for error in errors]


def _check_scene(scene: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(scene, Mapping):
        return [f"scene 必须是对象"]
    extra = [key for key in scene if key not in SCENE_KEYS]
    if extra:
        errors.append(f"scene 含不允许字段: {', '.join(sorted(extra))}（只写场景骨架）")
    summary = scene.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        errors.append("scene.summary 不能为空")
    for key in SCENE_KEYS:
        value = scene.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            errors.append(f"scene.{key} 必须是字符串")
            continue
        text = value.strip()
        if "\n" in text:
            errors.append(f"scene.{key} 不得包含换行（不写正文）")
        limit = SCENE_TEXT_LIMITS[key]
        if len(text) > limit:
            errors.append(f"scene.{key} 超过 {limit} 字（不写正文）")
    return errors


def _check_present(present: Any, allowed: set[str]) -> list[str]:
    errors: list[str] = []
    if not isinstance(present, list):
        return ["present 必须是数组"]
    for idx, item in enumerate(present):
        if not isinstance(item, Mapping):
            errors.append(f"present[{idx}] 必须是对象")
            continue
        name = item.get("name")
        if isinstance(name, str) and name not in allowed:
            errors.append(f"角色不在项目角色卡中: {name}")
        goal = item.get("goal")
        if isinstance(goal, str) and len(goal.strip()) > PRESENT_GOAL_MAX:
            errors.append(f"present[{idx}].goal 超过 {PRESENT_GOAL_MAX} 字")
    return errors


def _check_hard(hard: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(hard, list):
        return ["hard 必须是数组"]
    for idx, item in enumerate(hard):
        if not isinstance(item, Mapping):
            continue
        for key in ("goal", "evidence"):
            value = item.get(key)
            if isinstance(value, str) and len(value.strip()) > HARD_TEXT_MAX:
                errors.append(f"hard[{idx}].{key} 超过 {HARD_TEXT_MAX} 字")
    return errors


def _check_info_gap(info_gap: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(info_gap, list):
        return ["info_gap 必须是数组"]
    for idx, item in enumerate(info_gap):
        if not isinstance(item, Mapping):
            continue
        fact = item.get("fact")
        if isinstance(fact, str) and len(fact.strip()) > FACT_MAX:
            errors.append(f"info_gap[{idx}].fact 超过 {FACT_MAX} 字")
    return errors


def _check_forbid(forbid: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(forbid, list):
        return ["forbid 必须是数组"]
    for idx, item in enumerate(forbid):
        if isinstance(item, str) and len(item.strip()) > FORBID_MAX:
            errors.append(f"forbid[{idx}] 超过 {FORBID_MAX} 字")
    return errors


def build_beat(
    data: Mapping[str, Any],
    *,
    project_id: int,
    seq: int,
    allowed_names: set[str],
    target_len_min: int,
    target_len_max: int,
    outline_chars: int,
    model: str,
    prompt_hash: str,
) -> Beat:
    """把一条 P1 原始 beat 转成 Beat；不合法抛 P1ParseError（带 seq）。"""
    if not isinstance(data, Mapping):
        raise P1ParseError(f"beat seq={seq}: 必须是对象")

    raw_seq = data.get("seq", seq)
    errors: list[str] = []
    if isinstance(raw_seq, bool) or not isinstance(raw_seq, int) or raw_seq <= 0:
        errors.append(f"seq 必须是正整数，当前 {raw_seq!r}")
    elif raw_seq != seq:
        errors.append(f"seq 必须从 1 连续编号（期望 {seq}，实际 {raw_seq}）")

    errors.extend(_check_scene(data.get("scene")))
    errors.extend(_check_present(data.get("present"), allowed_names))
    # P1 契约里 hard 是单个对象；落库字段是数组，这里统一成 [hard]。
    hard_value = data.get("hard")
    if isinstance(hard_value, Mapping):
        hard_value = [hard_value]
    errors.extend(_check_hard(hard_value))
    errors.extend(_check_info_gap(data.get("info_gap")))
    errors.extend(_check_forbid(data.get("forbid")))

    target_len = data.get("target_len")
    if isinstance(target_len, bool) or not isinstance(target_len, int):
        errors.append(f"target_len 必须是整数，当前 {target_len!r}")
    elif not (target_len_min <= target_len <= target_len_max):
        errors.append(
            f"target_len 必须在 {target_len_min}–{target_len_max} 之间，当前 {target_len}"
        )

    exit_text = data.get("exit")
    if exit_text is not None and not isinstance(exit_text, str):
        errors.append("exit 必须是字符串")
    elif isinstance(exit_text, str) and len(exit_text.strip()) > EXIT_MAX:
        errors.append(f"exit 超过 {EXIT_MAX} 字")

    if errors:
        raise P1ParseError(
            f"beat seq={seq} 校验失败: " + "; ".join(errors), errors=_prefix(seq, errors)
        )

    beat = Beat(
        project_id=project_id,
        seq=seq,
        scene=dict(data.get("scene") or {}),
        present=list(data.get("present") or []),
        focus=str(data.get("focus") or ""),
        silent=list(data.get("silent") or []),
        tone=str(data.get("tone") or ""),
        goals=[],
        hard=list(hard_value or []),
        soft=list(data.get("soft") or []),
        forbid=list(data.get("forbid") or []),
        info_gap=list(data.get("info_gap") or []),
        exit=str(data.get("exit") or ""),
        target_len=int(target_len),
        status="parsed",
        parse_meta={
            "mode": "p1",
            "milestone": "M3",
            "model": model,
            "prompt_hash": prompt_hash,
            "outline_chars": outline_chars,
        },
    )
    try:
        beat.validate()
    except ValidationError as exc:
        parts = _split_errors(exc)
        raise P1ParseError(
            f"beat seq={seq} 校验失败: " + "; ".join(parts),
            errors=_prefix(seq, parts),
        ) from exc
    return beat


# ------------------------------------------------------------------ 入口
def parse_outline(
    outline: str,
    characters: Sequence[Any],
    llm: Any,
    project_id: int,
    config: Mapping[str, Any] | None = None,
) -> list[Beat]:
    """调 P1 解析章纲；任何 beat 不合法整批拒绝，不写库。"""
    if not isinstance(project_id, int) or project_id <= 0:
        raise P1ParseError("project_id 必须是正整数")
    if not isinstance(outline, str) or not outline.strip():
        raise P1ParseError("章纲为空")
    text = outline.strip()
    if len(text) > MAX_OUTLINE_CHARS:
        raise P1ParseError(
            f"章纲 {len(text)} 字，超过 {MAX_OUTLINE_CHARS} 字上限；请拆章"
        )

    records = normalize_characters(characters)
    allowed_names = {record["name"] for record in records}
    limits = _limits(config)

    template = load_prompt()
    prompt = render_prompt(template, text, records)
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

    payload = llm.complete_json(prompt, system=P1_SYSTEM)
    if isinstance(payload, Mapping) and "beats" in payload:
        raw_beats = payload.get("beats")
    elif isinstance(payload, list):
        raise P1ParseError("P1 输出必须是 {\"beats\": [...]}，收到裸数组")
    else:
        raise P1ParseError("P1 输出缺少 beats 字段")
    if not isinstance(raw_beats, list):
        raise P1ParseError("beats 必须是数组")

    count = len(raw_beats)
    if not (limits["min_beats"] <= count <= limits["max_beats"]):
        raise P1ParseError(
            f"beats 数量 {count}，必须在 {limits['min_beats']}–{limits['max_beats']} 之间",
            errors=[f"beats 数量 {count}"],
        )

    model = str(getattr(llm, "model", "") or "")
    beats: list[Beat] = []
    errors: list[str] = []
    for idx, raw in enumerate(raw_beats, start=1):
        try:
            beats.append(
                build_beat(
                    raw,
                    project_id=project_id,
                    seq=idx,
                    allowed_names=allowed_names,
                    target_len_min=limits["target_len_min"],
                    target_len_max=limits["target_len_max"],
                    outline_chars=len(text),
                    model=model,
                    prompt_hash=prompt_hash,
                )
            )
        except P1ParseError as exc:
            errors.extend(exc.errors or [str(exc)])

    if errors:
        raise P1ParseError(
            "P1 整批拒绝（任一 beat 不合法即不落库）: " + "; ".join(errors),
            errors=errors,
        )
    return beats


def apply_beats(
    store: Store,
    project_id: int,
    beats: Sequence[Beat],
    replace: bool = False,
) -> list[Beat]:
    """落库；默认已有 beat 时拒绝，replace=True 在同一事务里替换。"""
    if not isinstance(project_id, int) or project_id <= 0:
        raise BeatApplyError("project_id 必须是正整数")
    if not beats:
        raise BeatApplyError("beats 为空，没有可写入的内容")

    existing = store.list_beats(project_id)
    if existing and not replace:
        raise BeatApplyError(
            f"项目已有 {len(existing)} 个 beat；如需重新解析请加 --replace"
        )

    created: list[Beat] = []
    with store.transaction():
        if existing and replace:
            store.delete_beats(project_id)
        for idx, beat in enumerate(beats, start=1):
            candidate = dataclasses.replace(beat, project_id=project_id, seq=idx)
            candidate.validate()
            created.append(store.create_beat(candidate))
    return created


# ------------------------------------------------------------------ 备份
def backup_db(db_path: str | Path, backups_dir: str | Path) -> Path:
    """把 app.db 复制到 backups_dir/app-YYYYmmdd-HHMMSS.db，返回备份路径。"""
    source = Path(db_path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"数据库不存在，无法备份: {source}")
    target_dir = Path(backups_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = target_dir / f"app-{stamp}.db"
    suffix = 2
    while target.exists():
        target = target_dir / f"app-{stamp}-{suffix}.db"
        suffix += 1
    shutil.copy2(source, target)
    return target
