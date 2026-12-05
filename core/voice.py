"""P0 voice profile 提取与校验（M1）。

流程：
1. 读 `prompts/p0_voice.md`，渲染 `{chapters}` `{characters}` `{genre}`。
2. 调 LLM（`complete_json`）拿 voice_profile。
3. 本地校验：schema、原文子串、anti_voice 具体性、角色覆盖。
4. 校验通过才写 `voice_profiles`（status=draft，version=max+1）。

任何提取/校验失败都抛 `VoiceExtractionError`，且不写库。
SQL 仍只在 `core/store.py`。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from core import config as config_module
from core.llm import LLMError
from core.models import (
    VAGUE_ANTI_VOICE,
    Character,
    ValidationError,
    VoiceProfile,
    now_iso,
)
from core.store import Store

PROMPT_FILENAME = "p0_voice.md"
PROMPT_PATH = config_module.REPO_ROOT / "prompts" / PROMPT_FILENAME
PROMPT_VARIABLES = ("{chapters}", "{characters}", "{genre}")

P0_SYSTEM = (
    "你是严谨的小说声音分析师。只依据用户提供的正文提取，"
    "所有引语必须逐字复制原文；不确定就报样本不足，绝不编造。只输出 JSON。"
)

# anti_voice 必须写成「不会说/不会做」的具体描述。
_ANTI_VOICE_MARKERS = re.compile(
    r"(不会|不说|绝不|从不|不主动|不轻易|不随口|不屑于|不肯)"
)
_VAGUE_ANTI_SUBSTRINGS = ("ooc", "人设", "崩人设", "符合设定")
_SENTENCE_LENGTHS = ("short", "medium", "long")


class VoiceExtractionError(RuntimeError):
    """P0 提取失败或 profile 校验不通过。"""

    def __init__(self, message: str, *, errors: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.errors = list(errors or [])


class InsufficientExamplesError(VoiceExtractionError):
    """正文样本不足；应提示作者补章节，而不是编造。"""

    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = [str(item) for item in missing]
        detail = "；".join(self.missing) if self.missing else "未说明缺什么"
        super().__init__(f"正文样本不足: {detail}", errors=self.missing)


# ------------------------------------------------------------------ prompt
def load_prompt(path: str | Path | None = None) -> str:
    target = Path(path).expanduser() if path is not None else PROMPT_PATH
    if not target.exists():
        raise VoiceExtractionError(f"P0 提示词不存在: {target}")
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise VoiceExtractionError(f"无法读取 P0 提示词 {target}: {exc}") from exc
    missing = [name for name in PROMPT_VARIABLES if name not in text]
    if missing:
        raise VoiceExtractionError(
            f"P0 提示词缺少变量: {', '.join(missing)}（{target}）"
        )
    return text


def render_prompt(
    template: str,
    chapter_texts: Sequence[str],
    characters: Sequence[Mapping[str, Any]],
    genre: str,
) -> str:
    chapters_block = _format_chapters(chapter_texts)
    characters_block = json.dumps(
        list(characters), ensure_ascii=False, indent=2
    )
    rendered = template
    rendered = rendered.replace("{chapters}", chapters_block)
    rendered = rendered.replace("{characters}", characters_block)
    rendered = rendered.replace("{genre}", genre or "未指定")
    return rendered


def _format_chapters(chapter_texts: Sequence[str]) -> str:
    blocks = []
    for idx, text in enumerate(chapter_texts, start=1):
        blocks.append(f"===== 正文样本 {idx} =====\n{text.strip()}")
    return "\n\n".join(blocks)


# ------------------------------------------------------------------ 输入归一
def _normalize_chapters(chapter_texts: str | Iterable[str]) -> list[str]:
    if isinstance(chapter_texts, str):
        texts = [chapter_texts]
    else:
        texts = list(chapter_texts)
    if not texts:
        raise VoiceExtractionError("chapter_texts 为空")
    normalized: list[str] = []
    for idx, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise VoiceExtractionError(f"第 {idx + 1} 段正文为空或不是字符串")
        normalized.append(text)
    return normalized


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
            raise VoiceExtractionError("角色卡缺少 name")
        return {
            "name": name.strip(),
            "role": str(item.get("role") or ""),
            "persona": str(item.get("persona") or ""),
            "secret": str(item.get("secret") or ""),
        }
    raise VoiceExtractionError(f"无法识别的角色卡: {item!r}")


def normalize_characters(characters: Iterable[Any]) -> list[dict[str, Any]]:
    records = [_character_record(item) for item in characters]
    names = [record["name"] for record in records]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise VoiceExtractionError(f"角色重名: {', '.join(duplicates)}")
    if not records:
        raise VoiceExtractionError("characters 为空，无法提取 voice")
    return records


# ------------------------------------------------------------------ 校验
def _thresholds(config: Mapping[str, Any] | None) -> tuple[int, int]:
    voice = (config or {}).get("voice") if isinstance(config, Mapping) else None
    voice = voice if isinstance(voice, Mapping) else {}
    # v3 §5.1 的下限是硬要求；config 只能上调，不能降到 3/2 以下。
    min_examples = max(3, int(voice.get("min_examples", 3)))
    min_anti = max(2, int(voice.get("min_anti_voice", 2)))
    return min_examples, min_anti


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_specific_anti_voice(text: str) -> tuple[bool, str]:
    lowered = text.strip().lower()
    if not lowered:
        return False, "不能为空"
    if lowered in VAGUE_ANTI_VOICE:
        return False, "过于空泛"
    if any(token in lowered for token in _VAGUE_ANTI_SUBSTRINGS):
        return False, "过于空泛（不要写 OOC/人设）"
    if not _ANTI_VOICE_MARKERS.search(lowered):
        return False, "必须写成「不会说/不会做」的具体描述"
    # 去掉标记词后仍要有具体内容，避免「不会说话」这种无信息描述。
    stripped = _ANTI_VOICE_MARKERS.sub("", lowered).strip("，。,. ！!？?")
    if len(stripped) < 3 or len(text.strip()) < 6:
        return False, "过于空泛，缺少具体台词或行为"
    return True, ""


def validate_voice_profile(
    profile: Mapping[str, Any],
    source_text: str,
    project_characters: Sequence[str],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """按 v3 §5.1 / §6 校验；返回 profile，失败抛 VoiceExtractionError。"""
    if not isinstance(profile, Mapping):
        raise VoiceExtractionError("voice_profile 必须是 JSON 对象")
    if not isinstance(source_text, str) or not source_text:
        raise VoiceExtractionError("source_text 为空，无法校验原文子串")

    min_examples, min_anti = _thresholds(config)
    expected = [str(name) for name in project_characters]
    errors: list[str] = []

    author = profile.get("author")
    if not isinstance(author, Mapping):
        errors.append("author 缺失或不是对象")
        author = {}
    style_summary = author.get("style_summary")
    if not _non_empty_str(style_summary):
        errors.append("author.style_summary 必填")
    quotes = author.get("sample_quotes")
    if not isinstance(quotes, list) or len(quotes) < 2:
        errors.append("author.sample_quotes 至少 2 条")
    else:
        for idx, quote in enumerate(quotes):
            if not _non_empty_str(quote):
                errors.append(f"author.sample_quotes[{idx}] 不能为空")
            elif quote not in source_text:
                errors.append(f"author.sample_quotes[{idx}] 不是原文子串: {quote!r}")

    characters = profile.get("characters")
    if not isinstance(characters, Mapping) or not characters:
        errors.append("characters 缺失或为空")
        characters = {}

    missing = [name for name in expected if name not in characters]
    if missing:
        errors.append(f"缺少项目角色: {', '.join(missing)}")
    extra = [str(name) for name in characters if str(name) not in expected]
    if extra:
        errors.append(f"出现项目外角色: {', '.join(sorted(extra))}")

    for name, voice in characters.items():
        if not isinstance(voice, Mapping):
            errors.append(f"characters.{name} 必须是对象")
            continue
        self_ref = voice.get("self_reference")
        if not isinstance(self_ref, list) or not self_ref:
            errors.append(f"characters.{name}.self_reference 至少 1 条")
        else:
            for idx, item in enumerate(self_ref):
                if not _non_empty_str(item):
                    errors.append(f"characters.{name}.self_reference[{idx}] 不能为空")

        sentence_len = voice.get("sentence_len")
        if sentence_len is not None and sentence_len not in _SENTENCE_LENGTHS:
            errors.append(f"characters.{name}.sentence_len 非法: {sentence_len!r}")

        for list_key in ("slang", "verbal_tics"):
            value = voice.get(list_key)
            if value is not None and (
                not isinstance(value, list)
                or any(not _non_empty_str(item) for item in value)
            ):
                errors.append(f"characters.{name}.{list_key} 必须是非空字符串数组")

        address_terms = voice.get("address_terms")
        if address_terms is not None and not isinstance(address_terms, Mapping):
            errors.append(f"characters.{name}.address_terms 必须是对象")

        anti = voice.get("anti_voice")
        if not isinstance(anti, list) or len(anti) < min_anti:
            errors.append(
                f"characters.{name}.anti_voice 至少 {min_anti} 条"
            )
        else:
            for idx, item in enumerate(anti):
                if not _non_empty_str(item):
                    errors.append(f"characters.{name}.anti_voice[{idx}] 不能为空")
                    continue
                ok, reason = _is_specific_anti_voice(item)
                if not ok:
                    errors.append(
                        f"characters.{name}.anti_voice[{idx}] {reason}: {item!r}"
                    )

        policy = voice.get("thought_spoken_policy")
        if not _non_empty_str(policy):
            errors.append(f"characters.{name}.thought_spoken_policy 必填")

        examples = voice.get("examples")
        if not isinstance(examples, list) or len(examples) < min_examples:
            errors.append(
                f"characters.{name}.examples 至少 {min_examples} 条"
            )
        else:
            for idx, example in enumerate(examples):
                if not _non_empty_str(example):
                    errors.append(f"characters.{name}.examples[{idx}] 不能为空")
                elif example not in source_text:
                    errors.append(
                        f"characters.{name}.examples[{idx}] 不是原文子串: {example!r}"
                    )

    if errors:
        raise VoiceExtractionError(
            "voice_profile 校验失败: " + "; ".join(errors), errors=errors
        )
    return dict(profile)


# ------------------------------------------------------------------ 提取
def extract_voice_profile(
    store: Store,
    project_id: int,
    chapter_texts: str | Iterable[str],
    characters: Iterable[Any],
    llm: Any,
    source_meta: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    prompt_path: str | Path | None = None,
) -> VoiceProfile:
    """调 P0 提取 profile；校验通过后写 draft（version=max+1）。"""
    project = store.get_project(project_id)
    if project is None:
        raise VoiceExtractionError(f"project 不存在: {project_id}")

    texts = _normalize_chapters(chapter_texts)
    records = normalize_characters(characters)
    names = [record["name"] for record in records]
    source_text = "\n".join(texts)
    meta = dict(source_meta or {})
    genre = str(meta.get("genre") or project.genre or "")

    template = load_prompt(prompt_path)
    prompt = render_prompt(template, texts, records, genre)

    if not hasattr(llm, "complete_json"):
        raise VoiceExtractionError("llm 缺少 complete_json(prompt, system=...) 方法")
    try:
        response = llm.complete_json(prompt, system=P0_SYSTEM)
    except LLMError as exc:
        raise VoiceExtractionError(f"P0 LLM 调用失败: {exc}") from exc

    if not isinstance(response, Mapping):
        raise VoiceExtractionError("P0 返回值不是 JSON 对象")
    if isinstance(response.get("voice_profile"), Mapping):
        response = response["voice_profile"]  # 容忍外层包一层

    if response.get("status") == "insufficient_examples":
        missing = response.get("missing")
        if isinstance(missing, str):
            missing = [missing]
        if not isinstance(missing, list):
            missing = []
        raise InsufficientExamplesError([str(item) for item in missing])

    profile = {
        "author": response.get("author"),
        "characters": response.get("characters"),
    }
    if not isinstance(profile["author"], Mapping) or not isinstance(
        profile["characters"], Mapping
    ):
        raise VoiceExtractionError("P0 返回缺少 author 或 characters")

    try:
        validated = validate_voice_profile(
            profile, source_text, names, config
        )
    except ValidationError as exc:  # 理论上 validate 已转成 VoiceExtractionError
        raise VoiceExtractionError(str(exc)) from exc

    calibration = response.get("calibration")
    if not isinstance(calibration, Mapping):
        calibration = {}
    calibration = {
        "rounds": list(calibration.get("rounds") or []),
        "ratings": dict(calibration.get("ratings") or {}),
        "notes": str(calibration.get("notes") or ""),
    }

    existing = store.list_voice_profiles(project_id)
    version = max((item.version for item in existing), default=0) + 1

    chapter_names = meta.get("chapters")
    if not isinstance(chapter_names, list) or len(chapter_names) != len(texts):
        chapter_names = [f"chapter_{idx + 1}" for idx in range(len(texts))]
    source = {
        "chapters": [str(name) for name in chapter_names],
        "chapter_chars": [len(text) for text in texts],
        "characters": names,
        "genre": genre,
        "model": str(getattr(llm, "model", "") or meta.get("model") or ""),
        "prompt": str(Path(prompt_path).expanduser() if prompt_path else PROMPT_PATH),
        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "extracted_at": now_iso(),
    }
    for key, value in meta.items():
        source.setdefault(key, value)

    candidate = VoiceProfile(
        project_id=project_id,
        version=version,
        profile=validated,
        source=source,
        calibration=calibration,
        status="draft",
    )
    try:
        with store.transaction():
            created = store.create_voice_profile(candidate)
    except ValidationError as exc:
        raise VoiceExtractionError(f"voice_profile 落库前校验失败: {exc}") from exc
    return created


# ------------------------------------------------------------------ 查询
def list_profiles(store: Store, project_id: int) -> list[VoiceProfile]:
    return store.list_voice_profiles(project_id)


def active_profile(store: Store, project_id: int) -> VoiceProfile | None:
    project = store.get_project(project_id)
    if project is None:
        raise VoiceExtractionError(f"project 不存在: {project_id}")
    if project.active_voice_profile_id is not None:
        profile = store.get_voice_profile(project.active_voice_profile_id)
        if profile is not None and profile.status == "active":
            return profile
    active = [
        item
        for item in store.list_voice_profiles(project_id)
        if item.status == "active"
    ]
    if not active:
        return None
    return max(active, key=lambda item: item.version)
