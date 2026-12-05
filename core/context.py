"""P2 上下文构建（M4 信息闸门）。

`build_context` 只产出 P2 允许看到的变量：
- 当前角色的 voice（只这一个角色的 profile）；
- 作者风格摘要 + 2 条样句；
- 场景（summary/location/time/atmosphere + 在场者名字，不含章纲原文）；
- 当前角色的目的；
- 该角色已知的事实（带 id）；
- 只含该角色在场的最近轮次；
- forbid / tone / focus / 密度 / 长度上限。

绝不输出：unknown_facts、beat.hard、beat.next、别人的 goal、别人的内心。
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

from core.models import Beat, Character, Turn, ValidationError
from core import knowledge as knowledge_module

PROMPT_VARIABLES = (
    "voice_current",
    "author_style",
    "scene",
    "goal",
    "known_facts",
    "last_turns",
    "forbid",
    "tone",
    "focus",
    "narration_density",
    "line_max",
    "narration_max",
)

MAX_LAST_TURNS = 6
ACTION_MAX = 30
SUBTEXT_MAX = 40
SCENE_KEYS = ("summary", "location", "time", "atmosphere")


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


def _name(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Character):
        return item.name
    if isinstance(item, Mapping):
        value = item.get("name")
        return str(value) if value else ""
    return ""


def _names(items: Iterable[Any]) -> list[str]:
    result: list[str] = []
    for item in items:
        name = _name(item)
        if name and name not in result:
            result.append(name)
    return result


def _profile_payload(profile: Any) -> dict[str, Any]:
    if profile is None:
        return {}
    if isinstance(profile, Mapping):
        return dict(profile)
    raw = getattr(profile, "profile", None)
    if isinstance(raw, Mapping):
        return dict(raw)
    raise ValidationError("voice profile 不是对象")


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _goal_for(beat: Beat, name: str) -> str:
    for item in beat.present:
        if isinstance(item, Mapping) and item.get("name") == name:
            return str(item.get("goal") or "")
    return ""


def _scene_payload(beat: Beat, present_names: Sequence[str], speaker_name: str) -> dict[str, Any]:
    scene: dict[str, Any] = {}
    for key in SCENE_KEYS:
        value = beat.scene.get(key) if isinstance(beat.scene, Mapping) else None
        if isinstance(value, str) and value.strip():
            scene[key] = value.strip()
    scene["present"] = list(present_names)
    scene["speaker"] = speaker_name
    # 明确剔除章纲原文/来源等可能越界的字段：这里只按白名单取值。
    return scene


def _turn_record(turn: Turn, speaker_id: int | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "idx": turn.idx,
        "speaker": f"#{turn.speaker_id}" if turn.speaker_id is not None else "",
        "action": turn.action,
        "line": turn.line,
        "narration": turn.narration,
    }
    if turn.thought and speaker_id is not None and turn.speaker_id == speaker_id:
        # 只让当前 speaker 看到自己的过去内心；别人的内心永不进 prompt。
        # 这与项目 POV 无关：角色视角附身时同样成立。
        record["thought"] = turn.thought
    return record


def build_context(
    beat: Beat,
    speaker: Character | str,
    present: Sequence[Any] | None,
    turns: Sequence[Turn],
    knowledge: Sequence[Any],
    profile: Any,
    config: Mapping[str, Any] | None,
    *,
    pov_character_id: int | None = None,
    character: Character | None = None,
) -> dict[str, str]:
    """构建 P2 的单轮变量字典（值均为可直接替换的字符串）。"""
    speaker_name = _name(speaker)
    if not speaker_name:
        raise ValidationError("build_context 需要 speaker.name")
    present_names = _names(present or []) or _names(beat.present)
    if speaker_name not in present_names:
        present_names = [speaker_name] + present_names

    payload = _profile_payload(profile)
    characters = payload.get("characters")
    characters = characters if isinstance(characters, Mapping) else {}
    voice = characters.get(speaker_name)
    if not isinstance(voice, Mapping):
        raise ValidationError(f"voice profile 缺少角色: {speaker_name}")

    voice_current: dict[str, Any] = {"name": speaker_name}
    if character is not None:
        if character.role:
            voice_current["role"] = character.role
        if character.persona:
            voice_current["persona"] = character.persona
        if character.secret:
            # 只有本人看得到自己的隐藏心事；其他角色的 context 不会带。
            voice_current["secret"] = character.secret
    for key, value in voice.items():
        if key in ("secret",):
            continue
        voice_current[key] = value

    # M2 校准产出的例句/反例句：有就带给 P2，空的就不占位。
    for key in ("calibrated_examples", "calibrated_rejections"):
        value = voice.get(key)
        if isinstance(value, list) and value:
            voice_current[key] = [str(item) for item in value]

    author = payload.get("author")
    author = author if isinstance(author, Mapping) else {}
    quotes = author.get("sample_quotes")
    quotes = [str(item) for item in quotes[:2]] if isinstance(quotes, list) else []
    author_style = {
        "style_summary": author.get("style_summary", ""),
        "sentence_len": author.get("sentence_len", ""),
        "narration_density": author.get("narration_density", ""),
        "humor": author.get("humor", ""),
        "slang": author.get("slang", []),
        "sample_quotes": quotes,
    }

    known = knowledge_module.known_facts(knowledge, speaker_name)

    # present 过滤：只保留该角色在场的轮次；speaker_id 用在场者表换成名字。
    id_to_name: dict[int, str] = {}
    for item in list(present or []) + [speaker]:
        if isinstance(item, Character) and item.id is not None and item.name:
            id_to_name[int(item.id)] = item.name
        elif isinstance(item, Mapping) and isinstance(item.get("id"), int) and item.get("name"):
            id_to_name[int(item["id"])] = str(item["name"])
    # thought 可见性按「这条 turn 的说话人是不是当前 speaker」判断，
    # 而不是按项目 POV；这样角色 A 的内心不会进角色 B 的 prompt。
    speaker_id = (
        int(speaker.id)
        if isinstance(speaker, Character) and speaker.id is not None
        else None
    )
    last_turns: list[dict[str, Any]] = []
    for turn in turns:
        present_on_turn = _names(turn.present) if isinstance(turn.present, list) else []
        if present_on_turn and speaker_name not in present_on_turn:
            continue
        record = _turn_record(turn, speaker_id)
        token = str(record.get("speaker") or "")
        if token.startswith("#") and token[1:].isdigit():
            record["speaker"] = id_to_name.get(int(token[1:]), token)
        last_turns.append(record)
    last_turns = last_turns[-MAX_LAST_TURNS:]

    focus = beat.focus
    narration_density = str(author.get("narration_density") or "medium")

    return {
        "voice_current": _dumps(voice_current),
        "author_style": _dumps(author_style),
        "scene": _dumps(_scene_payload(beat, present_names, speaker_name)),
        "goal": _goal_for(beat, speaker_name) or "（本场没有写明目的，按角色性格自然反应）",
        "known_facts": _dumps(known) if known else "[]",
        "last_turns": _dumps(last_turns) if last_turns else "[]",
        "forbid": _dumps(list(beat.forbid)),
        "tone": beat.tone,
        "focus": focus,
        "narration_density": narration_density,
        "line_max": str(_int_setting(config, "line_max", 50)),
        "narration_max": str(_int_setting(config, "narration_max", 100)),
    }


def render_prompt(template: str, variables: Mapping[str, str]) -> str:
    """把 `{var}` 替换成 build_context 的值；缺变量直接报错。"""
    missing = [name for name in PROMPT_VARIABLES if name not in variables]
    if missing:
        raise ValidationError(f"context 缺少变量: {', '.join(missing)}")
    rendered = template
    for name in PROMPT_VARIABLES:
        rendered = rendered.replace("{" + name + "}", str(variables[name]))
    return rendered
