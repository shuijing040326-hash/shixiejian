"""M4 本地规则守门（P3 判定留给 M5）。

这一层只做确定性校验：
- 长度：line/narration/action/subtext；
- thought 权限：仅 POV；
- silent 角色不得有台词；
- reveals：必须存在、说话人知道、不是全员已知；
- no_new_facts：line/thought/narration 不得命中未知事实的 3-gram；
- 舞台指示：拒绝「努力摆出 / 做出一副」这类导演说明。

校验失败抛 `RuleViolation`，调用方负责「不写库 + 重试一次」。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from core import knowledge as knowledge_module
from core.models import Character, Knowledge, ValidationError

ACTION_MAX = 30
SUBTEXT_MAX = 40
STAGE_DIRECTION_MARKERS = (
    "努力摆出",
    "试图摆出",
    "做出一副",
    "装出一副",
    "摆出一副",
)
TEXT_FIELDS = ("action", "line", "thought", "narration", "subtext")


class RuleViolation(ValidationError):
    """本轮输出违反硬规则。"""

    def __init__(self, message: str, *, errors: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.errors = [str(item) for item in (errors or [])]


def _section(config: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    section = config.get(name)
    return section if isinstance(section, Mapping) else {}


def _limit(config: Mapping[str, Any] | None, name: str, default: int) -> int:
    value = _section(config, "voice").get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return default
    return value


def _reveal_id(item: Any) -> int | None:
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return item
    if isinstance(item, Mapping):
        value = item.get("knowledge_id", item.get("id"))
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def normalize_reveals(reveals: Any) -> list[int]:
    if reveals is None:
        return []
    if not isinstance(reveals, list):
        raise RuleViolation("reveals 必须是数组")
    result: list[int] = []
    for item in reveals:
        kid = _reveal_id(item)
        if kid is None:
            raise RuleViolation(f"reveals 项不是 knowledge.id: {item!r}")
        if kid not in result:
            result.append(kid)
    return result


def check_reveals(
    reveals: Sequence[int],
    *,
    speaker: Character,
    present_names: Sequence[str],
    knowledge: Sequence[Knowledge],
) -> None:
    rows = {item.id: item for item in knowledge if item.id is not None}
    errors: list[str] = []
    for kid in reveals:
        row = rows.get(kid)
        if row is None:
            errors.append(f"reveals 指向不存在的 knowledge: {kid}")
            continue
        known = set(row.known_by)
        if speaker.name not in known:
            errors.append(f"reveals 含说话人不知道的事实: {kid}")
        if known >= set(present_names):
            errors.append(f"reveals 含全员已知的事实: {kid}")
    if errors:
        raise RuleViolation("; ".join(errors), errors=errors)


def check_no_new_facts(
    text: str,
    unknown_facts: Sequence[dict[str, Any]],
    *,
    field: str,
    speaker: str | None = None,
    names: Sequence[str] = (),
) -> None:
    hits = knowledge_module.validate_no_leak(
        text, unknown_facts, speaker=speaker, names=names
    )
    if hits:
        detail = "；".join(
            f"{field} 命中未知事实 #{hit['id']}「{hit.get('ngram') or hit.get('bigram')}」" for hit in hits
        )
        raise RuleViolation(detail, errors=[detail])


def validate_turn_output(
    payload: Any,
    *,
    speaker: Character,
    pov_character_id: int | None,
    present_names: Sequence[str],
    knowledge: Sequence[Knowledge],
    silent_names: Sequence[str] = (),
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """校验 P2 单轮输出，返回可落库的规范字典。"""
    if not isinstance(payload, Mapping):
        raise RuleViolation("P2 输出必须是 JSON 对象")

    values: dict[str, str] = {}
    errors: list[str] = []
    for field in TEXT_FIELDS:
        raw = payload.get(field, "")
        if raw is None:
            raw = ""
        if not isinstance(raw, str):
            errors.append(f"{field} 必须是字符串")
            raw = ""
        values[field] = raw.strip()
    if errors:
        raise RuleViolation("; ".join(errors), errors=errors)

    line_max = _limit(config, "line_max", 50)
    narration_max = _limit(config, "narration_max", 100)

    if len(values["line"]) > line_max:
        errors.append(f"line 超过 {line_max} 字")
    if len(values["narration"]) > narration_max:
        errors.append(f"narration 超过 {narration_max} 字")
    if len(values["action"]) > ACTION_MAX:
        errors.append(f"action 超过 {ACTION_MAX} 字")
    if len(values["subtext"]) > SUBTEXT_MAX:
        errors.append(f"subtext 超过 {SUBTEXT_MAX} 字")

    # thought 只给 POV；非 POV 必须空。
    if values["thought"] and (
        pov_character_id is None or speaker.id != pov_character_id
    ):
        errors.append("thought 只允许 POV 角色")

    # silent 角色不得有台词。
    if values["line"] and speaker.name in set(silent_names):
        errors.append(f"silent 角色不得有台词: {speaker.name}")

    # 舞台指示。
    for field in ("action", "narration"):
        for marker in STAGE_DIRECTION_MARKERS:
            if marker in values[field]:
                errors.append(f"{field} 是舞台指示（{marker}），要写可见神态")
                break

    reveals = normalize_reveals(payload.get("reveals", []))

    if errors:
        raise RuleViolation("; ".join(errors), errors=errors)

    check_reveals(
        reveals,
        speaker=speaker,
        present_names=present_names,
        knowledge=knowledge,
    )

    unknown = knowledge_module.unknown_facts(knowledge, speaker.name)
    if unknown:
        for field in ("line", "thought", "narration"):
            check_no_new_facts(
                values[field], unknown, field=field, speaker=speaker.name,
                names=present_names,
            )

    return {
        "action": values["action"],
        "line": values["line"],
        "thought": values["thought"],
        "narration": values["narration"],
        "subtext": values["subtext"],
        "reveals": reveals,
    }


def validate_post_reveal(
    *,
    line: str,
    thought: str,
    narration: str,
    speaker_name: str,
    knowledge: Sequence[Knowledge],
    names: Sequence[str] = (),
) -> None:
    """apply_reveals 之后再查一次：不能提仍未公开的事实。"""
    unknown = knowledge_module.unknown_facts(knowledge, speaker_name)
    if not unknown:
        return
    for field, text in (("line", line), ("thought", thought), ("narration", narration)):
        check_no_new_facts(
            text, unknown, field=field, speaker=speaker_name, names=names
        )
