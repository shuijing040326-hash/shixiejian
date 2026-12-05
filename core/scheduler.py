"""选人调度（M4）。

确定性公式（v3 §8）：

    score = 0.45 * topic_relevance + 0.15 * named
          + 0.25 * silence_score + 0.15 * focus_bonus
          + participation_bonus

- `participation_bonus`：从未开口，或距上次开口 ≥4 轮，额外 +0.2，
  让长期不说话的配角也能插话；silent / 连说上限仍然优先。

- `silent` 角色不参与选人；
- 同角色连说：focus ≤ `focus_max_repeat`（默认 4），其他人 ≤ `max_repeat`（默认 2）；
- `thought` / 纯动作轮不算 spoken turn，不增加连说计数；
- 无人过阈值 → 返回 None（写 silence 轮，不调模型）。

本模块不调模型、不写库。
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from core.models import Beat, Character, Turn

_PUNCT = re.compile(
    r"[\s，。！？、；：“”‘’（）《》〈〉【】…—\-·,.!?;:\"'()\[\]{}<>/\\|~`]+"
)

PARTICIPATION_BONUS = 0.2
PARTICIPATION_GAP = 4


def _rules(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    section = config.get("rules")
    return section if isinstance(section, Mapping) else {}


def _number(config: Mapping[str, Any] | None, name: str, default: float) -> float:
    value = _rules(config).get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def _name(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Character):
        return item.name
    if isinstance(item, Mapping):
        return str(item.get("name") or "")
    return ""


def _present_names(beat: Beat, present: Sequence[Any] | None) -> list[str]:
    source = list(present) if present is not None else list(beat.present)
    names: list[str] = []
    for item in source:
        name = _name(item)
        if name and name not in names:
            names.append(name)
    return names


def _id_map(present: Sequence[Any] | None) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for item in present or []:
        if isinstance(item, Character) and item.id is not None:
            mapping[int(item.id)] = item.name
        elif isinstance(item, Mapping):
            value = item.get("id")
            if isinstance(value, int) and not isinstance(value, bool):
                mapping[value] = str(item.get("name") or "")
    return mapping


def _clean(text: str) -> str:
    return _PUNCT.sub("", text or "")


def _bigrams(text: str) -> set[str]:
    cleaned = _clean(text)
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _spoken(turn: Turn) -> bool:
    return bool((turn.line or "").strip())


def _turn_text(turn: Turn) -> str:
    return " ".join(
        part for part in (turn.line, turn.action, turn.narration) if part
    )


def repeat_limit(beat: Beat, name: str, config: Mapping[str, Any] | None = None) -> int:
    if name == beat.focus:
        return int(_number(config, "focus_max_repeat", 4))
    return int(_number(config, "max_repeat", 2))


def spoken_streak(
    turns: Sequence[Turn],
    id_to_name: Mapping[int, str] | None = None,
) -> tuple[str | None, int]:
    """从末尾往前数：同一个人连续说了几句（thought/纯动作不算）。"""
    speaker_id: int | None = None
    count = 0
    for turn in reversed(list(turns)):
        if turn.speaker_id is None:
            break
        if not _spoken(turn):
            # thought / 纯动作：不算 spoken，也不打断连续性。
            continue
        if speaker_id is None:
            speaker_id = turn.speaker_id
            count = 1
        elif turn.speaker_id == speaker_id:
            count += 1
        else:
            break
    name = None
    if speaker_id is not None and id_to_name:
        name = id_to_name.get(int(speaker_id))
    return name, count


def _goal_for(beat: Beat, name: str) -> str:
    for item in beat.present:
        if isinstance(item, Mapping) and item.get("name") == name:
            return str(item.get("goal") or "")
    return ""


def _topic_relevance(beat: Beat, name: str, recent_text: str) -> float:
    goal = _goal_for(beat, name)
    if not recent_text or not goal:
        return 0.8
    goal_grams = _bigrams(goal)
    if not goal_grams:
        return 0.8
    hit = len(goal_grams & _bigrams(recent_text))
    ratio = min(1.0, hit / len(goal_grams))
    return 0.8 + 0.2 * ratio


def _silence_score(turns: Sequence[Turn], speaker_id: int | None) -> float:
    """离上次开口越久越高；silence 轮也算时间流逝（否则会永久沉默）。"""
    if speaker_id is None or not turns:
        return 1.0
    last_pos = None
    for pos, turn in enumerate(turns):
        if turn.speaker_id == speaker_id and _spoken(turn):
            last_pos = pos
    if last_pos is None:
        return 1.0
    gap = len(turns) - 1 - last_pos
    return min(1.0, gap / 2.0)


def participation_bonus(
    turns: Sequence[Turn], speaker_id: int | None
) -> float:
    """配角参与分：从未开口，或距上次开口 ≥4 轮，加 0.2。"""
    if speaker_id is None:
        return 0.0
    last_pos: int | None = None
    for pos, turn in enumerate(turns):
        if turn.speaker_id == speaker_id and _spoken(turn):
            last_pos = pos
    if last_pos is None:
        return PARTICIPATION_BONUS
    gap = len(turns) - 1 - last_pos
    return PARTICIPATION_BONUS if gap >= PARTICIPATION_GAP else 0.0


def score_candidate(
    beat: Beat,
    name: str,
    *,
    turns: Sequence[Turn],
    present: Sequence[Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> float:
    """单个候选人的分数（供调试/测试）。"""
    id_to_name = _id_map(present)
    speaker_id = next(
        (cid for cid, cname in id_to_name.items() if cname == name), None
    )
    recent = [turn for turn in turns if _spoken(turn)][-2:]
    recent_text = " ".join(_turn_text(turn) for turn in recent)
    named = 0.0
    if recent and name in recent_text:
        named = 1.0
    topic = _topic_relevance(beat, name, recent_text)
    silence = _silence_score(turns, speaker_id)
    focus = 1.0 if name == beat.focus else 0.0
    participation = participation_bonus(turns, speaker_id)
    return (
        0.45 * topic
        + 0.15 * named
        + 0.25 * silence
        + 0.15 * focus
        + participation
    )


def pick(
    beat: Beat,
    turns: Sequence[Turn],
    config: Mapping[str, Any] | None = None,
    *,
    present: Sequence[Any] | None = None,
) -> str | None:
    """选下一个说话人；没人过阈值返回 None（silence）。"""
    names = _present_names(beat, present)
    if not names:
        return None
    silent = set(beat.silent or [])
    id_to_name = _id_map(present)
    last_name, streak = spoken_streak(turns, id_to_name)
    threshold = _number(config, "threshold", 0.6)

    scored: list[tuple[float, int, str]] = []
    for order, name in enumerate(names):
        if name in silent:
            continue
        if name == last_name and streak >= repeat_limit(beat, name, config):
            continue
        score = score_candidate(
            beat, name, turns=turns, present=present, config=config
        )
        scored.append((round(score, 6), -order, name))

    if not scored:
        return None
    best_score, _, best_name = max(
        scored,
        key=lambda item: (item[0], item[2] == beat.focus, item[1]),
    )
    if best_score < threshold:
        return None
    return best_name
