"""P3 判定（M5a）。

职责：
- 读 take / beat / project / voice_profile / turns，构造 P3 变量；
- 调 P3，校验 `status|reason|missing|intervention|ooc_flags|new_fact_flags`；
- `judge_take` 把结果写进 `takes.judge_json`（含 raw/model/prompt_hash/judged_at）；
- `judge_snapshot` 供 play 内部使用，不落库。

边界：
- 只读 turns/lines，绝不写 turn/line；
- SQL 只在 `core/store.py`；
- 判定规则（pass/continue/over/stall）在 prompt 里，代码只做结构与枚举校验。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from core import config as config_module
from core.models import Beat, Turn, ValidationError, VoiceProfile, now_iso

PROMPT_FILENAME = "p3_judge.md"
PROMPT_PATH = config_module.REPO_ROOT / "prompts" / PROMPT_FILENAME
P3_VARIABLES = ("beat", "turns", "voice_summary")

JUDGE_STATUSES = ("pass", "continue", "over", "stall")
INTERVENTION_TYPES = ("event", "shift", "exit")

P3_SYSTEM = (
    "你是小说场景的判定器。只根据已经发生的轮次和给定的 beat 判定状态，"
    "不写下一轮、不替角色说话、不给角色下指令。只输出 JSON。"
)


class JudgeError(ValidationError):
    """P3 输出不合规，或 judge 前置条件缺失。"""


def load_prompt(path: str | Path | None = None) -> str:
    target = Path(path).expanduser() if path is not None else PROMPT_PATH
    if not target.exists():
        raise JudgeError(f"P3 提示词不存在: {target}")
    text = target.read_text(encoding="utf-8")
    missing = [name for name in P3_VARIABLES if "{" + name + "}" not in text]
    if missing:
        raise JudgeError(f"P3 提示词缺少变量: {', '.join(missing)}")
    return text


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _name_of(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        value = item.get("name")
        return str(value) if value else ""
    value = getattr(item, "name", "")
    return str(value) if value else ""


# ------------------------------------------------------------------ 变量构建
def beat_payload(beat: Beat) -> dict[str, Any]:
    """P3 看到的完整 beat；P3 是服务端判定器，可以看到 hard/info_gap。"""
    return {
        "seq": beat.seq,
        "scene": beat.scene,
        "present": beat.present,
        "focus": beat.focus,
        "silent": list(beat.silent),
        "tone": beat.tone,
        "goals": beat.goals,
        "hard": list(beat.hard),
        "soft": list(beat.soft),
        "forbid": list(beat.forbid),
        "info_gap": list(beat.info_gap),
        "exit": beat.exit,
    }


def voice_summary(profile: VoiceProfile | Mapping[str, Any] | None) -> dict[str, Any]:
    """每个角色的 voice + anti_voice；secret 永不出现在 P3 输入里。"""
    if profile is None:
        return {}
    if isinstance(profile, VoiceProfile):
        data = profile.profile
    elif isinstance(profile, Mapping):
        raw = profile.get("profile")
        data = raw if isinstance(raw, Mapping) else profile
    else:
        raw = getattr(profile, "profile", None)
        data = raw if isinstance(raw, Mapping) else {}

    characters = data.get("characters")
    characters = characters if isinstance(characters, Mapping) else {}
    result: dict[str, Any] = {}
    for name, voice in characters.items():
        if not isinstance(voice, Mapping):
            continue
        cleaned = {
            key: value
            for key, value in voice.items()
            if key not in ("secret",)
        }
        anti = voice.get("anti_voice")
        result[str(name)] = {
            "voice": cleaned,
            "anti_voice": [str(item) for item in anti] if isinstance(anti, list) else [],
        }
    return result


def _speaker_name(
    turn: Turn | Mapping[str, Any],
    id_to_name: Mapping[int, str] | None,
) -> str:
    if isinstance(turn, Mapping):
        speaker = turn.get("speaker")
        if speaker:
            return str(speaker)
        speaker_id = turn.get("speaker_id")
    else:
        speaker_id = turn.speaker_id
    if speaker_id is None:
        return ""
    if id_to_name and _is_int(speaker_id):
        return str(id_to_name.get(int(speaker_id), ""))
    return f"#{speaker_id}"


def _turn_record(
    turn: Turn | Mapping[str, Any],
    id_to_name: Mapping[int, str] | None,
) -> dict[str, Any]:
    if isinstance(turn, Mapping):
        present = turn.get("present")
        return {
            "idx": turn.get("idx"),
            "speaker": _speaker_name(turn, id_to_name),
            "action": str(turn.get("action") or ""),
            "line": str(turn.get("line") or ""),
            "thought": str(turn.get("thought") or ""),
            "narration": str(turn.get("narration") or ""),
            "present": [str(item) for item in present] if isinstance(present, list) else [],
        }
    return {
        "idx": turn.idx,
        "speaker": _speaker_name(turn, id_to_name),
        "action": turn.action,
        "line": turn.line,
        "thought": turn.thought,
        "narration": turn.narration,
        "present": [_name_of(item) for item in turn.present if _name_of(item)],
    }


def build_variables(
    beat: Beat,
    turns: Sequence[Turn | Mapping[str, Any]],
    voice: Mapping[str, Any] | VoiceProfile | None,
    *,
    id_to_name: Mapping[int, str] | None = None,
) -> dict[str, str]:
    records = [_turn_record(turn, id_to_name) for turn in turns]
    return {
        "beat": _dumps(beat_payload(beat)),
        "turns": _dumps(records),
        "voice_summary": _dumps(
            voice if isinstance(voice, Mapping) else voice_summary(voice)
        ),
    }


def render_prompt(template: str, variables: Mapping[str, str]) -> str:
    missing = [name for name in P3_VARIABLES if name not in variables]
    if missing:
        raise JudgeError(f"P3 缺少变量: {', '.join(missing)}")
    rendered = template
    for name in P3_VARIABLES:
        rendered = rendered.replace("{" + name + "}", str(variables[name]))
    return rendered


# -------------------------------------------------------------------- 校验
def _flag_turn(value: Any, field: str, index: int) -> int:
    if not _is_int(value) or int(value) < 1:
        raise JudgeError(f"{field}[{index}].turn 必须是 >=1 的整数")
    return int(value)


def validate_judge(payload: Any) -> dict[str, Any]:
    """校验 P3 JSON；缺字段、枚举错、flags 结构错一律拒绝。"""
    if not isinstance(payload, Mapping):
        raise JudgeError("P3 输出必须是 JSON 对象")

    required = (
        "status",
        "reason",
        "missing",
        "intervention",
        "ooc_flags",
        "new_fact_flags",
    )
    for key in required:
        if key not in payload:
            raise JudgeError(f"P3 输出缺少字段: {key}")

    status = payload.get("status")
    if status not in JUDGE_STATUSES:
        raise JudgeError(
            f"P3 status 非法: {status!r}（允许 {', '.join(JUDGE_STATUSES)}）"
        )

    reason = payload.get("reason")
    if not isinstance(reason, str):
        raise JudgeError("P3 reason 必须是字符串")

    missing = payload.get("missing")
    if not isinstance(missing, list) or any(
        not isinstance(item, str) for item in missing
    ):
        raise JudgeError("P3 missing 必须是字符串数组")

    intervention = payload.get("intervention")
    if intervention is not None:
        if not isinstance(intervention, Mapping):
            raise JudgeError("P3 intervention 必须是对象或 null")
        kind = intervention.get("type")
        if kind not in INTERVENTION_TYPES:
            raise JudgeError(
                f"P3 intervention.type 非法: {kind!r}"
                f"（允许 {', '.join(INTERVENTION_TYPES)}）"
            )
        text = intervention.get("text")
        if not isinstance(text, str) or not text.strip():
            raise JudgeError("P3 intervention.text 必须是非空字符串")
        if len(text) > 200:
            raise JudgeError("P3 intervention.text 超过 200 字")
        intervention = {"type": kind, "text": text.strip()}

    ooc_flags = payload.get("ooc_flags")
    if not isinstance(ooc_flags, list):
        raise JudgeError("P3 ooc_flags 必须是数组")
    normalized_ooc: list[dict[str, Any]] = []
    for index, flag in enumerate(ooc_flags):
        if not isinstance(flag, Mapping):
            raise JudgeError(f"P3 ooc_flags[{index}] 必须是对象")
        if "turn" not in flag or "reason" not in flag:
            raise JudgeError(f"P3 ooc_flags[{index}] 缺少 turn/reason")
        turn = _flag_turn(flag.get("turn"), "ooc_flags", index)
        flag_reason = flag.get("reason")
        if not isinstance(flag_reason, str) or not flag_reason.strip():
            raise JudgeError(f"P3 ooc_flags[{index}].reason 必须是非空字符串")
        normalized_ooc.append({"turn": turn, "reason": flag_reason.strip()})

    new_facts = payload.get("new_fact_flags")
    if not isinstance(new_facts, list):
        raise JudgeError("P3 new_fact_flags 必须是数组")
    normalized_new: list[dict[str, Any]] = []
    for index, flag in enumerate(new_facts):
        if not isinstance(flag, Mapping):
            raise JudgeError(f"P3 new_fact_flags[{index}] 必须是对象")
        if "turn" not in flag or "claim" not in flag:
            raise JudgeError(f"P3 new_fact_flags[{index}] 缺少 turn/claim")
        turn = _flag_turn(flag.get("turn"), "new_fact_flags", index)
        claim = flag.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            raise JudgeError(f"P3 new_fact_flags[{index}].claim 必须是非空字符串")
        normalized_new.append({"turn": turn, "claim": claim.strip()})

    return {
        "status": status,
        "reason": reason,
        "missing": list(missing),
        "intervention": intervention,
        "ooc_flags": normalized_ooc,
        "new_fact_flags": normalized_new,
    }


# -------------------------------------------------------------------- 调用
def judge_snapshot(
    beat: Beat,
    turns: Sequence[Turn | Mapping[str, Any]],
    voice: Mapping[str, Any] | VoiceProfile | None,
    llm: Any,
    config: Mapping[str, Any] | None,
    *,
    id_to_name: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """play 内部使用：判定当前快照，不写库。返回带 raw/model/prompt_hash 的结果。"""
    if llm is None:
        raise JudgeError("judge_snapshot 需要 LLMClient（或 fake LLM）")
    template = load_prompt()
    variables = build_variables(beat, turns, voice, id_to_name=id_to_name)
    prompt = render_prompt(template, variables)
    raw = llm.complete_json(prompt, system=P3_SYSTEM)
    result = validate_judge(raw)
    result.update(
        {
            "raw": raw,
            "model": str(getattr(llm, "model", "") or ""),
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "judged_at": now_iso(),
        }
    )
    return result


def judge_take(
    store: Any,
    take_id: int,
    llm: Any,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """判定一条已存在的 take，只读 turns/lines，写 takes.judge_json。"""
    if llm is None:
        raise JudgeError("judge_take 需要 LLMClient（或 fake LLM）")
    cfg = config if config is not None else config_module.load_config()

    take = store.get_take(int(take_id))
    if take is None:
        raise JudgeError(f"take 不存在: {take_id}")
    beat = store.get_beat(int(take.beat_id))  # type: ignore[arg-type]
    if beat is None:
        raise JudgeError(f"take {take_id} 的 beat 不存在: {take.beat_id}")
    project = store.get_project(int(beat.project_id))  # type: ignore[arg-type]
    if project is None:
        raise JudgeError(f"beat {beat.id} 的 project 不存在: {beat.project_id}")

    profile_id = take.voice_profile_id or project.active_voice_profile_id
    profile = store.get_voice_profile(int(profile_id)) if profile_id else None
    if profile is None:
        raise JudgeError(f"take {take_id} 缺少 voice_profile")

    turns = store.list_turns(int(take_id))
    # 只读：lines 不参与 P3 变量（turn 已含 action/line/thought/narration），
    # 这里读一次只为确认行随 take 一起存在，不做任何写入。
    store.list_lines(int(take_id))

    characters = store.list_characters(int(project.id))  # type: ignore[arg-type]
    id_to_name = {
        int(character.id): character.name
        for character in characters
        if character.id is not None
    }

    result = judge_snapshot(
        beat,
        turns,
        profile,
        llm,
        cfg,
        id_to_name=id_to_name,
    )
    with store.transaction():
        store.update_take(int(take_id), judge=result)
    return result
