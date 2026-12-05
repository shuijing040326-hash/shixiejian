"""M4/M5a 推演：单个 beat 跑 take（P2 单轮生成 + 信息闸门 + P3 判定）。

执行顺序严格按 v3 §9.1：

    scheduler.pick
      → context.build（已知事实 / 当前 voice / 作者风格）
      → llm.complete_json(P2)
      → 长度 / thought 权限 / silent / reveals 校验
      → knowledge.apply_reveals（见证者 = 全场）
      → 仍未公开事实的泄漏复检
      → 写 turn + lines（一个事务）
      → 每 judge_every 轮或最后一轮 → P3 → 写 verdict / judge_json
    → 每轮提交；失败保留已提交轮次，take 标 failed

不传 `judge_llm` 时保持 M4 行为；不传 `judge_llm` 的调用方不会触发 P3。
M5b 的 resume / 分叉不在本模块。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from core import config as config_module
from core import context as context_module
from core import db as db_module
from core import judge as judge_module
from core import knowledge as knowledge_module
from core import scheduler
from core import rules
from core.llm import LLMError  # noqa: F401 - 供调用方捕获同一异常族
from core.models import (
    Beat,
    Character,
    Knowledge,
    Line,
    Project,
    Take,
    Turn,
    ValidationError,
    VoiceProfile,
)
from core.store import Store

PROMPT_FILENAME = "p2_turn.md"
PROMPT_PATH = config_module.REPO_ROOT / "prompts" / PROMPT_FILENAME

P2_SYSTEM = (
    "你是小说场景里的单轮执行器。每一轮只写一个人的一句话/一个动作/一个神态，"
    "只使用给定的事实，不编剧情、不写别人的内心、不写舞台指示。只输出 JSON。"
)

SILENCE_TEXT = "沉默"


class PlayError(RuntimeError):
    """play 前置条件不满足（无 active profile、角色缺失等）。"""


def load_prompt(path: str | Path | None = None) -> str:
    target = Path(path).expanduser() if path is not None else PROMPT_PATH
    if not target.exists():
        raise PlayError(f"P2 提示词不存在: {target}")
    text = target.read_text(encoding="utf-8")
    missing = [
        name for name in context_module.PROMPT_VARIABLES if "{" + name + "}" not in text
    ]
    if missing:
        raise PlayError(f"P2 提示词缺少变量: {', '.join(missing)}")
    return text


def _rules_section(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    section = config.get("rules")
    return section if isinstance(section, Mapping) else {}


def _max_turns(config: Mapping[str, Any] | None, override: int | None) -> int:
    return _rules_int(config, "max_turns", 8, override=override)


def _rules_int(
    config: Mapping[str, Any] | None,
    name: str,
    default: int,
    *,
    override: int | None = None,
    minimum: int = 1,
) -> int:
    value = override if override is not None else _rules_section(config).get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PlayError(f"{name} 必须是 >= {minimum} 的整数")
    return value


def _character_map(characters: Sequence[Character]) -> dict[str, Character]:
    return {character.name: character for character in characters}


def _seed_knowledge(store: Store, beat: Beat) -> list[Knowledge]:
    """首次 play beat 时，把 info_gap 落成 knowledge 行。"""
    existing = store.list_knowledge(int(beat.id))  # type: ignore[arg-type]
    if existing:
        return existing
    if not beat.info_gap:
        return []
    with store.transaction():
        for gap in beat.info_gap:
            if not isinstance(gap, Mapping):
                continue
            fact = str(gap.get("fact") or "").strip()
            known_by = [str(name) for name in (gap.get("known_by") or [])]
            if not fact or not known_by:
                continue
            store.create_knowledge(
                Knowledge(beat_id=int(beat.id), fact=fact, known_by=known_by)  # type: ignore[arg-type]
            )
    return store.list_knowledge(int(beat.id))  # type: ignore[arg-type]


def _snapshot_knowledge(store: Store, beat_id: int) -> list[tuple[int, list[str], int | None]]:
    """记录 beat 的初始知情状态；每条 take 都从同一状态起跑。"""
    return [
        (int(row.id), list(row.known_by), row.source_turn_id)  # type: ignore[arg-type]
        for row in store.list_knowledge(beat_id)
    ]


def _restore_knowledge(
    store: Store, snapshot: Sequence[tuple[int, list[str], int | None]]
) -> None:
    """把 knowledge 恢复到 take 开始前的状态，保证 3 条 take 相互独立。"""
    with store.transaction():
        for knowledge_id, known_by, source_turn_id in snapshot:
            store.update_knowledge(
                knowledge_id,
                known_by=list(known_by),
                source_turn_id=source_turn_id,
            )


def _add_lines(
    store: Store,
    take_id: int,
    turn_id: int,
    speaker_name: str,
    output: Mapping[str, Any],
    *,
    is_silent_turn: bool = False,
) -> list[Line]:
    lines: list[Line] = []
    if is_silent_turn:
        lines.append(
            store.create_line(
                Line(
                    take_id=take_id,
                    turn_id=turn_id,
                    type="env",
                    who="",
                    text=SILENCE_TEXT,
                    used=False,
                )
            )
        )
        return lines

    if output.get("line"):
        lines.append(
            store.create_line(
                Line(
                    take_id=take_id,
                    turn_id=turn_id,
                    type="dialogue",
                    who=speaker_name,
                    text=str(output["line"]),
                    subtext=str(output.get("subtext") or ""),
                    used=False,
                )
            )
        )
    if output.get("action"):
        lines.append(
            store.create_line(
                Line(
                    take_id=take_id,
                    turn_id=turn_id,
                    type="action",
                    who=speaker_name,
                    text=str(output["action"]),
                    used=False,
                )
            )
        )
    if output.get("narration"):
        lines.append(
            store.create_line(
                Line(
                    take_id=take_id,
                    turn_id=turn_id,
                    type="narration",
                    who=speaker_name,
                    text=str(output["narration"]),
                    used=False,
                )
            )
        )
    if output.get("thought"):
        lines.append(
            store.create_line(
                Line(
                    take_id=take_id,
                    turn_id=turn_id,
                    type="thought",
                    who=speaker_name,
                    text=str(output["thought"]),
                    used=False,
                )
            )
        )
    return lines


def _write_silence_turn(
    store: Store,
    take_id: int,
    idx: int,
    present_names: Sequence[str],
) -> tuple[Turn, list[Line]]:
    with store.transaction():
        turn = store.create_turn(
            Turn(
                take_id=take_id,
                idx=idx,
                speaker_id=None,
                present=list(present_names),
                action=SILENCE_TEXT,
                line="",
                thought="",
                narration="",
                subtext="",
                reveals=[],
            )
        )
        lines = _add_lines(
            store,
            take_id,
            int(turn.id),  # type: ignore[arg-type]
            "",
            {},
            is_silent_turn=True,
        )
    return turn, lines


def _generate_turn(
    *,
    store: Store,
    take_id: int,
    idx: int,
    beat: Beat,
    speaker: Character,
    present: Sequence[Character],
    present_names: Sequence[str],
    turns: Sequence[Turn],
    knowledge: Sequence[Knowledge],
    profile: VoiceProfile,
    project: Project,
    template: str,
    llm: Any,
    config: Mapping[str, Any] | None,
) -> tuple[Turn, list[Line]]:
    variables = context_module.build_context(
        beat,
        speaker,
        present,
        turns,
        knowledge,
        profile.profile,
        config,
        pov_character_id=project.pov_character_id,
        character=speaker,
    )
    prompt = context_module.render_prompt(template, variables)

    payload: Any = None
    last_error: RuleViolation | None = None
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
            output = rules.validate_turn_output(
                payload,
                speaker=speaker,
                pov_character_id=project.pov_character_id,
                present_names=present_names,
                knowledge=knowledge,
                silent_names=beat.silent,
                config=config,
            )
            break
        except rules.RuleViolation as exc:
            last_error = exc
            output = None
    else:  # pragma: no cover - 循环必然 break 或抛出
        raise last_error or rules.RuleViolation("P2 输出校验失败")

    assert output is not None

    # 一个事务：reveal 传播 → 复检 → turn + lines。
    with store.transaction():
        updated = knowledge_module.apply_reveals(
            store,
            int(beat.id),  # type: ignore[arg-type]
            speaker.name,
            list(present_names),
            output["reveals"],
        )
        if updated:
            knowledge = store.list_knowledge(int(beat.id))  # type: ignore[arg-type]
        rules.validate_post_reveal(
            line=output["line"],
            thought=output["thought"],
            narration=output["narration"],
            speaker_name=speaker.name,
            knowledge=knowledge,
            names=present_names,
        )
        turn = store.create_turn(
            Turn(
                take_id=take_id,
                idx=idx,
                speaker_id=speaker.id,
                present=list(present_names),
                action=output["action"],
                line=output["line"],
                thought=output["thought"],
                narration=output["narration"],
                subtext=output["subtext"],
                reveals=[
                    {"knowledge_id": kid} for kid in output["reveals"]
                ],
            )
        )
        lines = _add_lines(
            store,
            take_id,
            int(turn.id),  # type: ignore[arg-type]
            speaker.name,
            output,
        )
        if not lines:
            # 一句台词、动作、旁白、内心都没有：这一轮等于空转，按失败处理。
            raise rules.RuleViolation("本轮 action/line/thought/narration 全为空")
    return turn, lines


def _present_name(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        value = item.get("name")
        return str(value) if value else ""
    value = getattr(item, "name", "")
    return str(value) if value else ""


def _write_env_turn(
    store: Store,
    take_id: int,
    idx: int,
    present_names: Sequence[str],
    text: str,
) -> tuple[Turn, list[Line]]:
    """注入 P3 的 intervention：一条 env 行 + 对应 turn（next P2 能在上下文看到）。"""
    body = str(text).strip()[:100]
    if not body:
        raise PlayError("intervention.text 不能为空")
    with store.transaction():
        turn = store.create_turn(
            Turn(
                take_id=take_id,
                idx=idx,
                speaker_id=None,
                present=list(present_names),
                action="",
                line="",
                thought="",
                narration=body,
                subtext="",
                reveals=[],
            )
        )
        line = store.create_line(
            Line(
                take_id=take_id,
                turn_id=int(turn.id),  # type: ignore[arg-type]
                type="env",
                who="",
                text=body,
                used=False,
            )
        )
    return turn, [line]


def _judge_failure(result: Mapping[str, Any]) -> str:
    bits = [f"judge {result.get('status')}: {result.get('reason') or ''}"]
    for flag in result.get("ooc_flags") or []:
        if isinstance(flag, Mapping):
            bits.append(f"OOC turn {flag.get('turn')}: {flag.get('reason')}")
    for flag in result.get("new_fact_flags") or []:
        if isinstance(flag, Mapping):
            bits.append(f"new_fact turn {flag.get('turn')}: {flag.get('claim')}")
    return "；".join(part for part in bits if part.strip())


def _turn_summary(turn: Turn, id_to_name: Mapping[int, str], lines: Sequence[Line]) -> dict[str, Any]:
    return {
        "idx": turn.idx,
        "speaker": id_to_name.get(int(turn.speaker_id)) if turn.speaker_id else None,
        "present": [
            name
            for name in (_present_name(item) for item in turn.present)
            if name
        ],
        "action": turn.action,
        "line": turn.line,
        "thought": turn.thought,
        "narration": turn.narration,
        "subtext": turn.subtext,
        "reveals": turn.reveals,
        "verdict": turn.verdict,
        "lines": [
            {"type": line.type, "who": line.who, "text": line.text}
            for line in lines
        ],
    }


def play_beat(
    beat_id: int,
    takes: int = 3,
    db_path: str | Path | None = None,
    llm: Any = None,
    *,
    config: Mapping[str, Any] | None = None,
    max_turns: int | None = None,
    judge_llm: Any = None,
    judge_every: int | None = None,
    max_interventions: int | None = None,
) -> dict[str, Any]:
    """对单个 beat 跑 `takes` 条 take（每条最多 max_turns 轮）。

    传入 `judge_llm` 时，每 `judge_every` 轮（默认 2）和最后一轮调 P3；
    pass → completed，stall → 注入 intervention（最多 max_interventions），
    over / ooc_flags / new_fact_flags → failed（保留已提交轮次）。
    """
    if llm is None:
        raise PlayError("play_beat 需要 LLMClient（或 fake LLM）")
    if takes <= 0:
        raise PlayError("takes 必须是正整数")
    cfg = config if config is not None else config_module.load_config()
    if db_path is None:
        db_path = config_module.resolve_path(cfg, "db")
    limit = _max_turns(cfg, max_turns)
    every = _rules_int(cfg, "judge_every", 2, override=judge_every)
    intervention_cap = _rules_int(
        cfg, "max_interventions", 2, override=max_interventions, minimum=0
    )
    template = load_prompt()

    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        beat = store.get_beat(int(beat_id))
        if beat is None:
            raise PlayError(f"beat 不存在: {beat_id}")
        project = store.get_project(int(beat.project_id))  # type: ignore[arg-type]
        if project is None:
            raise PlayError(f"project 不存在: {beat.project_id}")
        if not project.active_voice_profile_id:
            raise PlayError(
                f"项目「{project.title}」没有 active voice profile；先做 Voice Studio"
            )
        profile = store.get_voice_profile(int(project.active_voice_profile_id))
        if profile is None:
            raise PlayError(
                f"active voice profile 不存在: {project.active_voice_profile_id}"
            )
        if profile.status != "active":
            raise PlayError(
                f"voice profile {profile.id} 状态是 {profile.status}，不是 active"
            )

        characters = store.list_characters(int(project.id))  # type: ignore[arg-type]
        by_name = _character_map(characters)
        present_names = [
            str(item.get("name"))
            for item in beat.present
            if isinstance(item, Mapping) and item.get("name")
        ]
        present: list[Character] = []
        for name in present_names:
            character = by_name.get(name)
            if character is None:
                raise PlayError(f"beat 在场角色不在角色卡里: {name}")
            present.append(character)
        id_to_name = {int(c.id): c.name for c in characters if c.id is not None}

        knowledge = _seed_knowledge(store, beat)
        initial_knowledge = _snapshot_knowledge(store, int(beat.id))  # type: ignore[arg-type]
        voice_payload = judge_module.voice_summary(profile) if judge_llm is not None else {}

        if beat.status in ("parsed", "edited"):
            with store.transaction():
                beat = store.update_beat(int(beat.id), status="playing")  # type: ignore[arg-type]

        summary: dict[str, Any] = {
            "beat_id": beat.id,
            "beat_seq": beat.seq,
            "project": project.title,
            "voice_profile_id": profile.id,
            "max_turns": limit,
            "takes": [],
        }

        for _ in range(takes):
            # 每条 take 都是独立分支：先恢复到 beat 的初始知情状态。
            _restore_knowledge(store, initial_knowledge)
            with store.transaction():
                take = store.create_take(
                    Take(
                        beat_id=int(beat.id),  # type: ignore[arg-type]
                        status="running",
                        voice_profile_id=profile.id,
                        model=str(getattr(llm, "model", "") or ""),
                        params={"max_turns": limit},
                    )
                )
            take_summary: dict[str, Any] = {
                "id": take.id,
                "take_index": take.take_index,
                "status": "running",
                "turns": [],
                "judge": None,
            }
            turns: list[Turn] = []
            failure: str | None = None
            interventions_used = 0
            idx = 1
            try:
                while idx <= limit:
                    speaker_name = scheduler.pick(
                        beat, turns, cfg, present=present
                    )
                    if speaker_name is None:
                        turn, lines = _write_silence_turn(
                            store, int(take.id), idx, present_names  # type: ignore[arg-type]
                        )
                    else:
                        speaker = by_name[speaker_name]
                        turn, lines = _generate_turn(
                            store=store,
                            take_id=int(take.id),  # type: ignore[arg-type]
                            idx=idx,
                            beat=beat,
                            speaker=speaker,
                            present=present,
                            present_names=present_names,
                            turns=turns,
                            knowledge=store.list_knowledge(int(beat.id)),  # type: ignore[arg-type]
                            profile=profile,
                            project=project,
                            template=template,
                            llm=llm,
                            config=cfg,
                        )
                    turns.append(turn)
                    turn_summary = _turn_summary(turn, id_to_name, lines)
                    take_summary["turns"].append(turn_summary)

                    # P3：每 judge_every 轮或最后一轮判定；没有 judge_llm 则不判。
                    if judge_llm is not None and (
                        idx % every == 0 or idx == limit
                    ):
                        judged = judge_module.judge_snapshot(
                            beat,
                            turns,
                            voice_payload,
                            judge_llm,
                            cfg,
                            id_to_name=id_to_name,
                        )
                        status = str(judged["status"])
                        with store.transaction():
                            store.update_turn(int(turn.id), verdict=status)  # type: ignore[arg-type]
                            store.update_take(int(take.id), judge=judged)  # type: ignore[arg-type]
                        turn_summary["verdict"] = status
                        take_summary["judge"] = judged

                        blocked = bool(
                            judged["ooc_flags"] or judged["new_fact_flags"]
                        )
                        if status == "over" or blocked:
                            failure = _judge_failure(judged)
                            break
                        if status == "pass":
                            break
                        if status == "stall":
                            intervention = judged.get("intervention")
                            if interventions_used >= intervention_cap:
                                failure = (
                                    "stall：干涉次数已用尽"
                                    f"（max_interventions={intervention_cap}）"
                                )
                                break
                            if intervention and idx < limit:
                                env_turn, env_lines = _write_env_turn(
                                    store,
                                    int(take.id),  # type: ignore[arg-type]
                                    idx + 1,
                                    present_names,
                                    str(intervention.get("text") or ""),
                                )
                                turns.append(env_turn)
                                take_summary["turns"].append(
                                    _turn_summary(env_turn, id_to_name, env_lines)
                                )
                                interventions_used += 1
                                idx += 1
                            elif idx >= limit:
                                failure = "stall：已到最大轮次，无法再注入干涉"
                                break
                    idx += 1

                if failure is not None:
                    with store.transaction():
                        store.update_take(int(take.id), status="failed")  # type: ignore[arg-type]
                    take_summary["status"] = "failed"
                    take_summary["error"] = failure
                else:
                    with store.transaction():
                        store.update_take(int(take.id), status="completed")  # type: ignore[arg-type]
                    take_summary["status"] = "completed"
            except Exception as exc:  # noqa: BLE001 - 单轮失败不能拖垮整个 beat
                with store.transaction():
                    store.update_take(int(take.id), status="failed")  # type: ignore[arg-type]
                take_summary["status"] = "failed"
                take_summary["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                # 无论成功/失败，都把 knowledge 还原，避免污染下一条 take。
                _restore_knowledge(store, initial_knowledge)
            summary["takes"].append(take_summary)

        final_knowledge = store.list_knowledge(int(beat.id))  # type: ignore[arg-type]
        summary["knowledge"] = [
            {"id": row.id, "fact": row.fact, "known_by": row.known_by}
            for row in final_knowledge
        ]
        return summary
    finally:
        conn.close()
