"""v4 舞台：上帝视角 + 角色视角，导演循环 + 时间线，复用 P2/P3。

设计边界（见 `文档/开发规格-v4-舞台.md`）：

- 不新增表：一次舞台 = 一条 `takes` 行（`params.mode == "stage"`），
  时间线 = 该 take 的 `turns`；旁白/时间推进 = `speaker_id=NULL`、
  `action="旁白"`、`narration=text` 的 turn。
- 一次 `start_stage` / `continue_stage` 只跑一批（默认 10 轮）就返回，
  批末保持 `running` 供作者继续；`stop_stage` 才标 `completed`。
- 上帝的内心：给每个说话角色生成时把 `project.pov_character_id` 换成
  当前 speaker，P2 与 rules 仍走原路径；不修改 P2 prompt / 变量。
- 同一 beat 的多条舞台 session 相互独立：`start_stage` 先把 knowledge
  恢复成 `beat.info_gap` 的初始知情状态；同一条 session 内不重置。
- 角色视角（v4.1）：`take.params.mode == "character"`，用户附身一个在场角色。
  scheduler 选到该角色时停止推演（`waiting_for_user=True`），等用户通过
  `submit_character_turn` 输入动作/台词/内心/旁白；其他角色照常自动反应。
  读取时只保留附身角色自己的 thought，其他角色 thought 置空。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Mapping, Sequence

from apps.shixiejian import play_scene as play
from core import config as config_module
from core import cost as cost_module
from core import db as db_module
from core import judge as judge_module
from core import scheduler
from core.models import (
    Beat,
    Character,
    Knowledge,
    Line,
    Project,
    Take,
    Turn,
    VoiceProfile,
)
from core.store import Store

MODE = "stage"
MODE_CHARACTER = "character"
STAGE_MODES = (MODE, MODE_CHARACTER)
GOD_VIEW = True
DEFAULT_TURNS = 10
MAX_TURNS_CAP = 50
NARRATION_ACTION = "旁白"
SKIP_ACTION = "沉默"
# 多场景连演：recap 取上一场最后几轮，摘要总长（含前缀）不超过 100 字。
RECAP_TURNS = 4
RECAP_PREFIX = "上一场结尾："
RECAP_LIMIT = 100
SKIP_VALUES = {
    "action": SKIP_ACTION,
    "line": "",
    "thought": "",
    "narration": "",
    "subtext": "",
}

# 角色视角单轮输入上限（与规则层保持一致）。
CHARACTER_LIMITS = {
    "action": 30,
    "line": 50,
    "thought": 100,
    "narration": 100,
    "subtext": 40,
}

# 无人可动时的导演时间推进（确定性轮换，方便测试与复现）。
TIME_ADVANCE_LINES = (
    "风从檐角掠过，光线又暗了一分。",
    "远处更声传来，时间往前走了一段。",
    "人群的喧闹低了下去，谁都没有先动。",
    "影子在地上挪了半尺，茶已经凉了。",
)


class StageError(RuntimeError):
    """舞台前置条件不满足，或 session 状态不允许该操作。"""


# ------------------------------------------------------------------ 查询工具
def _open(db_path: str | Path | None, config: Mapping[str, Any] | None) -> tuple[Any, Store]:
    cfg = config if config is not None else config_module.load_config()
    path = db_path if db_path is not None else config_module.resolve_path(cfg, "db")
    conn = db_module.open_db(path)
    return conn, Store(conn)


def _is_stage(take: Take) -> bool:
    return str((take.params or {}).get("mode") or "") in STAGE_MODES


def _turns_run(take: Take) -> int:
    value = (take.params or {}).get("turns_run")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _params_with(
    take: Take,
    turns_run: int,
    max_turns: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """在保留原 mode / god_view / possess 的前提下更新计数。"""
    params = dict(take.params or {})
    params.setdefault("mode", MODE)
    params.setdefault("god_view", GOD_VIEW)
    params["turns_run"] = turns_run
    if max_turns is not None:
        params["max_turns"] = max_turns
    params.update(extra)
    return params


def _take_mode(take: Take) -> str:
    mode = str((take.params or {}).get("mode") or MODE)
    return mode if mode in STAGE_MODES else MODE


def _possess_id(take: Take) -> int | None:
    value = (take.params or {}).get("possess_character_id")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _waiting(take: Take) -> bool:
    return bool((take.params or {}).get("waiting_for_user"))


def _take_chain(take: Take) -> tuple[int, int, int | None]:
    """读一条 take 的链字段；老 session 没有链字段时视为单场链。"""
    params = take.params or {}
    chain_id = params.get("chain_id")
    if (
        isinstance(chain_id, bool)
        or not isinstance(chain_id, int)
        or chain_id <= 0
    ):
        chain_id = int(take.id or 0)
    chain_index = params.get("chain_index")
    if (
        isinstance(chain_index, bool)
        or not isinstance(chain_index, int)
        or chain_index < 1
    ):
        chain_index = 1
    previous = params.get("previous_take_id")
    if (
        isinstance(previous, bool)
        or not isinstance(previous, int)
        or previous <= 0
    ):
        previous = None
    return int(chain_id), int(chain_index), previous


def _check_limit(limit: Any) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise StageError("max_turns 必须是整数")
    if limit < 1 or limit > MAX_TURNS_CAP:
        raise StageError(f"max_turns 必须在 1–{MAX_TURNS_CAP} 之间")
    return limit


def _check_max_calls(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageError("max_calls 必须是非负整数")
    if value < 0 or float(value) != int(value):
        raise StageError("max_calls 必须是非负整数")
    return int(value)


def _check_max_cost(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageError("max_cost 必须是非负数字")
    if value < 0:
        raise StageError("max_cost 不能小于 0")
    return float(value)


def _budget_defaults(config: Mapping[str, Any] | None) -> tuple[int, float]:
    section = config.get("budget") if isinstance(config, Mapping) else None
    section = section if isinstance(section, Mapping) else {}
    calls = section.get("max_calls_per_stage", 60)
    amount = section.get("max_cost_per_stage", 1.0)
    try:
        calls_v = _check_max_calls(calls)
    except StageError:
        calls_v = 60
    try:
        amount_v = _check_max_cost(amount)
    except StageError:
        amount_v = 1.0
    return calls_v, amount_v


def _stage_limits(
    take: Take,
    config: Mapping[str, Any] | None,
) -> tuple[int, float]:
    """session 已存的上限优先，否则用 config.budget 默认值。"""
    params = take.params or {}
    default_calls, default_cost = _budget_defaults(config)
    calls = params.get("max_calls")
    amount = params.get("max_cost")
    try:
        calls_v = _check_max_calls(calls) if calls is not None else default_calls
    except StageError:
        calls_v = default_calls
    try:
        amount_v = (
            _check_max_cost(amount) if amount is not None else default_cost
        )
    except StageError:
        amount_v = default_cost
    return calls_v, amount_v


def _prices(config: Mapping[str, Any] | None) -> dict[str, float]:
    section = config.get("cost") if isinstance(config, Mapping) else None
    return cost_module.normalize_prices(
        section if isinstance(section, Mapping) else None
    )


def _stored_calls(take: Take) -> int:
    value = (take.params or {}).get("calls_run")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return 0
    return int(value)


def _stored_cost(take: Take) -> float:
    value = (take.params or {}).get("cost_cny")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return 0.0
    return float(value)


def _add_usage(
    llm: Any,
    prices: Mapping[str, Any],
) -> float:
    """读完 `llm.last_usage` 返回本次成本（元）；缺失按 0。"""
    usage = getattr(llm, "last_usage", None)
    if not isinstance(usage, Mapping) or not usage:
        return 0.0
    return float(cost_module.usage_cost(usage, prices)["cost_cny"])


def _budget_view(
    take: Take,
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    max_calls, max_cost = _stage_limits(take, config)
    return {
        "calls_run": _stored_calls(take),
        "max_calls": max_calls,
        "cost_cny": round(_stored_cost(take), 8),
        "max_cost": max_cost,
        "prices_configured": cost_module.prices_configured(_prices(config)),
    }


# ------------------------------------------------------------------ 世界准备
def _seed_and_reset_knowledge(store: Store, beat: Beat) -> list[Knowledge]:
    """把 beat 的 knowledge 恢复成 info_gap 的初始状态（source_turn_id=None）。

    新 session 必须从同一知情状态起跑，否则上一条 session 的 reveal 会污染。
    """
    existing = {row.fact: row for row in store.list_knowledge(int(beat.id))}  # type: ignore[arg-type]
    with store.transaction():
        for gap in beat.info_gap:
            if not isinstance(gap, Mapping):
                continue
            fact = str(gap.get("fact") or "").strip()
            known_by = [str(name) for name in (gap.get("known_by") or [])]
            if not fact or not known_by:
                continue
            row = existing.get(fact)
            if row is None:
                store.create_knowledge(
                    Knowledge(
                        beat_id=int(beat.id),  # type: ignore[arg-type]
                        fact=fact,
                        known_by=known_by,
                    )
                )
            elif list(row.known_by) != known_by or row.source_turn_id is not None:
                store.update_knowledge(
                    int(row.id),  # type: ignore[arg-type]
                    known_by=list(known_by),
                    source_turn_id=None,
                )
    return store.list_knowledge(int(beat.id))  # type: ignore[arg-type]


def _seed_chain_knowledge(
    store: Store,
    previous_beat: Beat,
    next_beat: Beat,
) -> list[Knowledge]:
    """把上一场的知情状态带进下一场，再补下一场自己的 info_gap。

    上一场已经 reveal 的 fact 原样继承（`source_turn_id=None`）；下一场
    info_gap 只补缺失的 fact，不与继承来的同 fact 重复，也不覆盖上一场
    的知情状态（同 fact 以已发生的剧情为准）。
    """
    carried = [
        (row.fact, list(row.known_by))
        for row in store.list_knowledge(int(previous_beat.id))  # type: ignore[arg-type]
    ]
    carried_facts = {fact for fact, _ in carried}
    existing = {
        row.fact: row
        for row in store.list_knowledge(int(next_beat.id))  # type: ignore[arg-type]
    }
    with store.transaction():
        for gap in next_beat.info_gap:
            if not isinstance(gap, Mapping):
                continue
            fact = str(gap.get("fact") or "").strip()
            known_by = [str(name) for name in (gap.get("known_by") or [])]
            if not fact or not known_by or fact in carried_facts:
                continue
            row = existing.get(fact)
            if row is None:
                existing[fact] = store.create_knowledge(
                    Knowledge(
                        beat_id=int(next_beat.id),  # type: ignore[arg-type]
                        fact=fact,
                        known_by=known_by,
                    )
                )
            elif (
                list(row.known_by) != known_by
                or row.source_turn_id is not None
            ):
                existing[fact] = store.update_knowledge(
                    int(row.id),  # type: ignore[arg-type]
                    known_by=list(known_by),
                    source_turn_id=None,
                )
        for fact, known_by in carried:
            row = existing.get(fact)
            if row is None:
                existing[fact] = store.create_knowledge(
                    Knowledge(
                        beat_id=int(next_beat.id),  # type: ignore[arg-type]
                        fact=fact,
                        known_by=list(known_by),
                    )
                )
            elif (
                list(row.known_by) != known_by
                or row.source_turn_id is not None
            ):
                existing[fact] = store.update_knowledge(
                    int(row.id),  # type: ignore[arg-type]
                    known_by=list(known_by),
                    source_turn_id=None,
                )
    return store.list_knowledge(int(next_beat.id))  # type: ignore[arg-type]


def _recap_text(
    turns: Sequence[Turn],
    id_to_name: Mapping[int, str],
) -> str:
    """上一场最后 4 轮的 speaker/action/line 摘要，总长 ≤100 字。"""
    pieces: list[str] = []
    for turn in turns[-RECAP_TURNS:]:
        if turn.speaker_id is None:
            text = str(turn.narration or "").strip()
            # 上一场自己的 recap 旁白是派生文本：剥掉前缀后原样带下去，
            # 既不叠成「上一场结尾：上一场结尾：…」，也不至于断链。
            while text.startswith(RECAP_PREFIX):
                text = text[len(RECAP_PREFIX) :].strip()
            if text:
                pieces.append(text)
            continue
        name = id_to_name.get(int(turn.speaker_id), "")
        action = str(turn.action or "").strip()
        line = str(turn.line or "").strip()
        # 模型常把说话人写进 action 开头（"都灵鼻尖一抽…"），
        # 直接再拼一次名字会变成"都灵都灵…"，recap 读起来像结巴。
        if name and action.startswith(name):
            body = action
        else:
            body = f"{name}{action}" if name else action
        if line:
            body = f"{body}：{line}" if body else line
        if body:
            pieces.append(body)
    summary = "；".join(pieces).strip()
    if not summary:
        summary = "（上一场没有留下可复述的回合）"
    room = RECAP_LIMIT - len(RECAP_PREFIX)
    if len(summary) > room:
        summary = summary[: max(room - 1, 0)] + "…"
    return RECAP_PREFIX + summary


class _StageWorld:
    """一次 stage 调用需要的只读世界（beat / project / 角色 / 语感档案）。"""

    def __init__(self, store: Store, beat: Beat) -> None:
        self.beat = beat
        project = store.get_project(int(beat.project_id))  # type: ignore[arg-type]
        if project is None:
            raise StageError(f"project 不存在: {beat.project_id}")
        self.project: Project = project
        if not project.active_voice_profile_id:
            raise StageError(
                f"项目「{project.title}」没有 active voice profile；先做语感工坊"
            )
        profile = store.get_voice_profile(int(project.active_voice_profile_id))
        if profile is None:
            raise StageError(
                f"active voice profile 不存在: {project.active_voice_profile_id}"
            )
        if profile.status != "active":
            raise StageError(
                f"voice profile {profile.id} 状态是 {profile.status}，不是 active"
            )
        self.profile: VoiceProfile = profile

        characters = store.list_characters(int(project.id))  # type: ignore[arg-type]
        self.characters = characters
        self.by_name: dict[str, Character] = {c.name: c for c in characters}
        self.present_names = [
            str(item.get("name"))
            for item in beat.present
            if isinstance(item, Mapping) and item.get("name")
        ]
        self.present: list[Character] = []
        for name in self.present_names:
            character = self.by_name.get(name)
            if character is None:
                raise StageError(f"beat 在场角色不在角色卡里: {name}")
            self.present.append(character)
        self.id_to_name = {
            int(c.id): c.name for c in characters if c.id is not None
        }
        self.template = play.load_prompt()


# ------------------------------------------------------------------ 写时间线
def _write_narrator_turn(
    store: Store,
    take_id: int,
    idx: int,
    present_names: Sequence[str],
    text: str,
    *,
    line_type: str = "narration",
) -> tuple[Turn, list[Line]]:
    """写一条旁白/时间推进 turn；speaker_id=NULL，action="旁白"。"""
    body = str(text or "").strip()
    if not body:
        raise StageError("旁白文本不能为空")
    with store.transaction():
        turn = store.create_turn(
            Turn(
                take_id=take_id,
                idx=idx,
                speaker_id=None,
                present=list(present_names),
                action=NARRATION_ACTION,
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
                type=line_type,
                who="",
                text=body,
                used=False,
            )
        )
    return turn, [line]


def _resolve_possess(world: _StageWorld, possess_character_id: int) -> Character:
    for character in world.present:
        if character.id is not None and int(character.id) == int(possess_character_id):
            return character
    raise StageError(
        f"附身角色必须是本场景在场角色: {possess_character_id}"
    )


def _check_character_text(
    action: str,
    line: str,
    thought: str,
    narration: str,
    subtext: str,
) -> dict[str, str]:
    values = {
        "action": str(action or "").strip(),
        "line": str(line or "").strip(),
        "thought": str(thought or "").strip(),
        "narration": str(narration or "").strip(),
        "subtext": str(subtext or "").strip(),
    }
    if not any(values.values()):
        raise StageError("角色回合至少要有一项：动作 / 台词 / 内心 / 旁白")
    for field, limit in CHARACTER_LIMITS.items():
        if len(values[field]) > limit:
            raise StageError(f"{field} 不能超过 {limit} 字")
    return values


def _write_character_turn(
    store: Store,
    take_id: int,
    idx: int,
    possess: Character,
    present_names: Sequence[str],
    values: Mapping[str, str],
) -> tuple[Turn, list[Line]]:
    """把用户输入写成附身角色的 turn + lines。"""
    with store.transaction():
        turn = store.create_turn(
            Turn(
                take_id=take_id,
                idx=idx,
                speaker_id=possess.id,
                present=list(present_names),
                action=values["action"],
                line=values["line"],
                thought=values["thought"],
                narration=values["narration"],
                subtext=values["subtext"],
                reveals=[],
            )
        )
        lines = play._add_lines(
            store,
            take_id,
            int(turn.id),  # type: ignore[arg-type]
            possess.name,
            dict(values),
        )
    return turn, lines


def _judge(
    world: _StageWorld,
    turns: Sequence[Turn],
    judge_llm: Any,
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return judge_module.judge_snapshot(
        world.beat,
        turns,
        judge_module.voice_summary(world.profile),
        judge_llm,
        config,
        id_to_name=world.id_to_name,
    )


def _record_summary(
    turn: Turn,
    lines: Sequence[Line],
    id_to_name: Mapping[int, str],
    summary: dict[str, Any],
    *,
    possess_id: int | None = None,
    character_view: bool = False,
) -> dict[str, Any]:
    item = play._turn_summary(turn, id_to_name, lines)
    item["is_skip"] = bool(
        character_view
        and possess_id is not None
        and turn.speaker_id == possess_id
        and turn.action == SKIP_ACTION
        and not turn.line
        and not turn.thought
        and not turn.narration
    )
    if character_view and (
        possess_id is None or turn.speaker_id != possess_id
    ):
        # 角色视角：API 摘要里也不返回别人的内心。
        item["thought"] = ""
        item["lines"] = [
            line for line in item.get("lines", []) if line.get("type") != "thought"
        ]
    summary["turns"].append(item)
    return item


# ------------------------------------------------------------------ 导演循环
def _run_batch(
    store: Store,
    take: Take,
    world: _StageWorld,
    limit: int,
    llm: Any,
    judge_llm: Any,
    config: Mapping[str, Any] | None,
    *,
    narrator_event: str | None = None,
    possess_name: str | None = None,
    skip_possess: bool = False,
    max_calls: int,
    max_cost: float,
    prices: Mapping[str, Any],
) -> dict[str, Any]:
    """跑一批最多 `limit` 轮；返回本批摘要（含累计时间线）。"""
    take_id = int(take.id)  # type: ignore[arg-type]
    beat = world.beat
    present = world.present
    present_names = world.present_names

    turns = store.list_turns(take_id)
    total = len(turns)
    batch_done = 0
    calls_run = _stored_calls(take)
    cost_cny = _stored_cost(take)
    budget_hit = False

    rules = config.get("rules") if isinstance(config, Mapping) else {}
    rules = rules if isinstance(rules, Mapping) else {}
    every = rules.get("judge_every", 2)
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        every = 2

    mode = _take_mode(take)
    possess_id = _possess_id(take)
    waiting = False
    # 角色视角：附身角色即使写在 beat.silent 里，也必须能被 scheduler 选中，
    # 否则永远轮不到用户输入（行动 / 跳过）。其他 silent 角色保持不变。
    pick_beat = beat
    if possess_name:
        silent = [name for name in (beat.silent or []) if name != possess_name]
        if silent != list(beat.silent or []):
            pick_beat = dataclasses.replace(beat, silent=silent)
    summary: dict[str, Any] = {
        "take_id": take_id,
        "beat_id": beat.id,
        "mode": mode,
        "god_view": bool((take.params or {}).get("god_view", mode == MODE)),
        "possess_character_id": _possess_id(take),
        "possess_name": possess_name,
        "waiting_for_user": False,
        "max_turns": limit,
        "turns_run": total,
        "status": "running",
        "turns": [],
        "judge": None,
        "error": None,
        "budget": None,
    }
    failure: str | None = None
    passed = False

    try:
        # 1) 作者/调用方直接给的旁白优先，占本批第一轮。
        if narrator_event:
            idx = (turns[-1].idx + 1) if turns else 1
            turn, lines = _write_narrator_turn(
                store, take_id, idx, present_names, narrator_event
            )
            turns.append(turn)
            total += 1
            batch_done += 1
            _record_summary(
                turn,
                lines,
                world.id_to_name,
                summary,
                possess_id=possess_id,
                character_view=mode == MODE_CHARACTER,
            )

        # 2) 导演循环。
        while batch_done < limit:
            if calls_run >= max_calls or cost_cny >= max_cost:
                budget_hit = True
                break
            speaker_name = scheduler.pick(
                pick_beat, turns, config, present=present
            )
            # 用户刚演完这一轮：先让其他角色反应，避免立刻又轮到附身角色。
            if skip_possess and possess_name:
                skip_possess = False
                if speaker_name == possess_name:
                    others = [c for c in present if c.name != possess_name]
                    speaker_name = scheduler.pick(
                        pick_beat, turns, config, present=others
                    )
            if possess_name and speaker_name == possess_name:
                # 角色视角：轮到附身角色就停，交给用户输入。
                waiting = True
                break
            idx = (turns[-1].idx + 1) if turns else 1
            if speaker_name is None:
                text = TIME_ADVANCE_LINES[total % len(TIME_ADVANCE_LINES)]
                turn, lines = _write_narrator_turn(
                    store, take_id, idx, present_names, text
                )
            else:
                speaker = world.by_name[speaker_name]
                # 上帝视角：本轮 speaker 可写内心；其他角色依旧看不到。
                stage_project = dataclasses.replace(
                    world.project, pov_character_id=int(speaker.id)  # type: ignore[arg-type]
                )
                turn, lines = play._generate_turn(
                    store=store,
                    take_id=take_id,
                    idx=idx,
                    beat=beat,
                    speaker=speaker,
                    present=present,
                    present_names=present_names,
                    turns=turns,
                    knowledge=store.list_knowledge(int(beat.id)),  # type: ignore[arg-type]
                    profile=world.profile,
                    project=stage_project,
                    template=world.template,
                    llm=llm,
                    config=config,
                )
                calls_run += 1
                cost_cny += _add_usage(llm, prices)
            turns.append(turn)
            total += 1
            batch_done += 1
            item = _record_summary(
                turn,
                lines,
                world.id_to_name,
                summary,
                possess_id=possess_id,
                character_view=mode == MODE_CHARACTER,
            )

            # 3) P3：每 every 轮或本批最后一轮。
            if judge_llm is not None and (
                total % every == 0 or batch_done >= limit
            ):
                if calls_run >= max_calls or cost_cny >= max_cost:
                    budget_hit = True
                    break
                judged = _judge(world, turns, judge_llm, config)
                calls_run += 1
                cost_cny += _add_usage(judge_llm, prices)
                status = str(judged["status"])
                with store.transaction():
                    store.update_turn(int(turn.id), verdict=status)  # type: ignore[arg-type]
                    store.update_take(take_id, judge=judged)
                item["verdict"] = status
                summary["judge"] = judged

                blocked = bool(judged["ooc_flags"] or judged["new_fact_flags"])
                if status == "over" or blocked:
                    failure = play._judge_failure(judged)
                    break
                if status == "pass":
                    passed = True
                    break
                if status == "stall":
                    intervention = judged.get("intervention")
                    text = str((intervention or {}).get("text") or "").strip()
                    if text and batch_done < limit:
                        # 优先采用 P3 给的事件/转折，写一条旁白让角色下一轮反应。
                        idx = turns[-1].idx + 1
                        env_turn, env_lines = _write_narrator_turn(
                            store,
                            take_id,
                            idx,
                            present_names,
                            text,
                            line_type="env",
                        )
                        turns.append(env_turn)
                        total += 1
                        batch_done += 1
                        _record_summary(
                            env_turn,
                            env_lines,
                            world.id_to_name,
                            summary,
                            possess_id=possess_id,
                            character_view=mode == MODE_CHARACTER,
                        )
                    elif batch_done < limit:
                        # 没有 intervention：导演推进时间。
                        idx = turns[-1].idx + 1
                        text = TIME_ADVANCE_LINES[total % len(TIME_ADVANCE_LINES)]
                        adv_turn, adv_lines = _write_narrator_turn(
                            store, take_id, idx, present_names, text
                        )
                        turns.append(adv_turn)
                        total += 1
                        batch_done += 1
                        _record_summary(
                            adv_turn,
                            adv_lines,
                            world.id_to_name,
                            summary,
                            possess_id=possess_id,
                            character_view=mode == MODE_CHARACTER,
                        )
                    # 到批末仍 stall：结束本批，保持 running 交给 continue。

        # 4) 落状态：批末保持 running；预算耗尽 → budget_exceeded；
        #    pass → completed；失败 → failed。
        if budget_hit:
            new_status = "budget_exceeded"
        elif failure is not None:
            new_status = "failed"
        elif passed:
            new_status = "completed"
        else:
            new_status = "running"
        with store.transaction():
            store.update_take(
                take_id,
                status=new_status,
                params=_params_with(
                    take,
                    total,
                    limit,
                    waiting_for_user=waiting,
                    calls_run=calls_run,
                    cost_cny=round(cost_cny, 8),
                    max_calls=max_calls,
                    max_cost=max_cost,
                ),
            )
        summary["status"] = new_status
        summary["turns_run"] = total
        summary["waiting_for_user"] = waiting
        summary["error"] = failure
        summary["budget"] = {
            "calls_run": calls_run,
            "max_calls": max_calls,
            "cost_cny": round(cost_cny, 8),
            "max_cost": max_cost,
            "prices_configured": cost_module.prices_configured(prices),
        }
        return summary
    except Exception as exc:  # noqa: BLE001 - 失败保留已提交时间线
        with store.transaction():
            store.update_take(
                take_id,
                status="failed",
                params=_params_with(
                    take,
                    max(total, _turns_run(take)),
                    limit,
                    waiting_for_user=False,
                    calls_run=calls_run,
                    cost_cny=round(cost_cny, 8),
                    max_calls=max_calls,
                    max_cost=max_cost,
                ),
            )
        raise StageError(f"{type(exc).__name__}: {exc}") from exc


# ------------------------------------------------------------------ 公共 API
def start_stage(
    beat_id: int,
    max_turns: int = DEFAULT_TURNS,
    db_path: str | Path | None = None,
    llm: Any = None,
    judge_llm: Any = None,
    config: Mapping[str, Any] | None = None,
    narrator_event: str | None = None,
    max_calls: int | None = None,
    max_cost: float | None = None,
) -> dict[str, Any]:
    """新开一条舞台 session，跑一批最多 `max_turns` 轮。"""
    if llm is None:
        raise StageError("start_stage 需要 LLMClient（或 fake LLM）")
    limit = _check_limit(max_turns)
    cfg = config if config is not None else config_module.load_config()
    default_calls, default_cost = _budget_defaults(cfg)
    calls_limit = (
        default_calls if max_calls is None else _check_max_calls(max_calls)
    )
    cost_limit = default_cost if max_cost is None else _check_max_cost(max_cost)
    conn, store = _open(db_path, cfg)
    try:
        beat = store.get_beat(int(beat_id))
        if beat is None:
            raise StageError(f"beat 不存在: {beat_id}")
        world = _StageWorld(store, beat)
        _seed_and_reset_knowledge(store, beat)

        if beat.status in ("parsed", "edited"):
            with store.transaction():
                beat = store.update_beat(int(beat.id), status="playing")  # type: ignore[arg-type]
            world.beat = beat

        with store.transaction():
            take = store.create_take(
                Take(
                    beat_id=int(beat.id),  # type: ignore[arg-type]
                    status="running",
                    voice_profile_id=world.profile.id,
                    model=str(getattr(llm, "model", "") or ""),
                    params={
                        "mode": MODE,
                        "god_view": GOD_VIEW,
                        "turns_run": 0,
                        "max_turns": limit,
                        "calls_run": 0,
                        "cost_cny": 0.0,
                        "max_calls": calls_limit,
                        "max_cost": cost_limit,
                    },
                )
            )
            # 单场也是长度为 1 的链：chain_id 指向自己，方便 UI 统一展示。
            take = store.update_take(
                int(take.id),  # type: ignore[arg-type]
                params={
                    **(take.params or {}),
                    "chain_id": int(take.id),  # type: ignore[arg-type]
                    "chain_index": 1,
                    "previous_take_id": None,
                },
            )
        summary = _run_batch(
            store,
            take,
            world,
            limit,
            llm,
            judge_llm,
            cfg,
            narrator_event=narrator_event,
            max_calls=calls_limit,
            max_cost=cost_limit,
            prices=_prices(cfg),
        )
        summary["beat_seq"] = beat.seq
        summary["project"] = world.project.title
        summary["voice_profile_id"] = world.profile.id
        summary["chain_id"] = int(take.params.get("chain_id") or take.id)  # type: ignore[arg-type]
        summary["chain_index"] = int(take.params.get("chain_index") or 1)
        summary["previous_take_id"] = None
        return summary
    finally:
        conn.close()


def start_character_stage(
    beat_id: int,
    possess_character_id: int,
    max_turns: int = DEFAULT_TURNS,
    db_path: str | Path | None = None,
    llm: Any = None,
    judge_llm: Any = None,
    config: Mapping[str, Any] | None = None,
    narrator_event: str | None = None,
    max_calls: int | None = None,
    max_cost: float | None = None,
) -> dict[str, Any]:
    """新开一条角色视角舞台：附身一个在场角色，跑到该角色需要输入为止。"""
    if llm is None:
        raise StageError("start_character_stage 需要 LLMClient（或 fake LLM）")
    limit = _check_limit(max_turns)
    if isinstance(possess_character_id, bool) or not isinstance(
        possess_character_id, int
    ) or possess_character_id <= 0:
        raise StageError("possess_character_id 必须是正整数")
    cfg = config if config is not None else config_module.load_config()
    default_calls, default_cost = _budget_defaults(cfg)
    calls_limit = (
        default_calls if max_calls is None else _check_max_calls(max_calls)
    )
    cost_limit = default_cost if max_cost is None else _check_max_cost(max_cost)
    conn, store = _open(db_path, cfg)
    try:
        beat = store.get_beat(int(beat_id))
        if beat is None:
            raise StageError(f"beat 不存在: {beat_id}")
        world = _StageWorld(store, beat)
        possess = _resolve_possess(world, possess_character_id)
        _seed_and_reset_knowledge(store, beat)

        if beat.status in ("parsed", "edited"):
            with store.transaction():
                beat = store.update_beat(int(beat.id), status="playing")  # type: ignore[arg-type]
            world.beat = beat

        with store.transaction():
            take = store.create_take(
                Take(
                    beat_id=int(beat.id),  # type: ignore[arg-type]
                    status="running",
                    voice_profile_id=world.profile.id,
                    model=str(getattr(llm, "model", "") or ""),
                    params={
                        "mode": MODE_CHARACTER,
                        "god_view": False,
                        "possess_character_id": int(possess.id),  # type: ignore[arg-type]
                        "possess_name": possess.name,
                        "waiting_for_user": False,
                        "turns_run": 0,
                        "max_turns": limit,
                        "calls_run": 0,
                        "cost_cny": 0.0,
                        "max_calls": calls_limit,
                        "max_cost": cost_limit,
                    },
                )
            )
            # 单场也是长度为 1 的链：chain_id 指向自己，方便 UI 统一展示。
            take = store.update_take(
                int(take.id),  # type: ignore[arg-type]
                params={
                    **(take.params or {}),
                    "chain_id": int(take.id),  # type: ignore[arg-type]
                    "chain_index": 1,
                    "previous_take_id": None,
                },
            )
        summary = _run_batch(
            store,
            take,
            world,
            limit,
            llm,
            judge_llm,
            cfg,
            narrator_event=narrator_event,
            possess_name=possess.name,
            max_calls=calls_limit,
            max_cost=cost_limit,
            prices=_prices(cfg),
        )
        summary["beat_seq"] = beat.seq
        summary["project"] = world.project.title
        summary["voice_profile_id"] = world.profile.id
        summary["mode"] = MODE_CHARACTER
        summary["god_view"] = False
        summary["possess_character_id"] = int(possess.id)  # type: ignore[arg-type]
        summary["possess_name"] = possess.name
        summary["chain_id"] = int(take.params.get("chain_id") or take.id)  # type: ignore[arg-type]
        summary["chain_index"] = int(take.params.get("chain_index") or 1)
        summary["previous_take_id"] = None
        return summary
    finally:
        conn.close()


def continue_stage(
    take_id: int,
    max_turns: int = DEFAULT_TURNS,
    db_path: str | Path | None = None,
    llm: Any = None,
    judge_llm: Any = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """在已有舞台 session 的时间线后面继续跑一批。"""
    if llm is None:
        raise StageError("continue_stage 需要 LLMClient（或 fake LLM）")
    limit = _check_limit(max_turns)
    cfg = config if config is not None else config_module.load_config()
    conn, store = _open(db_path, cfg)
    try:
        take = store.get_take(int(take_id))
        if take is None:
            raise StageError(f"take 不存在: {take_id}")
        if not _is_stage(take):
            raise StageError(f"take {take_id} 不是舞台 session")
        if take.status == "budget_exceeded":
            view = _budget_view(take, cfg)
            raise StageError(
                f"舞台 session {take_id} 预算已用尽"
                f"（调用 {view['calls_run']}/{view['max_calls']}，"
                f"约 ¥{view['cost_cny']:.4f} / 上限 ¥{view['max_cost']:.4f}）；"
                "请开新 session 或调高 max_calls / max_cost"
            )
        if take.status != "running":
            raise StageError(
                f"舞台 session {take_id} 状态是 {take.status}，不能继续"
            )
        beat = store.get_beat(int(take.beat_id))  # type: ignore[arg-type]
        if beat is None:
            raise StageError(f"take {take_id} 的 beat 不存在: {take.beat_id}")
        world = _StageWorld(store, beat)
        possess_name = None
        if _take_mode(take) == MODE_CHARACTER:
            possess = _resolve_possess(world, _possess_id(take) or 0)
            possess_name = possess.name
        calls_limit, cost_limit = _stage_limits(take, cfg)
        summary = _run_batch(
            store,
            take,
            world,
            limit,
            llm,
            judge_llm,
            cfg,
            possess_name=possess_name,
            max_calls=calls_limit,
            max_cost=cost_limit,
            prices=_prices(cfg),
        )
        summary["beat_seq"] = beat.seq
        summary["project"] = world.project.title
        return summary
    finally:
        conn.close()


def next_scene(
    take_id: int,
    max_turns: int = DEFAULT_TURNS,
    db_path: str | Path | None = None,
    llm: Any = None,
    judge_llm: Any = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """当前场结束后，开同项目的下一场（beat.seq 更大），延续知情状态。

    - 当前 take 必须是 completed；running 请先 `stop_stage`。
    - 继承上一场的 mode / god_view / 预算上限；角色视角要求附身角色
      仍在下一场 present 中，否则报错并提示切上帝视角。
    - 新 take 的第一条 turn 是 recap 旁白（上一场最后 4 轮摘要）。
    - 上一场 knowledge 的 fact/known_by 复制到下一场（不重复，
      source_turn_id=None），再补下一场的 info_gap。
    """
    if llm is None:
        raise StageError("next_scene 需要 LLMClient（或 fake LLM）")
    limit = _check_limit(max_turns)
    cfg = config if config is not None else config_module.load_config()
    conn, store = _open(db_path, cfg)
    try:
        previous = store.get_take(int(take_id))
        if previous is None:
            raise StageError(f"take 不存在: {take_id}")
        if not _is_stage(previous):
            raise StageError(f"take {take_id} 不是舞台 session")
        if previous.status != "completed":
            hint = (
                "先结束当前场（结束）再开下一场"
                if previous.status == "running"
                else f"状态是 {previous.status}，不能开下一场"
            )
            raise StageError(f"舞台 session {take_id} {hint}")

        previous_beat = store.get_beat(int(previous.beat_id))  # type: ignore[arg-type]
        if previous_beat is None:
            raise StageError(
                f"take {take_id} 的 beat 不存在: {previous.beat_id}"
            )
        project = store.get_project(int(previous_beat.project_id))  # type: ignore[arg-type]
        if project is None:
            raise StageError(f"project 不存在: {previous_beat.project_id}")
        candidates = [
            beat
            for beat in store.list_beats(int(project.id))  # type: ignore[arg-type]
            if int(beat.seq) > int(previous_beat.seq)
        ]
        if not candidates:
            raise StageError(
                f"没有下一场：场景 {previous_beat.seq} 已是项目「{project.title}」"
                "的最后一场"
            )
        candidates.sort(key=lambda beat: (int(beat.seq), int(beat.id or 0)))
        next_beat = candidates[0]
        world = _StageWorld(store, next_beat)

        mode = _take_mode(previous)
        possess: Character | None = None
        if mode == MODE_CHARACTER:
            possess_id = _possess_id(previous)
            if possess_id is None:
                raise StageError("角色视角舞台缺少附身角色，无法开下一场")
            try:
                possess = _resolve_possess(world, possess_id)
            except StageError as exc:
                raise StageError(
                    f"附身角色不在下一场「场景 {next_beat.seq}」的在场角色中；"
                    "请切上帝视角，或换一个下一场在场的角色"
                ) from exc

        _seed_chain_knowledge(store, previous_beat, next_beat)
        if next_beat.status in ("parsed", "edited"):
            with store.transaction():
                next_beat = store.update_beat(  # type: ignore[assignment]
                    int(next_beat.id), status="playing"  # type: ignore[arg-type]
                )
            world.beat = next_beat

        recap = _recap_text(
            store.list_turns(int(previous.id)),  # type: ignore[arg-type]
            world.id_to_name,
        )
        chain_id, chain_index, _ = _take_chain(previous)
        calls_limit, cost_limit = _stage_limits(previous, cfg)
        params: dict[str, Any] = {
            "mode": mode,
            "god_view": bool(
                (previous.params or {}).get("god_view", mode == MODE)
            ),
            "turns_run": 0,
            "max_turns": limit,
            "calls_run": 0,
            "cost_cny": 0.0,
            "max_calls": calls_limit,
            "max_cost": cost_limit,
            "chain_id": chain_id,
            "chain_index": chain_index + 1,
            "previous_take_id": int(previous.id),  # type: ignore[arg-type]
        }
        if possess is not None:
            params.update(
                {
                    "possess_character_id": int(possess.id),  # type: ignore[arg-type]
                    "possess_name": possess.name,
                    "waiting_for_user": False,
                }
            )
        with store.transaction():
            take = store.create_take(
                Take(
                    beat_id=int(next_beat.id),  # type: ignore[arg-type]
                    status="running",
                    voice_profile_id=world.profile.id,
                    model=str(getattr(llm, "model", "") or ""),
                    params=params,
                )
            )
            if int(params["chain_id"]) <= 0:
                take = store.update_take(
                    int(take.id),  # type: ignore[arg-type]
                    params={**params, "chain_id": int(take.id)},  # type: ignore[arg-type]
                )

        summary = _run_batch(
            store,
            take,
            world,
            limit,
            llm,
            judge_llm,
            cfg,
            narrator_event=recap,
            possess_name=possess.name if possess is not None else None,
            max_calls=calls_limit,
            max_cost=cost_limit,
            prices=_prices(cfg),
        )
        summary["beat_seq"] = next_beat.seq
        summary["project"] = world.project.title
        summary["voice_profile_id"] = world.profile.id
        summary["previous_take_id"] = int(previous.id)  # type: ignore[arg-type]
        summary["chain_id"] = int(take.params.get("chain_id") or take.id)  # type: ignore[arg-type]
        summary["chain_index"] = int(take.params.get("chain_index") or 1)
        summary["recap"] = recap
        summary["chain"] = {
            "chain_id": summary["chain_id"],
            "chain_index": summary["chain_index"],
            "previous_take_id": summary["previous_take_id"],
        }
        return summary
    finally:
        conn.close()


def submit_character_turn(
    take_id: int,
    action: str = "",
    line: str = "",
    thought: str = "",
    narration: str = "",
    subtext: str = "",
    skip: bool = False,
    db_path: str | Path | None = None,
    llm: Any = None,
    judge_llm: Any = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """提交附身角色这一轮，然后继续跑到下一次轮到该角色或批末。

    `skip=True` 表示这一轮附身角色选择沉默：不要求任何输入，写一条
    `action="沉默"` 的附身角色 turn，然后照常让其他角色反应。
    """
    if skip:
        values = dict(SKIP_VALUES)
    else:
        values = _check_character_text(action, line, thought, narration, subtext)
    cfg = config if config is not None else config_module.load_config()
    conn, store = _open(db_path, cfg)
    try:
        take = store.get_take(int(take_id))
        if take is None:
            raise StageError(f"take 不存在: {take_id}")
        if not _is_stage(take):
            raise StageError(f"take {take_id} 不是舞台 session")
        if _take_mode(take) != MODE_CHARACTER:
            raise StageError(f"take {take_id} 不是角色视角舞台")
        if take.status != "running":
            raise StageError(
                f"舞台 session {take_id} 状态是 {take.status}，不能继续演"
            )
        beat = store.get_beat(int(take.beat_id))  # type: ignore[arg-type]
        if beat is None:
            raise StageError(f"take {take_id} 的 beat 不存在: {take.beat_id}")
        world = _StageWorld(store, beat)
        possess = _resolve_possess(world, _possess_id(take) or 0)

        turns = store.list_turns(int(take_id))
        idx = (turns[-1].idx + 1) if turns else 1
        turn, lines = _write_character_turn(
            store,
            int(take_id),
            idx,
            possess,
            world.present_names,
            values,
        )
        total = len(turns) + 1
        with store.transaction():
            store.update_take(
                int(take_id),
                params=_params_with(
                    take, total, waiting_for_user=False
                ),
            )

        submitted = play._turn_summary(turn, world.id_to_name, lines)
        submitted["is_skip"] = bool(skip)
        limit_value = (take.params or {}).get("max_turns", DEFAULT_TURNS)
        limit = _check_limit(limit_value)
        calls_limit, cost_limit = _stage_limits(take, cfg)

        if llm is None:
            summary: dict[str, Any] = {
                "take_id": int(take_id),
                "beat_id": int(beat.id),  # type: ignore[arg-type]
                "mode": MODE_CHARACTER,
                "god_view": False,
                "possess_character_id": int(possess.id),  # type: ignore[arg-type]
                "possess_name": possess.name,
                "waiting_for_user": False,
                "max_turns": limit,
                "turns_run": total,
                "status": take.status,
                "turns": [],
                "judge": take.judge or {},
                "error": None,
                "budget": _budget_view(take, cfg),
            }
        else:
            summary = _run_batch(
                store,
                take,
                world,
                limit,
                llm,
                judge_llm,
                cfg,
                possess_name=possess.name,
                skip_possess=True,
                max_calls=calls_limit,
                max_cost=cost_limit,
                prices=_prices(cfg),
            )
        summary["beat_seq"] = beat.seq
        summary["project"] = world.project.title
        summary["mode"] = MODE_CHARACTER
        summary["god_view"] = False
        summary["possess_character_id"] = int(possess.id)  # type: ignore[arg-type]
        summary["possess_name"] = possess.name
        summary["submitted"] = submitted
        return summary
    finally:
        conn.close()


def skip_character_turn(
    take_id: int,
    db_path: str | Path | None = None,
    llm: Any = None,
    judge_llm: Any = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """附身角色跳过这一轮（沉默），随后其他角色照常反应。"""
    return submit_character_turn(
        take_id,
        skip=True,
        db_path=db_path,
        llm=llm,
        judge_llm=judge_llm,
        config=config,
    )


def inject_narrator(
    take_id: int,
    text: str,
    db_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """作者注入一条旁白/时间推进；下一批角色会看到。"""
    body = str(text or "").strip()
    if not body:
        raise StageError("旁白文本不能为空")
    if len(body) > 100:
        raise StageError("旁白不能超过 100 字")
    conn, store = _open(db_path, config)
    try:
        take = store.get_take(int(take_id))
        if take is None:
            raise StageError(f"take 不存在: {take_id}")
        if not _is_stage(take):
            raise StageError(f"take {take_id} 不是舞台 session")
        if take.status != "running":
            raise StageError(
                f"舞台 session {take_id} 状态是 {take.status}，不能注入"
            )
        beat = store.get_beat(int(take.beat_id))  # type: ignore[arg-type]
        if beat is None:
            raise StageError(f"take {take_id} 的 beat 不存在: {take.beat_id}")
        present_names = [
            str(item.get("name"))
            for item in beat.present
            if isinstance(item, Mapping) and item.get("name")
        ]
        turns = store.list_turns(int(take_id))
        idx = (turns[-1].idx + 1) if turns else 1
        turn, lines = _write_narrator_turn(
            store, int(take_id), idx, present_names, body
        )
        total = len(turns) + 1
        with store.transaction():
            store.update_take(
                int(take_id), params=_params_with(take, total)
            )
        id_to_name = {}
        project = store.get_project(int(beat.project_id))  # type: ignore[arg-type]
        if project is not None:
            id_to_name = {
                int(c.id): c.name
                for c in store.list_characters(int(project.id))  # type: ignore[arg-type]
                if c.id is not None
            }
        return {
            "take_id": int(take_id),
            "status": take.status,
            "turns_run": total,
            "turn": play._turn_summary(turn, id_to_name, lines),
        }
    finally:
        conn.close()


def stop_stage(
    take_id: int,
    db_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """结束舞台 session：running → completed，保留时间线。"""
    conn, store = _open(db_path, config)
    try:
        take = store.get_take(int(take_id))
        if take is None:
            raise StageError(f"take 不存在: {take_id}")
        if not _is_stage(take):
            raise StageError(f"take {take_id} 不是舞台 session")
        if take.status == "running":
            turns = store.list_turns(int(take_id))
            with store.transaction():
                take = store.update_take(
                    int(take_id),
                    status="completed",
                    params=_params_with(
                        take, len(turns), waiting_for_user=False
                    ),
                )
        return {
            "take_id": int(take_id),
            "status": take.status,
            "turns_run": _turns_run(take),
            "judge": take.judge or {},
        }
    finally:
        conn.close()


def get_stage(
    take_id: int,
    db_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """读一条舞台 session：时间线 + 状态 + judge。"""
    cfg = config if config is not None else config_module.load_config()
    conn, store = _open(db_path, cfg)
    try:
        take = store.get_take(int(take_id))
        if take is None:
            raise StageError(f"take 不存在: {take_id}")
        if not _is_stage(take):
            raise StageError(f"take {take_id} 不是舞台 session")
        beat = store.get_beat(int(take.beat_id))  # type: ignore[arg-type]
        project = (
            store.get_project(int(beat.project_id))  # type: ignore[arg-type]
            if beat is not None
            else None
        )
        id_to_name = (
            {
                int(c.id): c.name
                for c in store.list_characters(int(project.id))  # type: ignore[arg-type]
                if c.id is not None
            }
            if project is not None
            else {}
        )
        turns = store.list_turns(int(take_id))
        lines = store.list_lines(int(take_id))
        params = take.params or {}
        mode = _take_mode(take)
        god_view = bool(params.get("god_view", mode == MODE))
        chain_id, chain_index, previous_take_id = _take_chain(take)
        possess_id = _possess_id(take)
        possess_name = id_to_name.get(possess_id) if possess_id is not None else None
        grouped: dict[int, list[Line]] = {}
        for line in lines:
            if line.turn_id is not None:
                grouped.setdefault(int(line.turn_id), []).append(line)
        timeline = []
        for turn in turns:
            item = play._turn_summary(
                turn, id_to_name, grouped.get(int(turn.id), [])  # type: ignore[arg-type]
            )
            item["is_skip"] = bool(
                mode == MODE_CHARACTER
                and possess_id is not None
                and turn.speaker_id == possess_id
                and turn.action == SKIP_ACTION
                and not turn.line
                and not turn.thought
                and not turn.narration
            )
            if mode == MODE_CHARACTER and (
                possess_id is None or turn.speaker_id != possess_id
            ):
                # 角色视角：只保留附身角色自己的内心。
                item["thought"] = ""
                item["lines"] = [
                    line
                    for line in item.get("lines", [])
                    if line.get("type") != "thought"
                ]
            item["is_narration"] = turn.speaker_id is None
            timeline.append(item)
        return {
            "take": take,
            "beat_id": beat.id if beat is not None else take.beat_id,
            "beat_seq": beat.seq if beat is not None else None,
            "project": project.title if project is not None else "",
            "mode": mode,
            "god_view": god_view,
            "chain_id": chain_id,
            "chain_index": chain_index,
            "previous_take_id": previous_take_id,
            "possess_character_id": possess_id,
            "possess_name": possess_name,
            "waiting_for_user": _waiting(take),
            "status": take.status,
            "turns_run": len(turns),
            "params": params,
            "turns": timeline,
            "judge": take.judge or {},
            "budget": _budget_view(take, cfg),
        }
    finally:
        conn.close()


def list_stages(
    project_id: int,
    db_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """列出项目下所有舞台 session（按 take id 倒序）。"""
    cfg = config if config is not None else config_module.load_config()
    conn, store = _open(db_path, cfg)
    try:
        project = store.get_project(int(project_id))
        if project is None:
            raise StageError(f"project 不存在: {project_id}")
        id_to_name = {
            int(c.id): c.name
            for c in store.list_characters(int(project_id))
            if c.id is not None
        }
        rows: list[dict[str, Any]] = []
        for beat in store.list_beats(int(project_id)):
            for take in store.list_takes(int(beat.id)):  # type: ignore[arg-type]
                if not _is_stage(take):
                    continue
                mode = _take_mode(take)
                chain_id, chain_index, previous_take_id = _take_chain(take)
                possess_id = _possess_id(take)
                rows.append(
                    {
                        "take_id": take.id,
                        "beat_id": beat.id,
                        "beat_seq": beat.seq,
                        "mode": mode,
                        "god_view": bool(
                            (take.params or {}).get("god_view", mode == MODE)
                        ),
                        "chain_id": chain_id,
                        "chain_index": chain_index,
                        "previous_take_id": previous_take_id,
                        "possess_character_id": possess_id,
                        "possess_name": id_to_name.get(possess_id)
                        if possess_id is not None
                        else None,
                        "waiting_for_user": _waiting(take),
                        "status": take.status,
                        "turns_run": _turns_run(take),
                        "budget": _budget_view(take, cfg),
                        "judge_status": (take.judge or {}).get("status"),
                        "model": take.model,
                        "created_at": take.created_at,
                    }
                )
        rows.sort(key=lambda item: int(item["take_id"]), reverse=True)
        return {"project_id": int(project_id), "stages": rows}
    finally:
        conn.close()
