"""v4.1 角色视角舞台测试：附身 / 等待 / POV 过滤 / 配角参与分。

全部离线：P2/P3 都是 fake，不联网。
"""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from apps.shixiejian import stage
from core import config as config_module
from core import context as context_module
from core import db as db_module
from core import scheduler
from core.models import Beat, Character, Knowledge, Project, Turn, VoiceProfile
from core.store import Store

NAMES = ("都灵", "喜子哥", "王羽")
POSSESS = "喜子哥"


def make_profile() -> dict[str, Any]:
    def voice(slang: str, tic: str) -> dict[str, Any]:
        return {
            "self_reference": ["我"],
            "sentence_len": "short",
            "slang": [slang],
            "verbal_tics": [tic],
            "anti_voice": ["不会说硬气台词", "不会主动服软"],
            "thought_spoken_policy": "决定说出来，吐槽藏心里",
            "examples": [f"{tic}一", f"{tic}二", f"{tic}三"],
        }

    return {
        "author": {
            "style_summary": "第三人称限知，短句",
            "sentence_len": "short",
            "narration_density": "high",
            "humor": "反差喜剧",
            "slang": ["尊嘟假嘟"],
            "sample_quotes": ["第一样句", "第二样句", "第三样句"],
        },
        "characters": {
            "都灵": voice("尊嘟假嘟", "巧了不是"),
            "喜子哥": voice("本帝", "本帝"),
            "王羽": voice("小杂种", "小杂种"),
        },
    }


def make_beat(project_id: int, *, focus: str = POSSESS) -> Beat:
    return Beat(
        project_id=project_id,
        seq=1,
        scene={
            "summary": "小山前，都灵堵住王羽追问都可下落",
            "location": "闻道城西小山下",
            "time": "黄昏",
            "atmosphere": "剑拔弩张",
        },
        present=[
            {"name": "都灵", "goal": "逼王羽说出都可的下落"},
            {"name": "喜子哥", "goal": "劝都灵别急着动手"},
            {"name": "王羽", "goal": "杀掉都灵灭口"},
        ],
        focus=focus,
        silent=[],
        tone="紧张",
        hard=[{"goal": "王羽承认抓走都可", "evidence": "王羽说出都可所在"}],
        forbid=["都灵死亡"],
        info_gap=[
            {"fact": "都可被王羽藏在山中", "known_by": ["王羽"]},
            {"fact": "都灵戴着猪鼻子追踪术", "known_by": ["都灵", "喜子哥"]},
        ],
        exit="王羽转身离开",
        target_len=1200,
    )


def p3_continue() -> dict[str, Any]:
    return {
        "status": "continue",
        "reason": "fake continue",
        "missing": [],
        "intervention": None,
        "ooc_flags": [],
        "new_fact_flags": [],
    }


class NameAwareLLM:
    """按 prompt 里的 voice_current.name 返回不同台词/内心。"""

    def __init__(self) -> None:
        self.model = "fake"
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        self.prompts.append(prompt)
        name = next((n for n in NAMES if f'"name": "{n}"' in prompt), "某人")
        return {
            "action": f"{name}抬眼",
            "line": f"{name}的台词",
            "thought": f"{name}的内心",
            "narration": "",
            "subtext": "",
            "reveals": [],
        }


class FixedLLM:
    def __init__(self, default: Any) -> None:
        self.default = default
        self.model = "fake"
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        self.prompts.append(prompt)
        return copy.deepcopy(self.default)


class CharacterStageBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "app.db"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.cfg = config_module.default_config()
        self.build_world()

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def build_world(self) -> None:
        with self.store.transaction():
            project = self.store.create_project(Project(title="角色视角测试", genre="仙侠"))
            self.chars = {}
            for name in NAMES:
                self.chars[name] = self.store.create_character(
                    Character(project_id=project.id, name=name, role="修士")
                )
            profile = self.store.create_voice_profile(
                VoiceProfile(
                    project_id=project.id,
                    version=1,
                    profile=make_profile(),
                    status="active",
                )
            )
            self.project = self.store.update_project(
                project.id,
                pov_character_id=self.chars["都灵"].id,
                active_voice_profile_id=profile.id,
            )
            self.beat = self.store.create_beat(make_beat(project.id, focus=POSSESS))
            for gap in self.beat.info_gap:
                self.store.create_knowledge(
                    Knowledge(
                        beat_id=self.beat.id,
                        fact=str(gap["fact"]),
                        known_by=list(gap["known_by"]),
                    )
                )

    def start(self, turns: int = 5, llm: Any = None, judge_llm: Any = None):
        return stage.start_character_stage(
            int(self.beat.id),
            int(self.chars[POSSESS].id),
            max_turns=turns,
            db_path=self.db_path,
            llm=llm or FixedLLM({"action": "", "line": "", "thought": "", "narration": "", "subtext": "", "reveals": []}),
            judge_llm=judge_llm or FixedLLM(p3_continue()),
            config=self.cfg,
        )


class CharacterStartTests(CharacterStageBase):
    def test_start_stops_at_possess_character(self) -> None:
        summary = self.start(
            llm=FixedLLM(
                {
                    "action": "抬眼",
                    "line": "台词",
                    "thought": "内心",
                    "narration": "",
                    "subtext": "",
                    "reveals": [],
                }
            )
        )
        self.assertEqual(summary["mode"], "character")
        self.assertFalse(summary["god_view"])
        self.assertEqual(summary["possess_name"], POSSESS)
        self.assertTrue(summary["waiting_for_user"])
        self.assertEqual(summary["turns_run"], 0)

        take = self.store.get_take(summary["take_id"])
        self.assertEqual(take.params["mode"], "character")
        self.assertEqual(take.params["possess_character_id"], self.chars[POSSESS].id)
        self.assertTrue(take.params["waiting_for_user"])
        self.assertEqual(take.status, "running")

    def test_start_rejects_character_not_present(self) -> None:
        with self.store.transaction():
            outsider = self.store.create_character(
                Character(project_id=self.project.id, name="路人甲", role="路人")
            )
        with self.assertRaises(stage.StageError):
            stage.start_character_stage(
                int(self.beat.id),
                int(outsider.id),
                db_path=self.db_path,
                llm=FixedLLM({}),
                config=self.cfg,
            )


class CharacterTurnTests(CharacterStageBase):
    def test_submit_writes_turn_and_other_characters_react(self) -> None:
        llm = NameAwareLLM()
        started = self.start(turns=5, llm=llm)
        take_id = started["take_id"]
        secret = "附身内心秘密XYZ"

        summary = stage.submit_character_turn(
            take_id,
            action="往前一步",
            line="都灵，先别动手。",
            thought=secret,
            subtext="压着情绪",
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )

        self.assertEqual(summary["submitted"]["speaker"], POSSESS)
        self.assertEqual(summary["submitted"]["thought"], secret)
        self.assertEqual(summary["mode"], "character")
        self.assertGreaterEqual(summary["turns_run"], 2)

        turns = self.store.list_turns(take_id)
        self.assertEqual(turns[0].speaker_id, self.chars[POSSESS].id)
        self.assertTrue(turns[0].line)
        self.assertTrue(turns[0].thought)
        reacted = [t for t in turns[1:] if t.speaker_id != self.chars[POSSESS].id]
        self.assertTrue(reacted, "其他角色应该自动反应")
        self.assertTrue(summary["waiting_for_user"])

    def test_other_character_prompt_hides_possess_thought(self) -> None:
        llm = NameAwareLLM()
        started = self.start(turns=5, llm=llm)
        secret = "附身内心秘密XYZ"
        stage.submit_character_turn(
            started["take_id"],
            line="都灵，先别动手。",
            thought=secret,
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        # 第一轮 P2 一定是其他角色（skip_possess），prompt 不能带附身内心。
        self.assertTrue(llm.prompts)
        self.assertNotIn(secret, llm.prompts[0])
        self.assertIn("都灵，先别动手。", llm.prompts[0])

    def test_get_stage_hides_other_thoughts(self) -> None:
        llm = NameAwareLLM()
        started = self.start(turns=5, llm=llm)
        secret = "附身内心秘密XYZ"
        summary = stage.submit_character_turn(
            started["take_id"],
            line="都灵，先别动手。",
            thought=secret,
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        detail = stage.get_stage(started["take_id"], db_path=self.db_path)
        self.assertEqual(detail["mode"], "character")
        self.assertFalse(detail["god_view"])
        self.assertEqual(detail["possess_name"], POSSESS)
        self.assertEqual(detail["waiting_for_user"], True)
        own = [
            turn for turn in detail["turns"]
            if turn["speaker"] == POSSESS and turn["thought"]
        ]
        self.assertTrue(own)
        self.assertEqual(own[0]["thought"], secret)
        others = [
            turn for turn in detail["turns"]
            if turn["speaker"] and turn["speaker"] != POSSESS
        ]
        self.assertTrue(others)
        for turn in others:
            self.assertEqual(turn["thought"], "")
            self.assertFalse(
                [line for line in turn.get("lines", []) if line.get("type") == "thought"]
            )
        self.assertEqual(summary["possess_name"], POSSESS)

    def test_submit_length_validation(self) -> None:
        started = self.start()
        with self.assertRaises(stage.StageError):
            stage.submit_character_turn(
                started["take_id"],
                action="动" * (stage.CHARACTER_LIMITS["action"] + 1),
                db_path=self.db_path,
                config=self.cfg,
            )
        self.assertEqual(self.store.list_turns(started["take_id"]), [])

    def test_submit_requires_some_content(self) -> None:
        started = self.start()
        with self.assertRaises(stage.StageError):
            stage.submit_character_turn(started["take_id"], db_path=self.db_path)

    def test_list_stages_includes_mode_and_possess(self) -> None:
        started = self.start()
        listed = stage.list_stages(int(self.project.id), db_path=self.db_path)
        row = next(r for r in listed["stages"] if r["take_id"] == started["take_id"])
        self.assertEqual(row["mode"], "character")
        self.assertEqual(row["possess_name"], POSSESS)
        self.assertFalse(row["god_view"])


class CharacterSkipTests(CharacterStageBase):
    def test_skip_writes_silent_turn_and_others_react(self) -> None:
        llm = NameAwareLLM()
        started = self.start(turns=5, llm=llm)
        take_id = started["take_id"]

        summary = stage.submit_character_turn(
            take_id,
            skip=True,
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )

        self.assertTrue(summary["submitted"]["is_skip"])
        self.assertEqual(summary["submitted"]["action"], "沉默")
        self.assertEqual(summary["submitted"]["line"], "")
        self.assertEqual(summary["submitted"]["thought"], "")
        self.assertIn(
            {"type": "action", "who": POSSESS, "text": "沉默"},
            summary["submitted"]["lines"],
        )
        self.assertTrue(summary["waiting_for_user"])

        turns = self.store.list_turns(take_id)
        self.assertEqual(turns[0].speaker_id, self.chars[POSSESS].id)
        self.assertEqual(turns[0].action, "沉默")
        self.assertEqual(turns[0].line, "")
        self.assertEqual(turns[0].thought, "")
        reacted = [t for t in turns[1:] if t.speaker_id != self.chars[POSSESS].id]
        self.assertTrue(reacted, "跳过之后其他角色应该继续反应")
        possess_lines = [
            t for t in turns
            if t.speaker_id == self.chars[POSSESS].id and t.line
        ]
        self.assertEqual(possess_lines, [], "P2 不应为附身角色自动生成台词")
        possess_turns = [
            t for t in turns if t.speaker_id == self.chars[POSSESS].id
        ]
        self.assertEqual(
            len(possess_turns), 1, "附身角色只应有一条用户主动提交的沉默回合"
        )

        detail = stage.get_stage(take_id, db_path=self.db_path)
        skipped = [turn for turn in detail["turns"] if turn.get("is_skip")]
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["action"], "沉默")

    def test_skip_requires_no_fields(self) -> None:
        started = self.start()
        summary = stage.skip_character_turn(
            started["take_id"],
            db_path=self.db_path,
            llm=NameAwareLLM(),
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        self.assertEqual(summary["submitted"]["action"], "沉默")
        self.assertTrue(summary["submitted"]["is_skip"])

    def test_skip_on_god_stage_is_rejected(self) -> None:
        started = stage.start_stage(
            int(self.beat.id),
            max_turns=2,
            db_path=self.db_path,
            llm=NameAwareLLM(),
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        with self.assertRaises(stage.StageError):
            stage.skip_character_turn(
                started["take_id"],
                db_path=self.db_path,
                llm=NameAwareLLM(),
                judge_llm=FixedLLM(p3_continue()),
                config=self.cfg,
            )


class CharacterContinueTests(CharacterStageBase):
    def test_continue_stops_at_possess_without_generating_line(self) -> None:
        llm = NameAwareLLM()
        started = self.start(turns=5, llm=llm)
        self.assertTrue(started["waiting_for_user"])

        summary = stage.continue_stage(
            started["take_id"],
            max_turns=5,
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        self.assertEqual(summary["mode"], "character")
        self.assertTrue(summary["waiting_for_user"])

        turns = self.store.list_turns(started["take_id"])
        possess_turns = [
            turn for turn in turns
            if turn.speaker_id == self.chars[POSSESS].id
        ]
        self.assertEqual(
            possess_turns, [], "continue 不应自动生成附身角色的回合"
        )
        self.assertTrue(
            all(not turn.line for turn in turns),
            "continue 不应替附身角色写台词",
        )

    def test_continue_after_skip_runs_others_then_waits(self) -> None:
        llm = NameAwareLLM()
        started = self.start(turns=5, llm=llm)
        stage.skip_character_turn(
            started["take_id"],
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        summary = stage.continue_stage(
            started["take_id"],
            max_turns=5,
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        self.assertTrue(summary["waiting_for_user"])
        turns = self.store.list_turns(started["take_id"])
        auto_possess = [
            turn for turn in turns[1:]
            if turn.speaker_id == self.chars[POSSESS].id
        ]
        self.assertEqual(auto_possess, [])


class SilentPossessTests(CharacterStageBase):
    def _make_possess_silent(self) -> None:
        with self.store.transaction():
            self.store.update_beat(
                int(self.beat.id), focus="都灵", silent=[POSSESS]
            )

    def test_silent_possess_still_reaches_waiting_and_can_act(self) -> None:
        self._make_possess_silent()
        llm = NameAwareLLM()
        started = self.start(turns=6, llm=llm)
        self.assertTrue(
            started["waiting_for_user"],
            "附身角色在 beat.silent 里也必须能轮到自己",
        )

        summary = stage.submit_character_turn(
            started["take_id"],
            action="按住刀柄",
            line="都灵，先别动手。",
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        self.assertEqual(summary["submitted"]["speaker"], POSSESS)

    def test_silent_possess_can_skip(self) -> None:
        self._make_possess_silent()
        llm = NameAwareLLM()
        started = self.start(turns=6, llm=llm)
        self.assertTrue(started["waiting_for_user"])
        summary = stage.skip_character_turn(
            started["take_id"],
            db_path=self.db_path,
            llm=llm,
            judge_llm=FixedLLM(p3_continue()),
            config=self.cfg,
        )
        self.assertTrue(summary["submitted"]["is_skip"])
        self.assertEqual(summary["submitted"]["action"], "沉默")
        other_silent = [
            turn for turn in self.store.list_turns(started["take_id"])
            if turn.speaker_id not in (None, self.chars[POSSESS].id)
        ]
        self.assertTrue(other_silent, "其他角色应继续反应")


class ParticipationBonusTests(unittest.TestCase):
    def _char(self, cid: int, name: str) -> Character:
        return Character(id=cid, project_id=1, name=name)

    def _turn(self, idx: int, speaker_id: int | None, line: str = "台词") -> Turn:
        return Turn(take_id=1, idx=idx, speaker_id=speaker_id, line=line)

    def test_bonus_for_never_spoken_and_long_gap(self) -> None:
        chars = [self._char(1, "都灵"), self._char(2, "喜子哥"), self._char(3, "王羽")]
        turns = [self._turn(i, 1) for i in range(1, 5)]
        self.assertEqual(
            scheduler.participation_bonus(turns, int(chars[1].id)), 0.2
        )
        turns = [
            self._turn(1, 2),
            self._turn(2, 1),
            self._turn(3, 1),
            self._turn(4, 1),
            self._turn(5, 1),
        ]
        # 喜子哥上次在位置 0，之后 4 轮 → +0.2。
        self.assertEqual(
            scheduler.participation_bonus(turns, int(chars[1].id)), 0.2
        )
        # 都灵最后一句在末尾 → 0。
        self.assertEqual(
            scheduler.participation_bonus(turns, int(chars[0].id)), 0.0
        )

    def test_pick_lets_silent_side_character_speak(self) -> None:
        chars = [self._char(1, "都灵"), self._char(2, "喜子哥"), self._char(3, "王羽")]
        beat = make_beat(1, focus="都灵")
        turns = [
            self._turn(1, 1, "都灵一句"),
            self._turn(2, 3, "王羽一句"),
            self._turn(3, 1, "都灵二句"),
            self._turn(4, 3, "王羽二句"),
        ]
        cfg = config_module.default_config()
        cfg["rules"]["threshold"] = 0.7
        chosen = scheduler.pick(beat, turns, cfg, present=chars)
        self.assertEqual(chosen, "喜子哥")


class ContextThoughtScopeTests(unittest.TestCase):
    """thought 可见性按 turn.speaker_id，而不是项目 POV。"""

    def test_each_speaker_only_sees_own_past_thought(self) -> None:
        chars = [
            Character(id=1, project_id=1, name="都灵"),
            Character(id=2, project_id=1, name="喜子哥"),
            Character(id=3, project_id=1, name="王羽"),
        ]
        by_name = {c.name: c for c in chars}
        beat = make_beat(1, focus="都灵")
        turns = [
            Turn(take_id=1, idx=1, speaker_id=1, present=list(NAMES), line="都灵一句", thought="都灵的内心"),
            Turn(take_id=1, idx=2, speaker_id=2, present=list(NAMES), line="喜子哥一句", thought="喜子哥的内心"),
        ]
        cfg = config_module.default_config()
        # 项目 POV 是都灵；喜子哥不是 POV，但仍应看到自己的过去内心。
        own = context_module.build_context(
            beat,
            by_name["喜子哥"],
            chars,
            turns,
            [],
            make_profile(),
            cfg,
            pov_character_id=1,
            character=by_name["喜子哥"],
        )
        blob = "\n".join(own.values())
        self.assertIn("喜子哥的内心", blob)
        self.assertNotIn("都灵的内心", blob)

        pov = context_module.build_context(
            beat,
            by_name["都灵"],
            chars,
            turns,
            [],
            make_profile(),
            cfg,
            pov_character_id=1,
            character=by_name["都灵"],
        )
        pov_blob = "\n".join(pov.values())
        self.assertIn("都灵的内心", pov_blob)
        self.assertNotIn("喜子哥的内心", pov_blob)

if __name__ == "__main__":
    unittest.main()
