"""M5a 验收测试：P3 prompt / judge_take / judge_snapshot / play 集成。

全部用 fake P2/P3，不联网、不装包。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from apps.shixiejian.play_scene import play_beat
from core import config as config_module
from core import db as db_module
from core import judge as judge_module
from core.models import (
    Beat,
    Character,
    Knowledge,
    Project,
    VoiceProfile,
)
from core.store import Store

NAMES = ("都灵", "喜子哥", "王羽")


def make_profile() -> dict:
    def voice(slang: str, tic: str) -> dict:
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
            "都灵": {**voice("尊嘟假嘟", "巧了不是"), "secret": "她的秘密"},
            "喜子哥": voice("本帝", "本帝"),
            "王羽": voice("小杂种", "小杂种"),
        },
    }


def make_beat(project_id: int) -> Beat:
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
        focus="都灵",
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


class TempDB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "app.db"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.cfg = config_module.default_config()

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def build_world(self):
        with self.store.transaction():
            project = self.store.create_project(Project(title="M5a 测试", genre="仙侠"))
            chars = {}
            for name in NAMES:
                chars[name] = self.store.create_character(
                    Character(project_id=project.id, name=name, role="修士", persona="")
                )
            profile = self.store.create_voice_profile(
                VoiceProfile(
                    project_id=project.id,
                    version=1,
                    profile=make_profile(),
                    status="active",
                )
            )
            project = self.store.update_project(
                project.id,
                pov_character_id=chars["都灵"].id,
                active_voice_profile_id=profile.id,
            )
            beat = self.store.create_beat(make_beat(project.id))
            for gap in beat.info_gap:
                self.store.create_knowledge(
                    Knowledge(
                        beat_id=beat.id,
                        fact=str(gap["fact"]),
                        known_by=list(gap["known_by"]),
                    )
                )
        return project, chars, profile, beat


class FakeP2:
    model = "fake-p2"

    def __init__(self) -> None:
        self.calls: list[str] = []

    @staticmethod
    def payload() -> dict:
        return {
            "action": "手指扣紧剑柄",
            "line": "你把她藏哪了？",
            "thought": "",
            "narration": "山风把衣角吹得猎猎作响。",
            "subtext": "压着杀意",
            "reveals": [],
        }

    def complete_json(self, prompt, system=None, model=None, temperature=None):
        self.calls.append(prompt)
        return self.payload()


class FakeP3:
    model = "fake-p3"

    def __init__(self, outputs) -> None:
        self.outputs = list(outputs)
        self.calls: list[str] = []

    def complete_json(self, prompt, system=None, model=None, temperature=None):
        self.calls.append(prompt)
        index = min(len(self.calls) - 1, len(self.outputs) - 1)
        return dict(self.outputs[index])


def judge_payload(status: str = "continue", **overrides) -> dict:
    base = {
        "status": status,
        "reason": f"fake {status}",
        "missing": [],
        "intervention": None,
        "ooc_flags": [],
        "new_fact_flags": [],
    }
    base.update(overrides)
    return base


class PromptTests(unittest.TestCase):
    def test_prompt_exists_and_declares_variables(self) -> None:
        template = judge_module.load_prompt()
        for name in judge_module.P3_VARIABLES:
            self.assertIn("{" + name + "}", template)
        self.assertIn("pass", template)
        self.assertIn("continue", template)
        self.assertIn("over", template)
        self.assertIn("stall", template)
        self.assertIn("new_fact_flags", template)


class JudgeSnapshotTests(TempDB):
    def setUp(self) -> None:
        super().setUp()
        self.project, self.chars, self.profile, self.beat = self.build_world()

    def test_snapshot_renders_full_beat_and_turns(self) -> None:
        turns = [
            {"idx": 1, "speaker": "都灵", "action": "", "line": "你把她藏哪了？",
             "thought": "", "narration": "", "present": list(NAMES)}
        ]
        llm = FakeP3([judge_payload("continue")])
        result = judge_module.judge_snapshot(
            self.beat, turns, judge_module.voice_summary(self.profile), llm, self.cfg
        )
        self.assertEqual(result["status"], "continue")
        self.assertEqual(result["model"], "fake-p3")
        self.assertEqual(len(result["prompt_hash"]), 64)
        self.assertTrue(result["judged_at"])
        prompt = llm.calls[0]
        self.assertIn("王羽承认抓走都可", prompt)  # hard 进 P3
        self.assertIn("都可被王羽藏在山中", prompt)  # info_gap 进 P3
        self.assertIn("你把她藏哪了？", prompt)
        self.assertNotIn("她的秘密", prompt)  # secret 不进 P3

    def test_invalid_status_is_rejected(self) -> None:
        llm = FakeP3([judge_payload("weird")])
        with self.assertRaises(judge_module.JudgeError):
            judge_module.judge_snapshot(self.beat, [], {}, llm, self.cfg)

    def test_missing_field_is_rejected(self) -> None:
        bad = judge_payload("continue")
        del bad["missing"]
        with self.assertRaises(judge_module.JudgeError):
            judge_module.judge_snapshot(self.beat, [], {}, FakeP3([bad]), self.cfg)

    def test_bad_flags_are_rejected(self) -> None:
        bad_ooc = judge_payload("over", ooc_flags=[{"turn": "x", "reason": "崩"}])
        with self.assertRaises(judge_module.JudgeError):
            judge_module.judge_snapshot(self.beat, [], {}, FakeP3([bad_ooc]), self.cfg)
        bad_new = judge_payload("over", new_fact_flags=[{"turn": 1}])
        with self.assertRaises(judge_module.JudgeError):
            judge_module.judge_snapshot(self.beat, [], {}, FakeP3([bad_new]), self.cfg)

    def test_bad_intervention_is_rejected(self) -> None:
        bad = judge_payload("stall", intervention={"type": "magic", "text": "x"})
        with self.assertRaises(judge_module.JudgeError):
            judge_module.judge_snapshot(self.beat, [], {}, FakeP3([bad]), self.cfg)
        empty = judge_payload("stall", intervention={"type": "event", "text": " "})
        with self.assertRaises(judge_module.JudgeError):
            judge_module.judge_snapshot(self.beat, [], {}, FakeP3([empty]), self.cfg)


class JudgeTakeTests(TempDB):
    def test_judge_take_writes_judge_json_and_leaves_turns_untouched(self) -> None:
        project, chars, profile, beat = self.build_world()
        summary = play_beat(
            beat.id, takes=1, db_path=self.db_path, llm=FakeP2(), config=self.cfg
        )
        take_id = summary["takes"][0]["id"]
        before_turns = [
            (t.id, t.idx, t.speaker_id, t.line, t.thought, t.verdict)
            for t in self.store.list_turns(take_id)
        ]
        before_lines = [
            (line.id, line.type, line.text, line.used)
            for line in self.store.list_lines(take_id)
        ]

        llm = FakeP3([judge_payload("continue")])
        result = judge_module.judge_take(self.store, take_id, llm, self.cfg)

        after_turns = [
            (t.id, t.idx, t.speaker_id, t.line, t.thought, t.verdict)
            for t in self.store.list_turns(take_id)
        ]
        after_lines = [
            (line.id, line.type, line.text, line.used)
            for line in self.store.list_lines(take_id)
        ]
        self.assertEqual(after_turns, before_turns)
        self.assertEqual(after_lines, before_lines)
        self.assertEqual(result["status"], "continue")

        stored = self.store.get_take(take_id)
        self.assertEqual(stored.judge["status"], "continue")
        for key in ("raw", "model", "prompt_hash", "judged_at"):
            self.assertIn(key, stored.judge)
        self.assertEqual(stored.judge["model"], "fake-p3")
        # P3 看到的是 turn 的 speaker 名字，而不是 #id
        self.assertIn("都灵", llm.calls[0])

    def test_judge_take_missing_take_raises(self) -> None:
        with self.assertRaises(judge_module.JudgeError):
            judge_module.judge_take(self.store, 9999, FakeP3([judge_payload()]), self.cfg)


class PlayJudgeTests(TempDB):
    def test_pass_at_turn_two_completes(self) -> None:
        project, chars, profile, beat = self.build_world()
        p2 = FakeP2()
        p3 = FakeP3([judge_payload("pass", reason="王羽已说出都可所在")])
        summary = play_beat(
            beat.id,
            takes=1,
            db_path=self.db_path,
            llm=p2,
            config=self.cfg,
            judge_llm=p3,
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "completed")
        self.assertEqual(len(take["turns"]), 2)
        self.assertEqual(len(p3.calls), 1)

        turns = self.store.list_turns(take["id"])
        self.assertEqual([t.idx for t in turns], [1, 2])
        self.assertEqual(turns[-1].verdict, "pass")

        stored = self.store.get_take(take["id"])
        self.assertEqual(stored.status, "completed")
        self.assertEqual(stored.judge["status"], "pass")
        self.assertEqual(take["judge"]["status"], "pass")

    def test_continue_runs_to_eight_and_judges_four_times(self) -> None:
        project, chars, profile, beat = self.build_world()
        p3 = FakeP3([judge_payload("continue")])
        summary = play_beat(
            beat.id,
            takes=1,
            db_path=self.db_path,
            llm=FakeP2(),
            config=self.cfg,
            judge_llm=p3,
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "completed")
        self.assertEqual(len(take["turns"]), 8)
        self.assertEqual(len(p3.calls), 4)  # 第 2/4/6/8 轮
        turns = self.store.list_turns(take["id"])
        self.assertEqual(turns[-1].verdict, "continue")

    def test_stall_injects_intervention_up_to_cap(self) -> None:
        project, chars, profile, beat = self.build_world()
        intervention = {"type": "event", "text": "门外忽然传来一声闷响。"}
        p3 = FakeP3(
            [judge_payload("stall", intervention=intervention)]
        )
        summary = play_beat(
            beat.id,
            takes=1,
            db_path=self.db_path,
            llm=FakeP2(),
            config=self.cfg,
            judge_llm=p3,
            max_interventions=1,
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "failed")
        self.assertIn("干涉次数已用尽", take["error"])

        lines = self.store.list_lines(take["id"])
        env_lines = [line for line in lines if line.type == "env"]
        self.assertEqual(len(env_lines), 1)
        self.assertEqual(env_lines[0].text, intervention["text"])
        # 注入后继续，最多 max_interventions 次
        self.assertEqual(sum(1 for t in self.store.list_turns(take["id"]) if t.idx == 3 and not t.speaker_id), 1)

    def test_over_fails_and_keeps_turns(self) -> None:
        project, chars, profile, beat = self.build_world()
        p3 = FakeP3(
            [judge_payload("over", reason="王羽说出了都可的位置")]
        )
        summary = play_beat(
            beat.id,
            takes=1,
            db_path=self.db_path,
            llm=FakeP2(),
            config=self.cfg,
            judge_llm=p3,
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "failed")
        self.assertEqual(len(take["turns"]), 2)
        self.assertEqual(len(self.store.list_turns(take["id"])), 2)
        self.assertEqual(self.store.list_turns(take["id"])[-1].verdict, "over")

        stored = self.store.get_take(take["id"])
        self.assertEqual(stored.status, "failed")
        self.assertEqual(stored.judge["status"], "over")
        self.assertIn("王羽说出了都可的位置", stored.judge["reason"])

    def test_new_fact_flags_fail_even_with_continue(self) -> None:
        project, chars, profile, beat = self.build_world()
        p3 = FakeP3(
            [
                judge_payload(
                    "continue",
                    new_fact_flags=[{"turn": 2, "claim": "都可已经死了"}],
                )
            ]
        )
        summary = play_beat(
            beat.id,
            takes=1,
            db_path=self.db_path,
            llm=FakeP2(),
            config=self.cfg,
            judge_llm=p3,
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "failed")
        self.assertIn("new_fact", take["error"])
        self.assertEqual(len(take["turns"]), 2)

    def test_ooc_flags_fail_even_with_continue(self) -> None:
        project, chars, profile, beat = self.build_world()
        p3 = FakeP3(
            [
                judge_payload(
                    "continue",
                    ooc_flags=[{"turn": 2, "reason": "说话不像王羽"}],
                )
            ]
        )
        summary = play_beat(
            beat.id,
            takes=1,
            db_path=self.db_path,
            llm=FakeP2(),
            config=self.cfg,
            judge_llm=p3,
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "failed")
        self.assertIn("OOC", take["error"])

    def test_no_judge_llm_keeps_m4_behavior(self) -> None:
        project, chars, profile, beat = self.build_world()
        summary = play_beat(
            beat.id, takes=1, db_path=self.db_path, llm=FakeP2(), config=self.cfg
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "completed")
        self.assertEqual(len(take["turns"]), 8)
        self.assertIsNone(take["judge"])
        self.assertEqual(self.store.get_take(take["id"]).judge, {})


if __name__ == "__main__":
    unittest.main()
