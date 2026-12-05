"""v4 舞台 MVP 测试：导演循环 / 旁白注入 / P3 停止 / knowledge 隔离。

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
from core import db as db_module
from core.models import Beat, Character, Knowledge, Project, VoiceProfile
from core.store import Store

NAMES = ("都灵", "喜子哥", "王羽")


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


def make_beat(project_id: int) -> Beat:
    return Beat(
        project_id=project_id,
        seq=1,
        scene={
            "summary": "小山前，都灵堵住王羽追问都可下落",
            "location": "闻道城西小山下",
            "time": "黄昏",
            "atmosphere": "剑拔弩张",
            "outline": "章纲原文：都灵大战王羽，王羽卒。",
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


def p2_payload() -> dict[str, Any]:
    return {
        "action": "抬脚向前一步",
        "line": "你先别动。",
        "thought": "他今天不太对劲。",
        "narration": "",
        "subtext": "压着情绪",
        "reveals": [],
    }


def p3(status: str = "continue", **extra: Any) -> dict[str, Any]:
    payload = {
        "status": status,
        "reason": f"fake {status}",
        "missing": [],
        "intervention": None,
        "ooc_flags": [],
        "new_fact_flags": [],
    }
    payload.update(extra)
    return payload


class FakeLLM:
    def __init__(
        self,
        responses: list[Any] | None = None,
        default: Any = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.default = default
        self.model = "fake"
        self.prompts: list[str] = []
        self.usage = dict(usage or {})
        self.last_usage: dict[str, Any] = {}

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        self.prompts.append(prompt)
        if self.responses:
            value = self.responses.pop(0)
        elif self.default is not None:
            value = copy.deepcopy(self.default)
        else:
            raise AssertionError("FakeLLM 没有更多预设响应")
        if isinstance(value, BaseException):
            raise value
        self.last_usage = dict(self.usage)
        return copy.deepcopy(value)


class StageTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "app.db"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.cfg = config_module.default_config()
        self.project, self.chars, self.profile, self.beat = self.build_world()

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def build_world(self, *, active: bool = True):
        with self.store.transaction():
            project = self.store.create_project(
                Project(title="舞台测试", genre="仙侠")
            )
            chars = {}
            for name in NAMES:
                chars[name] = self.store.create_character(
                    Character(project_id=project.id, name=name, role="修士")
                )
            profile = self.store.create_voice_profile(
                VoiceProfile(
                    project_id=project.id,
                    version=1,
                    profile=make_profile(),
                    status="active" if active else "draft",
                )
            )
            project = self.store.update_project(
                project.id,
                pov_character_id=chars["都灵"].id,
                active_voice_profile_id=profile.id if active else None,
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

    def start(self, turns: int = 10, **kwargs):
        cfg = kwargs.pop("config", self.cfg)
        return stage.start_stage(
            int(self.beat.id),
            max_turns=turns,
            db_path=self.db_path,
            llm=kwargs.pop("llm", FakeLLM(default=p2_payload())),
            judge_llm=kwargs.pop("judge_llm", FakeLLM(default=p3("continue"))),
            config=cfg,
            **kwargs,
        )


class StageLoopTests(StageTestBase):
    def test_start_ten_turns_has_character_action_line_thought(self) -> None:
        summary = self.start(10)
        self.assertEqual(summary["status"], "running")
        self.assertEqual(summary["turns_run"], 10)
        self.assertEqual(len(summary["turns"]), 10)

        characters = [t for t in summary["turns"] if t["speaker"]]
        self.assertGreaterEqual(len(characters), 8)
        self.assertGreaterEqual(len({t["speaker"] for t in characters}), 2)
        for turn in characters:
            self.assertTrue(turn["action"])
            self.assertTrue(turn["line"])
            self.assertTrue(turn["thought"])
            self.assertEqual(turn["thought"], "他今天不太对劲。")

        take = self.store.get_take(summary["take_id"])
        self.assertEqual(take.params["mode"], "stage")
        self.assertTrue(take.params["god_view"])
        self.assertEqual(take.params["turns_run"], 10)

    def test_start_with_narrator_event_puts_it_first(self) -> None:
        summary = self.start(3, narrator_event="远处忽然响起一声闷雷。")
        first = summary["turns"][0]
        self.assertIsNone(first["speaker"])
        self.assertEqual(first["action"], "旁白")
        self.assertEqual(first["narration"], "远处忽然响起一声闷雷。")
        self.assertEqual(summary["turns_run"], 3)

    def test_director_writes_time_advance_when_nobody_can_act(self) -> None:
        cfg = copy.deepcopy(self.cfg)
        cfg["rules"]["threshold"] = 0.99  # 谁都过不了选人阈值
        summary = self.start(
            3,
            config=cfg,
            llm=FakeLLM(),  # 不应被调用；调用即 AssertionError
        )
        self.assertEqual(summary["status"], "running")
        self.assertEqual(summary["turns_run"], 3)
        self.assertTrue(all(turn["speaker"] is None for turn in summary["turns"]))
        self.assertTrue(all(turn["action"] == "旁白" for turn in summary["turns"]))
        self.assertTrue(all(turn["narration"] for turn in summary["turns"]))

    def test_inject_narrator_then_continue_reacts_to_it(self) -> None:
        summary = self.start(3)
        take_id = summary["take_id"]

        injected = stage.inject_narrator(
            take_id, "门外忽然传来一声巨响。", db_path=self.db_path
        )
        self.assertEqual(injected["turn"]["action"], "旁白")
        self.assertIsNone(injected["turn"]["speaker"])
        self.assertEqual(injected["turn"]["narration"], "门外忽然传来一声巨响。")

        turn_llm = FakeLLM(default=p2_payload())
        continued = stage.continue_stage(
            take_id,
            max_turns=2,
            db_path=self.db_path,
            llm=turn_llm,
            judge_llm=FakeLLM(default=p3("continue")),
            config=self.cfg,
        )
        self.assertEqual(continued["status"], "running")
        self.assertEqual(continued["turns_run"], 6)
        self.assertTrue(
            any("门外忽然传来一声巨响" in prompt for prompt in turn_llm.prompts)
        )
        last = self.store.list_turns(take_id)[-1]
        self.assertIsNotNone(last.speaker_id)

    def test_p3_pass_stops_and_marks_completed(self) -> None:
        judge = FakeLLM([p3("continue"), p3("pass")])
        summary = self.start(10, judge_llm=judge)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["turns_run"], 4)
        self.assertEqual(summary["judge"]["status"], "pass")
        self.assertEqual(len(self.store.list_turns(summary["take_id"])), 4)

    def test_p3_over_stops_and_keeps_timeline(self) -> None:
        judge = FakeLLM([p3("continue"), p3("over")])
        summary = self.start(10, judge_llm=judge)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["turns_run"], 4)
        take = self.store.get_take(summary["take_id"])
        self.assertEqual(take.status, "failed")
        self.assertEqual(len(self.store.list_turns(summary["take_id"])), 4)
        self.assertTrue(summary["error"])

    def test_p3_new_fact_stops_and_marks_failed(self) -> None:
        judge = FakeLLM(
            [
                p3("continue"),
                p3("continue", new_fact_flags=[{"turn": 3, "claim": "凭空多出一把剑"}]),
            ]
        )
        summary = self.start(10, judge_llm=judge)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["turns_run"], 4)
        self.assertIn("new_fact", summary["error"])

    def test_continue_after_stop_is_rejected(self) -> None:
        summary = self.start(2)
        stage.stop_stage(summary["take_id"], db_path=self.db_path)
        with self.assertRaises(stage.StageError):
            stage.continue_stage(
                summary["take_id"],
                db_path=self.db_path,
                llm=FakeLLM(default=p2_payload()),
                judge_llm=None,
                config=self.cfg,
            )


class StageIsolationTests(StageTestBase):
    def test_start_resets_knowledge_for_new_session(self) -> None:
        # 先跑一条 session 拿到真实 turn id，再模拟 reveal 污染。
        first = self.start(2)
        first_turn_id = int(self.store.list_turns(first["take_id"])[0].id)
        rows = self.store.list_knowledge(int(self.beat.id))
        target = next(row for row in rows if "都可" in row.fact)
        with self.store.transaction():
            self.store.update_knowledge(
                int(target.id),
                known_by=list(NAMES),
                source_turn_id=first_turn_id,
            )

        self.start(2)
        refreshed = {row.fact: row for row in self.store.list_knowledge(int(self.beat.id))}
        reset = refreshed[target.fact]
        self.assertEqual(sorted(reset.known_by), ["王羽"])
        self.assertIsNone(reset.source_turn_id)

    def test_two_sessions_have_independent_timelines(self) -> None:
        first = self.start(2)
        second = self.start(2)
        self.assertNotEqual(first["take_id"], second["take_id"])
        self.assertEqual(len(self.store.list_turns(first["take_id"])), 2)
        self.assertEqual(len(self.store.list_turns(second["take_id"])), 2)

    def test_get_and_list_stage(self) -> None:
        summary = self.start(2)
        detail = stage.get_stage(summary["take_id"], db_path=self.db_path)
        self.assertEqual(detail["mode"], "stage")
        self.assertTrue(detail["god_view"])
        self.assertEqual(len(detail["turns"]), 2)
        self.assertIn("turns_run", detail)

        listed = stage.list_stages(int(self.project.id), db_path=self.db_path)
        ids = [row["take_id"] for row in listed["stages"]]
        self.assertIn(summary["take_id"], ids)
        self.assertTrue(all(row["status"] for row in listed["stages"]))


if __name__ == "__main__":
    unittest.main()
