"""v4.3 多场景连演测试：下一场 / recap / 知情状态延续 / 链字段。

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
from core.models import Beat, Character, Knowledge, Project, Turn, VoiceProfile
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


def make_beat(
    project_id: int,
    seq: int = 1,
    *,
    present_names: tuple[str, ...] = NAMES,
    focus: str = "都灵",
) -> Beat:
    summary = "小山前，都灵堵住王羽追问都可下落" if seq == 1 else "客栈里，王羽和都灵再次对峙"
    goals = {
        "都灵": "逼王羽说出都可的下落",
        "喜子哥": "劝都灵别急着动手",
        "王羽": "杀掉都灵灭口",
    }
    gaps = [
        {"fact": "都可被王羽藏在山中", "known_by": ["王羽"]},
        {"fact": "都灵戴着猪鼻子追踪术", "known_by": ["都灵", "喜子哥"]},
    ]
    if seq > 1:
        gaps = [
            {"fact": "王羽身上有半张旧地图", "known_by": ["王羽"]},
            {"fact": "喜子哥认识客栈掌柜", "known_by": ["喜子哥", "都灵"]},
        ]
    return Beat(
        project_id=project_id,
        seq=seq,
        scene={
            "summary": summary,
            "location": "闻道城西小山下" if seq == 1 else "闻道城客栈",
            "time": "黄昏" if seq == 1 else "夜",
            "atmosphere": "剑拔弩张",
        },
        present=[{"name": name, "goal": goals[name]} for name in present_names],
        focus=focus,
        silent=[],
        tone="紧张",
        hard=[{"goal": "王羽承认抓走都可", "evidence": "王羽说出都可所在"}],
        forbid=["都灵死亡"],
        info_gap=gaps,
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
    def __init__(self, responses: list[Any] | None = None, default: Any = None) -> None:
        self.responses = list(responses or [])
        self.default = default
        self.model = "fake"
        self.prompts: list[str] = []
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
        self.last_usage = {}
        return copy.deepcopy(value)


class ChainStageBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "app.db"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.cfg = config_module.default_config()
        self.project, self.chars, self.profile, self.beat1, self.beat2 = self.build_world()

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def build_world(self, *, present2: tuple[str, ...] = NAMES):
        with self.store.transaction():
            project = self.store.create_project(
                Project(title="连演测试", genre="仙侠")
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
                    status="active",
                )
            )
            project = self.store.update_project(
                project.id,
                pov_character_id=chars["都灵"].id,
                active_voice_profile_id=profile.id,
            )
            beat1 = self.store.create_beat(make_beat(project.id, 1))
            beat2 = self.store.create_beat(
                make_beat(project.id, 2, present_names=present2)
            )
            for beat in (beat1, beat2):
                for gap in beat.info_gap:
                    self.store.create_knowledge(
                        Knowledge(
                            beat_id=beat.id,
                            fact=str(gap["fact"]),
                            known_by=list(gap["known_by"]),
                        )
                    )
        return project, chars, profile, beat1, beat2

    def start(self, beat: Beat, turns: int = 3):
        return stage.start_stage(
            int(beat.id),
            max_turns=turns,
            db_path=self.db_path,
            llm=FakeLLM(default=p2_payload()),
            judge_llm=FakeLLM(default=p3("continue")),
            config=self.cfg,
        )

    def next(self, take_id: int, turns: int = 3, **kwargs):
        return stage.next_scene(
            take_id,
            max_turns=turns,
            db_path=self.db_path,
            llm=kwargs.pop("llm", FakeLLM(default=p2_payload())),
            judge_llm=kwargs.pop("judge_llm", FakeLLM(default=p3("continue"))),
            config=self.cfg,
        )


class ChainNextTests(ChainStageBase):
    def test_next_scene_creates_second_stage_with_recap_and_chain(self) -> None:
        first = self.start(self.beat1, 3)
        stage.stop_stage(first["take_id"], db_path=self.db_path)

        second = self.next(first["take_id"], 3)

        self.assertNotEqual(second["take_id"], first["take_id"])
        self.assertEqual(second["beat_id"], int(self.beat2.id))
        self.assertEqual(second["mode"], "stage")
        self.assertTrue(second["god_view"])
        self.assertEqual(second["chain_id"], first["take_id"])
        self.assertEqual(second["chain_index"], 2)
        self.assertEqual(second["previous_take_id"], first["take_id"])
        self.assertEqual(second["chain"], {
            "chain_id": first["take_id"],
            "chain_index": 2,
            "previous_take_id": first["take_id"],
        })

        turns = self.store.list_turns(second["take_id"])
        self.assertGreaterEqual(len(turns), 2)
        recap_turn = turns[0]
        self.assertIsNone(recap_turn.speaker_id)
        self.assertEqual(recap_turn.action, "旁白")
        self.assertTrue(recap_turn.narration.startswith("上一场结尾："))
        self.assertIn("你先别动", recap_turn.narration)
        self.assertLessEqual(len(recap_turn.narration), 100)

        take = self.store.get_take(second["take_id"])
        self.assertEqual(take.params["chain_id"], first["take_id"])
        self.assertEqual(take.params["chain_index"], 2)
        self.assertEqual(take.params["previous_take_id"], first["take_id"])
        self.assertEqual(take.params["max_turns"], 3)
        self.assertGreater(take.params["max_calls"], 0)

    def test_next_scene_carries_knowledge_and_seeds_new_gaps(self) -> None:
        first = self.start(self.beat1, 2)
        stage.stop_stage(first["take_id"], db_path=self.db_path)

        # 模拟第一场把秘密 reveal 给都灵。
        rows = self.store.list_knowledge(int(self.beat1.id))
        target = next(row for row in rows if "都可" in row.fact)
        with self.store.transaction():
            self.store.update_knowledge(
                int(target.id),
                known_by=["王羽", "都灵"],
                source_turn_id=int(self.store.list_turns(first["take_id"])[0].id),
            )

        turn_llm = FakeLLM(default=p2_payload())
        second = self.next(first["take_id"], 2, llm=turn_llm)

        next_rows = self.store.list_knowledge(int(self.beat2.id))
        facts = [row.fact for row in next_rows]
        self.assertEqual(len(facts), len(set(facts)), "同 fact 不能重复")
        carried = next(row for row in next_rows if row.fact == target.fact)
        self.assertEqual(set(carried.known_by), {"都灵", "王羽"})
        self.assertIsNone(carried.source_turn_id)
        for gap in self.beat2.info_gap:
            self.assertTrue(
                any(row.fact == gap["fact"] for row in next_rows),
                f"下一场 info_gap 未落地: {gap['fact']}",
            )
        # 第二场角色生成时 prompt 里能读到继承的知情状态。
        self.assertTrue(
            any(target.fact in prompt for prompt in turn_llm.prompts)
        )
        self.assertEqual(second["status"], "running")

    def test_next_scene_requires_completed(self) -> None:
        first = self.start(self.beat1, 2)
        with self.assertRaises(stage.StageError) as ctx:
            self.next(first["take_id"], 2)
        self.assertIn("先结束", str(ctx.exception))

    def test_no_next_scene_raises(self) -> None:
        last = self.start(self.beat2, 2)
        stage.stop_stage(last["take_id"], db_path=self.db_path)
        with self.assertRaises(stage.StageError) as ctx:
            self.next(last["take_id"], 2)
        self.assertIn("没有下一场", str(ctx.exception))

    def test_character_possess_missing_next_beat_raises(self) -> None:
        # 单独一个项目：第二场没有喜子哥，附身角色无法延续。
        with self.store.transaction():
            project = self.store.create_project(
                Project(title="附身连演测试", genre="仙侠")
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
                    status="active",
                )
            )
            project = self.store.update_project(
                project.id,
                pov_character_id=chars["都灵"].id,
                active_voice_profile_id=profile.id,
            )
            beat1 = self.store.create_beat(make_beat(project.id, 1))
            beat2 = make_beat(
                project.id,
                2,
                present_names=("都灵", "王羽"),
                focus="都灵",
            )
            beat2.info_gap = [
                {"fact": "王羽身上有半张旧地图", "known_by": ["王羽"]},
                {"fact": "都灵见过那张地图", "known_by": ["都灵"]},
            ]
            beat2 = self.store.create_beat(beat2)
            for beat in (beat1, beat2):
                for gap in beat.info_gap:
                    self.store.create_knowledge(
                        Knowledge(
                            beat_id=beat.id,
                            fact=str(gap["fact"]),
                            known_by=list(gap["known_by"]),
                        )
                    )

        started = stage.start_character_stage(
            int(beat1.id),
            int(chars["喜子哥"].id),
            max_turns=3,
            db_path=self.db_path,
            llm=FakeLLM(default=p2_payload()),
            judge_llm=FakeLLM(default=p3("continue")),
            config=self.cfg,
        )
        stage.stop_stage(started["take_id"], db_path=self.db_path)
        with self.assertRaises(stage.StageError) as ctx:
            self.next(started["take_id"], 3)
        message = str(ctx.exception)
        self.assertIn("不在下一场", message)
        self.assertIn("上帝视角", message)

    def test_get_and_list_expose_chain_fields(self) -> None:
        first = self.start(self.beat1, 2)
        stage.stop_stage(first["take_id"], db_path=self.db_path)
        second = self.next(first["take_id"], 2)

        detail = stage.get_stage(second["take_id"], db_path=self.db_path)
        self.assertEqual(detail["chain_id"], first["take_id"])
        self.assertEqual(detail["chain_index"], 2)
        self.assertEqual(detail["previous_take_id"], first["take_id"])

        listed = stage.list_stages(int(self.project.id), db_path=self.db_path)
        row = next(
            item for item in listed["stages"] if item["take_id"] == second["take_id"]
        )
        self.assertEqual(row["chain_id"], first["take_id"])
        self.assertEqual(row["chain_index"], 2)

        first_detail = stage.get_stage(first["take_id"], db_path=self.db_path)
        self.assertEqual(first_detail["chain_id"], first["take_id"])
        self.assertEqual(first_detail["chain_index"], 1)


class RecapTextTests(unittest.TestCase):
    """recap 是把上一场塞进下一场的第一句，别让它读起来像结巴。"""

    def test_speaker_not_duplicated_when_action_starts_with_name(self) -> None:
        turns = [
            Turn(
                idx=1,
                speaker_id=1,
                action="都灵鼻尖一抽，往前压半步",
                line="王长老，人在哪？",
            ),
            Turn(idx=2, speaker_id=2, action="沉默", line=""),
        ]
        text = stage._recap_text(turns, {1: "都灵", 2: "喜子哥"})
        self.assertNotIn("都灵都灵", text)
        self.assertIn("都灵鼻尖一抽", text)
        self.assertIn("喜子哥沉默", text)

    def test_prefix_added_when_action_lacks_name(self) -> None:
        turns = [Turn(idx=1, speaker_id=1, action="抬手抹了下鼻尖", line="")]
        text = stage._recap_text(turns, {1: "都灵"})
        self.assertIn("都灵抬手抹了下鼻尖", text)

    def test_previous_recap_is_unwrapped_not_nested(self) -> None:
        turns = [
            Turn(
                idx=1,
                speaker_id=None,
                action="旁白",
                narration=stage.RECAP_PREFIX + "都灵抬脚向前一步。",
            ),
            Turn(idx=2, speaker_id=1, action="抬手抹了下鼻尖", line="人在哪？"),
        ]
        text = stage._recap_text(turns, {1: "都灵"})
        self.assertEqual(text.count(stage.RECAP_PREFIX), 1)
        self.assertIn("都灵抬手抹了下鼻尖", text)
        self.assertIn("都灵抬脚向前一步", text)

    def test_double_wrapped_recap_is_flattened(self) -> None:
        turns = [
            Turn(
                idx=1,
                speaker_id=None,
                action="旁白",
                narration=stage.RECAP_PREFIX + stage.RECAP_PREFIX + "旧内容。",
            )
        ]
        text = stage._recap_text(turns, {})
        self.assertEqual(text.count(stage.RECAP_PREFIX), 1)
        self.assertIn("旧内容", text)


if __name__ == "__main__":
    unittest.main()
