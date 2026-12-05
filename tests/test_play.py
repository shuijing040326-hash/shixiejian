"""M4 验收测试：context / scheduler / knowledge / P2 校验 / play。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from apps.shixiejian.play_scene import PlayError, load_prompt, play_beat
from core import config as config_module
from core import context as context_module
from core import db as db_module
from core import knowledge as knowledge_module
from core import rules
from core import scheduler
from core.llm import LLMError
from core.models import (
    Beat,
    Character,
    Knowledge,
    Project,
    Take,
    Turn,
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
            "都灵": voice("尊嘟假嘟", "巧了不是"),
            "喜子哥": voice("本帝", "本帝"),
            "王羽": voice("小杂种", "小杂种"),
        },
    }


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

    # -------------------------------------------------------------- fixtures
    def build_world(self, *, active: bool = True):
        with self.store.transaction():
            project = self.store.create_project(Project(title="M4 测试", genre="仙侠"))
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


def make_beat(project_id: int, *, focus: str = "都灵", silent=None, seq: int = 1) -> Beat:
    return Beat(
        project_id=project_id,
        seq=seq,
        scene={
            "summary": "小山前，都灵堵住王羽追问都可下落",
            "location": "闻道城西小山下",
            "time": "黄昏",
            "atmosphere": "剑拔弩张",
            "outline": "章纲原文：都灵大战王羽，王羽卒。",  # 不应进 prompt
        },
        present=[
            {"name": "都灵", "goal": "逼王羽说出都可的下落"},
            {"name": "喜子哥", "goal": "劝都灵别急着动手"},
            {"name": "王羽", "goal": "杀掉都灵灭口"},
        ],
        focus=focus,
        silent=silent or [],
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


def turn(idx: int, speaker_id, line: str = "", *, present=None, thought: str = "") -> Turn:
    return Turn(
        take_id=1,
        idx=idx,
        speaker_id=speaker_id,
        present=present or list(NAMES),
        line=line,
        thought=thought,
    )


class ContextTests(TempDB):
    def _build(self):
        chars = {
            "都灵": Character(id=1, project_id=1, name="都灵"),
            "喜子哥": Character(id=2, project_id=1, name="喜子哥"),
            "王羽": Character(id=3, project_id=1, name="王羽"),
        }
        beat = make_beat(1)
        knowledge = [
            Knowledge(id=101, beat_id=1, fact="王羽已经杀了都可", known_by=["王羽"]),
            Knowledge(
                id=102,
                beat_id=1,
                fact="都灵戴着猪鼻子追踪术",
                known_by=list(NAMES),
            ),
        ]
        turns = [
            turn(1, 2, "只属于在场甲的台词", present=["都灵", "喜子哥"]),
            turn(2, 3, "只属于在场乙的台词", present=["王羽"], thought="王羽的内心"),
        ]
        return chars, beat, knowledge, turns

    def test_unknown_facts_and_hard_never_enter_prompt(self) -> None:
        chars, beat, knowledge, turns = self._build()
        variables = context_module.build_context(
            beat,
            chars["都灵"],
            list(chars.values()),
            turns,
            knowledge,
            make_profile(),
            self.cfg,
            pov_character_id=1,
        )
        blob = "\n".join(variables.values())
        self.assertNotIn("王羽已经杀了都可", blob)
        self.assertNotIn("章纲原文", blob)  # scene 白名单之外
        self.assertNotIn("王羽承认抓走都可", blob)  # hard 不进 P2
        self.assertIn("都灵戴着猪鼻子追踪术", blob)  # 已知事实要进
        self.assertEqual(
            set(variables), set(context_module.PROMPT_VARIABLES)
        )

    def test_last_turns_only_include_present(self) -> None:
        chars, beat, knowledge, turns = self._build()
        variables = context_module.build_context(
            beat,
            chars["都灵"],
            list(chars.values()),
            turns,
            knowledge,
            make_profile(),
            self.cfg,
            pov_character_id=1,
        )
        blob = "\n".join(variables.values())
        self.assertIn("只属于在场甲的台词", blob)
        self.assertNotIn("只属于在场乙的台词", blob)
        # 非 POV 的内心不得进入上下文
        self.assertNotIn("王羽的内心", blob)

    def test_voice_current_and_author_style_are_scoped(self) -> None:
        chars, beat, knowledge, turns = self._build()
        variables = context_module.build_context(
            beat,
            chars["都灵"],
            list(chars.values()),
            turns,
            knowledge,
            make_profile(),
            self.cfg,
            pov_character_id=1,
        )
        voice = json.loads(variables["voice_current"])
        author = json.loads(variables["author_style"])
        self.assertEqual(voice["name"], "都灵")
        self.assertEqual(voice["slang"], ["尊嘟假嘟"])
        self.assertNotIn("本帝", variables["voice_current"])
        self.assertEqual(len(author["sample_quotes"]), 2)
        self.assertNotIn("第三样句", json.dumps(author, ensure_ascii=False))

    def test_character_secret_only_in_own_voice_context(self) -> None:
        chars, beat, knowledge, turns = self._build()
        chars["都灵"].secret = "他其实早就知道都可没死"
        own = context_module.build_context(
            beat,
            chars["都灵"],
            list(chars.values()),
            turns,
            knowledge,
            make_profile(),
            self.cfg,
            pov_character_id=1,
            character=chars["都灵"],
        )
        own_voice = json.loads(own["voice_current"])
        self.assertEqual(own_voice["secret"], "他其实早就知道都可没死")

        other = context_module.build_context(
            beat,
            chars["喜子哥"],
            list(chars.values()),
            turns,
            knowledge,
            make_profile(),
            self.cfg,
            pov_character_id=1,
            character=chars["喜子哥"],
        )
        other_voice = json.loads(other["voice_current"])
        self.assertNotIn("secret", other_voice)

    def test_prompt_template_covers_all_variables(self) -> None:
        template = load_prompt()
        for name in context_module.PROMPT_VARIABLES:
            self.assertIn("{" + name + "}", template)
        chars, beat, knowledge, turns = self._build()
        variables = context_module.build_context(
            beat,
            chars["都灵"],
            list(chars.values()),
            turns,
            knowledge,
            make_profile(),
            self.cfg,
            pov_character_id=1,
        )
        rendered = context_module.render_prompt(template, variables)
        self.assertNotIn("{voice_current}", rendered)
        self.assertIn("都灵", rendered)


class SchedulerTests(TempDB):
    def setUp(self) -> None:
        super().setUp()
        self.chars = {
            "都灵": Character(id=1, project_id=1, name="都灵"),
            "喜子哥": Character(id=2, project_id=1, name="喜子哥"),
            "王羽": Character(id=3, project_id=1, name="王羽"),
        }
        self.present = list(self.chars.values())

    def test_first_pick_prefers_focus(self) -> None:
        beat = make_beat(1)
        chosen = scheduler.pick(beat, [], self.cfg, present=self.present)
        self.assertEqual(chosen, "都灵")

    def test_silent_character_never_picked(self) -> None:
        beat = make_beat(1, silent=["王羽"])
        turns = []
        for idx in range(1, 10):
            chosen = scheduler.pick(beat, turns, self.cfg, present=self.present)
            self.assertNotEqual(chosen, "王羽")
            speaker_id = self.chars[chosen].id if chosen else None
            turns.append(turn(idx, speaker_id, "台词"))

    def test_focus_can_speak_four_then_must_yield(self) -> None:
        beat = make_beat(1)
        turns = [turn(i, 1, f"都灵第{i}句") for i in range(1, 5)]
        chosen = scheduler.pick(beat, turns, self.cfg, present=self.present)
        self.assertNotEqual(chosen, "都灵")
        self.assertIn(chosen, {"喜子哥", "王羽"})

    def test_non_focus_blocked_after_two(self) -> None:
        beat = make_beat(1)
        turns = [turn(1, 1, "都灵一句"), turn(2, 2, "喜子哥一句"), turn(3, 2, "喜子哥二句")]
        chosen = scheduler.pick(beat, turns, self.cfg, present=self.present)
        self.assertNotEqual(chosen, "喜子哥")

    def test_thought_is_not_a_spoken_turn(self) -> None:
        turns = [
            turn(1, 2, "喜子哥一句"),
            turn(2, 2, "", thought="喜子哥心里嘀咕"),
        ]
        name, count = scheduler.spoken_streak(turns, {1: "都灵", 2: "喜子哥", 3: "王羽"})
        self.assertEqual(name, "喜子哥")
        self.assertEqual(count, 1)

    def test_no_candidate_over_threshold_is_silence(self) -> None:
        cfg = config_module.default_config()
        cfg["rules"]["threshold"] = 0.99
        beat = make_beat(1)
        self.assertIsNone(scheduler.pick(beat, [], cfg, present=self.present))


class KnowledgeTests(TempDB):
    def setUp(self) -> None:
        super().setUp()
        self.project, self.chars, self.profile, self.beat = self.build_world()
        self.knowledge = self.store.list_knowledge(self.beat.id)

    def test_seed_and_reveal_updates_known_by(self) -> None:
        rows = {row.fact: row for row in self.knowledge}
        fact = "都可被王羽藏在山中"
        row = rows[fact]
        self.assertEqual(row.known_by, ["王羽"])

        updated = knowledge_module.apply_reveals(
            self.store,
            self.beat.id,
            "王羽",
            list(NAMES),
            [row.id],
        )
        self.assertEqual(len(updated), 1)
        self.assertEqual(set(updated[0].known_by), set(NAMES))

        reread = self.store.get_knowledge(row.id)
        self.assertEqual(set(reread.known_by), set(NAMES))

    def test_reveal_of_all_known_fact_is_rejected(self) -> None:
        row = self.store.create_knowledge(
            Knowledge(beat_id=self.beat.id, fact="全场都知道的事", known_by=list(NAMES))
        )
        with self.assertRaises(knowledge_module.KnowledgeError):
            knowledge_module.apply_reveals(
                self.store, self.beat.id, "都灵", list(NAMES), [row.id]
            )

    def test_unknown_leak_hits_ngram_but_not_name_only(self) -> None:
        facts = [{"id": 1, "fact": "王羽杀了都可"}]
        self.assertTrue(knowledge_module.validate_no_leak("王羽杀了都可，是吧", facts))
        self.assertEqual(knowledge_module.validate_no_leak("你在说什么", facts), [])

        facts2 = [{"id": 2, "fact": "都可被王羽藏在山中"}]
        # 只提人名不算泄漏；真实 P2 会问「都可人呢？」
        self.assertEqual(knowledge_module.validate_no_leak("都可人呢？", facts2), [])
        # 说出「藏在山中」才算命中
        self.assertTrue(knowledge_module.validate_no_leak("你把她藏在山中", facts2))

    def test_character_name_inside_fact_is_not_secret(self) -> None:
        facts = [{"id": 23, "fact": "孔乙己脸上的伤疤是偷何家的书被吊着打出来的"}]
        # 事实里带角色名，不代表「叫他的名字」就是泄漏。
        self.assertTrue(knowledge_module.validate_no_leak("孔乙己脸上的伤疤", facts))
        self.assertEqual(
            knowledge_module.validate_no_leak(
                "孔乙己，你又偷了东西了！",
                facts,
                names=["孔乙己", "掌柜"],
            ),
            [],
        )
        # 名字剥掉后，真正的秘密（伤疤来历）仍然挡得住。
        self.assertTrue(
            knowledge_module.validate_no_leak(
                "他脸上的伤疤是偷何家的书被打的",
                facts,
                names=["孔乙己", "掌柜"],
            )
        )

    def test_known_map_and_unknown_facts(self) -> None:
        mapping = knowledge_module.known_map(self.knowledge)
        self.assertEqual(len(mapping), 2)
        unknown = knowledge_module.unknown_facts(self.knowledge, "都灵")
        self.assertTrue(all(item["fact"] != "都灵戴着猪鼻子追踪术" for item in unknown))


class RuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pov = Character(id=1, project_id=1, name="都灵")
        self.other = Character(id=2, project_id=1, name="喜子哥")
        self.present = list(NAMES)
        self.knowledge = [
            Knowledge(id=11, beat_id=1, fact="王羽杀了都可", known_by=["王羽"]),
            Knowledge(
                id=12,
                beat_id=1,
                fact="都灵戴着猪鼻子",
                known_by=list(NAMES),
            ),
        ]
        self.cfg = config_module.default_config()

    def payload(self, **overrides) -> dict:
        base = {
            "action": "手指扣紧剑柄",
            "line": "你把她藏哪了？",
            "thought": "",
            "narration": "山风把衣角吹得猎猎作响。",
            "subtext": "压着杀意",
            "reveals": [],
        }
        base.update(overrides)
        return base

    def validate(self, payload: dict, *, speaker=None):
        return rules.validate_turn_output(
            payload,
            speaker=speaker or self.pov,
            pov_character_id=1,
            present_names=self.present,
            knowledge=self.knowledge,
            silent_names=[],
            config=self.cfg,
        )

    def test_valid_payload_passes(self) -> None:
        out = self.validate(self.payload())
        self.assertEqual(out["line"], "你把她藏哪了？")
        self.assertEqual(out["reveals"], [])

    def test_line_and_narration_limits(self) -> None:
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(line="字" * 51))
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(narration="字" * 101))
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(action="字" * 31))

    def test_thought_only_for_pov(self) -> None:
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(thought="我不能露怯"), speaker=self.other)
        out = self.validate(self.payload(thought="我不能露怯"))
        self.assertEqual(out["thought"], "我不能露怯")

    def test_reveal_unknown_or_all_known_is_rejected(self) -> None:
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(reveals=[999]))
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(reveals=[12]))  # 全员已知
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(reveals=[11]))  # 都灵不知道

    def test_unknown_fact_leak_is_rejected(self) -> None:
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(line="王羽杀了都可，你别装了"))

    def test_stage_direction_is_rejected(self) -> None:
        with self.assertRaises(rules.RuleViolation):
            self.validate(self.payload(action="努力摆出威严的样子"))


class FakeLLM:
    model = "fake-p2"

    def __init__(self, outputs=None) -> None:
        self.outputs = outputs or [self.default_payload()]
        self.calls: list[str] = []

    @staticmethod
    def default_payload() -> dict:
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
        item = self.outputs[min(len(self.calls) - 1, len(self.outputs) - 1)]
        if isinstance(item, Exception):
            raise item
        return dict(item)


class PlayTests(TempDB):
    def test_play_one_take_commits_eight_turns_and_lines(self) -> None:
        project, chars, profile, beat = self.build_world()
        llm = FakeLLM()
        summary = play_beat(
            beat.id, takes=1, db_path=self.db_path, llm=llm, config=self.cfg
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "completed")
        self.assertEqual(len(take["turns"]), 8)

        stored = self.store.list_turns(take["id"])
        self.assertEqual(len(stored), 8)
        self.assertEqual([item.idx for item in stored], list(range(1, 9)))

        lines = self.store.list_lines(take["id"])
        self.assertGreaterEqual(len(lines), 8)
        self.assertTrue(any(line.type == "dialogue" for line in lines))
        self.assertTrue(any(line.type == "action" for line in lines))
        self.assertTrue(all(line.used is False for line in lines))

    def test_takes_start_from_same_initial_knowledge(self) -> None:
        project, chars, profile, beat = self.build_world()
        rows = {row.fact: row for row in self.store.list_knowledge(beat.id)}
        fact_id = rows["都灵戴着猪鼻子追踪术"].id
        reveal = dict(FakeLLM.default_payload())
        reveal["reveals"] = [fact_id]
        llm = FakeLLM([reveal, FakeLLM.default_payload()])
        before = [
            (row.id, list(row.known_by), row.source_turn_id)
            for row in self.store.list_knowledge(beat.id)
        ]
        summary = play_beat(
            beat.id, takes=2, db_path=self.db_path, llm=llm, config=self.cfg
        )
        after = [
            (row.id, list(row.known_by), row.source_turn_id)
            for row in self.store.list_knowledge(beat.id)
        ]
        self.assertEqual(after, before)
        self.assertEqual(
            [item["status"] for item in summary["takes"]],
            ["completed", "completed"],
        )

    def test_play_without_active_profile_raises(self) -> None:
        project, chars, profile, beat = self.build_world(active=False)
        with self.assertRaises(PlayError) as ctx:
            play_beat(beat.id, takes=1, db_path=self.db_path, llm=FakeLLM(), config=self.cfg)
        self.assertIn("active voice profile", str(ctx.exception))

    def test_failed_turn_keeps_committed_turns(self) -> None:
        project, chars, profile, beat = self.build_world()
        llm = FakeLLM([FakeLLM.default_payload(), LLMError("boom")])
        summary = play_beat(
            beat.id, takes=1, db_path=self.db_path, llm=llm, config=self.cfg
        )
        take = summary["takes"][0]
        self.assertEqual(take["status"], "failed")
        self.assertEqual(len(take["turns"]), 1)
        self.assertEqual(len(self.store.list_turns(take["id"])), 1)

    def test_reveal_spreads_to_present_and_persists(self) -> None:
        project, chars, profile, beat = self.build_world()
        rows = {row.fact: row for row in self.store.list_knowledge(beat.id)}
        fact = "都可被王羽藏在山中"
        kid = rows[fact].id

        # 第一轮喜子哥先说话，给一个他知道的事实；这里直接测 knowledge 层，
        # 避免依赖调度顺序。
        knowledge_module.apply_reveals(
            self.store,
            beat.id,
            "喜子哥",
            list(NAMES),
            [rows["都灵戴着猪鼻子追踪术"].id],
        )
        row = self.store.get_knowledge(rows["都灵戴着猪鼻子追踪术"].id)
        self.assertEqual(set(row.known_by), set(NAMES))
        # 未参与传播的事实保持原样
        self.assertEqual(self.store.get_knowledge(kid).known_by, ["王羽"])

    def test_max_turns_override(self) -> None:
        project, chars, profile, beat = self.build_world()
        summary = play_beat(
            beat.id,
            takes=1,
            db_path=self.db_path,
            llm=FakeLLM(),
            config=self.cfg,
            max_turns=3,
        )
        self.assertEqual(len(summary["takes"][0]["turns"]), 3)


if __name__ == "__main__":
    unittest.main()
