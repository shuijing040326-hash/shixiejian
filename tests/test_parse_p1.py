"""M3 验收测试：P1 提示词 / parse_outline / apply_beats / replace / CLI。

所有 LLM 调用都走 FakeLLM，不联网；所有写入都在临时库。
"""

from __future__ import annotations

import contextlib
import copy
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from apps.shixiejian.parse_chapter import parse_chapter
from core import config as config_module
from core import db as db_module
from core.llm import LLMClient
from core.models import (
    Character,
    Knowledge,
    Project,
)
from core.parse import (
    BeatApplyError,
    P1ParseError,
    apply_beats,
    backup_db,
    load_prompt,
    parse_outline,
    render_prompt,
)
from core.store import Store

FIXTURE = SOURCE / "tests" / "fixtures" / "ch31_outline.md"
PROMPT = SOURCE / "prompts" / "p1_parse.md"
CHARACTER_NAMES = ("都灵", "喜子哥", "王羽", "柳易桉", "都可")


class TempDirTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)


class FakeLLM:
    """按顺序返回预设 JSON；duck-type 与 LLMClient.complete_json 一致。"""

    model = "fake-parse-model"

    def __init__(self, *responses: object) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.systems: list[str | None] = []

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        self.prompts.append(prompt)
        self.systems.append(system)
        if not self.responses:
            raise AssertionError("FakeLLM 没有更多预设响应")
        value = self.responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        return copy.deepcopy(value)


# ------------------------------------------------------------------ 测试数据
def valid_beats() -> list[dict]:
    """第 31 章风格的 5 个合法 beat（只用角色卡里的名字）。"""
    return [
        {
            "seq": 1,
            "scene": {
                "summary": "都灵和柳易桉确认俘虏已死，刚到手的线索断了。",
                "location": "闻道城西门外破庙",
                "time": "夜",
                "atmosphere": "阴沉",
            },
            "present": [
                {"name": "都灵", "goal": "从尸体上再找出一条可用线索"},
                {"name": "柳易桉", "goal": "说服都灵让自己回宗搬救兵"},
            ],
            "focus": "都灵",
            "silent": ["柳易桉"],
            "tone": "压抑",
            "hard": {
                "goal": "柳易桉决定回宗找擅长追踪的帮手",
                "evidence": "柳易桉说出摇光峰有追踪弟子并动身回宗",
            },
            "soft": ["都灵不愿在柳易桉面前示弱"],
            "forbid": ["不得凭空出现新线索"],
            "info_gap": [
                {"fact": "柳易桉知道摇光峰有一名擅长追踪的弟子", "known_by": ["柳易桉"]},
                {"fact": "俘虏在都灵赶到前已被灭口", "known_by": ["都灵"]},
            ],
            "exit": "柳易桉离开破庙回宗",
            "target_len": 900,
        },
        {
            "seq": 2,
            "scene": {
                "summary": "喜子哥献出千里追踪术，都灵戴上猪鼻子闻到都可的气味。",
                "location": "破庙内",
                "time": "夜",
                "atmosphere": "滑稽",
            },
            "present": [
                {"name": "都灵", "goal": "追问喜子哥有没有追踪办法"},
                {"name": "喜子哥", "goal": "把千里追踪术和猪鼻子秘器交给都灵"},
            ],
            "focus": "喜子哥",
            "silent": ["都灵"],
            "tone": "喜剧",
            "hard": {
                "goal": "都灵戴上猪鼻子并第一次闻到都可的气味",
                "evidence": "都灵戴着猪鼻子说出西边气味最浓",
            },
            "soft": ["喜子哥的吹嘘与都灵的怀疑形成反差"],
            "forbid": ["不得让都灵立刻相信喜子哥"],
            "info_gap": [
                {"fact": "千里追踪术必须配合猪鼻子秘器才有效", "known_by": ["喜子哥"]},
                {"fact": "都可的气味特征是臭中带甜", "known_by": ["都灵"]},
            ],
            "exit": "都灵确定都可气味指向西边",
            "target_len": 1200,
        },
        {
            "seq": 3,
            "scene": {
                "summary": "都灵追到小山前，柳易桉带着追踪弟子赶到会合。",
                "location": "闻道城西门外小山下",
                "time": "次日清晨",
                "atmosphere": "紧绷",
            },
            "present": [
                {"name": "都灵", "goal": "确认都可就在山中并准备进山"},
                {"name": "柳易桉", "goal": "带援手赶到并解释自己的判断"},
            ],
            "focus": "柳易桉",
            "silent": ["都灵"],
            "tone": "紧张",
            "hard": {
                "goal": "柳易桉带追踪弟子在小山前与都灵会合",
                "evidence": "柳易桉与一名文弱修士出现在小山下",
            },
            "soft": ["都灵戴着猪鼻子被认出的尴尬"],
            "forbid": ["不得让柳易桉追问猪鼻子的来历"],
            "info_gap": [
                {"fact": "柳易桉请来的修士擅长追踪气息", "known_by": ["柳易桉"]},
                {"fact": "都可就在眼前这座小山中", "known_by": ["都灵"]},
            ],
            "exit": "两拨人准备一起进山",
            "target_len": 1000,
        },
        {
            "seq": 4,
            "scene": {
                "summary": "王羽从山中走出，堵住进山道路，双方剑拔弩张。",
                "location": "小山山口",
                "time": "次日清晨",
                "atmosphere": "杀机四伏",
            },
            "present": [
                {"name": "都灵", "goal": "逼王羽让开并试探都可的下落"},
                {"name": "王羽", "goal": "拦住都灵一行并灭口"},
            ],
            "focus": "王羽",
            "silent": ["都灵"],
            "tone": "杀意",
            "hard": {
                "goal": "王羽现身并挡住进山道路",
                "evidence": "王羽从山中走出并开口挑衅都灵",
            },
            "soft": ["王羽用旧怨激怒都灵"],
            "forbid": ["不得提前揭露王羽与都可的关系"],
            "info_gap": [
                {"fact": "王羽早已在此等候都灵", "known_by": ["王羽"]},
                {"fact": "都灵已突破到金丹期", "known_by": ["都灵"]},
            ],
            "exit": "王羽封死山口，战斗不可避免",
            "target_len": 1300,
        },
        {
            "seq": 5,
            "scene": {
                "summary": "都灵与王羽死战，最终斩杀王羽并在山中找到昏睡的都可。",
                "location": "小山内外",
                "time": "当日午后",
                "atmosphere": "血腥",
            },
            "present": [
                {"name": "都灵", "goal": "杀死王羽并救出都可"},
                {"name": "王羽", "goal": "杀掉都灵再去追杀柳易桉"},
            ],
            "focus": "都灵",
            "silent": [],
            "tone": "杀意",
            "hard": {
                "goal": "都灵斩杀王羽",
                "evidence": "王羽倒地身亡",
            },
            "soft": ["都灵用新学的神通配合系统百倍攻击"],
            "forbid": ["不得让王羽逃走"],
            "info_gap": [
                {"fact": "都灵有系统百倍攻击的底牌", "known_by": ["都灵"]},
                {"fact": "王羽是元婴中期修士", "known_by": ["王羽"]},
            ],
            "exit": "王羽身死，都灵进山找到都可",
            "target_len": 1800,
        },
    ]


def valid_payload() -> dict:
    return {"beats": valid_beats()}


def mutation_unknown_character(payload: dict) -> None:
    payload["beats"][0]["present"].append({"name": "张三", "goal": "偷袭都灵"})


def mutation_focus_not_present(payload: dict) -> None:
    payload["beats"][0]["focus"] = "王羽"


def mutation_silent_contains_focus(payload: dict) -> None:
    payload["beats"][0]["silent"] = ["都灵"]


def mutation_hard_empty(payload: dict) -> None:
    payload["beats"][0]["hard"] = []


def mutation_hard_vague(payload: dict) -> None:
    payload["beats"][0]["hard"] = [
        {"goal": "把气氛渲染得更紧张", "evidence": "读者能感觉到压迫感"}
    ]


def mutation_target_len_zero(payload: dict) -> None:
    payload["beats"][0]["target_len"] = 0


def mutation_info_gap_one(payload: dict) -> None:
    payload["beats"][0]["info_gap"] = payload["beats"][0]["info_gap"][:1]


def mutation_two_beats(payload: dict) -> None:
    payload["beats"] = payload["beats"][:2]


def mutation_scene_prose(payload: dict) -> None:
    payload["beats"][0]["scene"]["summary"] = (
        "都灵站在破庙门口，夜风吹动他的衣角。\n他想起都可，心里一紧。"
    )


class PromptTests(unittest.TestCase):
    def test_prompt_exists_and_has_variables(self) -> None:
        self.assertTrue(PROMPT.exists())
        text = load_prompt()
        self.assertIn("{outline}", text)
        self.assertIn("{characters}", text)
        self.assertIn('"beats"', text)
        self.assertIn("info_gap", text)

    def test_render_replaces_variables(self) -> None:
        rendered = render_prompt(
            load_prompt(),
            "章纲正文-唯一标记",
            [{"name": "都灵", "role": "主角", "persona": "", "secret": ""}],
        )
        self.assertIn("章纲正文-唯一标记", rendered)
        self.assertNotIn("{outline}", rendered)
        self.assertNotIn("{characters}", rendered)
        self.assertIn('"都灵"', rendered)


class ParseValidTests(TempDirTest):
    def setUp(self) -> None:
        super().setUp()
        self.db_path = self.tmp / "app.db"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.project = self.store.create_project(Project(title="第31章", genre="仙侠"))
        self.characters = [
            self.store.create_character(
                Character(project_id=self.project.id, name=name, role="角色")
            )
            for name in CHARACTER_NAMES
        ]
        self.outline = FIXTURE.read_text(encoding="utf-8")
        self.cfg = config_module.load_config(self.tmp / "config.json")

    def tearDown(self) -> None:
        self.conn.close()
        super().tearDown()

    def test_valid_beats_parse_and_apply(self) -> None:
        fake = FakeLLM(valid_payload())
        beats = parse_outline(
            self.outline,
            self.characters,
            fake,
            self.project.id,
            config=self.cfg,
        )

        self.assertEqual(len(beats), 5)
        self.assertEqual([beat.seq for beat in beats], [1, 2, 3, 4, 5])
        for beat in beats:
            self.assertEqual(beat.project_id, self.project.id)
            self.assertEqual(beat.status, "parsed")
            self.assertEqual(beat.parse_meta["mode"], "p1")
            self.assertEqual(len(beat.hard), 1)
            self.assertGreaterEqual(len(beat.info_gap), 2)
            self.assertGreaterEqual(len(beat.present), 2)
            self.assertIn(beat.focus, {item["name"] for item in beat.present})
            self.assertNotIn(beat.focus, beat.silent)
            for gap in beat.info_gap:
                self.assertTrue(gap["known_by"])
                self.assertLess(
                    len(set(gap["known_by"])), len(beat.present)
                )

        self.assertEqual(beats[0].tone, "压抑")
        self.assertEqual(beats[0].focus, "都灵")
        self.assertEqual(beats[0].silent, ["柳易桉"])
        self.assertEqual(beats[3].tone, "杀意")
        self.assertEqual(beats[4].focus, "都灵")

        # 提示词真的渲染了章纲与角色卡，且不联网。
        self.assertEqual(len(fake.prompts), 1)
        self.assertIn("新仇旧恨一起算", fake.prompts[0])
        self.assertIn("喜子哥", fake.prompts[0])
        self.assertIn("P1", fake.systems[0] or "")

        created = apply_beats(self.store, self.project.id, beats)
        self.assertEqual(len(created), 5)
        stored = self.store.list_beats(self.project.id)
        self.assertEqual([beat.seq for beat in stored], [1, 2, 3, 4, 5])
        self.assertEqual(stored[0].focus, "都灵")
        self.assertEqual(stored[0].parse_meta["mode"], "p1")
        self.assertEqual(stored[2].silent, ["都灵"])

    def test_rejections_write_zero_rows(self) -> None:
        cases = [
            ("未知角色", mutation_unknown_character),
            ("focus 不在 present", mutation_focus_not_present),
            ("silent 含 focus", mutation_silent_contains_focus),
            ("hard 为空", mutation_hard_empty),
            ("hard 模糊", mutation_hard_vague),
            ("target_len 0", mutation_target_len_zero),
            ("info_gap 少于 2", mutation_info_gap_one),
            ("beat 数量不足", mutation_two_beats),
            ("scene 塞正文", mutation_scene_prose),
        ]
        for label, mutate in cases:
            with self.subTest(label=label):
                payload = valid_payload()
                mutate(payload)
                fake = FakeLLM(payload)
                with self.assertRaises(P1ParseError) as ctx:
                    parse_outline(
                        self.outline,
                        self.characters,
                        fake,
                        self.project.id,
                        config=self.cfg,
                    )
                self.assertTrue(str(ctx.exception))
                self.assertEqual(len(self.store.list_beats(self.project.id)), 0)

    def test_unknown_focus_reports_seq(self) -> None:
        payload = valid_payload()
        payload["beats"][2]["present"][0]["name"] = "张三"
        with self.assertRaises(P1ParseError) as ctx:
            parse_outline(
                self.outline,
                self.characters,
                FakeLLM(payload),
                self.project.id,
                config=self.cfg,
            )
        message = str(ctx.exception)
        self.assertIn("beat seq=3", message)
        self.assertIn("张三", message)
        self.assertEqual(self.store.list_beats(self.project.id), [])

    def test_parse_outline_requires_characters(self) -> None:
        with self.assertRaises(P1ParseError):
            parse_outline(self.outline, [], FakeLLM(valid_payload()), self.project.id)

    def test_apply_refuses_when_beats_exist(self) -> None:
        beats = parse_outline(
            self.outline, self.characters, FakeLLM(valid_payload()), self.project.id
        )
        apply_beats(self.store, self.project.id, beats)
        second = parse_outline(
            self.outline, self.characters, FakeLLM(valid_payload()), self.project.id
        )
        with self.assertRaises(BeatApplyError):
            apply_beats(self.store, self.project.id, second)
        self.assertEqual(len(self.store.list_beats(self.project.id)), 5)


class ReplaceTests(TempDirTest):
    def setUp(self) -> None:
        super().setUp()
        self.db_path = self.tmp / "app.db"
        with contextlib.redirect_stdout(io.StringIO()):
            parse_chapter(FIXTURE, "replace-test", self.db_path)
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.project = self.store.get_project_by_title("replace-test")
        self.assertIsNotNone(self.project)
        # 占位角色之外补齐真实角色卡。
        for name in CHARACTER_NAMES:
            if self.store.get_character_by_name(self.project.id, name) is None:
                self.store.create_character(
                    Character(project_id=self.project.id, name=name, role="角色")
                )
        self.characters = self.store.list_characters(self.project.id)
        self.outline = FIXTURE.read_text(encoding="utf-8")

    def tearDown(self) -> None:
        self.conn.close()
        super().tearDown()

    def test_placeholder_then_real_replace(self) -> None:
        old_beats = self.store.list_beats(self.project.id)
        self.assertEqual(len(old_beats), 1)
        self.assertEqual(old_beats[0].parse_meta["mode"], "placeholder")
        knowledge = self.store.create_knowledge(
            Knowledge(
                beat_id=old_beats[0].id,
                fact="占位事实",
                known_by=["角色A"],
            )
        )
        self.assertEqual(len(self.store.list_knowledge(old_beats[0].id)), 1)

        beats = parse_outline(
            self.outline, self.characters, FakeLLM(valid_payload()), self.project.id
        )
        created = apply_beats(self.store, self.project.id, beats, replace=True)

        self.assertEqual([beat.seq for beat in created], [1, 2, 3, 4, 5])
        stored = self.store.list_beats(self.project.id)
        self.assertEqual(len(stored), 5)
        for beat in stored:
            self.assertEqual(beat.parse_meta["mode"], "p1")
            self.assertNotIn("角色A", {item["name"] for item in beat.present})
        # 旧 placeholder 的 knowledge 随 beat 一起删除。
        self.assertIsNone(self.store.get_knowledge(knowledge.id))
        self.assertTrue(
            all(beat.parse_meta.get("mode") != "placeholder" for beat in stored)
        )

    def test_replace_without_flag_is_rejected(self) -> None:
        beats = parse_outline(
            self.outline, self.characters, FakeLLM(valid_payload()), self.project.id
        )
        with self.assertRaises(BeatApplyError):
            apply_beats(self.store, self.project.id, beats, replace=False)
        stored = self.store.list_beats(self.project.id)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].parse_meta["mode"], "placeholder")


class BackupTests(TempDirTest):
    def test_backup_creates_timestamped_copy(self) -> None:
        db_path = self.tmp / "app.db"
        conn = db_module.open_db(db_path)
        conn.close()
        original = db_path.read_bytes()

        backup_dir = self.tmp / "backups"
        first = backup_db(db_path, backup_dir)
        second = backup_db(db_path, backup_dir)

        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertNotEqual(first, second)
        self.assertRegex(first.name, r"^app-\d{8}-\d{6}(-\d+)?\.db$")
        self.assertEqual(first.read_bytes(), original)


class CliParseHelpTests(TempDirTest):
    def test_parse_help_lists_real_and_replace(self) -> None:
        env = os.environ.copy()
        env[config_module.CONFIG_ENV] = str(self.tmp / "config.json")
        result = subprocess.run(
            [sys.executable, "cli.py", "parse", "--help"],
            cwd=SOURCE,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--real", result.stdout)
        self.assertIn("--replace", result.stdout)


class LlmModelKeyTests(TempDirTest):
    def test_from_config_model_key(self) -> None:
        cfg_path = self.tmp / "config.json"
        cfg = config_module.load_config(cfg_path)
        client = LLMClient.from_config(cfg, environ={})
        self.assertEqual(client.model, "strong-model")  # model_voice 默认
        parse_client = LLMClient.from_config(cfg, environ={}, model_key="model_parse")
        self.assertEqual(parse_client.model, "strong-model")
        cfg["llm"]["model_parse"] = "parse-model-x"
        self.assertEqual(
            LLMClient.from_config(cfg, environ={}, model_key="model_parse").model,
            "parse-model-x",
        )


if __name__ == "__main__":
    unittest.main()
