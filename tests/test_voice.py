"""M1 验收测试：P0 提示词 / LLM 客户端 / voice 提取与校验 / Voice Studio。

所有 LLM 调用都走 fake transport 或 FakeLLM，不联网。
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from apps.shixiejian.voice_studio import extract_from_files, status
from core import db as db_module
from core.llm import (
    LLMClient,
    LLMHTTPError,
    LLMParseError,
    parse_json_response,
)
from core.models import Character, Project
from core.store import Store
from core.voice import (
    InsufficientExamplesError,
    VoiceExtractionError,
    active_profile,
    extract_voice_profile,
    list_profiles,
    load_prompt,
    render_prompt,
    validate_voice_profile,
)

FIXTURE = SOURCE / "tests" / "fixtures" / "ch31_excerpt.txt"
PROMPT = SOURCE / "prompts" / "p0_voice.md"


class FakeLLM:
    """按顺序返回预设 JSON；不联网。"""

    model = "fake-voice-model"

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


def make_profile() -> dict:
    """一份所有 examples / sample_quotes 都来自 fixture 的合法 profile。"""
    return {
        "author": {
            "style_summary": "第三人称限知，短段落，现代口语混仙侠，喜剧靠反差",
            "sentence_len": "short",
            "narration_density": "medium",
            "slang": ["尊嘟假嘟", "你丫", "一脸懵逼"],
            "humor": "反差喜剧：自封本帝的羊、粉猪鼻子、羊膻味",
            "sample_quotes": [
                "本帝主人当年留下过一个秘术，叫千里追踪术。可以放大特定气息，千里之内，无所遁形。",
                "我道是谁，原来是你这小杂种。",
            ],
        },
        "characters": {
            "都灵": {
                "self_reference": ["我"],
                "address_terms": {"喜子哥": ["喜子哥"], "王羽": ["王长老"]},
                "sentence_len": "short",
                "slang": ["尊嘟假嘟", "你丫"],
                "verbal_tics": ["心想", "巧了不是"],
                "anti_voice": [
                    "不会说『我正想找你』这种硬气台词",
                    "不会说『我以为你只会吃』这种纯损台词",
                ],
                "thought_spoken_policy": "发现/决定/改变场上信息 → 说出来；吐槽/系统/内心算盘 → 心里",
                "examples": [
                    "尊嘟假嘟，快拿出来。",
                    "你丫几天没洗澡了？",
                    "这不是重点！",
                ],
            },
            "喜子哥": {
                "self_reference": ["本帝"],
                "address_terms": {"都灵": ["都灵"]},
                "sentence_len": "medium",
                "slang": [],
                "verbal_tics": ["本帝"],
                "anti_voice": [
                    "不会说『朕』这种正式自称，只会说本帝",
                    "不会在紧张时沉默，总要絮叨两句壮胆",
                ],
                "thought_spoken_policy": "摆谱和吹牛说出口；真怂和心虚留心里",
                "examples": [
                    "那个，其实本帝还有个办法。",
                    "本帝主人当年留下过一个秘术，叫千里追踪术。可以放大特定气息，千里之内，无所遁形。",
                    "秘器啊。",
                ],
            },
            "王羽": {
                "self_reference": ["我"],
                "address_terms": {"都灵": ["小杂种", "毛头小子"]},
                "sentence_len": "long",
                "slang": [],
                "verbal_tics": ["也罢", "我道是谁"],
                "anti_voice": [
                    "不会说『咱们好好谈谈』这种商量口气",
                    "不会用短句连珠炮，威胁时必是长句",
                ],
                "thought_spoken_policy": "威胁和杀意说出口；算计留心里，不解释动机",
                "examples": [
                    "我道是谁，原来是你这小杂种。",
                    "没想到数月前定天城的毛头小子，如今竟混成了摇光峰大长老。",
                    "当初就不该听你妹妹的，就该当场把你杀了！",
                ],
            },
        },
    }


class VoiceTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "app.db"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.project = self.store.create_project(
            Project(title="第31章 voice", genre="仙侠喜剧")
        )
        self.characters = [
            self.store.create_character(
                Character(project_id=self.project.id, name=name, role="测试角色")
            )
            for name in ("都灵", "喜子哥", "王羽")
        ]
        self.text = FIXTURE.read_text(encoding="utf-8")

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def extract(self, llm, **kwargs):
        return extract_voice_profile(
            self.store,
            self.project.id,
            self.text,
            self.characters,
            llm,
            source_meta={"chapters": ["ch31_excerpt.txt"], "genre": "仙侠喜剧"},
            **kwargs,
        )


class PromptTests(unittest.TestCase):
    def test_prompt_file_exists_and_has_required_variables(self) -> None:
        self.assertTrue(PROMPT.exists(), PROMPT)
        template = load_prompt()
        for name in ("{chapters}", "{characters}", "{genre}"):
            self.assertIn(name, template)

    def test_missing_variable_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_prompt.md"
            path.write_text("只有 {chapters}，没有其他变量", encoding="utf-8")
            with self.assertRaises(VoiceExtractionError):
                load_prompt(path)

    def test_render_prompt_injects_all_inputs(self) -> None:
        rendered = render_prompt(
            load_prompt(),
            ["正文甲乙丙"],
            [{"name": "都灵", "role": "主角"}],
            "仙侠",
        )
        self.assertIn("正文甲乙丙", rendered)
        self.assertIn("都灵", rendered)
        self.assertIn("仙侠", rendered)
        self.assertNotIn("{chapters}", rendered)
        self.assertNotIn("{characters}", rendered)
        self.assertNotIn("{genre}", rendered)


class ExtractTests(VoiceTestBase):
    def test_valid_profile_creates_draft_v1(self) -> None:
        llm = FakeLLM(make_profile())
        profile = self.extract(llm)

        self.assertEqual(profile.version, 1)
        self.assertEqual(profile.status, "draft")
        self.assertEqual(profile.project_id, self.project.id)
        self.assertEqual(set(profile.profile["characters"]), {"都灵", "喜子哥", "王羽"})
        self.assertEqual(profile.source["chapters"], ["ch31_excerpt.txt"])
        self.assertEqual(profile.source["model"], "fake-voice-model")
        self.assertEqual(len(profile.source["prompt_hash"]), 64)
        self.assertEqual(profile.calibration, {"rounds": [], "ratings": {}, "notes": ""})

        examples = [
            example
            for voice in profile.profile["characters"].values()
            for example in voice["examples"]
        ]
        self.assertEqual(len(examples), 9)
        for example in examples:
            self.assertIn(example, self.text)
        for quote in profile.profile["author"]["sample_quotes"]:
            self.assertIn(quote, self.text)

        # 提示词确实带上了正文和角色卡
        self.assertIn("喜子哥", llm.prompts[0])
        self.assertIn(self.text[:50], llm.prompts[0])
        self.assertEqual(len(list_profiles(self.store, self.project.id)), 1)
        self.assertIsNone(active_profile(self.store, self.project.id))

    def test_fabricated_quote_is_rejected_without_writing(self) -> None:
        bad = make_profile()
        bad["characters"]["都灵"]["examples"][0] = "我从来没说过这句话。"
        with self.assertRaises(VoiceExtractionError) as ctx:
            self.extract(FakeLLM(bad))
        self.assertIn("不是原文子串", str(ctx.exception))
        self.assertEqual(list_profiles(self.store, self.project.id), [])

    def test_fabricated_author_quote_is_rejected(self) -> None:
        bad = make_profile()
        bad["author"]["sample_quotes"][0] = "这是一句作者没写过的话。"
        with self.assertRaises(VoiceExtractionError):
            self.extract(FakeLLM(bad))
        self.assertEqual(list_profiles(self.store, self.project.id), [])

    def test_missing_character_is_rejected(self) -> None:
        bad = make_profile()
        del bad["characters"]["王羽"]
        with self.assertRaises(VoiceExtractionError) as ctx:
            self.extract(FakeLLM(bad))
        self.assertIn("王羽", str(ctx.exception))
        self.assertEqual(list_profiles(self.store, self.project.id), [])

    def test_missing_anti_voice_is_rejected(self) -> None:
        bad = make_profile()
        bad["characters"]["喜子哥"]["anti_voice"] = ["不会说『朕』这种正式自称"]
        with self.assertRaises(VoiceExtractionError) as ctx:
            self.extract(FakeLLM(bad))
        self.assertIn("anti_voice", str(ctx.exception))
        self.assertEqual(list_profiles(self.store, self.project.id), [])

    def test_vague_anti_voice_is_rejected(self) -> None:
        bad = make_profile()
        bad["characters"]["王羽"]["anti_voice"][0] = "不要OOC"
        with self.assertRaises(VoiceExtractionError) as ctx:
            self.extract(FakeLLM(bad))
        self.assertIn("空泛", str(ctx.exception))
        self.assertEqual(list_profiles(self.store, self.project.id), [])

    def test_missing_thought_policy_is_rejected(self) -> None:
        bad = make_profile()
        bad["characters"]["都灵"]["thought_spoken_policy"] = ""
        with self.assertRaises(VoiceExtractionError):
            self.extract(FakeLLM(bad))
        self.assertEqual(list_profiles(self.store, self.project.id), [])

    def test_second_extraction_gets_version_two(self) -> None:
        first = self.extract(FakeLLM(make_profile()))
        second = self.extract(FakeLLM(make_profile()))
        self.assertEqual(first.version, 1)
        self.assertEqual(second.version, 2)
        self.assertEqual(
            [item.version for item in list_profiles(self.store, self.project.id)],
            [1, 2],
        )

    def test_insufficient_examples_raises_clear_error_without_writing(self) -> None:
        response = {
            "status": "insufficient_examples",
            "missing": ["王羽: 只有 2 条有效台词", "喜子哥: 缺少自称样本"],
        }
        with self.assertRaises(InsufficientExamplesError) as ctx:
            self.extract(FakeLLM(response))
        self.assertEqual(len(ctx.exception.missing), 2)
        self.assertIn("王羽", str(ctx.exception))
        self.assertIn("样本不足", str(ctx.exception))
        self.assertEqual(list_profiles(self.store, self.project.id), [])

    def test_unknown_character_is_rejected(self) -> None:
        bad = make_profile()
        bad["characters"]["路人甲"] = copy.deepcopy(bad["characters"]["都灵"])
        with self.assertRaises(VoiceExtractionError) as ctx:
            self.extract(FakeLLM(bad))
        self.assertIn("项目外角色", str(ctx.exception))


class ValidateTests(unittest.TestCase):
    def test_direct_validation_requires_substring(self) -> None:
        text = "他说：走吧。"
        profile = make_profile()
        # 所有引语都不在 text 中，必须全部报错
        with self.assertRaises(VoiceExtractionError) as ctx:
            validate_voice_profile(
                profile, text, ["都灵", "喜子哥", "王羽"]
            )
        self.assertGreaterEqual(len(ctx.exception.errors), 9)


class VoiceStudioTests(VoiceTestBase):
    def test_extract_from_files_and_status(self) -> None:
        llm = FakeLLM(make_profile())
        profile = extract_from_files(
            self.project.id,
            [FIXTURE],
            self.db_path,
            llm,
            source_meta={"genre": "仙侠喜剧"},
        )
        self.assertEqual(profile.version, 1)
        self.assertEqual(profile.status, "draft")
        self.assertEqual(profile.source["chapters"], [FIXTURE.name])

        state = status(self.project.id, self.db_path)
        self.assertEqual(state["project"].id, self.project.id)
        self.assertEqual(len(state["profiles"]), 1)
        self.assertIsNone(state["active"])

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            extract_from_files(
                self.project.id,
                [self.tmp / "nope.txt"],
                self.db_path,
                FakeLLM(make_profile()),
            )


def _envelope(content: str) -> str:
    return json.dumps(
        {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 7}},
        ensure_ascii=False,
    )


class LLMClientTests(unittest.TestCase):
    def test_fenced_json_via_fake_transport(self) -> None:
        calls = []

        def transport(url, headers, payload, timeout):
            calls.append((url, headers, payload, timeout))
            return _envelope('```json\n{"ok": true}\n```')

        client = LLMClient(
            "https://fake.local/v1",
            model="m",
            api_key="secret",
            transport=transport,
            retry_delay=0,
        )
        result = client.complete_json("hi", system="sys")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(len(calls), 1)
        url, headers, payload, _ = calls[0]
        self.assertEqual(url, "https://fake.local/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer secret")
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "sys"})
        self.assertEqual(client.last_usage, {"total_tokens": 7})

    def test_invalid_json_is_repaired_once(self) -> None:
        contents = ["这不是 JSON", json.dumps({"ok": True})]
        calls = []

        def transport(url, headers, payload, timeout):
            calls.append(payload)
            return _envelope(contents.pop(0))

        client = LLMClient(
            "https://fake.local/v1", model="m", transport=transport, retry_delay=0
        )
        self.assertEqual(client.complete_json("hi"), {"ok": True})
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["messages"][-1]["role"], "user")
        self.assertIn("不是合法 JSON", calls[1]["messages"][-1]["content"])

    def test_two_bad_responses_raise_parse_error(self) -> None:
        def transport(url, headers, payload, timeout):
            return _envelope("还是不合法")

        client = LLMClient(
            "https://fake.local/v1", model="m", transport=transport, retry_delay=0
        )
        with self.assertRaises(LLMParseError):
            client.complete_json("hi")

    def test_http_429_retries_then_succeeds(self) -> None:
        calls = []

        def transport(url, headers, payload, timeout):
            calls.append(1)
            if len(calls) == 1:
                raise LLMHTTPError("rate limited", status=429)
            return _envelope('{"ok": 1}')

        client = LLMClient(
            "https://fake.local/v1",
            model="m",
            transport=transport,
            max_retries=1,
            retry_delay=0,
        )
        self.assertEqual(client.chat([{"role": "user", "content": "x"}]), '{"ok": 1}')
        self.assertEqual(len(calls), 2)

    def test_from_config_reads_key_from_env(self) -> None:
        cfg = {
            "llm": {
                "base_url": "https://fake.local/v1/",
                "api_key_env": "MY_TEST_KEY",
                "model_voice": "voice-model",
                "timeout": 5,
                "max_retries": 0,
            }
        }
        seen = {}

        def transport(url, headers, payload, timeout):
            seen.update(headers=headers, payload=payload, timeout=timeout)
            return _envelope('{"ok": true}')

        client = LLMClient.from_config(
            cfg, transport=transport, environ={"MY_TEST_KEY": "env-secret"}
        )
        client.complete_json("hi")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer env-secret")
        self.assertEqual(seen["payload"]["model"], "voice-model")
        self.assertEqual(seen["timeout"], 5)

    def test_parse_json_variants(self) -> None:
        self.assertEqual(parse_json_response('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_json_response('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(
            parse_json_response("{'a': 1, 'b': [2, 3,],}"), {"a": 1, "b": [2, 3]}
        )
        self.assertEqual(
            parse_json_response('前缀 {"a": {"b": 2}} 后缀'), {"a": {"b": 2}}
        )
        with self.assertRaises(LLMParseError):
            parse_json_response("完全没有 JSON")


if __name__ == "__main__":
    unittest.main()
