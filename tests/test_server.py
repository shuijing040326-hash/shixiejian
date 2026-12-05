"""M6b 验收测试：本地 Web 服务器（离线 fake LLM / ephemeral port）。

只使用标准库：ThreadingHTTPServer 由 web.server.create_server 创建，
客户端用 urllib.request；所有 LLM 调用注入 FakeLLM，不联网。
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import unquote

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from core import db as db_module  # noqa: E402
from core.models import Character, Project, VoiceProfile  # noqa: E402
from core.secrets import FileSecretStore  # noqa: E402
from core.store import Store  # noqa: E402
from shell.settings import AppSettings  # noqa: E402
from web.server import AppContext, create_server  # noqa: E402

FIXTURE = SOURCE / "tests" / "fixtures" / "ch31_excerpt.txt"


# ------------------------------------------------------------------ fakes
class FakeLLM:
    """按顺序返回预设 JSON；队列空时回落到 default。"""

    def __init__(self, responses: list[Any] | None = None, default: Any = None, model: str = "fake") -> None:
        self.responses = list(responses or [])
        self.default = default
        self.model = model
        self.calls = 0

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        self.calls += 1
        if self.responses:
            value = self.responses.pop(0)
        elif self.default is not None:
            value = self.default
        else:
            raise AssertionError("FakeLLM 没有更多预设响应")
        if isinstance(value, BaseException):
            raise value
        return copy.deepcopy(value)


class FakeFactory:
    def __init__(self) -> None:
        self.llms: dict[str, FakeLLM] = {}

    def set(self, task: str, llm: FakeLLM) -> None:
        self.llms[task] = llm

    def __call__(self, task: str) -> FakeLLM:
        if task not in self.llms:
            raise AssertionError(f"测试没有为 {task} 配置 FakeLLM")
        return self.llms[task]


# ------------------------------------------------------------------ fixtures
def make_p0_profile() -> dict[str, Any]:
    """与 tests/test_voice.py 一致的合法 P0 profile；examples 都在 fixture 里。"""

    def voice(slang: str, tic: str, examples: list[str]) -> dict[str, Any]:
        return {
            "self_reference": ["我"],
            "sentence_len": "short",
            "slang": [slang] if slang else [],
            "verbal_tics": [tic],
            "anti_voice": ["不会说硬气台词", "不会主动服软"],
            "thought_spoken_policy": "决定说出来，吐槽藏心里",
            "examples": examples,
        }

    return {
        "author": {
            "style_summary": "第三人称限知，短段落，现代口语混仙侠",
            "sentence_len": "short",
            "narration_density": "medium",
            "slang": ["尊嘟假嘟", "你丫"],
            "humor": "反差喜剧",
            "sample_quotes": [
                "本帝主人当年留下过一个秘术，叫千里追踪术。可以放大特定气息，千里之内，无所遁形。",
                "我道是谁，原来是你这小杂种。",
            ],
        },
        "characters": {
            "都灵": voice(
                "尊嘟假嘟",
                "巧了不是",
                ["尊嘟假嘟，快拿出来。", "你丫几天没洗澡了？", "这不是重点！"],
            ),
            "喜子哥": voice(
                "本帝",
                "本帝",
                [
                    "那个，其实本帝还有个办法。",
                    "本帝主人当年留下过一个秘术，叫千里追踪术。可以放大特定气息，千里之内，无所遁形。",
                    "秘器啊。",
                ],
            ),
            "王羽": voice(
                "",
                "我道是谁",
                [
                    "我道是谁，原来是你这小杂种。",
                    "没想到数月前定天城的毛头小子，如今竟混成了摇光峰大长老。",
                    "当初就不该听你妹妹的，就该当场把你杀了！",
                ],
            ),
        },
    }


def make_p1_beats() -> list[dict[str, Any]]:
    return [
        {
            "seq": 1,
            "scene": {
                "summary": "都灵在破庙堵住喜子哥，逼它交出追踪线索。",
                "location": "闻道城西破庙",
                "time": "夜",
                "atmosphere": "压抑",
            },
            "present": [
                {"name": "都灵", "goal": "逼喜子哥交出血迹追踪的办法"},
                {"name": "喜子哥", "goal": "先吹牛再交出秘术"},
            ],
            "focus": "都灵",
            "silent": ["喜子哥"],
            "tone": "紧张",
            "hard": {"goal": "喜子哥交出追踪秘术", "evidence": "喜子哥说出秘术口诀"},
            "soft": ["都灵不想显得着急"],
            "forbid": ["不得出现新角色"],
            "info_gap": [
                {"fact": "秘术需要猪鼻子才能生效", "known_by": ["喜子哥"]},
                {"fact": "都可的气息指向西边", "known_by": ["都灵"]},
            ],
            "exit": "两人决定向西追",
            "target_len": 900,
        },
        {
            "seq": 2,
            "scene": {
                "summary": "王羽在山道上拦住都灵，双方剑拔弩张。",
                "location": "小山道",
                "time": "黄昏",
                "atmosphere": "杀意",
            },
            "present": [
                {"name": "都灵", "goal": "从王羽嘴里问出都可下落"},
                {"name": "王羽", "goal": "杀掉都灵灭口"},
            ],
            "focus": "王羽",
            "silent": ["都灵"],
            "tone": "杀意",
            "hard": {"goal": "王羽承认抓走都可", "evidence": "王羽说出都可所在"},
            "soft": ["都灵压着怒意"],
            "forbid": ["都灵不得死亡"],
            "info_gap": [
                {"fact": "王羽把都可藏在小山里", "known_by": ["王羽"]},
                {"fact": "都灵脸上戴着猪鼻子", "known_by": ["都灵"]},
            ],
            "exit": "王羽拔剑",
            "target_len": 1100,
        },
        {
            "seq": 3,
            "scene": {
                "summary": "喜子哥用秘术制造混乱，帮都灵脱身。",
                "location": "小山道",
                "time": "黄昏",
                "atmosphere": "滑稽",
            },
            "present": [
                {"name": "喜子哥", "goal": "用秘术拖延王羽"},
                {"name": "王羽", "goal": "识破秘术并追击"},
            ],
            "focus": "喜子哥",
            "silent": ["王羽"],
            "tone": "喜剧",
            "hard": {"goal": "喜子哥成功拖住王羽一轮", "evidence": "王羽被浓烟逼退"},
            "soft": ["喜子哥的吹嘘与实战反差"],
            "forbid": ["不得让王羽立刻识破"],
            "info_gap": [
                {"fact": "秘术的副作用是浓烟", "known_by": ["喜子哥"]},
                {"fact": "王羽的剑怕烟", "known_by": ["王羽"]},
            ],
            "exit": "都灵趁机退入山中",
            "target_len": 800,
        },
    ]


def p2_payload() -> dict[str, Any]:
    return {
        "action": "手指扣紧剑柄",
        "line": "你把她藏哪了？",
        "thought": "",
        "narration": "山风把衣角吹得猎猎作响。",
        "subtext": "压着杀意",
        "reveals": [],
    }


def p3_pass() -> dict[str, Any]:
    return {
        "status": "pass",
        "reason": "fake pass",
        "missing": [],
        "intervention": None,
        "ooc_flags": [],
        "new_fact_flags": [],
    }


# ------------------------------------------------------------------ base
class ServerTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "app.db"
        self.data_dir = self.tmp / "data"
        self.export_dir = self.tmp / "exports"

        self.factory = FakeFactory()
        self.factory.set("voice", FakeLLM([make_p0_profile()], model="fake-p0"))
        self.factory.set("parse", FakeLLM([{"beats": make_p1_beats()}], model="fake-p1"))
        self.factory.set("turn", FakeLLM(default=p2_payload(), model="fake-p2"))
        self.factory.set("judge", FakeLLM(default=p3_pass(), model="fake-p3"))

        def fake_transport(url, headers, payload, timeout):
            return json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "pong"}}],
                "model": payload.get("model") or "fake-model",
            })

        self.server = create_server(
            "127.0.0.1",
            0,
            db_path=self.db_path,
            data_dir=self.data_dir,
            export_dir=self.export_dir,
            llm_factory=self.factory,
            provider_transport=fake_transport,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.base = f"http://{host}:{port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    # -------------------------------------------------------------- helpers
    def request(self, method: str, path: str, body: Any = None):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), exc.read()

    def json_request(self, method: str, path: str, body: Any = None, expected: int = 200):
        status, headers, raw = self.request(method, path, body)
        self.assertEqual(status, expected, raw.decode("utf-8", errors="replace"))
        return json.loads(raw.decode("utf-8"))

    def create_project(self, title: str = "M6b 测试", genre: str = "仙侠喜剧") -> dict:
        return self.json_request(
            "POST", "/api/projects", {"title": title, "genre": genre}, expected=201
        )["project"]

    def add_character(self, project_id: int, name: str, **extra) -> dict:
        body = {"name": name, **extra}
        return self.json_request(
            "POST", f"/api/project/{project_id}/characters", body, expected=201
        )["character"]

    def full_project(self) -> dict:
        project = self.create_project()
        for name in ("都灵", "喜子哥", "王羽"):
            self.add_character(project["id"], name)
        return project

    def seed_active_profile(self, project_id: int) -> dict:
        conn = db_module.open_db(self.db_path)
        try:
            store = Store(conn)
            profile = store.create_voice_profile(
                VoiceProfile(
                    project_id=project_id,
                    version=1,
                    profile=make_p0_profile(),
                    status="active",
                )
            )
            store.update_project(project_id, active_voice_profile_id=profile.id)
            return {"id": profile.id, "version": profile.version}
        finally:
            conn.close()


# ------------------------------------------------------------------ tests
class ProductionLLMFactoryTests(unittest.TestCase):
    """Settings 页保存的 provider/model + secrets 必须真的进入生产 LLM 客户端。"""

    def test_context_uses_saved_settings_and_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            AppSettings(
                data_dir=str(data_dir),
                provider_id="custom",
                base_url="https://example.invalid/v1",
                model_mapping={
                    "voice": "voice-model",
                    "parse": "parse-model",
                    "turn": "turn-model",
                    "judge": "judge-model",
                },
            ).validate(check_writable=True).save()
            FileSecretStore(data_dir / "secrets.json").set(
                "provider:custom", "sk-test-123"
            )

            app = AppContext(data_dir / "app.db", data_dir=data_dir, config={})
            client = app.llm("turn")
            self.assertEqual(client.base_url, "https://example.invalid/v1")
            self.assertEqual(client.model, "turn-model")
            self.assertEqual(client.api_key, "sk-test-123")

    def test_context_without_key_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            AppSettings(
                data_dir=str(data_dir),
                provider_id="custom",
                base_url="https://example.invalid/v1",
                model_mapping={
                    "voice": "voice-model",
                    "parse": "parse-model",
                    "turn": "turn-model",
                    "judge": "judge-model",
                },
            ).validate(check_writable=True).save()
            app = AppContext(data_dir / "app.db", data_dir=data_dir, config={})
            with self.assertRaises(RuntimeError) as ctx:
                app.llm("turn")
            self.assertIn("API key", str(ctx.exception))


class BasicApiTests(ServerTestBase):
    def test_health_projects_and_characters(self) -> None:
        status, _, raw = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(raw)["ok"])

        project = self.create_project("基础测试", "仙侠")
        self.assertEqual(project["title"], "基础测试")

        listed = self.json_request("GET", "/api/projects")["projects"]
        self.assertEqual([item["id"] for item in listed], [project["id"]])

        character = self.add_character(project["id"], "都灵", role="主角", persona="嘴硬")
        self.assertEqual(character["name"], "都灵")

        detail = self.json_request("GET", f"/api/project/{project['id']}")
        self.assertEqual(len(detail["characters"]), 1)
        self.assertEqual(detail["beats"], [])

        updated = self.json_request(
            "PUT", f"/api/character/{character['id']}", {"persona": "嘴硬心软"}
        )["character"]
        self.assertEqual(updated["persona"], "嘴硬心软")

    def test_index_html_is_served(self) -> None:
        status, headers, raw = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn("试写间".encode("utf-8"), raw)


class VoiceFlowTests(ServerTestBase):
    def test_extract_calibrate_rate_apply(self) -> None:
        project = self.full_project()
        text = FIXTURE.read_text(encoding="utf-8")

        extracted = self.json_request(
            "POST",
            "/api/voice/extract",
            {"project_id": project["id"], "chapter_texts": [text], "genre": "仙侠喜剧"},
            expected=201,
        )["profile"]
        self.assertEqual(extracted["status"], "draft")
        self.assertEqual(set(extracted["profile"]["characters"]), {"都灵", "喜子哥", "王羽"})
        profile_id = extracted["id"]

        status = self.json_request("GET", f"/api/voice/profile/{project['id']}")
        self.assertIsNone(status["active"])
        self.assertEqual(status["draft"]["id"], profile_id)

        calibrated = self.json_request(
            "POST",
            "/api/voice/calibrate",
            {"project_id": project["id"], "character": "都灵"},
            expected=201,
        )
        self.assertEqual(calibrated["profile_id"], profile_id)
        samples = calibrated["samples"]
        self.assertEqual([sample["id"] for sample in samples], ["s1", "s2", "s3"])

        self.json_request(
            "POST", "/api/voice/rate",
            {"profile_id": profile_id, "sample_id": "s1", "rating": "use"},
        )
        self.json_request(
            "POST", "/api/voice/rate",
            {
                "profile_id": profile_id,
                "sample_id": "s2",
                "rating": "polish",
                "edited_text": "改过的台词。",
            },
        )
        self.json_request(
            "POST", "/api/voice/rate",
            {"profile_id": profile_id, "sample_id": "s3", "rating": "reject"},
        )

        applied = self.json_request(
            "POST", "/api/voice/apply", {"profile_id": profile_id}
        )
        new_profile = applied["profile"]
        self.assertEqual(new_profile["status"], "active")
        self.assertEqual(applied["active_voice_profile_id"], new_profile["id"])

        status = self.json_request("GET", f"/api/voice/profile/{project['id']}")
        self.assertEqual(status["active"]["id"], new_profile["id"])
        examples = status["active"]["profile"]["characters"]["都灵"]["calibrated_examples"]
        self.assertIn("你把她藏哪了？", examples)
        self.assertIn("改过的台词。", examples)


class ParsePlayExportTests(ServerTestBase):
    def test_parse_play_take_toggle_export(self) -> None:
        project = self.full_project()
        self.seed_active_profile(project["id"])

        parsed = self.json_request(
            "POST",
            "/api/parse",
            {"project_id": project["id"], "outline": "都灵和喜子哥追查都可下落，王羽在山道拦截。"},
        )
        self.assertEqual(parsed["count"], 3)
        self.assertEqual([beat["seq"] for beat in parsed["beats"]], [1, 2, 3])

        detail = self.json_request("GET", f"/api/project/{project['id']}")
        self.assertEqual(len(detail["beats"]), 3)
        beat = parsed["beats"][0]

        played = self.json_request(
            "POST", "/api/play", {"beat_id": beat["id"], "takes": 1}
        )
        self.assertEqual(len(played["takes"]), 1)
        take = played["takes"][0]
        self.assertEqual(take["status"], "completed")
        self.assertGreaterEqual(len(take["turns"]), 1)

        take_detail = self.json_request("GET", f"/api/take/{take['id']}")
        self.assertEqual(take_detail["take"]["id"], take["id"])
        self.assertTrue(take_detail["turns"])
        self.assertEqual(take_detail["judge"]["status"], "pass")
        self.assertTrue(take_detail["lines"])

        line = take_detail["lines"][0]
        toggled = self.json_request(
            "POST", "/api/lines/toggle", {"line_id": line["id"], "used": True}
        )["line"]
        self.assertTrue(toggled["used"])

        status, headers, raw = self.request(
            "GET", f"/api/export/{project['id']}?format=md&only_used=1"
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
        self.assertIn("attachment", headers.get("Content-Disposition", ""))
        export_path = Path(unquote(headers["X-Export-Path"]))
        self.assertTrue(export_path.exists())
        self.assertIn(toggled["text"], export_path.read_text(encoding="utf-8"))

        lines = self.json_request("GET", f"/api/project/{project['id']}/lines")["lines"]
        self.assertTrue(any(item["id"] == line["id"] for item in lines))


class SettingsTests(ServerTestBase):
    def test_settings_get_post_hides_key(self) -> None:
        data = self.json_request("GET", "/api/settings")
        self.assertIn("openai", [preset["id"] for preset in data["providers"]])
        self.assertFalse(data["has_key"])
        self.assertNotIn("sk-test-secret", json.dumps(data, ensure_ascii=False))

        saved = self.json_request(
            "POST",
            "/api/settings",
            {
                "provider_id": "deepseek",
                "base_url": "https://api.deepseek.com/v1",
                "model_mapping": {
                    "voice": "deepseek-reasoner",
                    "parse": "deepseek-chat",
                    "turn": "deepseek-chat",
                    "judge": "deepseek-chat",
                },
                "api_key": "sk-test-secret",
                "theme": "dark",
                "language": "zh-CN",
            },
        )
        self.assertEqual(saved["provider_id"], "deepseek")
        self.assertTrue(saved["has_key"])
        self.assertEqual(saved["theme"], "dark")
        self.assertNotIn("sk-test-secret", json.dumps(saved, ensure_ascii=False))

        again = self.json_request("GET", "/api/settings")
        self.assertEqual(again["provider_id"], "deepseek")
        self.assertTrue(again["has_key"])
        self.assertNotIn("sk-test-secret", json.dumps(again, ensure_ascii=False))

    def test_provider_test_uses_fake_transport(self) -> None:
        result = self.json_request(
            "POST",
            "/api/provider/test",
            {
                "provider_id": "openai",
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-fake",
                "model": "gpt-test",
            },
        )
        self.assertTrue(result["ok"])
        self.assertIn("model", result)


if __name__ == "__main__":
    unittest.main()
