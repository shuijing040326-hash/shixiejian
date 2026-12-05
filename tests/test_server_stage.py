"""v4 舞台 server 端点测试（ephemeral server + fake factory，不联网）。"""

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

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from core import db as db_module  # noqa: E402
from core.models import Beat, Character, Knowledge, Project, VoiceProfile  # noqa: E402
from core.store import Store  # noqa: E402
from web.server import create_server  # noqa: E402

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


def p2_payload() -> dict[str, Any]:
    return {
        "action": "抬脚向前一步",
        "line": "你先别动。",
        "thought": "他今天不太对劲。",
        "narration": "",
        "subtext": "压着情绪",
        "reveals": [],
    }


def p3_continue() -> dict[str, Any]:
    return {
        "status": "continue",
        "reason": "fake continue",
        "missing": [],
        "intervention": None,
        "ooc_flags": [],
        "new_fact_flags": [],
    }


class FakeLLM:
    def __init__(self, default: Any) -> None:
        self.default = default
        self.model = "fake"

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        return copy.deepcopy(self.default)


class FakeFactory:
    def __init__(self) -> None:
        self.llms: dict[str, FakeLLM] = {}

    def set(self, task: str, llm: FakeLLM) -> None:
        self.llms[task] = llm

    def __call__(self, task: str) -> FakeLLM:
        if task not in self.llms:
            raise AssertionError(f"测试没有为 {task} 配置 FakeLLM")
        return self.llms[task]


class StageServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "app.db"
        self.data_dir = self.tmp / "data"

        factory = FakeFactory()
        factory.set("turn", FakeLLM(p2_payload()))
        factory.set("judge", FakeLLM(p3_continue()))

        self.server = create_server(
            "127.0.0.1",
            0,
            db_path=self.db_path,
            data_dir=self.data_dir,
            export_dir=self.tmp / "exports",
            llm_factory=factory,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.base = f"http://{host}:{port}"

        self.project_id, self.beat_id = self.seed_world()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def seed_world(self) -> tuple[int, int]:
        conn = db_module.open_db(self.db_path)
        try:
            store = Store(conn)
            with store.transaction():
                project = store.create_project(Project(title="舞台服务测试", genre="仙侠"))
                chars = {}
                for name in NAMES:
                    chars[name] = store.create_character(
                        Character(project_id=project.id, name=name)
                    )
                profile = store.create_voice_profile(
                    VoiceProfile(
                        project_id=project.id,
                        version=1,
                        profile=make_profile(),
                        status="active",
                    )
                )
                store.update_project(
                    project.id,
                    pov_character_id=chars["都灵"].id,
                    active_voice_profile_id=profile.id,
                )
                beat = store.create_beat(
                    Beat(
                        project_id=project.id,
                        seq=1,
                        scene={"summary": "小山前对质", "location": "山下", "time": "黄昏"},
                        present=[
                            {"name": "都灵", "goal": "逼问下落"},
                            {"name": "喜子哥", "goal": "劝架"},
                            {"name": "王羽", "goal": "灭口"},
                        ],
                        focus="都灵",
                        tone="紧张",
                        hard=[{"goal": "王羽承认抓走都可", "evidence": "王羽说出下落"}],
                        forbid=["都灵死亡"],
                        info_gap=[
                            {"fact": "都可被王羽藏在山中", "known_by": ["王羽"]},
                            {
                                "fact": "都灵戴着猪鼻子追踪术",
                                "known_by": ["都灵", "喜子哥"],
                            },
                        ],
                    )
                )
                for gap in beat.info_gap:
                    store.create_knowledge(
                        Knowledge(
                            beat_id=beat.id,
                            fact=str(gap["fact"]),
                            known_by=list(gap["known_by"]),
                        )
                    )
            return int(project.id), int(beat.id)
        finally:
            conn.close()

    def request(self, method: str, path: str, body: Any = None):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def json_request(self, method: str, path: str, body: Any = None, expected: int = 200):
        status, raw = self.request(method, path, body)
        self.assertEqual(status, expected, raw.decode("utf-8", errors="replace"))
        return json.loads(raw.decode("utf-8"))

    def test_stage_endpoints_flow(self) -> None:
        started = self.json_request(
            "POST", "/api/stage/start", {"beat_id": self.beat_id, "max_turns": 4}
        )
        self.assertEqual(started["status"], "running")
        self.assertEqual(started["turns_run"], 4)
        self.assertEqual(started["mode"], "stage")
        take_id = started["take_id"]
        self.assertTrue(started["turns"])

        injected = self.json_request(
            "POST", f"/api/stage/{take_id}/inject", {"text": "门外忽然传来一声巨响。"}
        )
        self.assertEqual(injected["turn"]["action"], "旁白")
        self.assertIsNone(injected["turn"]["speaker"])

        continued = self.json_request(
            "POST", f"/api/stage/{take_id}/continue", {"max_turns": 2}
        )
        self.assertEqual(continued["status"], "running")
        self.assertEqual(continued["turns_run"], 7)

        detail = self.json_request("GET", f"/api/stage/{take_id}")
        self.assertEqual(detail["mode"], "stage")
        self.assertTrue(detail["god_view"])
        self.assertEqual(len(detail["turns"]), 7)
        narrator = [t for t in detail["turns"] if t["is_narration"]]
        self.assertEqual(len(narrator), 1)
        self.assertEqual(narrator[0]["narration"], "门外忽然传来一声巨响。")

        listed = self.json_request("GET", f"/api/project/{self.project_id}/stages")
        ids = [row["take_id"] for row in listed["stages"]]
        self.assertIn(take_id, ids)

        stopped = self.json_request("POST", f"/api/stage/{take_id}/stop")
        self.assertEqual(stopped["status"], "completed")

        status, _ = self.request(
            "POST", f"/api/stage/{take_id}/continue", {"max_turns": 2}
        )
        self.assertEqual(status, 400)

    def test_stage_start_rejects_bad_beat(self) -> None:
        status, _ = self.request(
            "POST", "/api/stage/start", {"beat_id": 9999, "max_turns": 2}
        )
        self.assertEqual(status, 400)

    def test_stage_start_rejects_bad_limit(self) -> None:
        status, _ = self.request(
            "POST", "/api/stage/start", {"beat_id": self.beat_id, "max_turns": 0}
        )
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
