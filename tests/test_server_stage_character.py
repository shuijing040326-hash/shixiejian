"""v4.1 角色视角舞台 server 端点测试（ephemeral server + fake factory，不联网）。"""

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


class NameAwareLLM:
    def __init__(self) -> None:
        self.model = "fake"

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        name = next((n for n in NAMES if f'"name": "{n}"' in prompt), "某人")
        return {
            "action": f"{name}抬眼",
            "line": f"{name}的台词",
            "thought": f"{name}的内心",
            "narration": "",
            "subtext": "",
            "reveals": [],
        }


class JudgeLLM:
    def __init__(self) -> None:
        self.model = "fake"

    def complete_json(self, prompt: str, *, system=None, model=None, temperature=None):
        return copy.deepcopy(
            {
                "status": "continue",
                "reason": "fake continue",
                "missing": [],
                "intervention": None,
                "ooc_flags": [],
                "new_fact_flags": [],
            }
        )


class FakeFactory:
    def __init__(self) -> None:
        self.llms: dict[str, Any] = {}

    def set(self, task: str, llm: Any) -> None:
        self.llms[task] = llm

    def __call__(self, task: str):
        if task not in self.llms:
            raise AssertionError(f"测试没有为 {task} 配置 FakeLLM")
        return self.llms[task]


class CharacterStageServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "app.db"
        self.data_dir = self.tmp / "data"

        factory = FakeFactory()
        factory.set("turn", NameAwareLLM())
        factory.set("judge", JudgeLLM())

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

        self.project_id, self.beat_id, self.chars = self.seed_world()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def seed_world(self):
        conn = db_module.open_db(self.db_path)
        try:
            store = Store(conn)
            with store.transaction():
                project = store.create_project(Project(title="角色视角服务测试", genre="仙侠"))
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
                        focus="喜子哥",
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
            return int(project.id), int(beat.id), {
                name: int(character.id) for name, character in chars.items()
            }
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

    def test_character_stage_flow(self) -> None:
        started = self.json_request(
            "POST",
            "/api/stage/start",
            {
                "beat_id": self.beat_id,
                "max_turns": 5,
                "mode": "character",
                "possess_character_id": self.chars[POSSESS],
            },
        )
        self.assertEqual(started["mode"], "character")
        self.assertFalse(started["god_view"])
        self.assertTrue(started["waiting_for_user"])
        self.assertEqual(started["possess_name"], POSSESS)
        take_id = started["take_id"]

        acted = self.json_request(
            "POST",
            f"/api/stage/{take_id}/act",
            {
                "action": "往前一步",
                "line": "都灵，先别动手。",
                "thought": "API秘密XYZ",
                "narration": "",
                "subtext": "压着情绪",
            },
        )
        self.assertEqual(acted["mode"], "character")
        self.assertEqual(acted["submitted"]["speaker"], POSSESS)
        self.assertEqual(acted["submitted"]["thought"], "API秘密XYZ")
        self.assertGreaterEqual(acted["turns_run"], 2)

        detail = self.json_request("GET", f"/api/stage/{take_id}")
        self.assertEqual(detail["mode"], "character")
        self.assertFalse(detail["god_view"])
        self.assertEqual(detail["possess_name"], POSSESS)
        self.assertTrue(detail["waiting_for_user"])
        own = [
            turn for turn in detail["turns"]
            if turn["speaker"] == POSSESS and turn["thought"]
        ]
        self.assertTrue(own)
        self.assertEqual(own[0]["thought"], "API秘密XYZ")
        others = [
            turn for turn in detail["turns"]
            if turn["speaker"] and turn["speaker"] != POSSESS
        ]
        self.assertTrue(others)
        for turn in others:
            self.assertEqual(turn["thought"], "")

        listed = self.json_request("GET", f"/api/project/{self.project_id}/stages")
        row = next(r for r in listed["stages"] if r["take_id"] == take_id)
        self.assertEqual(row["mode"], "character")
        self.assertEqual(row["possess_name"], POSSESS)

    def test_character_start_requires_possess(self) -> None:
        status, _ = self.request(
            "POST",
            "/api/stage/start",
            {"beat_id": self.beat_id, "max_turns": 2, "mode": "character"},
        )
        self.assertEqual(status, 400)

    def test_invalid_mode_is_rejected(self) -> None:
        status, _ = self.request(
            "POST",
            "/api/stage/start",
            {"beat_id": self.beat_id, "max_turns": 2, "mode": "roleplay"},
        )
        self.assertEqual(status, 400)

    def test_act_rejects_god_stage(self) -> None:
        started = self.json_request(
            "POST", "/api/stage/start", {"beat_id": self.beat_id, "max_turns": 2}
        )
        self.assertEqual(started["mode"], "stage")
        status, _ = self.request(
            "POST", f"/api/stage/{started['take_id']}/act", {"line": "你好"}
        )
        self.assertEqual(status, 400)

    def test_act_length_validation(self) -> None:
        started = self.json_request(
            "POST",
            "/api/stage/start",
            {
                "beat_id": self.beat_id,
                "max_turns": 2,
                "mode": "character",
                "possess_character_id": self.chars[POSSESS],
            },
        )
        status, _ = self.request(
            "POST",
            f"/api/stage/{started['take_id']}/act",
            {"action": "动" * 31},
        )
        self.assertEqual(status, 400)

    def _start_character(self, max_turns: int = 5) -> int:
        started = self.json_request(
            "POST",
            "/api/stage/start",
            {
                "beat_id": self.beat_id,
                "max_turns": max_turns,
                "mode": "character",
                "possess_character_id": self.chars[POSSESS],
            },
        )
        self.assertTrue(started["waiting_for_user"])
        return started["take_id"]

    def test_act_skip_writes_silent_turn(self) -> None:
        take_id = self._start_character()
        skipped = self.json_request(
            "POST", f"/api/stage/{take_id}/act", {"skip": True}
        )
        self.assertTrue(skipped["submitted"]["is_skip"])
        self.assertEqual(skipped["submitted"]["action"], "沉默")
        self.assertEqual(skipped["submitted"]["line"], "")
        self.assertEqual(skipped["submitted"]["thought"], "")

        detail = self.json_request("GET", f"/api/stage/{take_id}")
        skipped_turns = [turn for turn in detail["turns"] if turn.get("is_skip")]
        self.assertEqual(len(skipped_turns), 1)
        self.assertEqual(skipped_turns[0]["action"], "沉默")
        others = [
            turn for turn in detail["turns"]
            if turn["speaker"] and turn["speaker"] != POSSESS
        ]
        self.assertTrue(others, "跳过之后其他角色应该继续反应")
        self.assertTrue(detail["waiting_for_user"])

    def test_skip_endpoint_writes_silent_turn(self) -> None:
        take_id = self._start_character()
        skipped = self.json_request(
            "POST", f"/api/stage/{take_id}/skip", {}
        )
        self.assertTrue(skipped["submitted"]["is_skip"])
        self.assertEqual(skipped["submitted"]["action"], "沉默")
        detail = self.json_request("GET", f"/api/stage/{take_id}")
        self.assertTrue(
            any(turn.get("is_skip") for turn in detail["turns"])
        )

    def test_skip_rejects_god_stage(self) -> None:
        started = self.json_request(
            "POST", "/api/stage/start", {"beat_id": self.beat_id, "max_turns": 2}
        )
        status, _ = self.request(
            "POST", f"/api/stage/{started['take_id']}/skip", {}
        )
        self.assertEqual(status, 400)

    def test_continue_character_waits_at_possess(self) -> None:
        take_id = self._start_character()
        continued = self.json_request(
            "POST", f"/api/stage/{take_id}/continue", {"max_turns": 5}
        )
        self.assertEqual(continued["mode"], "character")
        self.assertTrue(continued["waiting_for_user"])
        detail = self.json_request("GET", f"/api/stage/{take_id}")
        possess_turns = [
            turn for turn in detail["turns"] if turn["speaker"] == POSSESS
        ]
        self.assertEqual(possess_turns, [])


if __name__ == "__main__":
    unittest.main()
