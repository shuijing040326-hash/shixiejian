"""M2 验收测试：Voice Studio 校准后端（生成样句 / 评级 / apply / context）。

所有 LLM 调用都走 FakeLLM，不联网。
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

from core import config as config_module
from core import context as context_module
from core import db as db_module
from core.calibration import (
    CalibrationError,
    apply_calibration,
    calibration_counts,
    generate_calibration_samples,
    load_prompt,
    rate_calibration_sample,
)
from core.models import Beat, Character, Project, VoiceProfile
from core.store import Store


def make_profile() -> dict:
    def voice(tic: str, slang: str) -> dict:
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
            "narration_density": "medium",
            "humor": "反差喜剧",
            "slang": ["尊嘟假嘟"],
            "sample_quotes": ["原句一", "原句二"],
        },
        "characters": {
            "都灵": voice("巧了不是", "尊嘟假嘟"),
            "喜子哥": voice("本帝", "本帝"),
        },
    }


OUTPUTS = (
    {
        "action": "手指在袖口一顿",
        "line": "行，我认。",
        "thought": "",
        "narration": "他没抬眼。",
        "subtext": "",
        "reveals": [],
    },
    {
        "action": "把茶盏往外推了推",
        "line": "这事我帮不了。",
        "thought": "",
        "narration": "",
        "subtext": "",
        "reveals": [],
    },
    {
        "action": "下巴抬起来",
        "line": "你也配问？",
        "thought": "",
        "narration": "",
        "subtext": "",
        "reveals": [],
    },
)


class FakeLLM:
    """按顺序返回预设 JSON；不联网。"""

    model = "fake-p2"

    def __init__(self, *responses: object) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.systems: list[str | None] = []

    def complete_json(self, prompt: str, *, system=None, **kwargs: object):
        self.prompts.append(prompt)
        self.systems.append(system)
        if not self.responses:
            raise AssertionError("FakeLLM 没有更多预设响应")
        value = self.responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        return copy.deepcopy(value)


class CalibrationBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "app.db"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)
        self.cfg = config_module.default_config()

        self.project = self.store.create_project(
            Project(title="M2 校准", genre="仙侠喜剧")
        )
        self.chars = {
            name: self.store.create_character(
                Character(project_id=self.project.id, name=name, role="测试角色")
            )
            for name in ("都灵", "喜子哥")
        }
        self.project = self.store.update_project(
            self.project.id, pov_character_id=self.chars["都灵"].id
        )
        self.profile = self.store.create_voice_profile(
            VoiceProfile(
                project_id=self.project.id,
                version=1,
                profile=make_profile(),
                status="draft",
            )
        )

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def generate(self, llm, character: str = "都灵"):
        return generate_calibration_samples(
            self.store,
            self.profile.id,
            character,
            llm,
            self.cfg,
        )

    def rate_all_three(self) -> None:
        rate_calibration_sample(self.store, self.profile.id, "s1", "use", note="这句像我")
        rate_calibration_sample(
            self.store,
            self.profile.id,
            "s2",
            "polish",
            note="语气松一点",
            edited_text="帮不了，你另找别人。",
        )
        rate_calibration_sample(
            self.store, self.profile.id, "s3", "reject", note="太冲了，不像"
        )


class GenerateTests(CalibrationBase):
    def test_three_valid_samples_set_calibrating(self) -> None:
        llm = FakeLLM(*OUTPUTS)
        samples = self.generate(llm)

        self.assertEqual([item["id"] for item in samples], ["s1", "s2", "s3"])
        for item in samples:
            self.assertEqual(item["character"], "都灵")
            self.assertIsNone(item["rating"])
            self.assertTrue(item["created_at"])
            self.assertIn("output", item)
            self.assertIn("prompt", item)

        self.assertEqual(len(llm.prompts), 3)
        self.assertIn("当面拆穿", llm.prompts[0])
        self.assertIn("求你帮忙", llm.prompts[1])
        self.assertIn("看不起的人", llm.prompts[2])
        self.assertNotIn("{voice_current}", llm.prompts[0])
        self.assertNotIn("{scene}", llm.prompts[0])

        profile = self.store.get_voice_profile(self.profile.id)
        self.assertEqual(profile.status, "calibrating")
        self.assertEqual(len(profile.calibration["samples"]), 3)
        self.assertEqual(profile.calibration["samples"][0]["output"]["line"], "行，我认。")

    def test_retry_once_on_length_violation(self) -> None:
        bad = copy.deepcopy(OUTPUTS[0])
        bad["line"] = "字" * 60  # 超过 line_max=50
        llm = FakeLLM(bad, *OUTPUTS)

        samples = self.generate(llm)

        self.assertEqual([item["id"] for item in samples], ["s1", "s2", "s3"])
        self.assertEqual(samples[0]["output"]["line"], "行，我认。")
        self.assertEqual(len(llm.prompts), 4)
        self.assertIn("上一次输出不合规", llm.prompts[1])

    def test_two_bad_outputs_raise_without_writing(self) -> None:
        bad = copy.deepcopy(OUTPUTS[0])
        bad["action"] = "动作" * 20  # 超过 action=30
        llm = FakeLLM(bad, copy.deepcopy(bad))
        with self.assertRaises(CalibrationError):
            self.generate(llm)
        profile = self.store.get_voice_profile(self.profile.id)
        self.assertEqual(profile.status, "draft")
        self.assertFalse(profile.calibration.get("samples"))

    def test_unknown_character_is_rejected(self) -> None:
        with self.assertRaises(CalibrationError):
            self.generate(FakeLLM(*OUTPUTS), character="路人甲")

    def test_active_profile_cannot_generate(self) -> None:
        self.store.update_voice_profile(self.profile.id, status="active")
        with self.assertRaises(CalibrationError):
            self.generate(FakeLLM(*OUTPUTS))

    def test_prompt_file_has_calibration_hints(self) -> None:
        text = load_prompt()
        self.assertIn("calibrated_examples", text)
        self.assertIn("calibrated_rejections", text)


class RateTests(CalibrationBase):
    def test_rating_validation(self) -> None:
        self.generate(FakeLLM(*OUTPUTS))
        with self.assertRaises(CalibrationError):
            rate_calibration_sample(self.store, self.profile.id, "s1", "maybe")
        with self.assertRaises(CalibrationError):
            rate_calibration_sample(self.store, self.profile.id, "s1", "polish")
        with self.assertRaises(CalibrationError):
            rate_calibration_sample(self.store, self.profile.id, "s9", "use")

    def test_overwrite_is_allowed_and_records_updated_at(self) -> None:
        self.generate(FakeLLM(*OUTPUTS))
        first = rate_calibration_sample(self.store, self.profile.id, "s1", "use")
        second = rate_calibration_sample(
            self.store, self.profile.id, "s1", "polish", edited_text="我觉得行。"
        )
        self.assertEqual(second["rating"], "polish")
        self.assertTrue(second["updated_at"])
        self.assertEqual(second["created_at"], first["created_at"])
        profile = self.store.get_voice_profile(self.profile.id)
        self.assertEqual(profile.calibration["ratings"]["s1"]["rating"], "polish")


class ApplyTests(CalibrationBase):
    def test_apply_creates_active_version_and_archives_old(self) -> None:
        self.generate(FakeLLM(*OUTPUTS))
        self.rate_all_three()

        new = apply_calibration(self.store, self.profile.id)

        self.assertEqual(new.version, 2)
        self.assertEqual(new.status, "active")
        self.assertNotEqual(new.id, self.profile.id)

        old = self.store.get_voice_profile(self.profile.id)
        self.assertEqual(old.status, "archived")

        project = self.store.get_project(self.project.id)
        self.assertEqual(project.active_voice_profile_id, new.id)

        voice = new.profile["characters"]["都灵"]
        self.assertEqual(
            voice["calibrated_examples"],
            ["行，我认。", "帮不了，你另找别人。"],
        )
        self.assertEqual(voice["calibrated_rejections"], ["你也配问？"])

        counts = calibration_counts(new)
        self.assertEqual(counts["use"], 1)
        self.assertEqual(counts["polish"], 1)
        self.assertEqual(counts["reject"], 1)
        self.assertEqual(counts["calibrated_examples"], 2)
        self.assertEqual(counts["calibrated_rejections"], 1)
        self.assertEqual(len(new.calibration["rounds"]), 1)
        self.assertEqual(new.calibration["rounds"][0]["ratings"]["s1"], "use")

    def test_apply_without_all_ratings_is_rejected(self) -> None:
        self.generate(FakeLLM(*OUTPUTS))
        rate_calibration_sample(self.store, self.profile.id, "s1", "use")
        with self.assertRaises(CalibrationError) as ctx:
            apply_calibration(self.store, self.profile.id)
        self.assertIn("未全部评分", str(ctx.exception))
        self.assertEqual(len(self.store.list_voice_profiles(self.project.id)), 1)

    def test_apply_requires_calibrating_status(self) -> None:
        with self.assertRaises(CalibrationError):
            apply_calibration(self.store, self.profile.id)

    def test_context_includes_calibrated_examples_after_apply(self) -> None:
        self.generate(FakeLLM(*OUTPUTS))
        self.rate_all_three()
        new = apply_calibration(self.store, self.profile.id)

        beat = Beat(
            project_id=self.project.id,
            seq=1,
            scene={"summary": "测试场景"},
            present=[
                {"name": "都灵", "goal": "试探"},
                {"name": "喜子哥", "goal": "打岔"},
            ],
            focus="都灵",
            forbid=["不得引入剧情事实"],
            tone="日常",
        )
        variables = context_module.build_context(
            beat,
            self.chars["都灵"],
            [self.chars["都灵"], self.chars["喜子哥"]],
            [],
            [],
            new.profile,
            self.cfg,
            pov_character_id=self.project.pov_character_id,
            character=self.chars["都灵"],
        )
        payload = json.loads(variables["voice_current"])
        self.assertEqual(
            payload["calibrated_examples"],
            ["行，我认。", "帮不了，你另找别人。"],
        )
        self.assertEqual(payload["calibrated_rejections"], ["你也配问？"])


if __name__ == "__main__":
    unittest.main()
