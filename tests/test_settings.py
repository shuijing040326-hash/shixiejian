"""M8 验收：AppSettings 默认值 / 保存加载 / 校验 / 不含 key。"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from core.provider import MODEL_SLOTS, PROVIDER_PRESETS
from shell.settings import (
    DEFAULT_LANGUAGE,
    DEFAULT_THEME,
    SETTINGS_FILENAME,
    AppSettings,
    SettingsError,
    settings_path,
)


class TempDirTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.data_dir = self.tmp / "data"

    def tearDown(self) -> None:
        self._tmp.cleanup()


class DefaultTests(TempDirTest):
    def test_defaults_come_from_openai_preset(self) -> None:
        settings = AppSettings.default(self.data_dir)
        self.assertEqual(settings.provider_id, "openai")
        self.assertEqual(settings.base_url, PROVIDER_PRESETS["openai"]["base_url"])
        self.assertEqual(settings.model_mapping, PROVIDER_PRESETS["openai"]["default_models"])
        self.assertEqual(settings.theme, DEFAULT_THEME)
        self.assertEqual(settings.language, DEFAULT_LANGUAGE)
        self.assertEqual(settings.data_dir, str(self.data_dir))
        self.assertEqual(settings.price_overrides, {})

    def test_default_settings_validate(self) -> None:
        settings = AppSettings.default(self.data_dir).validate()
        self.assertEqual(set(settings.model_mapping), set(MODEL_SLOTS))

    def test_empty_dir_falls_back_to_home(self) -> None:
        settings = AppSettings()
        self.assertTrue(settings.data_dir.endswith(".shixiejian"))

    def test_switching_provider_fills_its_models(self) -> None:
        settings = AppSettings(data_dir=str(self.data_dir), provider_id="deepseek")
        self.assertEqual(settings.base_url, PROVIDER_PRESETS["deepseek"]["base_url"])
        self.assertEqual(settings.model_mapping["voice"], "deepseek-reasoner")

    def test_path_property(self) -> None:
        settings = AppSettings.default(self.data_dir)
        self.assertEqual(settings.path, self.data_dir / SETTINGS_FILENAME)
        self.assertEqual(settings_path(self.data_dir), settings.path)


class SaveLoadTests(TempDirTest):
    def test_load_missing_returns_defaults(self) -> None:
        settings = AppSettings.load(self.data_dir)
        self.assertEqual(settings.provider_id, "openai")
        self.assertEqual(settings.data_dir, str(self.data_dir.resolve()))
        self.assertFalse((self.data_dir / SETTINGS_FILENAME).exists())

    def test_roundtrip(self) -> None:
        settings = AppSettings(
            data_dir=str(self.data_dir),
            provider_id="deepseek",
            base_url="https://api.deepseek.com/v1",
            model_mapping={
                "voice": "deepseek-reasoner",
                "parse": "deepseek-chat",
                "turn": "deepseek-chat",
                "judge": "deepseek-chat",
            },
            price_overrides={"price_in": 2.5, "price_out": 9.0},
            theme="dark",
            language="en",
        )
        written = settings.save()
        self.assertTrue(written.exists())

        loaded = AppSettings.load(self.data_dir)
        self.assertEqual(loaded.provider_id, "deepseek")
        self.assertEqual(loaded.model_mapping, settings.model_mapping)
        self.assertEqual(loaded.price_overrides, {"price_in": 2.5, "price_out": 9.0})
        self.assertEqual(loaded.theme, "dark")
        self.assertEqual(loaded.language, "en")
        self.assertEqual(loaded.data_dir, str(self.data_dir.resolve()))

    def test_save_creates_data_dir(self) -> None:
        settings = AppSettings.default(self.data_dir)
        self.assertFalse(self.data_dir.exists())
        settings.save()
        self.assertTrue(self.data_dir.is_dir())
        self.assertTrue((self.data_dir / SETTINGS_FILENAME).exists())

    @unittest.skipUnless(os.name == "posix", "POSIX 权限位")
    def test_settings_file_is_0600(self) -> None:
        AppSettings.default(self.data_dir).save()
        target = self.data_dir / SETTINGS_FILENAME
        self.assertEqual(oct(stat.S_IMODE(target.stat().st_mode)), "0o600")

    def test_json_is_readable_and_chinese_preserved(self) -> None:
        AppSettings.default(self.data_dir).save()
        raw = (self.data_dir / SETTINGS_FILENAME).read_text(encoding="utf-8")
        parsed = json.loads(raw)
        self.assertEqual(parsed["provider_id"], "openai")
        self.assertIn("\n", raw)

    def test_explicit_path(self) -> None:
        target = self.tmp / "custom" / "settings.json"
        settings = AppSettings.default(self.data_dir)
        settings.save(path=target)
        self.assertTrue(target.exists())
        loaded = AppSettings.load(self.data_dir, path=target)
        self.assertEqual(loaded.provider_id, "openai")

    def test_corrupt_json_raises(self) -> None:
        (self.data_dir).mkdir(parents=True)
        (self.data_dir / SETTINGS_FILENAME).write_text("{broken", encoding="utf-8")
        with self.assertRaises(SettingsError):
            AppSettings.load(self.data_dir)

    def test_unknown_field_raises(self) -> None:
        self.data_dir.mkdir(parents=True)
        (self.data_dir / SETTINGS_FILENAME).write_text(
            json.dumps({"provider_id": "openai", "nonsense": 1}), encoding="utf-8"
        )
        with self.assertRaises(SettingsError) as ctx:
            AppSettings.load(self.data_dir)
        self.assertIn("nonsense", str(ctx.exception))


class ValidationTests(TempDirTest):
    def test_unknown_provider_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.provider_id = "not-a-provider"
        with self.assertRaises(SettingsError) as ctx:
            settings.validate()
        self.assertIn("provider", str(ctx.exception))

    def test_missing_model_slot_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        del settings.model_mapping["judge"]
        with self.assertRaises(SettingsError) as ctx:
            settings.save()
        self.assertIn("judge", str(ctx.exception))

    def test_empty_model_slot_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.model_mapping["turn"] = ""
        with self.assertRaises(SettingsError):
            settings.validate()

    def test_unknown_model_slot_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.model_mapping["voice_extra"] = "x"
        with self.assertRaises(SettingsError) as ctx:
            settings.validate()
        self.assertIn("voice_extra", str(ctx.exception))

    def test_empty_base_url_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.base_url = ""
        with self.assertRaises(SettingsError):
            settings.validate()

    def test_invalid_base_url_scheme_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.base_url = "api.openai.com/v1"
        with self.assertRaises(SettingsError):
            settings.validate()

    def test_data_dir_that_is_a_file_rejected(self) -> None:
        blocked = self.tmp / "file"
        blocked.write_text("x", encoding="utf-8")
        settings = AppSettings.default(blocked)
        with self.assertRaises(SettingsError):
            settings.validate()

    def test_unwritable_data_dir_rejected(self) -> None:
        blocked = self.tmp / "file"
        blocked.write_text("x", encoding="utf-8")
        settings = AppSettings.default(blocked / "data")
        with self.assertRaises(SettingsError) as ctx:
            settings.save()
        self.assertIn("data_dir", str(ctx.exception))

    def test_negative_price_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.price_overrides = {"price_in": -1}
        with self.assertRaises(SettingsError):
            settings.validate()

    def test_unknown_price_key_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.price_overrides = {"price": 1.0}
        with self.assertRaises(SettingsError) as ctx:
            settings.validate()
        self.assertIn("price", str(ctx.exception))

    def test_invalid_theme_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.theme = "neon"
        with self.assertRaises(SettingsError):
            settings.validate()

    def test_empty_language_rejected(self) -> None:
        settings = AppSettings.default(self.data_dir)
        settings.language = " "
        with self.assertRaises(SettingsError):
            settings.validate()


class NoSecretTests(TempDirTest):
    def test_to_dict_has_no_secret_fields(self) -> None:
        text = json.dumps(AppSettings.default(self.data_dir).to_dict(), ensure_ascii=False)
        for marker in ("api_key", "secret", "token", "password"):
            self.assertNotIn(marker, text)

    def test_saved_file_contains_no_key(self) -> None:
        AppSettings.default(self.data_dir).save()
        raw = (self.data_dir / SETTINGS_FILENAME).read_text(encoding="utf-8")
        self.assertNotIn("sk-", raw)
        self.assertNotIn("api_key", raw)

    def test_load_rejects_api_key_field(self) -> None:
        self.data_dir.mkdir(parents=True)
        (self.data_dir / SETTINGS_FILENAME).write_text(
            json.dumps({"api_key": "sk-should-not-be-here"}), encoding="utf-8"
        )
        with self.assertRaises(SettingsError) as ctx:
            AppSettings.load(self.data_dir)
        self.assertIn("core.secrets", str(ctx.exception))

    def test_load_rejects_nested_provider_key(self) -> None:
        self.data_dir.mkdir(parents=True)
        (self.data_dir / SETTINGS_FILENAME).write_text(
            json.dumps({"provider_secret": "x"}), encoding="utf-8"
        )
        with self.assertRaises(SettingsError):
            AppSettings.load(self.data_dir)


class ProviderBridgeTests(TempDirTest):
    def test_provider_config_bridge(self) -> None:
        settings = AppSettings.default(self.data_dir).validate()
        cfg = settings.provider_config(api_key="sk-x")
        self.assertEqual(cfg.base_url, settings.base_url)
        self.assertEqual(cfg.model_mapping, settings.model_mapping)
        self.assertEqual(cfg.api_key, "sk-x")
        self.assertNotIn("sk-x", repr(cfg))


if __name__ == "__main__":
    unittest.main()
