"""M8 验收：provider 预设 / 模型映射 / 错误归一化 / 连接测试。

全部使用 fake transport，不联网。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from core.provider import (
    MODEL_SLOTS,
    PROVIDER_PRESETS,
    ProviderConfig,
    ProviderConfigError,
    ProviderTransportError,
    get_preset,
    normalize_error,
    preset_ids,
    test_connection,
    validate_model_mapping,
)

EXPECTED_IDS = ("openai", "deepseek", "moonshot", "zhipu", "qwen", "ollama", "custom")


def ok_transport(model: str = "echo-model"):
    calls: dict[str, object] = {}

    def transport(url, headers, payload, timeout):
        calls["url"] = url
        calls["headers"] = dict(headers)
        calls["payload"] = dict(payload)
        calls["timeout"] = timeout
        return json.dumps(
            {
                "model": model,
                "choices": [{"message": {"role": "assistant", "content": "pong"}}],
            }
        )

    return transport, calls


def error_transport(status: int | None, body: str = ""):
    def transport(url, headers, payload, timeout):
        raise ProviderTransportError("boom", status=status, body=body)

    return transport


class PresetTests(unittest.TestCase):
    def test_all_seven_presets_present_in_order(self) -> None:
        self.assertEqual(preset_ids(), EXPECTED_IDS)
        self.assertEqual(len(PROVIDER_PRESETS), 7)

    def test_preset_fields_complete(self) -> None:
        required = {
            "id",
            "label",
            "base_url",
            "auth",
            "docs",
            "default_models",
            "price",
        }
        for provider_id, preset in PROVIDER_PRESETS.items():
            with self.subTest(provider=provider_id):
                self.assertTrue(required.issubset(preset), f"缺字段: {required - set(preset)}")
                self.assertEqual(preset["id"], provider_id)
                self.assertTrue(preset["label"])
                self.assertIn(preset["auth"], ("bearer", "none"))
                self.assertEqual(set(preset["default_models"]), set(MODEL_SLOTS))
                self.assertEqual(
                    set(preset["price"]), {"price_in", "price_cached", "price_out"}
                )

    def test_non_custom_presets_have_base_url_and_models(self) -> None:
        for provider_id in EXPECTED_IDS:
            if provider_id == "custom":
                continue
            with self.subTest(provider=provider_id):
                preset = PROVIDER_PRESETS[provider_id]
                self.assertTrue(preset["base_url"].startswith("http"))
                for slot in MODEL_SLOTS:
                    self.assertTrue(preset["default_models"][slot].strip())
                self.assertTrue(preset["docs"])

    def test_custom_has_no_default_base_url_or_models(self) -> None:
        custom = PROVIDER_PRESETS["custom"]
        self.assertEqual(custom["base_url"], "")
        for slot in MODEL_SLOTS:
            self.assertEqual(custom["default_models"][slot], "")

    def test_ollama_needs_no_key(self) -> None:
        self.assertEqual(PROVIDER_PRESETS["ollama"]["auth"], "none")
        self.assertFalse(PROVIDER_PRESETS["ollama"]["requires_key"])

    def test_get_preset_returns_copy(self) -> None:
        preset = get_preset("deepseek")
        preset["base_url"] = "http://mutated"
        self.assertNotEqual(PROVIDER_PRESETS["deepseek"]["base_url"], "http://mutated")
        with self.assertRaises(ProviderConfigError):
            get_preset("no-such-provider")


class ProviderConfigTests(unittest.TestCase):
    def test_from_preset_fills_defaults(self) -> None:
        cfg = ProviderConfig.from_preset("deepseek").validate()
        self.assertEqual(cfg.base_url, "https://api.deepseek.com/v1")
        self.assertEqual(set(cfg.model_mapping), set(MODEL_SLOTS))
        self.assertEqual(cfg.auth, "bearer")

    def test_trailing_slash_is_normalized(self) -> None:
        cfg = ProviderConfig(provider_id="openai", base_url="https://api.openai.com/v1/")
        self.assertEqual(cfg.base_url, "https://api.openai.com/v1")
        cfg.validate()

    def test_custom_requires_base_url(self) -> None:
        cfg = ProviderConfig(provider_id="custom")
        with self.assertRaises(ProviderConfigError) as ctx:
            cfg.validate()
        self.assertIn("base_url", str(ctx.exception))

    def test_custom_with_base_url_and_models_ok(self) -> None:
        cfg = ProviderConfig(
            provider_id="custom",
            base_url="https://example.com/v1",
            model_mapping={slot: f"m-{slot}" for slot in MODEL_SLOTS},
        ).validate()
        self.assertEqual(cfg.model_mapping["voice"], "m-voice")

    def test_unknown_provider_rejected(self) -> None:
        with self.assertRaises(ProviderConfigError):
            ProviderConfig(provider_id="typo")

    def test_non_http_base_url_rejected(self) -> None:
        cfg = ProviderConfig(provider_id="openai", base_url="api.openai.com/v1")
        with self.assertRaises(ProviderConfigError) as ctx:
            cfg.validate()
        self.assertIn("http", str(ctx.exception))

    def test_price_keys_follow_v3_cost_schema(self) -> None:
        cfg = ProviderConfig.from_preset("openai")
        self.assertEqual(
            set(cfg.price), {"price_in", "price_cached", "price_out"}
        )

    def test_to_dict_excludes_api_key(self) -> None:
        cfg = ProviderConfig.from_preset("openai", api_key="sk-super-secret-value")
        dumped = json.dumps(cfg.to_dict(), ensure_ascii=False)
        self.assertNotIn("sk-super-secret-value", dumped)
        self.assertNotIn("api_key", dumped)

    def test_repr_hides_api_key(self) -> None:
        cfg = ProviderConfig.from_preset("openai", api_key="sk-super-secret-value")
        self.assertNotIn("sk-super-secret-value", repr(cfg))


class ValidateModelMappingTests(unittest.TestCase):
    def test_valid_mapping_is_stripped(self) -> None:
        cleaned = validate_model_mapping(
            {
                "voice": " strong-model ",
                "parse": "strong-model",
                "turn": "small-model",
                "judge": "small-model",
            }
        )
        self.assertEqual(cleaned["voice"], "strong-model")
        self.assertEqual(set(cleaned), set(MODEL_SLOTS))

    def test_missing_slot_rejected(self) -> None:
        with self.assertRaises(ProviderConfigError) as ctx:
            validate_model_mapping({"voice": "a", "parse": "b", "turn": "c"})
        self.assertIn("judge", str(ctx.exception))

    def test_empty_slot_rejected(self) -> None:
        with self.assertRaises(ProviderConfigError) as ctx:
            validate_model_mapping(
                {"voice": "a", "parse": "b", "turn": "  ", "judge": "d"}
            )
        self.assertIn("turn", str(ctx.exception))

    def test_unknown_slot_rejected(self) -> None:
        with self.assertRaises(ProviderConfigError) as ctx:
            validate_model_mapping(
                {
                    "voice": "a",
                    "parse": "b",
                    "turn": "c",
                    "judge": "d",
                    "extra": "e",
                }
            )
        self.assertIn("extra", str(ctx.exception))

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaises(ProviderConfigError):
            validate_model_mapping(["voice", "parse", "turn", "judge"])  # type: ignore[arg-type]


class NormalizeErrorTests(unittest.TestCase):
    def assert_info(self, status, body, code, keyword, retryable):
        info = normalize_error(status, body)
        self.assertEqual(info.code, code, f"status={status!r} body={body!r}")
        self.assertIn(keyword, info.message)
        self.assertTrue(info.action.strip(), "必须有下一步动作")
        self.assertEqual(info.retryable, retryable)
        return info

    def test_401_invalid_key(self) -> None:
        info = self.assert_info(401, '{"error":"invalid api key"}', "invalid_key", "key", False)
        self.assertIn("Settings", info.action)

    def test_403_forbidden(self) -> None:
        self.assert_info(403, "", "forbidden", "权限", False)

    def test_404_not_found(self) -> None:
        info = self.assert_info(404, "", "not_found", "模型名", False)
        self.assertIn("base_url", info.message)

    def test_429_rate_limited(self) -> None:
        info = self.assert_info(429, "", "rate_limited", "限流", True)
        self.assertIn("10 秒", info.action)

    def test_5xx_provider_error(self) -> None:
        for status in (500, 502, 503):
            with self.subTest(status=status):
                self.assert_info(status, "", "provider_error", "故障", True)

    def test_timeout_none_and_string(self) -> None:
        self.assert_info(None, "", "timeout", "网络", True)
        self.assert_info("timeout", "", "timeout", "网络", True)

    def test_json_parse(self) -> None:
        self.assert_info("json_parse", "", "json_parse", "JSON", False)

    def test_context_length_from_body(self) -> None:
        body = '{"error":{"code":"context_length_exceeded","message":"maximum context length is 8192"}}'
        info = self.assert_info(400, body, "context_length", "上下文", False)
        self.assertIn("长上下文", info.action)

    def test_context_length_status_413(self) -> None:
        self.assert_info(413, "payload too large", "context_length", "上下文", False)

    def test_generic_4xx(self) -> None:
        self.assert_info(418, "teapot", "bad_request", "拒绝", False)

    def test_unknown_string_status(self) -> None:
        info = normalize_error("weird")
        self.assertEqual(info.code, "unknown")
        self.assertTrue(info.action)

    def test_missing_key_and_invalid_config(self) -> None:
        self.assertEqual(normalize_error("missing_key").code, "missing_key")
        self.assertEqual(normalize_error("invalid_config").code, "invalid_config")

    def test_5xx_action_is_retry_guidance(self) -> None:
        info = normalize_error(503)
        self.assertIn("重试", info.action)


class TestConnectionTests(unittest.TestCase):
    def test_success_with_fake_transport(self) -> None:
        transport, calls = ok_transport("gpt-4o-mini")
        result = test_connection(
            "openai", model="gpt-4o-mini", api_key="sk-test-123", transport=transport
        )
        self.assertTrue(result["ok"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["model"], "gpt-4o-mini")
        self.assertIsInstance(result["latency_ms"], float)
        self.assertGreaterEqual(result["latency_ms"], 0.0)

        self.assertEqual(
            calls["url"], "https://api.openai.com/v1/chat/completions"
        )
        self.assertEqual(calls["headers"]["Authorization"], "Bearer sk-test-123")
        self.assertEqual(calls["payload"]["model"], "gpt-4o-mini")
        self.assertEqual(calls["payload"]["max_tokens"], 1)
        self.assertEqual(len(calls["payload"]["messages"]), 1)

    def test_default_model_uses_turn_slot(self) -> None:
        transport, calls = ok_transport()
        result = test_connection("openai", api_key="sk-test", transport=transport)
        self.assertTrue(result["ok"])
        self.assertEqual(calls["payload"]["model"], "gpt-4o-mini")

    def test_provider_config_object_accepted(self) -> None:
        cfg = ProviderConfig.from_preset("deepseek", api_key="sk-ds")
        transport, calls = ok_transport()
        result = test_connection(cfg, transport=transport)
        self.assertTrue(result["ok"])
        self.assertIn("api.deepseek.com", calls["url"])
        self.assertEqual(calls["headers"]["Authorization"], "Bearer sk-ds")

    def test_dict_provider_accepted(self) -> None:
        transport, _ = ok_transport()
        result = test_connection(
            {
                "provider_id": "custom",
                "base_url": "https://example.com/v1",
                "model_mapping": {slot: "m" for slot in MODEL_SLOTS},
            },
            model="m",
            api_key="sk-x",
            transport=transport,
        )
        self.assertTrue(result["ok"])

    def test_bytes_response_supported(self) -> None:
        def transport(url, headers, payload, timeout):
            return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

        result = test_connection("openai", api_key="sk", transport=transport)
        self.assertTrue(result["ok"])

    def test_401_returns_structured_error(self) -> None:
        result = test_connection(
            "openai",
            api_key="sk-bad",
            transport=error_transport(401, '{"error":"invalid key"}'),
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_key")
        self.assertIn("Settings", result["error"]["action"])
        self.assertFalse(result["error"]["retryable"])

    def test_429_returns_rate_limited(self) -> None:
        result = test_connection(
            "openai", api_key="sk", transport=error_transport(429, "slow down")
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "rate_limited")
        self.assertTrue(result["error"]["retryable"])

    def test_timeout_exception(self) -> None:
        def transport(url, headers, payload, timeout):
            raise TimeoutError("timed out")

        result = test_connection("openai", api_key="sk", transport=transport)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "timeout")

    def test_duck_typed_http_error(self) -> None:
        class FakeHTTPError(RuntimeError):
            status = 404
            body = "not found"

        def transport(url, headers, payload, timeout):
            raise FakeHTTPError("404")

        result = test_connection("openai", api_key="sk", transport=transport)
        self.assertEqual(result["error"]["code"], "not_found")

    def test_non_json_response(self) -> None:
        def transport(url, headers, payload, timeout):
            return "<html>gateway error</html>"

        result = test_connection("openai", api_key="sk", transport=transport)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "json_parse")

    def test_missing_choices(self) -> None:
        def transport(url, headers, payload, timeout):
            return json.dumps({"object": "list", "data": []})

        result = test_connection("openai", api_key="sk", transport=transport)
        self.assertEqual(result["error"]["code"], "json_parse")

    def test_missing_key_is_caught_before_network(self) -> None:
        called = []

        def transport(url, headers, payload, timeout):  # pragma: no cover
            called.append(1)
            return "{}"

        result = test_connection("openai", transport=transport)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "missing_key")
        self.assertEqual(called, [])

    def test_ollama_needs_no_key(self) -> None:
        transport, calls = ok_transport()
        result = test_connection("ollama", transport=transport)
        self.assertTrue(result["ok"])
        self.assertNotIn("Authorization", calls["headers"])
        self.assertTrue(calls["url"].startswith("http://127.0.0.1:11434/v1"))

    def test_custom_without_base_url_returns_invalid_config(self) -> None:
        result = test_connection("custom", model="m", api_key="sk", transport=ok_transport()[0])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_config")

    def test_invalid_provider_returns_invalid_config(self) -> None:
        result = test_connection("nope", api_key="sk", transport=ok_transport()[0])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_config")

    def test_result_has_exactly_four_keys(self) -> None:
        transport, _ = ok_transport()
        result = test_connection("openai", api_key="sk", transport=transport)
        self.assertEqual(set(result), {"ok", "latency_ms", "model", "error"})


if __name__ == "__main__":
    unittest.main()
