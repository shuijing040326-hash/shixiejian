"""成本估算与舞台预算配置测试（离线）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from core import config as config_module
from core import cost as cost_module

PRICES = {"price_in": 1.0, "price_cached": 0.5, "price_out": 2.0}


class UsageCostTests(unittest.TestCase):
    def test_openai_style_prompt_and_completion(self) -> None:
        result = cost_module.usage_cost(
            {"prompt_tokens": 1000, "completion_tokens": 500}, PRICES
        )
        self.assertEqual(result["prompt_tokens"], 1000)
        self.assertEqual(result["completion_tokens"], 500)
        self.assertEqual(result["cached_tokens"], 0)
        self.assertAlmostEqual(result["cost_cny"], 0.002, places=8)

    def test_deepseek_cache_hit_and_miss(self) -> None:
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "prompt_cache_hit_tokens": 200,
            "prompt_cache_miss_tokens": 800,
        }
        result = cost_module.usage_cost(usage, PRICES)
        self.assertEqual(result["cached_tokens"], 200)
        self.assertAlmostEqual(result["cost_cny"], 0.0019, places=8)

    def test_hit_miss_without_prompt_total(self) -> None:
        usage = {
            "prompt_cache_hit_tokens": 200,
            "prompt_cache_miss_tokens": 800,
            "completion_tokens": 500,
        }
        result = cost_module.usage_cost(usage, PRICES)
        self.assertEqual(result["prompt_tokens"], 1000)
        self.assertAlmostEqual(result["cost_cny"], 0.0019, places=8)

    def test_top_level_cached_tokens(self) -> None:
        usage = {"prompt_tokens": 1000, "cached_tokens": 300, "completion_tokens": 0}
        result = cost_module.usage_cost(usage, PRICES)
        self.assertEqual(result["cached_tokens"], 300)
        self.assertAlmostEqual(result["cost_cny"], 0.00085, places=8)

    def test_prompt_tokens_details_cached_tokens(self) -> None:
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 400},
        }
        result = cost_module.usage_cost(usage, PRICES)
        self.assertEqual(result["cached_tokens"], 400)
        expected = (600 * 1.0 + 400 * 0.5 + 100 * 2.0) / 1_000_000
        self.assertAlmostEqual(result["cost_cny"], expected, places=8)

    def test_cached_tokens_clamped_to_prompt(self) -> None:
        usage = {"prompt_tokens": 100, "cached_tokens": 500}
        result = cost_module.usage_cost(usage, PRICES)
        self.assertEqual(result["cached_tokens"], 100)
        self.assertAlmostEqual(result["cost_cny"], 0.00005, places=8)

    def test_zero_prices_mean_zero_cost(self) -> None:
        usage = {"prompt_tokens": 1000, "completion_tokens": 500}
        result = cost_module.usage_cost(usage, {})
        self.assertEqual(result["prompt_tokens"], 1000)
        self.assertEqual(result["completion_tokens"], 500)
        self.assertEqual(result["cost_cny"], 0.0)

    def test_unknown_and_invalid_fields_are_zero(self) -> None:
        usage = {
            "prompt_tokens": "not-a-number",
            "completion_tokens": None,
            "mystery_tokens": 999,
            "prompt_cache_hit_tokens": True,
        }
        result = cost_module.usage_cost(usage, PRICES)
        self.assertEqual(
            result,
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_cny": 0.0,
            },
        )

    def test_none_usage_and_negative_values(self) -> None:
        self.assertEqual(cost_module.usage_cost(None, PRICES)["cost_cny"], 0.0)
        result = cost_module.usage_cost(
            {"prompt_tokens": -5, "completion_tokens": -1}, PRICES
        )
        self.assertEqual(result["prompt_tokens"], 0)
        self.assertEqual(result["completion_tokens"], 0)
        self.assertEqual(result["cost_cny"], 0.0)

    def test_prices_configured(self) -> None:
        self.assertFalse(cost_module.prices_configured({}))
        self.assertFalse(
            cost_module.prices_configured(
                {"price_in": 0, "price_cached": 0.0, "price_out": 0}
            )
        )
        self.assertTrue(cost_module.prices_configured({"price_out": 1.5}))
        self.assertTrue(
            cost_module.prices_configured(
                {"price_in": "x", "price_cached": -1, "price_out": 0.01}
            )
        )


class StageBudgetConfigTests(unittest.TestCase):
    def test_stage_budget_defaults_when_config_lacks_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"rules": {"max_turns": 6}}), encoding="utf-8")
            cfg = config_module.load_config(path)
        self.assertEqual(cfg["budget"]["max_calls_per_stage"], 60)
        self.assertEqual(cfg["budget"]["max_cost_per_stage"], 1.0)

    def test_stage_budget_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps({"budget": {"max_calls_per_stage": 3, "max_cost_per_stage": 0.5}}),
                encoding="utf-8",
            )
            cfg = config_module.load_config(path)
        self.assertEqual(cfg["budget"]["max_calls_per_stage"], 3)
        self.assertEqual(cfg["budget"]["max_cost_per_stage"], 0.5)

    def test_negative_stage_budget_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps({"budget": {"max_calls_per_stage": -1}}), encoding="utf-8"
            )
            with self.assertRaises(config_module.ConfigError):
                config_module.load_config(path)


if __name__ == "__main__":
    unittest.main()
