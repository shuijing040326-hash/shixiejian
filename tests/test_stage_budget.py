"""v4 舞台预算守卫测试：调用数 / 成本上限 / 角色等待不计调用。

全部离线：P2/P3 都是 fake，不联网。
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from apps.shixiejian import stage
from test_stage import FakeLLM, StageTestBase, p2_payload, p3

USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 500,
    "prompt_cache_hit_tokens": 200,
    "prompt_cache_miss_tokens": 800,
}
PRICES = {"price_in": 1.0, "price_cached": 0.5, "price_out": 2.0}
PER_CALL = 0.0019  # (800*1 + 200*0.5 + 500*2) / 1e6


class StageBudgetTestBase(StageTestBase):
    def cfg_with_prices(self) -> dict[str, Any]:
        cfg = copy.deepcopy(self.cfg)
        cfg["rules"]["threshold"] = 0.0  # 每题都有人行动，调用数可预测
        cfg["cost"].update(PRICES)
        return cfg

    def fake_llm(self) -> Any:
        return FakeLLM(default=p2_payload(), usage=USAGE)

    def fake_judge(self) -> Any:
        return FakeLLM(default=p3("continue"), usage=USAGE)


class StageBudgetAccumulationTests(StageBudgetTestBase):
    def test_four_rounds_accumulate_calls_and_cost(self) -> None:
        summary = self.start(
            4,
            config=self.cfg_with_prices(),
            llm=self.fake_llm(),
            judge_llm=self.fake_judge(),
        )
        self.assertEqual(summary["status"], "running")
        self.assertEqual(summary["turns_run"], 4)
        # 4 次 P2 + 每 2 轮 1 次 P3 = 6 次调用。
        self.assertEqual(summary["budget"]["calls_run"], 6)
        self.assertEqual(summary["budget"]["max_calls"], 60)
        self.assertAlmostEqual(summary["budget"]["cost_cny"], 6 * PER_CALL, places=8)
        self.assertTrue(summary["budget"]["prices_configured"])

        take = self.store.get_take(summary["take_id"])
        self.assertEqual(take.params["calls_run"], 6)
        self.assertAlmostEqual(take.params["cost_cny"], 6 * PER_CALL, places=8)
        self.assertEqual(take.params["max_calls"], 60)
        self.assertEqual(take.params["max_cost"], 1.0)

    def test_get_stage_and_list_stage_include_budget(self) -> None:
        cfg = self.cfg_with_prices()
        summary = self.start(
            2, config=cfg, llm=self.fake_llm(), judge_llm=self.fake_judge()
        )
        detail = stage.get_stage(summary["take_id"], db_path=self.db_path, config=cfg)
        self.assertEqual(detail["budget"]["calls_run"], 3)  # 2 P2 + 1 P3
        self.assertTrue(detail["budget"]["prices_configured"])

        listed = stage.list_stages(
            int(self.project.id), db_path=self.db_path, config=cfg
        )
        row = next(
            item for item in listed["stages"] if item["take_id"] == summary["take_id"]
        )
        self.assertEqual(row["budget"]["calls_run"], 3)
        self.assertEqual(row["budget"]["max_calls"], 60)

    def test_unconfigured_prices_report_false(self) -> None:
        cfg = self.cfg_with_prices()
        for key in ("price_in", "price_cached", "price_out"):
            cfg["cost"][key] = 0.0
        summary = self.start(
            2, config=cfg, llm=self.fake_llm(), judge_llm=self.fake_judge()
        )
        self.assertFalse(summary["budget"]["prices_configured"])
        self.assertEqual(summary["budget"]["cost_cny"], 0.0)
        self.assertEqual(summary["budget"]["calls_run"], 3)


class StageMaxCallsTests(StageBudgetTestBase):
    def test_max_calls_triggers_budget_exceeded(self) -> None:
        summary = self.start(
            10,
            config=self.cfg_with_prices(),
            llm=self.fake_llm(),
            judge_llm=self.fake_judge(),
            max_calls=2,
            max_cost=100.0,
        )
        self.assertEqual(summary["status"], "budget_exceeded")
        self.assertEqual(summary["budget"]["calls_run"], 2)
        self.assertEqual(summary["budget"]["max_calls"], 2)
        self.assertFalse(summary["waiting_for_user"])
        self.assertEqual(summary["turns_run"], 2)

        take = self.store.get_take(summary["take_id"])
        self.assertEqual(take.status, "budget_exceeded")
        self.assertEqual(take.params["calls_run"], 2)
        self.assertEqual(take.params["max_calls"], 2)

    def test_continue_rejects_budget_exceeded(self) -> None:
        summary = self.start(
            10,
            config=self.cfg_with_prices(),
            llm=self.fake_llm(),
            judge_llm=self.fake_judge(),
            max_calls=1,
            max_cost=100.0,
        )
        self.assertEqual(summary["status"], "budget_exceeded")
        with self.assertRaises(stage.StageError) as ctx:
            stage.continue_stage(
                summary["take_id"],
                max_turns=2,
                db_path=self.db_path,
                llm=self.fake_llm(),
                judge_llm=self.fake_judge(),
                config=self.cfg_with_prices(),
            )
        self.assertIn("预算", str(ctx.exception))
        self.assertIn("开新 session", str(ctx.exception))


class StageMaxCostTests(StageBudgetTestBase):
    def test_max_cost_triggers_budget_exceeded(self) -> None:
        summary = self.start(
            10,
            config=self.cfg_with_prices(),
            llm=self.fake_llm(),
            judge_llm=self.fake_judge(),
            max_calls=100,
            max_cost=0.001,
        )
        self.assertEqual(summary["status"], "budget_exceeded")
        self.assertEqual(summary["budget"]["calls_run"], 1)
        self.assertAlmostEqual(summary["budget"]["cost_cny"], PER_CALL, places=8)
        self.assertFalse(summary["waiting_for_user"])
        take = self.store.get_take(summary["take_id"])
        self.assertEqual(take.status, "budget_exceeded")


class StageCharacterBudgetTests(StageBudgetTestBase):
    def test_waiting_for_user_does_not_count_as_call(self) -> None:
        # 把聚焦角色改成附身角色，保证第一轮就轮到用户。
        with self.store.transaction():
            self.store.update_beat(int(self.beat.id), focus="喜子哥")
        cfg = self.cfg_with_prices()
        summary = stage.start_character_stage(
            int(self.beat.id),
            int(self.chars["喜子哥"].id),
            max_turns=5,
            db_path=self.db_path,
            llm=self.fake_llm(),
            judge_llm=self.fake_judge(),
            config=cfg,
            max_calls=10,
            max_cost=1.0,
        )
        self.assertEqual(summary["mode"], "character")
        self.assertTrue(summary["waiting_for_user"])
        self.assertEqual(summary["turns_run"], 0)
        self.assertEqual(summary["budget"]["calls_run"], 0)
        self.assertEqual(summary["budget"]["cost_cny"], 0.0)
        self.assertEqual(summary["budget"]["max_calls"], 10)
        take = self.store.get_take(summary["take_id"])
        self.assertEqual(take.status, "running")
        self.assertEqual(take.params["calls_run"], 0)


if __name__ == "__main__":
    unittest.main()
