"""成本估算：从 LLM 的 `usage` 计算 token 数与人民币成本。

约定（对应 `config.cost`）：

- 价格单位是「元 / 百万 token」：`price_in`（未命中缓存输入）、
  `price_cached`（命中缓存输入）、`price_out`（输出）。
- 兼容 OpenAI / DeepSeek 两种 usage 形状：
  - `prompt_tokens` / `completion_tokens`；
  - `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`；
  - `cached_tokens`（顶层或 `prompt_tokens_details.cached_tokens`）。
- 未知/非法字段按 0 处理，不抛错：成本守卫宁可少算，也不能因供应商多返回
  一个字段就打断舞台。

纯函数，不联网、不读配置。
"""

from __future__ import annotations

from typing import Any, Mapping

MILLION = 1_000_000.0
PRICE_KEYS = ("price_in", "price_cached", "price_out")


def _as_tokens(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if value <= 0:
        return 0
    return int(value)


def _as_price(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    value = float(value)
    return value if value > 0 else 0.0


def normalize_prices(prices: Mapping[str, Any] | None) -> dict[str, float]:
    """把价格表规整成三个非负 float；缺失/非法按 0。"""
    source = prices if isinstance(prices, Mapping) else {}
    return {key: _as_price(source.get(key)) for key in PRICE_KEYS}


def prices_configured(prices: Mapping[str, Any] | None) -> bool:
    """三个价格里是否至少有一个 > 0。"""
    return any(value > 0 for value in normalize_prices(prices).values())


def _prompt_parts(usage: Mapping[str, Any]) -> tuple[int, int, int]:
    """返回 (prompt_tokens, completion_tokens, cached_tokens)，全部非负。"""
    hit = _as_tokens(usage.get("prompt_cache_hit_tokens"))
    miss = _as_tokens(usage.get("prompt_cache_miss_tokens"))
    prompt = _as_tokens(usage.get("prompt_tokens"))
    if prompt == 0 and (
        "prompt_cache_hit_tokens" in usage or "prompt_cache_miss_tokens" in usage
    ):
        prompt = hit + miss

    if "prompt_cache_hit_tokens" in usage:
        cached = hit
    elif "cached_tokens" in usage:
        cached = _as_tokens(usage.get("cached_tokens"))
    else:
        details = usage.get("prompt_tokens_details")
        cached = (
            _as_tokens(details.get("cached_tokens"))
            if isinstance(details, Mapping)
            else 0
        )
    if prompt > 0:
        cached = min(cached, prompt)
    completion = _as_tokens(usage.get("completion_tokens"))
    return prompt, completion, cached


def usage_cost(
    usage: Mapping[str, Any] | None,
    prices: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """按一次调用（或累计）的 usage 计算 token 与成本。

    返回 `{prompt_tokens, completion_tokens, cached_tokens, cost_cny}`；
    `cost_cny` 单位为元，未配置价格时为 0。
    """
    source = usage if isinstance(usage, Mapping) else {}
    prompt, completion, cached = _prompt_parts(source)
    table = normalize_prices(prices)
    uncached = max(prompt - cached, 0)
    cost = (
        uncached * table["price_in"]
        + cached * table["price_cached"]
        + completion * table["price_out"]
    ) / MILLION
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "cost_cny": round(cost, 8),
    }
