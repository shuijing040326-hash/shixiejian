"""配置加载（M0）。

规则：
- 默认读取仓库根目录的 config.json；不存在则按默认值生成。
- 优先使用 SHIXIEJIAN_CONFIG 环境变量指定的路径。
- 采用 deep merge：用户只写想改的字段，其余保留默认。
- config.json 不得存明文 API key，只存环境变量名（llm.api_key_env）。
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILENAME = "config.json"
CONFIG_ENV = "SHIXIEJIAN_CONFIG"


class ConfigError(ValueError):
    """配置缺失、格式错误或包含明文密钥。"""


DEFAULT_CONFIG: dict[str, Any] = {
    "llm": {
        "base_url": "https://api.example.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "model_voice": "strong-model",
        "model_parse": "strong-model",
        "model_turn": "small-model",
        "model_judge": "small-model",
        "timeout": 60,
        "max_retries": 3,
    },
    "voice": {
        "min_examples": 3,
        "min_anti_voice": 2,
        "sample_lines": 3,
        "max_calibration_rounds": 3,
        "line_max": 50,
        "narration_max": 100,
        "narration_per_dialogue": 0.5,
    },
    "rules": {
        "max_turns": 8,
        "judge_every": 2,
        "max_repeat": 2,
        "focus_max_repeat": 4,
        "threshold": 0.6,
        "max_rollback": 3,
        "max_interventions": 2,
        "takes_per_beat": 3,
    },
    "budget": {
        "max_calls_per_chapter": 200,
        "max_cost_per_chapter": 3.0,
        "max_calls_per_stage": 60,
        "max_cost_per_stage": 1.0,
    },
    "paths": {
        "db": "data/app.db",
        "exports": "data/exports",
        "backups": "data/backups",
        "prompts": "prompts",
        "failed": "data/failed",
    },
    "cost": {"price_in": 0.0, "price_cached": 0.0, "price_out": 0.0},
}


def default_config() -> dict[str, Any]:
    """返回一份默认配置的深拷贝。"""
    return copy.deepcopy(DEFAULT_CONFIG)


def config_path(path: str | os.PathLike[str] | None = None) -> Path:
    """解析配置文件路径：显式参数 > SHIXIEJIAN_CONFIG > 仓库根 config.json。"""
    if path is not None:
        return Path(path).expanduser().resolve()
    env_path = os.environ.get(CONFIG_ENV)
    if env_path:
        return Path(env_path).expanduser().resolve()
    return REPO_ROOT / CONFIG_FILENAME


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并字典；列表和标量直接替换。"""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """加载并校验配置；文件不存在时按默认值生成。"""
    target = config_path(path)
    data: dict[str, Any] = {}

    if target.exists():
        try:
            raw = target.read_text(encoding="utf-8")
        except OSError as exc:  # pragma: no cover - IO 环境问题
            raise ConfigError(f"无法读取配置文件 {target}: {exc}") from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"配置文件不是合法 JSON（{target}）: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ConfigError(f"配置文件顶层必须是对象（{target}）")
        data = parsed
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    merged = deep_merge(DEFAULT_CONFIG, data)
    validate_config(merged)
    return merged


def resolve_path(
    cfg: dict[str, Any],
    name: str,
    path: str | os.PathLike[str] | None = None,
) -> Path:
    """把 paths.<name> 解析为绝对路径，相对路径以配置文件所在目录为基准。"""
    value = cfg["paths"][name]
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate
    return (config_path(path).parent / candidate).resolve()


def _require_dict(cfg: dict[str, Any], section: str) -> dict[str, Any]:
    value = cfg.get(section)
    if not isinstance(value, dict):
        raise ConfigError(f"配置缺少对象字段 {section}")
    return value


def _require_number(section: dict[str, Any], section_name: str, key: str,
                    minimum: float | None = None,
                    maximum: float | None = None) -> None:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{section_name}.{key} 必须是数字")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{section_name}.{key} 不能小于 {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{section_name}.{key} 不能大于 {maximum}")


def _require_string(section: dict[str, Any], section_name: str, key: str,
                    allow_empty: bool = True) -> None:
    value = section.get(key)
    if not isinstance(value, str):
        raise ConfigError(f"{section_name}.{key} 必须是字符串")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{section_name}.{key} 不能为空")


def validate_config(cfg: dict[str, Any]) -> None:
    """校验配置结构与数值范围。"""
    for name in ("llm", "voice", "rules", "budget", "paths", "cost"):
        _require_dict(cfg, name)

    llm = cfg["llm"]
    _require_string(llm, "llm", "api_key_env", allow_empty=False)
    _require_string(llm, "llm", "base_url")
    for model_key in ("model_voice", "model_parse", "model_turn", "model_judge"):
        _require_string(llm, "llm", model_key)
    _require_number(llm, "llm", "timeout", minimum=1)
    _require_number(llm, "llm", "max_retries", minimum=0)

    # 不存明文 key：只允许 api_key_env；其他疑似 key 字段只要非空就拒绝。
    for key, value in llm.items():
        if key == "api_key_env":
            continue
        if not isinstance(value, str) or not value.strip():
            continue
        lowered = key.lower()
        if lowered == "api_key" or lowered.endswith("_key") or lowered in ("key", "token", "secret"):
            raise ConfigError(
                f"config.json 不得存明文 API key（llm.{key}）；请改用 llm.api_key_env 指向环境变量"
            )

    voice = cfg["voice"]
    _require_number(voice, "voice", "min_examples", minimum=1)
    _require_number(voice, "voice", "min_anti_voice", minimum=1)
    _require_number(voice, "voice", "sample_lines", minimum=1)
    _require_number(voice, "voice", "max_calibration_rounds", minimum=1)
    _require_number(voice, "voice", "line_max", minimum=1)
    _require_number(voice, "voice", "narration_max", minimum=1)
    _require_number(voice, "voice", "narration_per_dialogue", minimum=0)

    rules = cfg["rules"]
    _require_number(rules, "rules", "max_turns", minimum=1)
    _require_number(rules, "rules", "judge_every", minimum=1)
    _require_number(rules, "rules", "max_repeat", minimum=1)
    _require_number(rules, "rules", "focus_max_repeat", minimum=1)
    _require_number(rules, "rules", "threshold", minimum=0, maximum=1)
    _require_number(rules, "rules", "max_rollback", minimum=0)
    _require_number(rules, "rules", "max_interventions", minimum=0)
    _require_number(rules, "rules", "takes_per_beat", minimum=1)

    budget = cfg["budget"]
    _require_number(budget, "budget", "max_calls_per_chapter", minimum=0)
    _require_number(budget, "budget", "max_cost_per_chapter", minimum=0)
    _require_number(budget, "budget", "max_calls_per_stage", minimum=0)
    _require_number(budget, "budget", "max_cost_per_stage", minimum=0)

    paths = cfg["paths"]
    for key in ("db", "exports", "backups", "prompts", "failed"):
        _require_string(paths, "paths", key, allow_empty=False)

    cost = cfg["cost"]
    for key in ("price_in", "price_cached", "price_out"):
        _require_number(cost, "cost", key, minimum=0)
