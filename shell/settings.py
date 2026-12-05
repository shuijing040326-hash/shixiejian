"""应用设置（M8 应用层，非密钥）。

与 `core.config` 的分工：
- `config.json` 是开发者/CLI 的底层配置；本文件是给应用外壳（Settings 页）用的独立设置。
- 这里**绝不存 API key**（key 走 `core.secrets`），保存前会拒绝任何密钥字段。
- 文件：`<data_dir>/app_settings.json`，原子写，权限 0600。
- 只用标准库；不修改 core.config。
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from core.provider import (
    MODEL_SLOTS,
    PRICE_KEYS,
    PROVIDER_PRESETS,
    ProviderConfig,
    ProviderConfigError,
    validate_model_mapping,
)

SETTINGS_FILENAME = "app_settings.json"
DEFAULT_DATA_DIR = Path.home() / ".shixiejian"
THEMES: tuple[str, ...] = ("system", "light", "dark")
DEFAULT_THEME = "system"
DEFAULT_LANGUAGE = "zh-CN"

# 这些键一旦出现在设置文件里，说明有人把密钥写错了地方。
_SECRET_KEY_MARKERS = ("api_key", "apikey", "secret", "token", "password", "access_key")

_FIELDS = (
    "data_dir",
    "provider_id",
    "base_url",
    "model_mapping",
    "price_overrides",
    "theme",
    "language",
)


class SettingsError(ValueError):
    """应用设置不合法（目录不可写、provider 未知、映射缺项、含密钥等）。"""


def settings_path(data_dir: str | os.PathLike[str]) -> Path:
    """数据目录内的设置文件路径。"""
    return Path(data_dir).expanduser() / SETTINGS_FILENAME


@dataclass
class AppSettings:
    """Settings 页持久化的全部内容（不含 key）。"""

    data_dir: str = ""
    provider_id: str = "openai"
    base_url: str = ""
    model_mapping: dict[str, str] = field(default_factory=dict)
    price_overrides: dict[str, float] = field(default_factory=dict)
    theme: str = DEFAULT_THEME
    language: str = DEFAULT_LANGUAGE

    def __post_init__(self) -> None:
        if not self.data_dir:
            self.data_dir = str(DEFAULT_DATA_DIR)
        if not self.provider_id:
            self.provider_id = "openai"
        preset = PROVIDER_PRESETS.get(self.provider_id)
        if preset is not None:
            if not self.base_url:
                self.base_url = preset["base_url"]
            if not self.model_mapping:
                self.model_mapping = dict(preset["default_models"])

    # ------------------------------------------------------------ 构造
    @classmethod
    def default(cls, data_dir: str | os.PathLike[str] | None = None) -> "AppSettings":
        """开箱默认值：OpenAI 预设 + 它的四个默认模型。"""
        return cls(data_dir=str(data_dir) if data_dir else "")

    @classmethod
    def load(
        cls,
        data_dir: str | os.PathLike[str] | None = None,
        *,
        path: str | os.PathLike[str] | None = None,
    ) -> "AppSettings":
        """从 `<data_dir>/app_settings.json` 读取；不存在则返回默认值。

        读取时只校验结构，不要求目录可写（只读介质也能打开设置）。
        """
        base_dir = Path(data_dir).expanduser() if data_dir else DEFAULT_DATA_DIR
        target = Path(path).expanduser() if path else settings_path(base_dir)
        if not target.exists():
            return cls.default(base_dir)

        try:
            raw = target.read_text(encoding="utf-8")
        except OSError as exc:
            raise SettingsError(f"无法读取设置文件 {target}: {exc}") from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SettingsError(f"设置文件不是合法 JSON（{target}）: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise SettingsError(f"设置文件顶层必须是对象（{target}）")

        cls._reject_secret_fields(parsed)

        unknown = sorted(set(parsed) - set(_FIELDS))
        if unknown:
            raise SettingsError(f"设置文件包含未知字段：{', '.join(unknown)}")

        payload: dict[str, Any] = {}
        for name in _FIELDS:
            if name in parsed:
                payload[name] = parsed[name]
        settings = cls(**payload)
        settings.validate(check_writable=False)
        return settings

    # ------------------------------------------------------------ 校验
    def validate(self, *, check_writable: bool = True) -> "AppSettings":
        """校验 provider / base_url / 四模型映射 / 价格 / 外观 / 数据目录。"""
        if not isinstance(self.provider_id, str) or self.provider_id not in PROVIDER_PRESETS:
            raise SettingsError(
                f"未知 provider：{self.provider_id!r}；可选：{', '.join(PROVIDER_PRESETS)}"
            )

        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise SettingsError("base_url 不能为空：从预设选一个，或填自定义 OpenAI 兼容地址")
        base_url = self.base_url.strip().rstrip("/")
        if not base_url.lower().startswith(("http://", "https://")):
            raise SettingsError(f"base_url 必须以 http:// 或 https:// 开头（当前：{self.base_url!r}）")
        self.base_url = base_url

        try:
            self.model_mapping = validate_model_mapping(self.model_mapping)
        except ProviderConfigError as exc:
            raise SettingsError(str(exc)) from exc

        self.price_overrides = self._validate_prices(self.price_overrides)

        if self.theme not in THEMES:
            raise SettingsError(f"theme 只支持 {', '.join(THEMES)}（当前：{self.theme!r}）")
        if not isinstance(self.language, str) or not self.language.strip():
            raise SettingsError("language 不能为空（默认 zh-CN）")

        self.data_dir = self._validate_data_dir(self.data_dir, check_writable=check_writable)
        return self

    @staticmethod
    def _validate_prices(prices: Mapping[str, Any] | None) -> dict[str, float]:
        if prices is None:
            return {}
        if not isinstance(prices, Mapping):
            raise SettingsError("price_overrides 必须是对象（price_in/price_cached/price_out）")
        unknown = sorted(set(prices) - set(PRICE_KEYS))
        if unknown:
            raise SettingsError(
                f"price_overrides 含未知键：{', '.join(unknown)}；只允许 {', '.join(PRICE_KEYS)}"
            )
        cleaned: dict[str, float] = {}
        for key, value in prices.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SettingsError(f"price_overrides.{key} 必须是数字")
            if value < 0:
                raise SettingsError(f"price_overrides.{key} 不能为负")
            cleaned[key] = float(value)
        return cleaned

    @staticmethod
    def _validate_data_dir(data_dir: str | os.PathLike[str], *, check_writable: bool) -> str:
        if not isinstance(data_dir, (str, os.PathLike)) or not str(data_dir).strip():
            raise SettingsError("data_dir 不能为空")
        path = Path(data_dir).expanduser()
        try:
            path = path.resolve()
        except OSError:
            path = path.absolute()
        if path.exists() and not path.is_dir():
            raise SettingsError(f"data_dir 不是目录：{path}")
        if check_writable:
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise SettingsError(f"data_dir 不可写（无法创建）：{path}: {exc}") from exc
            probe = None
            try:
                fd, probe_name = tempfile.mkstemp(dir=str(path), prefix=".write-test-")
                probe = Path(probe_name)
                os.close(fd)
            except OSError as exc:
                raise SettingsError(f"data_dir 不可写：{path}: {exc}") from exc
            finally:
                if probe is not None:
                    try:
                        probe.unlink()
                    except OSError:  # pragma: no cover
                        pass
        return str(path)

    @staticmethod
    def _reject_secret_fields(payload: Mapping[str, Any]) -> None:
        offending = []
        for key in payload:
            lowered = str(key).lower()
            if any(marker in lowered for marker in _SECRET_KEY_MARKERS):
                offending.append(str(key))
        if offending:
            raise SettingsError(
                "app_settings.json 不能存 API key："
                f"{', '.join(offending)}；请用 core.secrets 的 SecretStore 保存。"
            )

    # ------------------------------------------------------------ 保存
    @property
    def path(self) -> Path:
        return settings_path(self.data_dir)

    def to_dict(self) -> dict[str, Any]:
        """导出可持久化字段；结构上不存在密钥字段。"""
        return {
            "data_dir": self.data_dir,
            "provider_id": self.provider_id,
            "base_url": self.base_url,
            "model_mapping": {slot: self.model_mapping.get(slot, "") for slot in MODEL_SLOTS},
            "price_overrides": dict(sorted(self.price_overrides.items())),
            "theme": self.theme,
            "language": self.language,
        }

    def save(self, *, path: str | os.PathLike[str] | None = None) -> Path:
        """校验后原子写入设置文件（0600），返回写入路径。"""
        self.validate(check_writable=True)
        target = Path(path).expanduser() if path else self.path
        parent = target.parent
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SettingsError(f"无法创建设置目录 {parent}: {exc}") from exc

        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=str(parent), prefix=".settings-", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:  # pragma: no cover
                pass
            os.replace(tmp_path, target)
        except OSError as exc:
            raise SettingsError(f"无法写入设置文件 {target}: {exc}") from exc
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:  # pragma: no cover
                    pass
        return target

    # ------------------------------------------------------------ 桥接
    def provider_config(self, api_key: str | None = None) -> ProviderConfig:
        """转成 core.provider.ProviderConfig，供连接测试/客户端使用。"""
        return ProviderConfig(
            provider_id=self.provider_id,
            base_url=self.base_url,
            model_mapping=dict(self.model_mapping),
            api_key=api_key,
        ).validate()
