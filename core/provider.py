"""Provider 预设、连接测试与错误归一化（M8 应用层）。

边界：
- 只做 provider 相关的纯逻辑：预设、模型映射校验、最小连接测试、错误翻译。
- 不读写 config.json / app_settings.json，不存 API key（key 由 `core.secrets` 管）。
- 只用标准库；测试注入 fake transport，绝不联网。

错误文案原则：说明「发生了什么」+「下一步做什么」，不只给错误码（v3.1 §C.3 / §H）。
"""

from __future__ import annotations

import copy
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

# 与 core.llm.Transport 保持同一签名：(url, headers, payload, timeout) -> 响应文本
Transport = Callable[[str, dict[str, str], dict[str, Any], float], str]

MODEL_SLOTS: tuple[str, ...] = ("voice", "parse", "turn", "judge")
MODEL_SLOT_LABELS: dict[str, str] = {
    "voice": "Voice 提取（P0）",
    "parse": "章纲解析（P1）",
    "turn": "单轮生成（P2）",
    "judge": "判定（P3）",
}
AUTH_MODES: tuple[str, ...] = ("bearer", "none")
PRICE_KEYS: tuple[str, ...] = ("price_in", "price_cached", "price_out")

# 价格默认值：元 / 百万 token，仅作开箱估算，用户可在 Settings 覆盖（v3.1 §E.3）。
PRICE_NOTE = "默认价格为粗略估算，按 provider 官方价自行覆盖"


class ProviderConfigError(ValueError):
    """provider 配置或模型映射不合法。"""


class ProviderTransportError(RuntimeError):
    """transport 层失败（HTTP 状态或网络）。status 为 None 表示网络/超时。"""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


# ---------------------------------------------------------------- 预设
# 每个预设：id / label / base_url / auth / requires_key / models_source / docs /
#           default_models{voice,parse,turn,judge} / price{price_in,price_cached,price_out}
PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "id": "openai",
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "auth": "bearer",
        "requires_key": True,
        "models_source": "static",
        "docs": "https://platform.openai.com/docs/api-reference",
        "default_models": {
            "voice": "gpt-4o",
            "parse": "gpt-4o",
            "turn": "gpt-4o-mini",
            "judge": "gpt-4o-mini",
        },
        "price": {"price_in": 18.0, "price_cached": 4.5, "price_out": 72.0},
    },
    "deepseek": {
        "id": "deepseek",
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "auth": "bearer",
        "requires_key": True,
        "models_source": "static",
        "docs": "https://api-docs.deepseek.com/",
        "default_models": {
            "voice": "deepseek-reasoner",
            "parse": "deepseek-chat",
            "turn": "deepseek-chat",
            "judge": "deepseek-chat",
        },
        "price": {"price_in": 2.0, "price_cached": 0.5, "price_out": 8.0},
    },
    "moonshot": {
        "id": "moonshot",
        "label": "Moonshot / Kimi",
        "base_url": "https://api.moonshot.cn/v1",
        "auth": "bearer",
        "requires_key": True,
        "models_source": "static",
        "docs": "https://platform.moonshot.cn/docs",
        "default_models": {
            "voice": "moonshot-v1-32k",
            "parse": "moonshot-v1-32k",
            "turn": "moonshot-v1-8k",
            "judge": "moonshot-v1-8k",
        },
        "price": {"price_in": 12.0, "price_cached": 3.0, "price_out": 12.0},
    },
    "zhipu": {
        "id": "zhipu",
        "label": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "auth": "bearer",
        "requires_key": True,
        "models_source": "static",
        "docs": "https://open.bigmodel.cn/dev/api",
        "default_models": {
            "voice": "glm-4-plus",
            "parse": "glm-4-plus",
            "turn": "glm-4-flash",
            "judge": "glm-4-flash",
        },
        "price": {"price_in": 50.0, "price_cached": 50.0, "price_out": 50.0},
    },
    "qwen": {
        "id": "qwen",
        "label": "通义 Qwen / DashScope",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "auth": "bearer",
        "requires_key": True,
        "models_source": "static",
        "docs": "https://help.aliyun.com/zh/model-studio/",
        "default_models": {
            "voice": "qwen-max",
            "parse": "qwen-max",
            "turn": "qwen-turbo",
            "judge": "qwen-turbo",
        },
        "price": {"price_in": 20.0, "price_cached": 4.0, "price_out": 60.0},
    },
    "ollama": {
        "id": "ollama",
        "label": "Ollama（本地）",
        "base_url": "http://127.0.0.1:11434/v1",
        "auth": "none",
        "requires_key": False,
        "models_source": "api",
        "docs": "https://ollama.com/",
        "default_models": {
            "voice": "qwen2.5:14b",
            "parse": "qwen2.5:14b",
            "turn": "qwen2.5:7b",
            "judge": "qwen2.5:7b",
        },
        "price": {"price_in": 0.0, "price_cached": 0.0, "price_out": 0.0},
    },
    "custom": {
        "id": "custom",
        "label": "自定义（OpenAI 兼容）",
        "base_url": "",
        "auth": "bearer",
        "requires_key": True,
        "models_source": "static",
        "docs": "",
        "default_models": {"voice": "", "parse": "", "turn": "", "judge": ""},
        "price": {"price_in": 0.0, "price_cached": 0.0, "price_out": 0.0},
    },
}


def preset_ids() -> tuple[str, ...]:
    """按展示顺序返回所有预设 id。"""
    return tuple(PROVIDER_PRESETS)


def get_preset(provider_id: str) -> dict[str, Any]:
    """返回预设深拷贝；未知 id 抛 ProviderConfigError。"""
    preset = PROVIDER_PRESETS.get(provider_id)
    if preset is None:
        raise ProviderConfigError(
            f"未知 provider：{provider_id!r}；可选：{', '.join(preset_ids())}"
        )
    return copy.deepcopy(preset)


# ---------------------------------------------------------------- 配置
@dataclass
class ProviderConfig:
    """一个 provider 的运行时配置（不含明文 key 的持久化）。

    api_key 只允许内存传递，repr 中被隐藏；to_dict() 不导出。
    """

    provider_id: str
    base_url: str = ""
    auth: str = "bearer"
    model_mapping: dict[str, str] = field(default_factory=dict)
    price: dict[str, float] = field(default_factory=dict)
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        preset = PROVIDER_PRESETS.get(self.provider_id)
        if preset is None:
            raise ProviderConfigError(
                f"未知 provider：{self.provider_id!r}；可选：{', '.join(preset_ids())}"
            )
        if not self.base_url:
            self.base_url = preset["base_url"]
        if not self.auth:
            self.auth = preset["auth"]
        if not self.model_mapping:
            self.model_mapping = dict(preset["default_models"])
        if not self.price:
            self.price = dict(preset["price"])
        if isinstance(self.base_url, str):
            self.base_url = self.base_url.strip().rstrip("/")

    # ------------------------------------------------------------ 构造
    @classmethod
    def from_preset(
        cls,
        provider_id: str,
        *,
        base_url: str | None = None,
        model_mapping: Mapping[str, str] | None = None,
        api_key: str | None = None,
    ) -> "ProviderConfig":
        preset = get_preset(provider_id)
        return cls(
            provider_id=provider_id,
            base_url=(base_url if base_url is not None else preset["base_url"]),
            auth=preset["auth"],
            model_mapping=dict(model_mapping) if model_mapping else dict(preset["default_models"]),
            price=dict(preset["price"]),
            api_key=api_key,
        )

    # ------------------------------------------------------------ 校验
    def validate(self) -> "ProviderConfig":
        """校验 base_url / 鉴权 / 模型四件套；返回自身便于链式调用。"""
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ProviderConfigError(
                "base_url 必填：填 provider 的 OpenAI 兼容地址，例如 https://api.deepseek.com/v1"
            )
        if not re.match(r"^https?://", self.base_url, re.IGNORECASE):
            raise ProviderConfigError(
                f"base_url 必须以 http:// 或 https:// 开头（当前：{self.base_url!r}）"
            )
        if self.auth not in AUTH_MODES:
            raise ProviderConfigError(
                f"auth 只支持 {', '.join(AUTH_MODES)}（当前：{self.auth!r}）"
            )
        if self.provider_id == "custom" and not self.base_url.strip():
            raise ProviderConfigError("自定义 provider 必须填 base_url")
        self.model_mapping = validate_model_mapping(self.model_mapping)
        return self

    @property
    def requires_key(self) -> bool:
        preset = PROVIDER_PRESETS.get(self.provider_id) or {}
        return bool(preset.get("requires_key", True))

    def to_dict(self) -> dict[str, Any]:
        """导出可持久化字段；绝不包含 api_key。"""
        return {
            "provider_id": self.provider_id,
            "base_url": self.base_url,
            "auth": self.auth,
            "model_mapping": dict(self.model_mapping),
            "price": dict(self.price),
        }


def validate_model_mapping(mapping: Mapping[str, Any]) -> dict[str, str]:
    """校验四个模型槽位：必须齐全、非空；未知键直接拒绝。"""
    if not isinstance(mapping, Mapping):
        raise ProviderConfigError("model_mapping 必须是对象（voice/parse/turn/judge）")

    unknown = sorted(set(mapping) - set(MODEL_SLOTS))
    if unknown:
        raise ProviderConfigError(
            f"未知的模型槽位：{', '.join(unknown)}；只允许 {', '.join(MODEL_SLOTS)}"
        )

    missing: list[str] = []
    cleaned: dict[str, str] = {}
    for slot in MODEL_SLOTS:
        value = mapping.get(slot)
        if not isinstance(value, str) or not value.strip():
            missing.append(slot)
        else:
            cleaned[slot] = value.strip()
    if missing:
        labels = "、".join(f"{slot}（{MODEL_SLOT_LABELS[slot]}）" for slot in missing)
        raise ProviderConfigError(f"模型映射不完整或为空：{labels}")
    return cleaned


# ---------------------------------------------------------------- 错误归一化
@dataclass(frozen=True)
class ProviderErrorInfo:
    """一条可展示给用户的 provider 错误。"""

    code: str
    message: str
    action: str
    retryable: bool = False
    status: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "action": self.action,
            "retryable": self.retryable,
            "status": self.status,
        }

    def __str__(self) -> str:
        return f"{self.message}；{self.action}"


_CONTEXT_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
    "prompt is too long",
    "input is too long",
    "reduce the length",
)
_JSON_MARKERS = ("json", "response_format", "json_object")
_RATE_MARKERS = ("rate limit", "rate_limit", "too many requests", "quota exceeded")


def normalize_error(status: int | str | None, body: Any = "") -> ProviderErrorInfo:
    """把 HTTP 状态 / transport 异常 / 解析失败翻译成中文提示 + 下一步动作。

    status 可以是 HTTP 码、None（网络/超时），或 "timeout" / "json_parse" /
    "context_length" / "invalid_config" 这类内部错误码。
    """
    text = body if isinstance(body, str) else json.dumps(body or "", ensure_ascii=False)
    lowered = text.lower()

    # 1) 内部错误码优先
    if isinstance(status, str):
        code = status.strip().lower().replace("-", "_")
        known = _INTERNAL_ERRORS.get(code)
        if known is not None:
            return known
        return ProviderErrorInfo(
            code="unknown",
            message=f"未知错误：{status}",
            action="复制这条信息到诊断里；先换一个 provider 或模型确认是不是单点问题。",
            status=None,
        )

    # 2) 响应体里能识别的具体原因（400/413/422 常见）
    if any(marker in lowered for marker in _CONTEXT_MARKERS):
        return _with_status(_ERR_CONTEXT, status)
    if status in (400, 413, 422) and any(marker in lowered for marker in _JSON_MARKERS):
        return _with_status(_ERR_JSON, status)
    if status == 429 or any(marker in lowered for marker in _RATE_MARKERS):
        return _with_status(_ERR_RATE, status)

    # 3) 按状态码
    if status is None:
        return _ERR_TIMEOUT
    if status == 401:
        return _ERR_401
    if status == 403:
        return _ERR_403
    if status == 404:
        return _ERR_404
    if status == 408:
        return _with_status(_ERR_TIMEOUT, status)
    if status == 413:
        return _with_status(_ERR_CONTEXT, status)
    if 500 <= int(status) <= 599:
        return _with_status(_ERR_5XX, status)
    if 400 <= int(status) <= 499:
        return _with_status(_ERR_4XX, status)
    return _with_status(_ERR_UNKNOWN, status)


def _with_status(info: ProviderErrorInfo, status: int | None) -> ProviderErrorInfo:
    if info.status == status:
        return info
    return ProviderErrorInfo(
        code=info.code,
        message=info.message,
        action=info.action,
        retryable=info.retryable,
        status=status,
    )


_ERR_401 = ProviderErrorInfo(
    code="invalid_key",
    message="API key 无效或已过期",
    action="打开 Settings 重新粘贴 key（注意别带空格/换行），保存后再点「测试连接」。",
    retryable=False,
    status=401,
)
_ERR_403 = ProviderErrorInfo(
    code="forbidden",
    message="这个 key 没有该模型的权限",
    action="到 provider 控制台为该 key 开通该模型，或换一个已开通的模型。",
    retryable=False,
    status=403,
)
_ERR_404 = ProviderErrorInfo(
    code="not_found",
    message="base_url 或模型名不对",
    action="检查 base_url 是否按预设填写（一般以 /v1 结尾），并确认模型名存在于 provider 的模型列表。",
    retryable=False,
    status=404,
)
_ERR_RATE = ProviderErrorInfo(
    code="rate_limited",
    message="触发限流",
    action="等 10 秒再试；还不行就换模型，或在 provider 控制台提升配额。",
    retryable=True,
    status=429,
)
_ERR_5XX = ProviderErrorInfo(
    code="provider_error",
    message="provider 服务故障",
    action="稍后重试；持续失败请看 provider 状态页，或临时换一个 provider。",
    retryable=True,
    status=None,
)
_ERR_TIMEOUT = ProviderErrorInfo(
    code="timeout",
    message="网络或代理问题，请求没有完成",
    action="检查网络/代理；把 timeout 调大；用 Ollama 时确认本地服务已启动。",
    retryable=True,
    status=None,
)
_ERR_JSON = ProviderErrorInfo(
    code="json_parse",
    message="模型不支持或没有按要求输出 JSON",
    action="换一个支持 JSON 输出的模型，或在请求里开启 JSON mode 后重试。",
    retryable=False,
    status=None,
)
_ERR_CONTEXT = ProviderErrorInfo(
    code="context_length",
    message="上下文超限",
    action="减少输入（拆章、缩短章纲/示例），或换一个长上下文模型。",
    retryable=False,
    status=None,
)
_ERR_4XX = ProviderErrorInfo(
    code="bad_request",
    message="请求被 provider 拒绝（参数或模型名不对）",
    action="检查模型名和参数；若模型不支持 JSON，换模型或开启 JSON mode。",
    retryable=False,
    status=None,
)
_ERR_UNKNOWN = ProviderErrorInfo(
    code="unknown",
    message="请求失败，provider 返回了未识别的结果",
    action="重试一次；仍失败就复制这段信息，换 provider/模型排查。",
    retryable=True,
    status=None,
)

_INTERNAL_ERRORS: dict[str, ProviderErrorInfo] = {
    "timeout": _ERR_TIMEOUT,
    "network": _ERR_TIMEOUT,
    "json_parse": _ERR_JSON,
    "context_length": _ERR_CONTEXT,
    "invalid_config": ProviderErrorInfo(
        code="invalid_config",
        message="provider 配置不完整",
        action="在 Settings 里补全 base_url 和四个模型名后再测试。",
        retryable=False,
        status=None,
    ),
    "missing_key": ProviderErrorInfo(
        code="missing_key",
        message="还没有填 API key",
        action="在 Settings 粘贴该 provider 的 key；Ollama 本地模型不需要 key。",
        retryable=False,
        status=None,
    ),
}


# ---------------------------------------------------------------- 连接测试
def _urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> str:
    """默认 transport：真实 HTTP POST（测试不会走到这里）。"""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover - 响应体不可读
            body = ""
        raise ProviderTransportError(
            f"HTTP {exc.code} {exc.reason}", status=exc.code, body=body
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderTransportError(f"连接失败: {exc}", status=None, body=str(exc)) from exc


def test_connection(
    provider: str | ProviderConfig | Mapping[str, Any],
    model: str | None = None,
    api_key: str | None = None,
    transport: Transport | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """发一条最小 chat 请求，返回 {ok, latency_ms, model, error}。

    - provider 可以是预设 id、ProviderConfig 或同名字典。
    - model 省略时取 model_mapping["turn"]（便宜/快），再退到 voice。
    - transport 省略时才走真实网络；测试必须注入 fake。
    - 任何失败都返回结构化 error（code/message/action/retryable/status），不抛异常。
    """
    started = time.perf_counter()
    effective_model = (model or "").strip()

    try:
        cfg = _coerce_provider(provider)
        if not effective_model:
            effective_model = (
                cfg.model_mapping.get("turn")
                or cfg.model_mapping.get("voice")
                or ""
            ).strip()
        cfg.validate()
        if not effective_model:
            raise ProviderConfigError("模型名为空：先选一个模型再测试")
    except ProviderConfigError as exc:
        return _result_failure(
            started, effective_model, normalize_error("invalid_config", str(exc))
        )

    key = (api_key or cfg.api_key or "").strip()
    if cfg.auth == "bearer" and not key and cfg.requires_key:
        return _result_failure(
            started, effective_model, _INTERNAL_ERRORS["missing_key"]
        )

    url = f"{cfg.base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload: dict[str, Any] = {
        "model": effective_model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "temperature": 0,
    }

    runner = transport or _urllib_transport
    try:
        raw = runner(url, headers, payload, float(timeout))
    except ProviderTransportError as exc:
        info = normalize_error(exc.status, exc.body or str(exc))
        return _result_failure(started, effective_model, info)
    except TimeoutError as exc:
        return _result_failure(started, effective_model, normalize_error("timeout", str(exc)))
    except Exception as exc:  # 兼容 core.llm.LLMHTTPError 等鸭子类型异常
        status = getattr(exc, "status", None)
        body = getattr(exc, "body", None) or str(exc)
        return _result_failure(started, effective_model, normalize_error(status, body))

    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    try:
        envelope = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return _result_failure(started, effective_model, normalize_error("json_parse", text[:200]))

    if not isinstance(envelope, Mapping):
        return _result_failure(started, effective_model, normalize_error("json_parse", "响应顶层不是对象"))
    choices = envelope.get("choices")
    if not isinstance(choices, list) or not choices:
        body_error = envelope.get("error")
        if body_error:
            return _result_failure(
                started,
                effective_model,
                normalize_error(None if not isinstance(body_error, Mapping) else 400,
                                json.dumps(body_error, ensure_ascii=False)),
            )
        return _result_failure(started, effective_model, normalize_error("json_parse", "响应缺少 choices"))

    echo = envelope.get("model") or effective_model
    return {
        "ok": True,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "model": str(echo),
        "error": None,
    }


def _coerce_provider(provider: str | ProviderConfig | Mapping[str, Any]) -> ProviderConfig:
    if isinstance(provider, ProviderConfig):
        return provider
    if isinstance(provider, str):
        return ProviderConfig.from_preset(provider)
    if isinstance(provider, Mapping):
        provider_id = str(provider.get("provider_id") or provider.get("id") or "")
        if not provider_id:
            raise ProviderConfigError("provider 配置缺少 provider_id")
        mapping = provider.get("model_mapping") or provider.get("default_models") or {}
        return ProviderConfig(
            provider_id=provider_id,
            base_url=str(provider.get("base_url") or ""),
            auth=str(provider.get("auth") or ""),
            model_mapping=dict(mapping) if isinstance(mapping, Mapping) else {},
            price=dict(provider.get("price") or {}),
        )
    raise ProviderConfigError(f"provider 必须是预设 id、ProviderConfig 或字典（当前：{type(provider).__name__}）")


def _result_failure(
    started: float,
    model: str,
    info: ProviderErrorInfo,
) -> dict[str, Any]:
    return {
        "ok": False,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "model": model,
        "error": info.as_dict(),
    }
