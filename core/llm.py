"""OpenAI 兼容 LLM 客户端（M1）。

约定：
- 只用标准库；POST `{base_url}/chat/completions`。
- API key 只从环境变量读取（`config.llm.api_key_env`），不写进配置或日志。
- `transport` 可注入：测试传 fake，构造后不会联网。
- JSON 解析失败先重试 1 次（附带纠正提示），仍失败抛 `LLMParseError`。
"""

from __future__ import annotations

import ast
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Sequence

# transport(url, headers, payload, timeout) -> 响应文本
Transport = Callable[[str, dict[str, str], dict[str, Any], float], str]


class LLMError(RuntimeError):
    """LLM 调用的基类错误。"""


class LLMHTTPError(LLMError):
    """HTTP / 网络层失败。"""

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


class LLMParseError(LLMError):
    """响应不是可解析的 JSON。"""


class LLMConfigError(LLMError):
    """客户端配置缺失。"""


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
        raise LLMHTTPError(
            f"HTTP {exc.code} {exc.reason}", status=exc.code, body=body
        ) from exc
    except urllib.error.URLError as exc:
        raise LLMHTTPError(f"连接失败: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMHTTPError(f"请求超时（{timeout}s）") from exc


class LLMClient:
    """最小可用的 OpenAI 兼容 chat 客户端。"""

    def __init__(
        self,
        base_url: str,
        model: str = "",
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        transport: Transport | None = None,
        temperature: float = 0.2,
        retry_delay: float = 0.5,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.transport: Transport = transport or _urllib_transport
        self.temperature = temperature
        self.retry_delay = max(0.0, float(retry_delay))
        self.last_usage: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        *,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        model_key: str = "model_voice",
    ) -> "LLMClient":
        """按 config.llm 构造；key 只从环境变量取。

        `model_key` 选择 `llm.<model_key>` 作为模型名（默认 model_voice，
        M3 解析用 model_parse）。缺失时回落到 model_voice。
        """
        llm = cfg.get("llm") if isinstance(cfg, Mapping) else None
        if not isinstance(llm, Mapping):
            raise LLMConfigError("config.llm 缺失")
        env = os.environ if environ is None else environ
        key_env = str(llm.get("api_key_env") or "OPENAI_API_KEY")
        api_key = env.get(key_env) or None
        model = str(llm.get(model_key) or llm.get("model_voice") or "")
        return cls(
            base_url=str(llm.get("base_url") or ""),
            model=model,
            api_key=api_key,
            timeout=float(llm.get("timeout", 60)),
            max_retries=int(llm.get("max_retries", 3)),
            transport=transport,
        )

    # ------------------------------------------------------------- 请求
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _retryable(exc: LLMHTTPError) -> bool:
        if exc.status is None:
            return True
        return exc.status == 429 or exc.status >= 500

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """发一轮 chat，返回 assistant 文本。"""
        if not self.base_url:
            raise LLMConfigError("llm.base_url 为空")
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": list(messages),
            "temperature": self.temperature if temperature is None else temperature,
        }
        headers = self._headers()
        attempts = self.max_retries + 1
        last_error: LLMHTTPError | None = None
        raw = ""
        for attempt in range(attempts):
            try:
                raw = self.transport(url, headers, payload, self.timeout)
                break
            except LLMHTTPError as exc:
                last_error = exc
                if not self._retryable(exc) or attempt == attempts - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = LLMHTTPError(f"连接失败: {exc}")
                if attempt == attempts - 1:
                    raise last_error from exc
            if self.retry_delay:
                time.sleep(min(self.retry_delay * (2**attempt), 5.0))
        else:  # pragma: no cover - 循环必然 break 或 raise
            raise last_error or LLMHTTPError("请求失败")

        return self._extract_content(raw)

    def _extract_content(self, raw: str | bytes) -> str:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        try:
            envelope = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise LLMParseError(f"响应不是 JSON: {raw[:200]!r}") from exc
        if not isinstance(envelope, Mapping):
            raise LLMParseError("响应顶层不是对象")
        self.last_usage = dict(envelope.get("usage") or {})
        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMParseError("响应缺少 choices")
        first = choices[0]
        message = first.get("message") if isinstance(first, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, list):  # 少数供应商返回分段 content
            parts = []
            for part in content:
                if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
            content = "".join(parts)
        if not isinstance(content, str) or not content.strip():
            raise LLMParseError("assistant content 为空")
        return content

    # --------------------------------------------------------- JSON 便捷
    def complete_json(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> Any:
        """要求模型输出 JSON；解析失败自动纠正重试 1 次。"""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        text = self.chat(messages, model=model, temperature=temperature)
        try:
            return parse_json_response(text)
        except LLMParseError as first:
            repair = messages + [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": (
                        "上一条输出不是合法 JSON。请只输出修正后的 JSON 对象，"
                        "不要解释、不要 Markdown 代码块、不要注释。"
                    ),
                },
            ]
            retried = self.chat(repair, model=model, temperature=temperature)
            try:
                return parse_json_response(retried)
            except LLMParseError as second:
                raise LLMParseError(
                    f"两次响应都无法解析为 JSON：{second}"
                ) from first


# ---------------------------------------------------------------- JSON 解析
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
_SINGLE_QUOTED = re.compile(r"'((?:[^'\\]|\\.)*)'")


def parse_json_response(text: str) -> Any:
    """五步解析：严格 → 代码块 → 括号配对 → 去尾逗号/单引号 → 抛错。"""
    if not isinstance(text, str) or not text.strip():
        raise LLMParseError("空响应")

    candidates = [text.strip()]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())

    # 1) 严格解析（原文本 / 代码块内容）。
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            pass

    # 2) 括号配对，只取最外层 JSON。
    for candidate in candidates:
        block = _extract_balanced(candidate)
        if not block:
            continue
        try:
            return json.loads(block)
        except (TypeError, json.JSONDecodeError):
            pass
        # 3) 去尾逗号 + 单引号转双引号。
        loosened = _loosen_json(block)
        if loosened != block:
            try:
                return json.loads(loosened)
            except (TypeError, json.JSONDecodeError):
                pass
        # 4) Python 字面量兜底（覆盖单引号 + 尾逗号）。
        try:
            value = ast.literal_eval(block)
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, (dict, list)):
            return value

    raise LLMParseError(f"无法从响应中解析 JSON：{text[:200]!r}")


def _extract_balanced(text: str) -> str | None:
    """找第一个 { 或 [，按配对返回到对应闭括号的子串。"""
    start = None
    for idx, char in enumerate(text):
        if char in "{[":
            start = idx
            break
    if start is None:
        return None

    stack: list[str] = []
    in_string: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == in_string:
                in_string = None
            continue
        if char in "\"'":
            in_string = char
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack:
                return None
            opener = stack.pop()
            if (opener, char) not in (("{", "}"), ("[", "]")):
                return None
            if not stack:
                return text[start : idx + 1]
    return None


def _loosen_json(text: str) -> str:
    text = _TRAILING_COMMA.sub(r"\1", text)
    # 把单引号字符串整体替换成合法的 JSON 双引号字符串。
    text = _SINGLE_QUOTED.sub(
        lambda match: json.dumps(match.group(1), ensure_ascii=False), text
    )
    return text
