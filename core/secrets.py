"""API key 存储（M8 应用层）。

策略（v3.1 §C.4）：
- 优先 OS keychain；M8 先交付 0600 JSON 文件，keyring 版本留接口占位。
- 文件原子写（同目录临时文件 + os.replace），权限 0600。
- key 不进 repr、不进日志；导出/错误信息统一走 `redact()`。
- 只用标准库。
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

DEFAULT_SECRETS_FILENAME = "secrets.json"
REDACTED = "***"


class SecretStoreError(RuntimeError):
    """密钥存储读写失败（文件损坏、权限不足、名称非法）。"""


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise SecretStoreError("密钥名称不能为空")
    cleaned = name.strip()
    if any(ch in cleaned for ch in "\r\n\t\x00"):
        raise SecretStoreError(f"密钥名称包含非法字符：{cleaned!r}")
    return cleaned


class SecretStore:
    """密钥存储接口；实现只需覆盖 get/set/delete/names。"""

    def get(self, name: str) -> str | None:  # pragma: no cover - 接口
        raise NotImplementedError

    def set(self, name: str, value: str) -> None:  # pragma: no cover - 接口
        raise NotImplementedError

    def delete(self, name: str) -> bool:  # pragma: no cover - 接口
        raise NotImplementedError

    def names(self) -> list[str]:  # pragma: no cover - 接口
        raise NotImplementedError


class FileSecretStore(SecretStore):
    """`~/.shixiejian/secrets.json` 风格的本地文件存储。

    结构：{"provider:openai": "sk-...", ...}
    - set/delete 立即落盘；写入使用 0600 临时文件 + os.replace。
    - 文件不存在 → 空存储；JSON 损坏 → SecretStoreError（不静默覆盖用户数据）。
    """

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_SECRETS_FILENAME) -> None:
        self.path = Path(path).expanduser()

    # ------------------------------------------------------------ 公开 API
    def get(self, name: str) -> str | None:
        return self._read().get(_validate_name(name))

    def set(self, name: str, value: str) -> None:
        key = _validate_name(name)
        if not isinstance(value, str) or not value.strip():
            raise SecretStoreError(f"密钥 {key!r} 的值不能为空")
        data = self._read()
        data[key] = value.strip()
        self._write(data)

    def delete(self, name: str) -> bool:
        key = _validate_name(name)
        data = self._read()
        if key not in data:
            return False
        del data[key]
        self._write(data)
        return True

    def names(self) -> list[str]:
        """返回已存储的名称（绝不含值），按字母序。"""
        return sorted(self._read())

    def exists(self, name: str) -> bool:
        return _validate_name(name) in self._read()

    def __repr__(self) -> str:
        # 不读取文件内容，避免 repr/日志里出现任何值。
        return f"FileSecretStore(path={str(self.path)!r})"

    # ------------------------------------------------------------ 内部
    def _read(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SecretStoreError(f"无法读取密钥文件 {self.path}: {exc}") from exc
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SecretStoreError(
                f"密钥文件不是合法 JSON（{self.path}）；请修复或备份后删除：{exc}"
            ) from exc
        if not isinstance(parsed, Mapping):
            raise SecretStoreError(f"密钥文件顶层必须是对象（{self.path}）")

        data: dict[str, str] = {}
        for key, value in parsed.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise SecretStoreError(
                    f"密钥文件条目必须是字符串键值（{self.path}，问题键：{key!r}）"
                )
            data[key] = value
        self._harden_permissions()
        return data

    def _write(self, data: Mapping[str, str]) -> None:
        parent = self.path.parent
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SecretStoreError(f"无法创建密钥目录 {parent}: {exc}") from exc
        try:
            os.chmod(parent, 0o700)
        except OSError:  # pragma: no cover - 非 POSIX 或权限不足时忽略
            pass

        fd, tmp_name = tempfile.mkstemp(
            dir=str(parent), prefix=".secrets-", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(dict(sorted(data.items())), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:  # pragma: no cover
                pass
            os.replace(tmp_path, self.path)
        except OSError as exc:
            raise SecretStoreError(f"无法写入密钥文件 {self.path}: {exc}") from exc
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:  # pragma: no cover
                    pass

    def _harden_permissions(self) -> None:
        """发现文件权限过宽时收紧到 0600（best effort，仅 POSIX）。"""
        if os.name != "posix":
            return
        try:
            mode = stat.S_IMODE(self.path.stat().st_mode)
            if mode & 0o077:
                os.chmod(self.path, 0o600)
        except OSError:  # pragma: no cover
            pass


class KeyringSecretStore(SecretStore):
    """OS keychain 版本占位（v3.1 §C.4 优先项）。

    M8 不引入第三方依赖，因此这里只保留接口形状；真正启用需要安装 `keyring`
    并为 Windows Credential Manager / macOS Keychain / Linux Secret Service 做适配。
    """

    def __init__(self, service: str = "shixiejian") -> None:
        raise NotImplementedError(
            "KeyringSecretStore 尚未启用：当前版本请使用 FileSecretStore（0600 文件）。"
            "启用 OS keychain 需要额外安装 keyring 依赖。"
        )


def redact(text: str, secret: str | Iterable[str] | None) -> str:
    """把文本中的密钥替换为 `***`；空值原样返回。

    secret 可以是单个字符串或一组字符串（导出前把所有 key 都过一遍）。
    """
    if text is None:
        return ""
    result = str(text)
    if not secret:
        return result

    secrets: list[str]
    if isinstance(secret, str):
        secrets = [secret]
    else:
        secrets = [item for item in secret if isinstance(item, str)]

    # 长的先替换，避免一个 key 是另一个的前缀时留下残片。
    for item in sorted({s for s in secrets if s}, key=len, reverse=True):
        result = result.replace(item, REDACTED)
    return result


def redact_mapping(mapping: Mapping[str, object], secret: str | Iterable[str] | None) -> dict[str, object]:
    """对字典的值做 redact（浅层），用于日志/诊断输出。"""
    return {
        str(key): redact(value, secret) if isinstance(value, str) else value
        for key, value in mapping.items()
    }
