"""M8 验收：FileSecretStore 读写 / 0600 权限 / 原子写 / redact。"""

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

from core.secrets import (
    REDACTED,
    FileSecretStore,
    KeyringSecretStore,
    SecretStoreError,
    redact,
    redact_mapping,
)


class TempDirTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.path = self.tmp / "secrets.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()


class FileSecretStoreTests(TempDirTest):
    def test_missing_file_is_empty_store(self) -> None:
        store = FileSecretStore(self.path)
        self.assertIsNone(store.get("openai"))
        self.assertEqual(store.names(), [])
        self.assertFalse(store.delete("openai"))
        self.assertFalse(self.path.exists())

    def test_set_get_roundtrip_persists_across_instances(self) -> None:
        FileSecretStore(self.path).set("provider:openai", "sk-abc123")
        self.assertEqual(FileSecretStore(self.path).get("provider:openai"), "sk-abc123")

    def test_values_are_trimmed(self) -> None:
        store = FileSecretStore(self.path)
        store.set("k", "  sk-abc\n")
        self.assertEqual(store.get("k"), "sk-abc")

    def test_overwrite_and_names(self) -> None:
        store = FileSecretStore(self.path)
        store.set("b", "1")
        store.set("a", "2")
        store.set("b", "3")
        self.assertEqual(store.names(), ["a", "b"])
        self.assertEqual(store.get("b"), "3")

    def test_delete(self) -> None:
        store = FileSecretStore(self.path)
        store.set("a", "1")
        self.assertTrue(store.delete("a"))
        self.assertFalse(store.delete("a"))
        self.assertIsNone(store.get("a"))
        self.assertEqual(store.names(), [])

    def test_empty_name_or_value_rejected(self) -> None:
        store = FileSecretStore(self.path)
        with self.assertRaises(SecretStoreError):
            store.set("", "x")
        with self.assertRaises(SecretStoreError):
            store.set("a", "   ")
        with self.assertRaises(SecretStoreError):
            store.get("")

    @unittest.skipUnless(os.name == "posix", "POSIX 权限位")
    def test_file_is_0600(self) -> None:
        store = FileSecretStore(self.path)
        store.set("k", "sk-secret")
        mode = stat.S_IMODE(self.path.stat().st_mode)
        self.assertEqual(oct(mode), "0o600")

    @unittest.skipUnless(os.name == "posix", "POSIX 权限位")
    def test_loose_permissions_are_repaired_on_read(self) -> None:
        store = FileSecretStore(self.path)
        store.set("k", "sk-secret")
        os.chmod(self.path, 0o644)
        self.assertEqual(store.get("k"), "sk-secret")
        self.assertEqual(oct(stat.S_IMODE(self.path.stat().st_mode)), "0o600")

    def test_atomic_write_leaves_no_temp_files(self) -> None:
        store = FileSecretStore(self.path)
        store.set("k", "v")
        leftovers = [p.name for p in self.tmp.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_corrupt_json_raises_and_preserves_file(self) -> None:
        self.path.write_text("{not json", encoding="utf-8")
        store = FileSecretStore(self.path)
        with self.assertRaises(SecretStoreError) as ctx:
            store.get("k")
        self.assertIn("JSON", str(ctx.exception))
        self.assertEqual(self.path.read_text(encoding="utf-8"), "{not json")

    def test_non_object_json_rejected(self) -> None:
        self.path.write_text('["a"]', encoding="utf-8")
        with self.assertRaises(SecretStoreError):
            FileSecretStore(self.path).names()

    def test_non_string_entry_rejected(self) -> None:
        self.path.write_text('{"k": 123}', encoding="utf-8")
        with self.assertRaises(SecretStoreError):
            FileSecretStore(self.path).get("k")

    def test_empty_file_is_empty_store(self) -> None:
        self.path.write_text("", encoding="utf-8")
        self.assertEqual(FileSecretStore(self.path).names(), [])

    def test_repr_never_contains_values(self) -> None:
        store = FileSecretStore(self.path)
        store.set("k", "sk-very-secret")
        text = repr(store)
        self.assertIn("FileSecretStore", text)
        self.assertNotIn("sk-very-secret", text)

    def test_creates_parent_directory(self) -> None:
        nested = self.tmp / "a" / "b" / "secrets.json"
        FileSecretStore(nested).set("k", "v")
        self.assertTrue(nested.exists())


class RedactTests(unittest.TestCase):
    def test_single_secret(self) -> None:
        text = "Authorization: Bearer sk-abc123 failed"
        self.assertEqual(
            redact(text, "sk-abc123"), f"Authorization: Bearer {REDACTED} failed"
        )

    def test_multiple_occurrences(self) -> None:
        self.assertEqual(redact("sk-1 sk-1", "sk-1"), f"{REDACTED} {REDACTED}")

    def test_multiple_secrets_longest_first(self) -> None:
        text = "keys: sk-abc sk-abcdef"
        result = redact(text, ["sk-abc", "sk-abcdef"])
        self.assertNotIn("sk-abc", result)
        self.assertNotIn("sk-abcdef", result)
        self.assertEqual(result, f"keys: {REDACTED} {REDACTED}")

    def test_empty_secret_is_noop(self) -> None:
        self.assertEqual(redact("plain text", ""), "plain text")
        self.assertEqual(redact("plain text", None), "plain text")

    def test_non_string_text(self) -> None:
        self.assertEqual(redact(123, "x"), "123")

    def test_redact_mapping(self) -> None:
        result = redact_mapping({"key": "sk-abc", "n": 1}, "sk-abc")
        self.assertEqual(result, {"key": REDACTED, "n": 1})

    def test_redact_json_text(self) -> None:
        payload = json.dumps({"api_key": "sk-abc", "model": "gpt-4o"})
        cleaned = redact(payload, "sk-abc")
        self.assertNotIn("sk-abc", cleaned)
        self.assertEqual(json.loads(cleaned)["api_key"], REDACTED)


class KeyringPlaceholderTests(unittest.TestCase):
    def test_placeholder_raises_clear_error(self) -> None:
        with self.assertRaises(NotImplementedError) as ctx:
            KeyringSecretStore()
        self.assertIn("FileSecretStore", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
