"""M0 验收测试：迁移 / config / parse / store / CLI。"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from apps.shixiejian.parse_chapter import build_placeholder_beat, parse_chapter
from core import config as config_module
from core import db as db_module
from core.config import ConfigError
from core.models import (
    Beat,
    Character,
    Knowledge,
    Line,
    Project,
    Take,
    Turn,
    ValidationError,
    VoiceProfile,
)
from core.store import Store, StoreError

FIXTURE = SOURCE / "tests" / "fixtures" / "ch03.md"


class TempDirTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()


class MigrationTests(TempDirTest):
    def test_migration_creates_eight_tables_and_indexes(self) -> None:
        db_path = self.tmp / "app.db"
        conn = db_module.open_db(db_path)
        try:
            tables = set(db_module.table_names(conn))
            self.assertEqual(tables, set(db_module.TABLE_NAMES))
            self.assertEqual(len(tables), 8)
            self.assertEqual(db_module.user_version(conn), db_module.SCHEMA_VERSION)
            self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)

            indexes = set(db_module.index_names(conn))
            for name in db_module.INDEX_NAMES:
                self.assertIn(name, indexes)

            # 所有表都有 created_at
            for table in db_module.TABLE_NAMES:
                columns = {
                    row["name"]
                    for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                self.assertIn("created_at", columns, table)
        finally:
            conn.close()

    def test_migrate_is_idempotent(self) -> None:
        db_path = self.tmp / "app.db"
        conn = db_module.open_db(db_path)
        conn.close()
        conn = db_module.open_db(db_path)
        try:
            self.assertEqual(len(db_module.table_names(conn)), 8)
            self.assertEqual(db_module.user_version(conn), 1)
        finally:
            conn.close()


class ConfigTests(TempDirTest):
    def test_missing_config_is_generated_from_defaults(self) -> None:
        cfg_path = self.tmp / "cfg" / "config.json"
        cfg = config_module.load_config(cfg_path)
        self.assertTrue(cfg_path.exists())
        self.assertEqual(cfg["rules"]["max_turns"], 8)
        self.assertEqual(cfg["voice"]["line_max"], 50)
        self.assertEqual(cfg["paths"]["db"], "data/app.db")
        self.assertNotIn("api_key", cfg["llm"])
        self.assertEqual(cfg["llm"]["api_key_env"], "OPENAI_API_KEY")
        disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(disk, cfg)

    def test_deep_merge_keeps_defaults(self) -> None:
        cfg_path = self.tmp / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": {"timeout": 9},
                    "rules": {"threshold": 0.75},
                    "custom": {"x": 1},
                }
            ),
            encoding="utf-8",
        )
        cfg = config_module.load_config(cfg_path)
        self.assertEqual(cfg["llm"]["timeout"], 9)
        self.assertEqual(cfg["llm"]["model_turn"], "small-model")
        self.assertEqual(cfg["rules"]["threshold"], 0.75)
        self.assertEqual(cfg["rules"]["max_turns"], 8)
        self.assertEqual(cfg["custom"], {"x": 1})

    def test_env_override(self) -> None:
        cfg_path = self.tmp / "env" / "config.json"
        with mock.patch.dict(os.environ, {config_module.CONFIG_ENV: str(cfg_path)}):
            self.assertEqual(config_module.config_path(), cfg_path.resolve())
            cfg = config_module.load_config()
        self.assertEqual(cfg["budget"]["max_calls_per_chapter"], 200)

    def test_plaintext_api_key_rejected(self) -> None:
        cfg_path = self.tmp / "config.json"
        cfg_path.write_text(
            json.dumps({"llm": {"api_key": "sk-should-not-be-here"}}),
            encoding="utf-8",
        )
        with self.assertRaises(ConfigError):
            config_module.load_config(cfg_path)

    def test_invalid_threshold_rejected(self) -> None:
        cfg_path = self.tmp / "config.json"
        cfg_path.write_text(json.dumps({"rules": {"threshold": 2}}), encoding="utf-8")
        with self.assertRaises(ConfigError):
            config_module.load_config(cfg_path)

    def test_resolve_path_relative_to_config(self) -> None:
        cfg_path = self.tmp / "nested" / "config.json"
        cfg = config_module.load_config(cfg_path)
        self.assertEqual(
            config_module.resolve_path(cfg, "db", cfg_path),
            (cfg_path.parent / "data" / "app.db").resolve(),
        )


class ParseTests(TempDirTest):
    def test_parse_creates_project_and_placeholder_beat(self) -> None:
        db_path = self.tmp / "app.db"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary = parse_chapter(FIXTURE, "test", db_path)
        output = buf.getvalue()
        self.assertIn("beat:", output)
        self.assertIn("status=parsed", output)
        self.assertTrue(summary["project_created"])
        self.assertEqual(summary["characters_created"], 2)

        conn = db_module.open_db(db_path)
        try:
            store = Store(conn)
            projects = store.list_projects()
            self.assertEqual(len(projects), 1)
            self.assertEqual(projects[0].title, "test")
            beats = store.list_beats(projects[0].id)
            self.assertEqual(len(beats), 1)
            beat = beats[0]
            self.assertEqual(beat.seq, 1)
            self.assertEqual(beat.status, "parsed")
            self.assertEqual(len(beat.hard), 1)
            self.assertGreaterEqual(len(beat.present), 2)
            self.assertGreaterEqual(len(beat.info_gap), 2)
            self.assertEqual(beat.parse_meta["mode"], "placeholder")
            characters = store.list_characters(projects[0].id)
            names = {c.name for c in characters}
            self.assertTrue({"角色A", "角色B"} <= names)
            for item in beat.present:
                self.assertIn(item["name"], names)
            beat.validate()
        finally:
            conn.close()

    def test_parse_twice_reuses_project_and_appends_seq(self) -> None:
        db_path = self.tmp / "app.db"
        with contextlib.redirect_stdout(io.StringIO()):
            parse_chapter(FIXTURE, "test", db_path)
            parse_chapter(FIXTURE, "test", db_path)
        conn = db_module.open_db(db_path)
        try:
            store = Store(conn)
            projects = store.list_projects()
            self.assertEqual(len(projects), 1)
            beats = store.list_beats(projects[0].id)
            self.assertEqual([b.seq for b in beats], [1, 2])
        finally:
            conn.close()

    def test_overlong_outline_rejected(self) -> None:
        big = self.tmp / "big.md"
        big.write_text("字" * 3001, encoding="utf-8")
        with self.assertRaises(ValueError):
            with contextlib.redirect_stdout(io.StringIO()):
                parse_chapter(big, "test", self.tmp / "app.db")


class StoreTests(TempDirTest):
    def setUp(self) -> None:
        super().setUp()
        self.conn = db_module.open_db(self.tmp / "app.db")
        self.store = Store(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        super().tearDown()

    def test_project_character_crud(self) -> None:
        project = self.store.create_project(Project(title="书", genre="仙侠"))
        self.assertIsNotNone(project.id)
        self.assertEqual(self.store.get_project(project.id).title, "书")
        self.assertEqual(self.store.get_project_by_title("书").id, project.id)

        updated = self.store.update_project(project.id, genre="喜剧", style={"x": 1})
        self.assertEqual(updated.genre, "喜剧")
        self.assertEqual(updated.style, {"x": 1})

        character = self.store.create_character(
            Character(project_id=project.id, name="甲", role="主角", persona="谨慎")
        )
        self.assertEqual(self.store.list_characters(project.id)[0].name, "甲")
        self.assertEqual(
            self.store.get_character_by_name(project.id, "甲").id, character.id  # type: ignore[union-attr]
        )
        changed = self.store.update_character(character.id, persona="更谨慎")
        self.assertEqual(changed.persona, "更谨慎")

        with self.assertRaises(StoreError):
            self.store.create_character(Character(project_id=project.id, name="甲"))

    def test_beat_take_turn_line_knowledge_roundtrip(self) -> None:
        project = self.store.create_project(Project(title="书"))
        character = self.store.create_character(
            Character(project_id=project.id, name="甲", role="主角")
        )
        beat = build_placeholder_beat(project.id, 1, "章纲", "ch.md")  # type: ignore[arg-type]
        beat = self.store.create_beat(beat)
        self.assertEqual(self.store.next_beat_seq(project.id), 2)  # type: ignore[arg-type]
        self.assertEqual(self.store.list_beats(project.id)[0].id, beat.id)

        edited = self.store.update_beat(beat.id, status="edited")
        self.assertEqual(edited.status, "edited")

        voice = self.store.create_voice_profile(
            VoiceProfile(project_id=project.id, version=1)
        )
        self.assertEqual(voice.status, "draft")
        self.assertEqual(len(self.store.list_voice_profiles(project.id)), 1)  # type: ignore[arg-type]

        take = self.store.create_take(Take(beat_id=beat.id))
        self.assertEqual(take.take_index, 1)
        self.assertEqual(self.store.next_take_index(beat.id), 2)  # type: ignore[arg-type]
        self.assertEqual(self.store.list_takes(beat.id)[0].id, take.id)

        turn = self.store.create_turn(
            Turn(
                take_id=take.id,
                idx=1,
                speaker_id=character.id,
                action="点头",
                line="走吧",
                narration="他把伞往她那边偏了偏。",
            )
        )
        self.assertEqual(self.store.list_turns(take.id)[0].line, "走吧")  # type: ignore[arg-type]
        turn = self.store.update_turn(turn.id, verdict="pass")
        self.assertEqual(turn.verdict, "pass")

        line = self.store.create_line(
            Line(
                take_id=take.id,
                turn_id=turn.id,
                type="dialogue",
                who="甲",
                text="走吧",
            )
        )
        self.assertFalse(line.used)
        self.assertEqual(self.store.list_lines(take.id, only_used=True), [])  # type: ignore[arg-type]
        line = self.store.update_line(line.id, used=True)
        self.assertTrue(line.used)
        self.assertEqual(len(self.store.list_lines(take.id, only_used=True)), 1)  # type: ignore[arg-type]

        knowledge = self.store.create_knowledge(
            Knowledge(beat_id=beat.id, fact="匣子里是旧信", known_by=["甲"])
        )
        self.assertEqual(self.store.list_knowledge(beat.id)[0].id, knowledge.id)  # type: ignore[arg-type]

    def test_transaction_rolls_back(self) -> None:
        project = self.store.create_project(Project(title="书"))
        try:
            with self.store.transaction():
                self.store.create_character(
                    Character(project_id=project.id, name="乙")
                )
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertEqual(self.store.list_characters(project.id), [])  # type: ignore[arg-type]


class ModelValidationTests(unittest.TestCase):
    def _valid_beat(self) -> Beat:
        return build_placeholder_beat(1, 1, "章纲", "ch.md")

    def test_beat_rejects_vague_hard_goal(self) -> None:
        beat = self._valid_beat()
        beat.hard[0]["goal"] = "尽量把气氛做得更紧张"
        with self.assertRaises(ValidationError):
            beat.validate()

    def test_beat_focus_must_be_present(self) -> None:
        beat = self._valid_beat()
        beat.focus = "角色C"
        with self.assertRaises(ValidationError):
            beat.validate()

    def test_turn_thought_only_for_pov(self) -> None:
        turn = Turn(take_id=1, idx=1, speaker_id=2, thought="他心里想")
        with self.assertRaises(ValidationError):
            turn.validate(pov_character_id=1)
        turn.validate(pov_character_id=2)

    def test_silent_character_cannot_speak(self) -> None:
        turn = Turn(take_id=1, idx=1, speaker_id=1, line="我说一句")
        with self.assertRaises(ValidationError):
            turn.validate(silent_names={"甲"}, speaker_name="甲")

    def test_line_type_and_length(self) -> None:
        with self.assertRaises(ValidationError):
            Line(take_id=1, type="speech", text="x").validate()
        with self.assertRaises(ValidationError):
            Line(take_id=1, type="dialogue", text="字" * 101).validate()

    def test_take_branch_requires_fork_idx(self) -> None:
        with self.assertRaises(ValidationError):
            Take(beat_id=1, take_index=2, branch_of=1).validate()


class CliSmokeTests(TempDirTest):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env[config_module.CONFIG_ENV] = str(self.tmp / "config.json")
        return subprocess.run(
            [sys.executable, "cli.py", *args],
            cwd=SOURCE,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )

    def test_cli_init_doctor_parse_play_export(self) -> None:
        db_path = self.tmp / "cli.db"

        # doctor 在空库上也应能初始化并返回 0
        doctor = self._run("doctor", "--db", str(db_path))
        self.assertEqual(doctor.returncode, 0, doctor.stderr)
        self.assertIn("status: ok", doctor.stdout)
        self.assertIn("tables (8)", doctor.stdout)

        init = self._run("init", "--db", str(db_path))
        self.assertEqual(init.returncode, 0, init.stderr)
        self.assertIn("schema_version: 1", init.stdout)
        self.assertIn("tables (8)", init.stdout)

        play = self._run("play", "1", "--db", str(db_path))
        self.assertNotEqual(play.returncode, 0)
        self.assertIn("play failed", play.stderr)

        export = self._run("export", "test", "--db", str(db_path))
        self.assertNotEqual(export.returncode, 0)
        self.assertIn("export failed", export.stderr)

        missing = self._run("voice", "status", "test", "--db", str(db_path))
        self.assertEqual(missing.returncode, 1)

        parsed = self._run(
            "parse", str(FIXTURE), "--project", "cli", "--db", str(db_path)
        )
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        self.assertIn("project: cli", parsed.stdout)
        self.assertIn("status=parsed", parsed.stdout)

        status = self._run("voice", "status", "cli", "--db", str(db_path))
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn("voice_profiles: none", status.stdout)

    def test_cli_config_error_is_nonzero(self) -> None:
        bad = self.tmp / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        result = self._run("doctor", "--config", str(bad))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("config: FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
