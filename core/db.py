"""SQLite 连接与迁移（M0）。

- 8 张表，schema 见 v3 §5。
- PRAGMA foreign_keys=ON；PRAGMA user_version 记录 schema 版本。
- 迁移按 user_version 顺序执行；当前只有 v1。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

TABLE_NAMES = (
    "projects",
    "voice_profiles",
    "characters",
    "beats",
    "knowledge",
    "takes",
    "turns",
    "lines",
)

INDEX_NAMES = (
    "idx_voice_profiles_project_status",
    "idx_takes_beat",
    "idx_turns_take_idx",
    "idx_lines_take_used",
    "idx_knowledge_beat",
)

MIGRATION_V1: tuple[str, ...] = (
    """
    CREATE TABLE projects (
        id INTEGER PRIMARY KEY,
        title TEXT NOT NULL,
        genre TEXT NOT NULL DEFAULT '',
        pov_character_id INTEGER REFERENCES characters(id),
        active_voice_profile_id INTEGER REFERENCES voice_profiles(id),
        style_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE voice_profiles (
        id INTEGER PRIMARY KEY,
        project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        version INTEGER NOT NULL,
        profile_json TEXT NOT NULL DEFAULT '{}',
        source_json TEXT NOT NULL DEFAULT '{}',
        calibration_json TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL DEFAULT 'draft'
            CHECK (status IN ('draft', 'calibrating', 'active', 'archived')),
        created_at TEXT NOT NULL,
        UNIQUE (project_id, version)
    )
    """,
    """
    CREATE TABLE characters (
        id INTEGER PRIMARY KEY,
        project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        name TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT '',
        persona TEXT NOT NULL DEFAULT '',
        secret TEXT NOT NULL DEFAULT '',
        attitudes_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        UNIQUE (project_id, name)
    )
    """,
    """
    CREATE TABLE beats (
        id INTEGER PRIMARY KEY,
        project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        scene_json TEXT NOT NULL DEFAULT '{}',
        present_json TEXT NOT NULL DEFAULT '[]',
        focus TEXT NOT NULL DEFAULT '',
        silent_json TEXT NOT NULL DEFAULT '[]',
        tone TEXT NOT NULL DEFAULT '日常',
        goals_json TEXT NOT NULL DEFAULT '[]',
        hard_json TEXT NOT NULL DEFAULT '[]',
        soft_json TEXT NOT NULL DEFAULT '[]',
        forbid_json TEXT NOT NULL DEFAULT '[]',
        info_gap_json TEXT NOT NULL DEFAULT '[]',
        "exit" TEXT NOT NULL DEFAULT '',
        target_len INTEGER NOT NULL DEFAULT 1200,
        status TEXT NOT NULL DEFAULT 'parsed'
            CHECK (status IN ('parsed', 'edited', 'playing', 'judged', 'exported')),
        parse_meta_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        UNIQUE (project_id, seq)
    )
    """,
    """
    CREATE TABLE knowledge (
        id INTEGER PRIMARY KEY,
        beat_id INTEGER NOT NULL REFERENCES beats(id) ON DELETE CASCADE,
        fact TEXT NOT NULL,
        known_by_json TEXT NOT NULL DEFAULT '[]',
        source_turn_id INTEGER REFERENCES turns(id),
        created_at TEXT NOT NULL,
        UNIQUE (beat_id, fact)
    )
    """,
    """
    CREATE TABLE takes (
        id INTEGER PRIMARY KEY,
        beat_id INTEGER NOT NULL REFERENCES beats(id) ON DELETE CASCADE,
        take_index INTEGER NOT NULL,
        branch_of INTEGER REFERENCES takes(id),
        fork_turn_idx INTEGER,
        status TEXT NOT NULL DEFAULT 'queued'
            CHECK (status IN ('queued', 'running', 'completed', 'failed', 'budget_exceeded')),
        voice_profile_id INTEGER REFERENCES voice_profiles(id),
        model TEXT NOT NULL DEFAULT '',
        prompt_hash TEXT NOT NULL DEFAULT '',
        params_json TEXT NOT NULL DEFAULT '{}',
        cost_json TEXT NOT NULL DEFAULT '{}',
        judge_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        UNIQUE (beat_id, take_index)
    )
    """,
    """
    CREATE TABLE turns (
        id INTEGER PRIMARY KEY,
        take_id INTEGER NOT NULL REFERENCES takes(id) ON DELETE CASCADE,
        idx INTEGER NOT NULL,
        speaker_id INTEGER REFERENCES characters(id),
        present_json TEXT NOT NULL DEFAULT '[]',
        action TEXT NOT NULL DEFAULT '',
        line TEXT NOT NULL DEFAULT '',
        thought TEXT NOT NULL DEFAULT '',
        narration TEXT NOT NULL DEFAULT '',
        subtext TEXT NOT NULL DEFAULT '',
        reveals_json TEXT NOT NULL DEFAULT '[]',
        verdict TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        UNIQUE (take_id, idx)
    )
    """,
    """
    CREATE TABLE lines (
        id INTEGER PRIMARY KEY,
        take_id INTEGER NOT NULL REFERENCES takes(id) ON DELETE CASCADE,
        turn_id INTEGER REFERENCES turns(id),
        type TEXT NOT NULL
            CHECK (type IN ('dialogue', 'action', 'narration', 'thought', 'reaction', 'env')),
        who TEXT NOT NULL DEFAULT '',
        text TEXT NOT NULL,
        subtext TEXT NOT NULL DEFAULT '',
        used INTEGER NOT NULL DEFAULT 0 CHECK (used IN (0, 1)),
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX idx_voice_profiles_project_status ON voice_profiles(project_id, status)",
    "CREATE INDEX idx_takes_beat ON takes(beat_id)",
    "CREATE INDEX idx_turns_take_idx ON turns(take_id, idx)",
    "CREATE INDEX idx_lines_take_used ON lines(take_id, used)",
    "CREATE INDEX idx_knowledge_beat ON knowledge(beat_id)",
)

MIGRATIONS: dict[int, tuple[str, ...]] = {1: MIGRATION_V1}


def connect(db_path: str | Path) -> sqlite3.Connection:
    """打开连接并设置 PRAGMA；不自动迁移。"""
    target = Path(db_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """按 user_version 顺序执行迁移，返回目标版本。"""
    version = user_version(conn)
    if version > SCHEMA_VERSION:
        raise sqlite3.DatabaseError(
            f"数据库 schema 版本 {version} 高于代码支持的 {SCHEMA_VERSION}"
        )
    while version < SCHEMA_VERSION:
        next_version = version + 1
        statements = MIGRATIONS.get(next_version)
        if statements is None:
            raise sqlite3.DatabaseError(f"缺少迁移脚本 v{next_version}")
        conn.execute("BEGIN IMMEDIATE")
        try:
            for statement in statements:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {next_version}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        version = next_version
    return version


def open_db(db_path: str | Path) -> sqlite3.Connection:
    """打开连接并确保 schema 已迁移。"""
    conn = connect(db_path)
    migrate(conn)
    return conn


def user_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def table_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [row[0] for row in rows]


def index_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'index' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [row[0] for row in rows]
