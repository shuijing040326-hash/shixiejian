"""数据访问层（M0）。

约定：
- 业务 SQL 全部集中在本模块；其他模块只调用 Store 方法。
- JSON 字段在模型中是 dict/list，在库中是 TEXT。
- 多步写入用 Store.transaction()；支持嵌套（SAVEPOINT）。
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from core.models import (
    Beat,
    Character,
    Knowledge,
    Line,
    Project,
    Take,
    Turn,
    VoiceProfile,
    now_iso,
)


class StoreError(RuntimeError):
    """数据访问错误（唯一约束、引用缺失、JSON 损坏等）。"""


def _loads(value: Any, default: Any) -> Any:
    if value is None or value == "":
        return default() if callable(default) else default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise StoreError(f"数据库 JSON 字段损坏: {value!r}") from exc


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class Store:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._savepoint_depth = 0

    # ------------------------------------------------------------------ 事务
    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self.conn.in_transaction:
            name = f"store_sp_{self._savepoint_depth}"
            self._savepoint_depth += 1
            self.conn.execute(f"SAVEPOINT {name}")
            try:
                yield
                self.conn.execute(f"RELEASE SAVEPOINT {name}")
            except BaseException:
                self.conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
                self.conn.execute(f"RELEASE SAVEPOINT {name}")
                raise
            finally:
                self._savepoint_depth -= 1
        else:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

    def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        try:
            return self.conn.execute(sql, params)
        except sqlite3.IntegrityError as exc:
            raise StoreError(f"唯一约束或引用失败: {exc}") from exc

    # -------------------------------------------------------------- projects
    def create_project(self, project: Project) -> Project:
        project.validate()
        created_at = project.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO projects "
            "(title, genre, pov_character_id, active_voice_profile_id, style_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                project.title,
                project.genre,
                project.pov_character_id,
                project.active_voice_profile_id,
                _dumps(project.style),
                created_at,
            ),
        )
        return self.get_project(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_project(self, project_id: int) -> Project | None:
        row = self.conn.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
        return _row_to_project(row) if row else None

    def get_project_by_title(self, title: str) -> Project | None:
        row = self.conn.execute(
            "SELECT * FROM projects WHERE title = ? ORDER BY id LIMIT 1", (title,)
        ).fetchone()
        return _row_to_project(row) if row else None

    def list_projects(self) -> list[Project]:
        rows = self.conn.execute("SELECT * FROM projects ORDER BY id").fetchall()
        return [_row_to_project(row) for row in rows]

    def update_project(self, project_id: int, **changes: Any) -> Project:
        allowed = {"title", "genre", "pov_character_id", "active_voice_profile_id", "style"}
        _reject_unknown(changes, allowed)
        project = self.get_project(project_id)
        if project is None:
            raise StoreError(f"project 不存在: {project_id}")
        for key, value in changes.items():
            setattr(project, key, value)
        project.validate()
        self._execute(
            "UPDATE projects SET title = ?, genre = ?, pov_character_id = ?, "
            "active_voice_profile_id = ?, style_json = ? WHERE id = ?",
            (
                project.title,
                project.genre,
                project.pov_character_id,
                project.active_voice_profile_id,
                _dumps(project.style),
                project_id,
            ),
        )
        return self.get_project(project_id)  # type: ignore[return-value]

    # -------------------------------------------------------- voice_profiles
    def create_voice_profile(self, profile: VoiceProfile) -> VoiceProfile:
        profile.validate()
        created_at = profile.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO voice_profiles "
            "(project_id, version, profile_json, source_json, calibration_json, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                profile.project_id,
                profile.version,
                _dumps(profile.profile),
                _dumps(profile.source),
                _dumps(profile.calibration),
                profile.status,
                created_at,
            ),
        )
        return self.get_voice_profile(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_voice_profile(self, profile_id: int) -> VoiceProfile | None:
        row = self.conn.execute(
            "SELECT * FROM voice_profiles WHERE id = ?", (profile_id,)
        ).fetchone()
        return _row_to_voice_profile(row) if row else None

    def list_voice_profiles(self, project_id: int) -> list[VoiceProfile]:
        rows = self.conn.execute(
            "SELECT * FROM voice_profiles WHERE project_id = ? ORDER BY version",
            (project_id,),
        ).fetchall()
        return [_row_to_voice_profile(row) for row in rows]

    def update_voice_profile(self, profile_id: int, **changes: Any) -> VoiceProfile:
        allowed = {"status", "profile", "source", "calibration"}
        _reject_unknown(changes, allowed)
        profile = self.get_voice_profile(profile_id)
        if profile is None:
            raise StoreError(f"voice_profile 不存在: {profile_id}")
        for key, value in changes.items():
            setattr(profile, key, value)
        profile.validate()
        self._execute(
            "UPDATE voice_profiles SET profile_json = ?, source_json = ?, "
            "calibration_json = ?, status = ? WHERE id = ?",
            (
                _dumps(profile.profile),
                _dumps(profile.source),
                _dumps(profile.calibration),
                profile.status,
                profile_id,
            ),
        )
        return self.get_voice_profile(profile_id)  # type: ignore[return-value]

    # ----------------------------------------------------------- characters
    def create_character(self, character: Character) -> Character:
        character.validate()
        created_at = character.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO characters "
            "(project_id, name, role, persona, secret, attitudes_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                character.project_id,
                character.name,
                character.role,
                character.persona,
                character.secret,
                _dumps(character.attitudes),
                created_at,
            ),
        )
        return self.get_character(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_character(self, character_id: int) -> Character | None:
        row = self.conn.execute(
            "SELECT * FROM characters WHERE id = ?", (character_id,)
        ).fetchone()
        return _row_to_character(row) if row else None

    def get_character_by_name(self, project_id: int, name: str) -> Character | None:
        row = self.conn.execute(
            "SELECT * FROM characters WHERE project_id = ? AND name = ?",
            (project_id, name),
        ).fetchone()
        return _row_to_character(row) if row else None

    def list_characters(self, project_id: int) -> list[Character]:
        rows = self.conn.execute(
            "SELECT * FROM characters WHERE project_id = ? ORDER BY id",
            (project_id,),
        ).fetchall()
        return [_row_to_character(row) for row in rows]

    def update_character(self, character_id: int, **changes: Any) -> Character:
        allowed = {"name", "role", "persona", "secret", "attitudes"}
        _reject_unknown(changes, allowed)
        character = self.get_character(character_id)
        if character is None:
            raise StoreError(f"character 不存在: {character_id}")
        for key, value in changes.items():
            setattr(character, key, value)
        character.validate()
        self._execute(
            "UPDATE characters SET name = ?, role = ?, persona = ?, secret = ?, "
            "attitudes_json = ? WHERE id = ?",
            (
                character.name,
                character.role,
                character.persona,
                character.secret,
                _dumps(character.attitudes),
                character_id,
            ),
        )
        return self.get_character(character_id)  # type: ignore[return-value]

    # ---------------------------------------------------------------- beats
    def create_beat(self, beat: Beat) -> Beat:
        beat.validate()
        created_at = beat.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO beats "
            "(project_id, seq, scene_json, present_json, focus, silent_json, tone, "
            "goals_json, hard_json, soft_json, forbid_json, info_gap_json, "
            '"exit", target_len, status, parse_meta_json, created_at) '
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                beat.project_id,
                beat.seq,
                _dumps(beat.scene),
                _dumps(beat.present),
                beat.focus,
                _dumps(beat.silent),
                beat.tone,
                _dumps(beat.goals),
                _dumps(beat.hard),
                _dumps(beat.soft),
                _dumps(beat.forbid),
                _dumps(beat.info_gap),
                beat.exit,
                beat.target_len,
                beat.status,
                _dumps(beat.parse_meta),
                created_at,
            ),
        )
        return self.get_beat(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_beat(self, beat_id: int) -> Beat | None:
        row = self.conn.execute("SELECT * FROM beats WHERE id = ?", (beat_id,)).fetchone()
        return _row_to_beat(row) if row else None

    def list_beats(self, project_id: int) -> list[Beat]:
        rows = self.conn.execute(
            "SELECT * FROM beats WHERE project_id = ? ORDER BY seq", (project_id,)
        ).fetchall()
        return [_row_to_beat(row) for row in rows]

    def next_beat_seq(self, project_id: int) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM beats WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        return int(row[0])

    def delete_beats(self, project_id: int) -> int:
        """删除项目全部 beats，按依赖顺序显式清理 knowledge/takes/turns/lines。

        返回删除的 beat 行数。调用方负责事务边界。
        """
        beat_filter = "SELECT id FROM beats WHERE project_id = ?"
        take_filter = f"SELECT id FROM takes WHERE beat_id IN ({beat_filter})"
        self._execute(
            f"DELETE FROM lines WHERE take_id IN ({take_filter})", (project_id,)
        )
        self._execute(
            f"DELETE FROM turns WHERE take_id IN ({take_filter})", (project_id,)
        )
        self._execute(f"DELETE FROM takes WHERE beat_id IN ({beat_filter})", (project_id,))
        self._execute(
            f"DELETE FROM knowledge WHERE beat_id IN ({beat_filter})", (project_id,)
        )
        cursor = self._execute("DELETE FROM beats WHERE project_id = ?", (project_id,))
        return cursor.rowcount

    def update_beat(self, beat_id: int, **changes: Any) -> Beat:
        allowed = {
            "scene",
            "present",
            "focus",
            "silent",
            "tone",
            "goals",
            "hard",
            "soft",
            "forbid",
            "info_gap",
            "exit",
            "target_len",
            "status",
            "parse_meta",
        }
        _reject_unknown(changes, allowed)
        beat = self.get_beat(beat_id)
        if beat is None:
            raise StoreError(f"beat 不存在: {beat_id}")
        for key, value in changes.items():
            setattr(beat, key, value)
        beat.validate()
        self._execute(
            "UPDATE beats SET scene_json = ?, present_json = ?, focus = ?, "
            "silent_json = ?, tone = ?, goals_json = ?, hard_json = ?, soft_json = ?, "
            "forbid_json = ?, info_gap_json = ?, \"exit\" = ?, target_len = ?, "
            "status = ?, parse_meta_json = ? WHERE id = ?",
            (
                _dumps(beat.scene),
                _dumps(beat.present),
                beat.focus,
                _dumps(beat.silent),
                beat.tone,
                _dumps(beat.goals),
                _dumps(beat.hard),
                _dumps(beat.soft),
                _dumps(beat.forbid),
                _dumps(beat.info_gap),
                beat.exit,
                beat.target_len,
                beat.status,
                _dumps(beat.parse_meta),
                beat_id,
            ),
        )
        return self.get_beat(beat_id)  # type: ignore[return-value]

    # ------------------------------------------------------------ knowledge
    def create_knowledge(self, knowledge: Knowledge) -> Knowledge:
        knowledge.validate()
        created_at = knowledge.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO knowledge "
            "(beat_id, fact, known_by_json, source_turn_id, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                knowledge.beat_id,
                knowledge.fact,
                _dumps(knowledge.known_by),
                knowledge.source_turn_id,
                created_at,
            ),
        )
        return self.get_knowledge(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_knowledge(self, knowledge_id: int) -> Knowledge | None:
        row = self.conn.execute(
            "SELECT * FROM knowledge WHERE id = ?", (knowledge_id,)
        ).fetchone()
        return _row_to_knowledge(row) if row else None

    def list_knowledge(self, beat_id: int) -> list[Knowledge]:
        rows = self.conn.execute(
            "SELECT * FROM knowledge WHERE beat_id = ? ORDER BY id", (beat_id,)
        ).fetchall()
        return [_row_to_knowledge(row) for row in rows]

    def update_knowledge(self, knowledge_id: int, **changes: Any) -> Knowledge:
        allowed = {"known_by", "fact", "source_turn_id"}
        _reject_unknown(changes, allowed)
        knowledge = self.get_knowledge(knowledge_id)
        if knowledge is None:
            raise StoreError(f"knowledge 不存在: {knowledge_id}")
        for key, value in changes.items():
            setattr(knowledge, key, value)
        knowledge.validate()
        self._execute(
            "UPDATE knowledge SET fact = ?, known_by_json = ?, source_turn_id = ? "
            "WHERE id = ?",
            (
                knowledge.fact,
                _dumps(knowledge.known_by),
                knowledge.source_turn_id,
                knowledge_id,
            ),
        )
        return self.get_knowledge(knowledge_id)  # type: ignore[return-value]

    # ---------------------------------------------------------------- takes
    def create_take(self, take: Take) -> Take:
        if take.take_index is None:
            take.take_index = self.next_take_index(int(take.beat_id))  # type: ignore[arg-type]
        take.validate()
        created_at = take.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO takes "
            "(beat_id, take_index, branch_of, fork_turn_idx, status, voice_profile_id, "
            "model, prompt_hash, params_json, cost_json, judge_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                take.beat_id,
                take.take_index,
                take.branch_of,
                take.fork_turn_idx,
                take.status,
                take.voice_profile_id,
                take.model,
                take.prompt_hash,
                _dumps(take.params),
                _dumps(take.cost),
                _dumps(take.judge),
                created_at,
            ),
        )
        return self.get_take(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_take(self, take_id: int) -> Take | None:
        row = self.conn.execute("SELECT * FROM takes WHERE id = ?", (take_id,)).fetchone()
        return _row_to_take(row) if row else None

    def list_takes(self, beat_id: int) -> list[Take]:
        rows = self.conn.execute(
            "SELECT * FROM takes WHERE beat_id = ? ORDER BY take_index", (beat_id,)
        ).fetchall()
        return [_row_to_take(row) for row in rows]

    def next_take_index(self, beat_id: int) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(take_index), 0) + 1 FROM takes WHERE beat_id = ?",
            (beat_id,),
        ).fetchone()
        return int(row[0])

    def update_take(self, take_id: int, **changes: Any) -> Take:
        allowed = {
            "status",
            "voice_profile_id",
            "model",
            "prompt_hash",
            "params",
            "cost",
            "judge",
        }
        _reject_unknown(changes, allowed)
        take = self.get_take(take_id)
        if take is None:
            raise StoreError(f"take 不存在: {take_id}")
        for key, value in changes.items():
            setattr(take, key, value)
        take.validate()
        self._execute(
            "UPDATE takes SET status = ?, voice_profile_id = ?, model = ?, "
            "prompt_hash = ?, params_json = ?, cost_json = ?, judge_json = ? WHERE id = ?",
            (
                take.status,
                take.voice_profile_id,
                take.model,
                take.prompt_hash,
                _dumps(take.params),
                _dumps(take.cost),
                _dumps(take.judge),
                take_id,
            ),
        )
        return self.get_take(take_id)  # type: ignore[return-value]

    # ---------------------------------------------------------------- turns
    def create_turn(self, turn: Turn) -> Turn:
        turn.validate()
        created_at = turn.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO turns "
            "(take_id, idx, speaker_id, present_json, action, line, thought, narration, "
            "subtext, reveals_json, verdict, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                turn.take_id,
                turn.idx,
                turn.speaker_id,
                _dumps(turn.present),
                turn.action,
                turn.line,
                turn.thought,
                turn.narration,
                turn.subtext,
                _dumps(turn.reveals),
                turn.verdict,
                created_at,
            ),
        )
        return self.get_turn(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_turn(self, turn_id: int) -> Turn | None:
        row = self.conn.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()
        return _row_to_turn(row) if row else None

    def list_turns(self, take_id: int) -> list[Turn]:
        rows = self.conn.execute(
            "SELECT * FROM turns WHERE take_id = ? ORDER BY idx", (take_id,)
        ).fetchall()
        return [_row_to_turn(row) for row in rows]

    def update_turn(self, turn_id: int, **changes: Any) -> Turn:
        allowed = {"action", "line", "thought", "narration", "subtext", "reveals", "verdict"}
        _reject_unknown(changes, allowed)
        turn = self.get_turn(turn_id)
        if turn is None:
            raise StoreError(f"turn 不存在: {turn_id}")
        for key, value in changes.items():
            setattr(turn, key, value)
        turn.validate()
        self._execute(
            "UPDATE turns SET action = ?, line = ?, thought = ?, narration = ?, "
            "subtext = ?, reveals_json = ?, verdict = ? WHERE id = ?",
            (
                turn.action,
                turn.line,
                turn.thought,
                turn.narration,
                turn.subtext,
                _dumps(turn.reveals),
                turn.verdict,
                turn_id,
            ),
        )
        return self.get_turn(turn_id)  # type: ignore[return-value]

    # ---------------------------------------------------------------- lines
    def create_line(self, line: Line) -> Line:
        line.validate()
        created_at = line.created_at or now_iso()
        cursor = self._execute(
            "INSERT INTO lines "
            "(take_id, turn_id, type, who, text, subtext, used, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                line.take_id,
                line.turn_id,
                line.type,
                line.who,
                line.text,
                line.subtext,
                int(line.used),
                created_at,
            ),
        )
        return self.get_line(int(cursor.lastrowid))  # type: ignore[arg-type]

    def get_line(self, line_id: int) -> Line | None:
        row = self.conn.execute("SELECT * FROM lines WHERE id = ?", (line_id,)).fetchone()
        return _row_to_line(row) if row else None

    def list_lines(self, take_id: int, only_used: bool = False) -> list[Line]:
        sql = "SELECT * FROM lines WHERE take_id = ?"
        params: list[Any] = [take_id]
        if only_used:
            sql += " AND used = 1"
        sql += " ORDER BY id"
        rows = self.conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_line(row) for row in rows]

    def update_line(self, line_id: int, **changes: Any) -> Line:
        allowed = {"type", "who", "text", "subtext", "used"}
        _reject_unknown(changes, allowed)
        line = self.get_line(line_id)
        if line is None:
            raise StoreError(f"line 不存在: {line_id}")
        for key, value in changes.items():
            setattr(line, key, value)
        line.validate()
        self._execute(
            "UPDATE lines SET type = ?, who = ?, text = ?, subtext = ?, used = ? WHERE id = ?",
            (
                line.type,
                line.who,
                line.text,
                line.subtext,
                int(line.used),
                line_id,
            ),
        )
        return self.get_line(line_id)  # type: ignore[return-value]


def _reject_unknown(changes: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(changes) - allowed
    if unknown:
        raise StoreError(f"不允许更新的字段: {', '.join(sorted(unknown))}")


# ---------------------------------------------------------------- row mappers
def _row_to_project(row: sqlite3.Row) -> Project:
    return Project(
        id=row["id"],
        title=row["title"],
        genre=row["genre"],
        pov_character_id=row["pov_character_id"],
        active_voice_profile_id=row["active_voice_profile_id"],
        style=_loads(row["style_json"], dict),
        created_at=row["created_at"],
    )


def _row_to_voice_profile(row: sqlite3.Row) -> VoiceProfile:
    return VoiceProfile(
        id=row["id"],
        project_id=row["project_id"],
        version=row["version"],
        profile=_loads(row["profile_json"], dict),
        source=_loads(row["source_json"], dict),
        calibration=_loads(row["calibration_json"], dict),
        status=row["status"],
        created_at=row["created_at"],
    )


def _row_to_character(row: sqlite3.Row) -> Character:
    return Character(
        id=row["id"],
        project_id=row["project_id"],
        name=row["name"],
        role=row["role"],
        persona=row["persona"],
        secret=row["secret"],
        attitudes=_loads(row["attitudes_json"], dict),
        created_at=row["created_at"],
    )


def _row_to_beat(row: sqlite3.Row) -> Beat:
    return Beat(
        id=row["id"],
        project_id=row["project_id"],
        seq=row["seq"],
        scene=_loads(row["scene_json"], dict),
        present=_loads(row["present_json"], list),
        focus=row["focus"],
        silent=_loads(row["silent_json"], list),
        tone=row["tone"],
        goals=_loads(row["goals_json"], list),
        hard=_loads(row["hard_json"], list),
        soft=_loads(row["soft_json"], list),
        forbid=_loads(row["forbid_json"], list),
        info_gap=_loads(row["info_gap_json"], list),
        exit=row["exit"],
        target_len=row["target_len"],
        status=row["status"],
        parse_meta=_loads(row["parse_meta_json"], dict),
        created_at=row["created_at"],
    )


def _row_to_knowledge(row: sqlite3.Row) -> Knowledge:
    return Knowledge(
        id=row["id"],
        beat_id=row["beat_id"],
        fact=row["fact"],
        known_by=_loads(row["known_by_json"], list),
        source_turn_id=row["source_turn_id"],
        created_at=row["created_at"],
    )


def _row_to_take(row: sqlite3.Row) -> Take:
    return Take(
        id=row["id"],
        beat_id=row["beat_id"],
        take_index=row["take_index"],
        branch_of=row["branch_of"],
        fork_turn_idx=row["fork_turn_idx"],
        status=row["status"],
        voice_profile_id=row["voice_profile_id"],
        model=row["model"],
        prompt_hash=row["prompt_hash"],
        params=_loads(row["params_json"], dict),
        cost=_loads(row["cost_json"], dict),
        judge=_loads(row["judge_json"], dict),
        created_at=row["created_at"],
    )


def _row_to_turn(row: sqlite3.Row) -> Turn:
    return Turn(
        id=row["id"],
        take_id=row["take_id"],
        idx=row["idx"],
        speaker_id=row["speaker_id"],
        present=_loads(row["present_json"], list),
        action=row["action"],
        line=row["line"],
        thought=row["thought"],
        narration=row["narration"],
        subtext=row["subtext"],
        reveals=_loads(row["reveals_json"], list),
        verdict=row["verdict"],
        created_at=row["created_at"],
    )


def _row_to_line(row: sqlite3.Row) -> Line:
    return Line(
        id=row["id"],
        take_id=row["take_id"],
        turn_id=row["turn_id"],
        type=row["type"],
        who=row["who"],
        text=row["text"],
        subtext=row["subtext"],
        used=bool(row["used"]),
        created_at=row["created_at"],
    )
