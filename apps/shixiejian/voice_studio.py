"""试写间应用层：Voice Studio 的 M1 后端（无 UI）。

`extract_from_files` 负责文件 IO + 调 P0 + 落 draft profile；SQL 仍走 core.store。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from core import config as config_module
from core import db as db_module
from core.store import Store
from core.voice import (
    VoiceExtractionError,
    active_profile,
    extract_voice_profile,
    list_profiles,
)


def _read_chapter(path: str | Path) -> str:
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"正文章节不存在: {target}")
    if not target.is_file():
        raise VoiceExtractionError(f"不是文件: {target}")
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise VoiceExtractionError(f"无法读取 {target}: {exc}") from exc
    if not text.strip():
        raise VoiceExtractionError(f"正文章节为空: {target}")
    return text


def extract_from_files(
    project_id: int,
    chapter_paths: Iterable[str | Path],
    db_path: str | Path,
    llm: Any,
    *,
    config: Mapping[str, Any] | None = None,
    source_meta: Mapping[str, Any] | None = None,
) -> Any:
    """读 1–2 章文件 → P0 → 校验 → 写 draft profile。"""
    paths = [Path(item).expanduser() for item in chapter_paths]
    if not paths:
        raise VoiceExtractionError("chapter_paths 为空")
    if len(paths) > 2:
        raise VoiceExtractionError("P0 只接受 1–2 章正文，避免跨书混样")

    texts = [_read_chapter(path) for path in paths]
    meta: dict[str, Any] = {
        "chapters": [path.name for path in paths],
        "paths": [str(path.resolve()) for path in paths],
    }
    if source_meta:
        meta.update(dict(source_meta))

    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        project = store.get_project(project_id)
        if project is None:
            raise VoiceExtractionError(f"project 不存在: {project_id}")
        characters = store.list_characters(project_id)
        if not characters:
            raise VoiceExtractionError(
                f"project {project_id} 没有角色卡；先建角色再提取 voice"
            )
        meta.setdefault("genre", project.genre)
        return extract_voice_profile(
            store,
            project_id,
            texts,
            characters,
            llm,
            source_meta=meta,
            config=config,
        )
    finally:
        conn.close()


def status(project_id: int, db_path: str | Path | None = None) -> dict[str, Any]:
    """返回项目、全部 profile、active profile 的当前状态。"""
    if db_path is None:
        cfg = config_module.load_config()
        db_path = config_module.resolve_path(cfg, "db")
    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        project = store.get_project(project_id)
        if project is None:
            raise VoiceExtractionError(f"project 不存在: {project_id}")
        profiles = list_profiles(store, project_id)
        return {
            "project": project,
            "profiles": profiles,
            "active": active_profile(store, project_id),
        }
    finally:
        conn.close()
