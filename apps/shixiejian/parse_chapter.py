"""M0 章纲解析空壳。

只做：读章纲 → 确保 project 存在 → 写 1 个结构合法的 placeholder beat。
不调用 LLM；真正的 P1 解析在 M3。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core import db as db_module
from core.models import Beat, Character, Project
from core.store import Store

MAX_OUTLINE_CHARS = 3000


def read_outline(md_path: str | Path) -> str:
    """读取 .md/.txt 章纲并做 M0 级检查。"""
    path = Path(md_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"章纲不存在: {path}")
    if path.suffix.lower() not in (".md", ".txt"):
        raise ValueError(f"M0 只支持 .md/.txt 章纲: {path.suffix}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"章纲为空: {path}")
    if len(text) > MAX_OUTLINE_CHARS:
        raise ValueError(
            f"章纲 {len(text)} 字，超过 {MAX_OUTLINE_CHARS} 字上限；请拆章"
        )
    return text


def build_placeholder_beat(
    project_id: int,
    seq: int,
    outline: str,
    source_name: str,
) -> Beat:
    """构造一个结构合法、明确标记为占位的 beat。"""
    summary = " ".join(outline.split())[:200]
    beat = Beat(
        project_id=project_id,
        seq=seq,
        scene={
            "summary": summary,
            "source": source_name,
            "outline": outline,
            "mode": "placeholder",
        },
        present=[
            {"name": "角色A", "goal": "占位：说出本场诉求并推进对话"},
            {"name": "角色B", "goal": "占位：回应角色A的诉求"},
        ],
        focus="角色A",
        silent=[],
        tone="日常",
        goals=[],
        hard=[
            {
                "goal": "占位目标：角色A在本场结束前得到明确答复",
                "evidence": "占位证据：章纲已导入且场景可定位",
            }
        ],
        soft=[],
        forbid=["不得引入章纲之外的新剧情事实"],
        info_gap=[
            {"fact": "占位：章纲未写明的前情", "known_by": ["角色A"]},
            {"fact": "占位：章纲未写明的动机", "known_by": ["角色B"]},
        ],
        exit="",
        target_len=1200,
        status="parsed",
        parse_meta={
            "mode": "placeholder",
            "milestone": "M0",
            "source": source_name,
            "chars": len(outline),
            "note": "P1 真实解析在 M3 替换",
        },
    )
    beat.validate()
    return beat


def parse_chapter(
    md_path: str | Path,
    project_name: str,
    db_path: str | Path,
    title: str | None = None,
) -> dict[str, Any]:
    """读章纲、落 project + placeholder beat，打印摘要并返回摘要。"""
    path = Path(md_path).expanduser()
    outline = read_outline(path)

    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        with store.transaction():
            project = store.get_project_by_title(project_name)
            created_project = project is None
            if project is None:
                project = store.create_project(
                    Project(title=title or project_name, genre="")
                )
            # M0 占位角色：保证 beat.present 的名字在 characters 表中存在，
            # 避免留下引用不存在的角色的脏数据。M3 由 P1 真实角色卡替换。
            created_characters = 0
            for name, goal in (
                ("角色A", "占位：说出本场诉求并推进对话"),
                ("角色B", "占位：回应角色A的诉求"),
            ):
                if store.get_character_by_name(project.id, name) is None:
                    store.create_character(
                        Character(
                            project_id=project.id,
                            name=name,
                            role="placeholder",
                            persona=f"M0 占位角色；{goal}",
                        )
                    )
                    created_characters += 1
            seq = store.next_beat_seq(project.id)  # type: ignore[arg-type]
            beat = build_placeholder_beat(
                project_id=project.id,  # type: ignore[arg-type]
                seq=seq,
                outline=outline,
                source_name=path.name,
            )
            beat = store.create_beat(beat)
        summary = {
            "project_id": project.id,
            "project_name": project.title,
            "project_created": created_project,
            "characters_created": created_characters,
            "beat_id": beat.id,
            "beat_seq": beat.seq,
            "beat_status": beat.status,
            "source": str(path),
            "outline_chars": len(outline),
        }
    finally:
        conn.close()

    print(f"parsed: {path}")
    print(
        f"project: {summary['project_name']} (id={summary['project_id']}, "
        f"created={str(summary['project_created']).lower()})"
    )
    print(
        f"beat: id={summary['beat_id']} seq={summary['beat_seq']} "
        f"status={summary['beat_status']} (placeholder, M0)"
    )
    print(f"outline_chars: {summary['outline_chars']}")
    print(f"characters_created: {summary['characters_created']} (placeholder, M0)")
    return summary
