"""M6a 细节包导出：把 used 行按时间顺序（或按类型分组）写成 md/json。

规则（v3 §11 细节包 / §10 export）：

- 默认只导出 `used=1` 的行；`only_used=False` 导出全部。
- 默认按 `beat.seq → turn.idx → line.id` 排序。
- `order="type"` 先按 `dialogue/action/narration/thought/reaction/env`
  分组，组内仍按时间顺序，并保留 beat/turn 信息。
- 文件名 `{slug}-{timestamp}.{md|json}`，默认写入 `config.paths.exports`。
- 没有任何 used 行时写空壳并返回 warning，不抛错。

SQL 仍然只出现在 `core/store.py`；本模块只调用 Store 方法。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from core import config as config_module
from core import db as db_module
from core.models import LINE_TYPES, Line, now_iso
from core.store import Store, StoreError

TYPE_LABELS: dict[str, str] = {
    "dialogue": "对白",
    "action": "动作",
    "narration": "旁白",
    "thought": "内心",
    "reaction": "反应",
    "env": "环境",
}

EMPTY_WARNING = "没有勾选的行，已导出空壳"


class ExportError(ValueError):
    """导出参数或项目状态不合法。"""


def _slugify(title: str) -> str:
    """标题 → 文件名安全 slug；保留中文与字母数字。"""
    slug = re.sub(r"[^\w]+", "-", title.strip(), flags=re.UNICODE)
    slug = slug.strip("-_")
    return slug or "project"


def _unique_path(out_dir: Path, slug: str, fmt: str, stamp: str) -> Path:
    base = out_dir / f"{slug}-{stamp}.{fmt}"
    if not base.exists():
        return base
    index = 2
    while True:
        candidate = out_dir / f"{slug}-{stamp}-{index}.{fmt}"
        if not candidate.exists():
            return candidate
        index += 1


def _default_out_dir() -> Path:
    cfg = config_module.load_config()
    return config_module.resolve_path(cfg, "exports")


def _collect_records(
    store: Store,
    project_id: int,
    *,
    only_used: bool,
    order: str,
) -> list[dict[str, Any]]:
    """读取 project 下所有 beat/take/turn/line，返回已排序的行记录。"""
    records: list[dict[str, Any]] = []
    for beat in store.list_beats(project_id):
        for take in store.list_takes(int(beat.id)):  # type: ignore[arg-type]
            turns = {
                int(turn.id): turn  # type: ignore[arg-type]
                for turn in store.list_turns(int(take.id))  # type: ignore[arg-type]
            }
            for line in store.list_lines(int(take.id), only_used=only_used):  # type: ignore[arg-type]
                turn = turns.get(int(line.turn_id)) if line.turn_id is not None else None
                records.append(
                    {
                        "line_id": int(line.id),  # type: ignore[arg-type]
                        "beat_id": int(beat.id),  # type: ignore[arg-type]
                        "beat_seq": beat.seq,
                        "take_id": int(take.id),  # type: ignore[arg-type]
                        "turn_idx": turn.idx if turn is not None else 0,
                        "type": line.type,
                        "who": line.who,
                        "text": line.text,
                        "subtext": line.subtext,
                    }
                )

    records.sort(
        key=lambda row: (row["beat_seq"], row["turn_idx"], row["line_id"])
    )
    if order == "type":
        type_rank = {name: index for index, name in enumerate(LINE_TYPES)}
        records.sort(
            key=lambda row: (
                type_rank.get(row["type"], len(LINE_TYPES)),
                row["beat_seq"],
                row["turn_idx"],
                row["line_id"],
            )
        )
    return records


def _line_text(row: Mapping[str, Any]) -> str:
    label = TYPE_LABELS.get(str(row["type"]), str(row["type"]))
    who = str(row["who"] or "—")
    text = f"[{label}] {who}：{row['text']}"
    if row.get("subtext"):
        text += f"\n  潜台词：{row['subtext']}"
    return text


def _render_md(
    project_title: str,
    records: list[dict[str, Any]],
    *,
    order: str,
    exported_at: str,
) -> str:
    parts: list[str] = [
        f"# {project_title} · 细节包",
        "",
        f"- 项目: {project_title}",
        f"- 导出时间: {exported_at}",
        f"- 行数: {len(records)}",
    ]
    if not records:
        parts += ["", "> 没有勾选的行（空壳）。"]
        return "\n".join(parts) + "\n"

    if order == "type":
        current_type: str | None = None
        for row in records:
            if row["type"] != current_type:
                current_type = row["type"]
                label = TYPE_LABELS.get(current_type, current_type)
                parts += ["", f"## {label}", ""]
            who = str(row["who"] or "—")
            parts.append(
                f"- [{TYPE_LABELS.get(row['type'], row['type'])}] "
                f"beat {row['beat_seq']} · 第 {row['turn_idx']} 轮 · {who}：{row['text']}"
            )
            if row.get("subtext"):
                parts.append(f"  潜台词：{row['subtext']}")
        return "\n".join(parts) + "\n"

    current_beat: int | None = None
    for row in records:
        if row["beat_seq"] != current_beat:
            current_beat = row["beat_seq"]
            parts += ["", f"## Beat {current_beat}", ""]
        parts.append(_line_text(row))
    return "\n".join(parts) + "\n"


def _render_json(
    project: Mapping[str, Any],
    records: list[dict[str, Any]],
    *,
    exported_at: str,
) -> str:
    payload = {
        "project": {
            "id": project["id"],
            "title": project["title"],
            "genre": project["genre"],
        },
        "exported_at": exported_at,
        "lines": [
            {
                "beat_id": row["beat_id"],
                "beat_seq": row["beat_seq"],
                "take_id": row["take_id"],
                "turn_idx": row["turn_idx"],
                "type": row["type"],
                "who": row["who"],
                "text": row["text"],
                "subtext": row["subtext"],
            }
            for row in records
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def export_pack(
    project_id: int,
    db_path: str | Path,
    fmt: str = "md",
    only_used: bool = True,
    order: str = "chronological",
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """导出项目细节包。

    返回 `{"path": str, "count": int, "warning": str | None}`。
    """
    if fmt not in ("md", "json"):
        raise ExportError(f"不支持的导出格式: {fmt!r}")
    if order not in ("chronological", "type"):
        raise ExportError(f"不支持的排序方式: {order!r}")

    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        project = store.get_project(int(project_id))
        if project is None:
            raise StoreError(f"project 不存在: {project_id}")
        records = _collect_records(
            store, int(project_id), only_used=only_used, order=order
        )
    finally:
        conn.close()

    target_dir = Path(out_dir) if out_dir is not None else _default_out_dir()
    target_dir = target_dir.expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    exported_at = now_iso()
    slug = _slugify(project.title)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = _unique_path(target_dir, slug, fmt, stamp)

    if fmt == "md":
        content = _render_md(
            project.title, records, order=order, exported_at=exported_at
        )
    else:
        content = _render_json(
            {"id": project.id, "title": project.title, "genre": project.genre},
            records,
            exported_at=exported_at,
        )
    path.write_text(content, encoding="utf-8")

    warning = None if records else EMPTY_WARNING
    return {"path": str(path), "count": len(records), "warning": warning}


def toggle_line(store: Store, line_id: int, used: bool | None = None) -> Line:
    """切换/设置一行的 used；used=None 表示取反。返回更新后的 Line。"""
    line = store.get_line(int(line_id))
    if line is None:
        raise StoreError(f"line 不存在: {line_id}")
    target = (not line.used) if used is None else bool(used)
    return store.update_line(int(line_id), used=target)
