"""M6a 验收测试：细节包导出 + used 勾选（不调 LLM）。"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from apps.shixiejian.export_pack import ExportError, export_pack, toggle_line
from cli import main as cli_main
from core import db as db_module
from core.models import Beat, Line, Project, Take, Turn
from core.store import Store


def make_beat(project_id: int, seq: int) -> Beat:
    return Beat(
        project_id=project_id,
        seq=seq,
        scene={"location": "山门"},
        present=[
            {"name": "都灵", "goal": "拿到钥匙"},
            {"name": "喜子哥", "goal": "拦住都灵"},
        ],
        focus="都灵",
        silent=[],
        tone="日常",
        goals=[{"who": "都灵", "goal": "拿到钥匙"}],
        hard=[{"goal": "拿到钥匙", "evidence": "钥匙在桌上"}],
        forbid=["不得提到剑"],
        info_gap=[
            {"fact": "钥匙在桌上", "known_by": ["都灵"]},
            {"fact": "门外有人", "known_by": ["喜子哥"]},
        ],
        exit="两人离开山门",
        target_len=800,
    )


class TempDB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "app.db"
        self.out_dir = self.tmp / "exports"
        self.conn = db_module.open_db(self.db_path)
        self.store = Store(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    # -------------------------------------------------------------- fixtures
    def build_world(self):
        project = self.store.create_project(
            Project(title="试写间导出测试", genre="仙侠")
        )
        pid = int(project.id)

        # 先建 seq=2，确保排序不能依赖 id 大小。
        beat2 = self.store.create_beat(make_beat(pid, 2))
        beat1 = self.store.create_beat(make_beat(pid, 1))

        take2 = self.store.create_take(
            Take(beat_id=int(beat2.id), take_index=1, status="completed")
        )
        turn2 = self.store.create_turn(Turn(take_id=int(take2.id), idx=1))
        line_second = self.store.create_line(
            Line(
                take_id=int(take2.id),
                turn_id=int(turn2.id),
                type="dialogue",
                who="都灵",
                text="第二个 beat 的台词",
                used=True,
            )
        )

        take1 = self.store.create_take(
            Take(beat_id=int(beat1.id), take_index=1, status="completed")
        )
        turns = {
            idx: self.store.create_turn(Turn(take_id=int(take1.id), idx=idx))
            for idx in (1, 2, 3)
        }

        def add(key: str, idx: int, **kwargs):
            kwargs.setdefault("take_id", int(take1.id))
            kwargs.setdefault("turn_id", int(turns[idx].id))
            return self.store.create_line(Line(**kwargs))

        lines = {
            "dialogue1": add(
                "dialogue1",
                1,
                type="dialogue",
                who="都灵",
                text="把钥匙交出来",
                subtext="我早就知道",
                used=True,
            ),
            "action1": add(
                "action1",
                1,
                type="action",
                who="都灵",
                text="伸手",
                used=False,
            ),
            "narration": add(
                "narration",
                2,
                type="narration",
                who="",
                text="烛火晃了一下",
                used=True,
            ),
            "thought": add(
                "thought",
                2,
                type="thought",
                who="都灵",
                text="他果然在骗我",
                used=True,
            ),
            "dialogue3": add(
                "dialogue3",
                3,
                type="dialogue",
                who="喜子哥",
                text="给你",
                used=False,
            ),
            "reaction": add(
                "reaction",
                3,
                type="reaction",
                who="喜子哥",
                text="挑眉",
                used=True,
            ),
        }
        return project, beat1, beat2, lines, line_second

    def build_empty(self):
        project = self.store.create_project(Project(title="空项目", genre="悬疑"))
        pid = int(project.id)
        beat = self.store.create_beat(make_beat(pid, 1))
        take = self.store.create_take(
            Take(beat_id=int(beat.id), take_index=1, status="completed")
        )
        turn = self.store.create_turn(Turn(take_id=int(take.id), idx=1))
        self.store.create_line(
            Line(
                take_id=int(take.id),
                turn_id=int(turn.id),
                type="dialogue",
                who="都灵",
                text="没勾选的一句",
                used=False,
            )
        )
        return project

    # ---------------------------------------------------------------- tests
    def test_export_md_only_used_chronological(self):
        project, *_ = self.build_world()
        result = export_pack(
            int(project.id),
            self.db_path,
            fmt="md",
            only_used=True,
            order="chronological",
            out_dir=self.out_dir,
        )

        self.assertEqual(result["count"], 5)
        self.assertIsNone(result["warning"])
        path = Path(result["path"])
        self.assertTrue(path.exists())
        self.assertEqual(path.suffix, ".md")
        text = path.read_text(encoding="utf-8")

        self.assertIn("# 试写间导出测试 · 细节包", text)
        self.assertIn("## Beat 1", text)
        self.assertIn("## Beat 2", text)
        self.assertIn("[对白] 都灵：把钥匙交出来", text)
        self.assertIn("潜台词：我早就知道", text)
        self.assertIn("[旁白] —：烛火晃了一下", text)
        self.assertIn("[内心] 都灵：他果然在骗我", text)
        self.assertIn("[反应] 喜子哥：挑眉", text)
        # 未勾选的行不出现
        self.assertNotIn("伸手", text)
        self.assertNotIn("给你", text)

        # beat/turn 顺序：beat1 的所有行在 beat2 前；beat1 内按 turn。
        order = [
            "把钥匙交出来",
            "烛火晃了一下",
            "他果然在骗我",
            "挑眉",
            "第二个 beat 的台词",
        ]
        positions = [text.index(item) for item in order]
        self.assertEqual(positions, sorted(positions))

    def test_export_json_fields_and_order(self):
        project, *_ = self.build_world()
        result = export_pack(
            int(project.id),
            self.db_path,
            fmt="json",
            only_used=True,
            out_dir=self.out_dir,
        )
        self.assertEqual(result["count"], 5)
        payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))

        self.assertEqual(payload["project"]["title"], "试写间导出测试")
        self.assertTrue(payload["exported_at"])
        self.assertEqual(len(payload["lines"]), 5)
        expected_keys = {
            "beat_id",
            "beat_seq",
            "take_id",
            "turn_idx",
            "type",
            "who",
            "text",
            "subtext",
        }
        for row in payload["lines"]:
            self.assertEqual(set(row), expected_keys)

        self.assertEqual(
            [row["beat_seq"] for row in payload["lines"]], [1, 1, 1, 1, 2]
        )
        self.assertEqual(
            [row["turn_idx"] for row in payload["lines"]], [1, 2, 2, 3, 1]
        )
        self.assertEqual(
            [row["type"] for row in payload["lines"]],
            ["dialogue", "narration", "thought", "reaction", "dialogue"],
        )
        self.assertEqual(payload["lines"][0]["subtext"], "我早就知道")

    def test_export_all_includes_unused(self):
        project, *_ = self.build_world()
        result = export_pack(
            int(project.id),
            self.db_path,
            fmt="md",
            only_used=False,
            out_dir=self.out_dir,
        )
        self.assertEqual(result["count"], 7)
        text = Path(result["path"]).read_text(encoding="utf-8")
        self.assertIn("伸手", text)
        self.assertIn("给你", text)

    def test_export_order_type_groups(self):
        project, *_ = self.build_world()
        result = export_pack(
            int(project.id),
            self.db_path,
            fmt="json",
            only_used=True,
            order="type",
            out_dir=self.out_dir,
        )
        payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))
        self.assertEqual(
            [row["type"] for row in payload["lines"]],
            ["dialogue", "dialogue", "narration", "thought", "reaction"],
        )
        # 分组后仍保留 beat/turn 信息
        self.assertEqual(
            [row["beat_seq"] for row in payload["lines"]], [1, 2, 1, 1, 1]
        )

        md = export_pack(
            int(project.id),
            self.db_path,
            fmt="md",
            only_used=True,
            order="type",
            out_dir=self.out_dir,
        )
        text = Path(md["path"]).read_text(encoding="utf-8")
        self.assertLess(text.index("## 对白"), text.index("## 旁白"))
        self.assertLess(text.index("## 旁白"), text.index("## 内心"))
        self.assertLess(text.index("## 内心"), text.index("## 反应"))
        self.assertIn("beat 2 · 第 1 轮", text)

    def test_empty_shell_md_and_json(self):
        project = self.build_empty()
        md = export_pack(
            int(project.id), self.db_path, fmt="md", out_dir=self.out_dir
        )
        self.assertEqual(md["count"], 0)
        self.assertTrue(md["warning"])
        md_path = Path(md["path"])
        self.assertTrue(md_path.exists())
        self.assertIn("空壳", md_path.read_text(encoding="utf-8"))

        js = export_pack(
            int(project.id), self.db_path, fmt="json", out_dir=self.out_dir
        )
        self.assertEqual(js["count"], 0)
        self.assertTrue(js["warning"])
        payload = json.loads(Path(js["path"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["lines"], [])

    def test_toggle_line(self):
        _, _, _, lines, _ = self.build_world()
        line_id = int(lines["action1"].id)
        self.assertFalse(self.store.get_line(line_id).used)

        toggled = toggle_line(self.store, line_id)
        self.assertTrue(toggled.used)
        self.assertTrue(self.store.get_line(line_id).used)

        toggled = toggle_line(self.store, line_id)
        self.assertFalse(toggled.used)

        toggled = toggle_line(self.store, line_id, used=True)
        self.assertTrue(toggled.used)

        toggled = toggle_line(self.store, line_id, used=False)
        self.assertFalse(toggled.used)

    def test_bad_format_and_order(self):
        project, *_ = self.build_world()
        with self.assertRaises(ExportError):
            export_pack(int(project.id), self.db_path, fmt="txt", out_dir=self.out_dir)
        with self.assertRaises(ExportError):
            export_pack(
                int(project.id), self.db_path, order="random", out_dir=self.out_dir
            )

    def test_export_help_smoke(self):
        proc = subprocess.run(
            [sys.executable, str(SOURCE / "cli.py"), "export", "--help"],
            capture_output=True,
            text=True,
            cwd=str(SOURCE),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--format", "--only-used", "--all", "--order", "--out-dir"):
            self.assertIn(flag, proc.stdout)

    def test_cli_export_command(self):
        self.build_world()
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli_main(
                [
                    "export",
                    "试写间导出测试",
                    "--format",
                    "json",
                    "--all",
                    "--out-dir",
                    str(self.out_dir),
                    "--db",
                    str(self.db_path),
                    "--config",
                    str(SOURCE / "config.json"),
                ]
            )
        output = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("path: ", output)
        self.assertIn("count: 7", output)


if __name__ == "__main__":
    unittest.main()
