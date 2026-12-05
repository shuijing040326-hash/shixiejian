#!/usr/bin/env python3
"""试写间 CLI（M4）。

命令：
  init                 初始化数据库（建 8 表）
  doctor               检查 Python / 配置 / 数据库
  parse <md>           导入章纲；默认写 placeholder beat，--real 走 P1 真实解析
  voice extract <p>    从 1–2 章正文提取 voice profile（P0）
  voice calibrate <p> --character <name>   用 P2 生成 3 条校准样句（M2）
  voice rate <id> --sample s1 --rating ...   给样句评级
  voice apply <id>     应用评级，生成新的 active profile
  voice status <p>     查看项目的 voice profile 状态
  play <beat_id>       M5a 推演：P2 生成 + P3 判定（--no-judge 关闭）
  judge <take_id>      对已有 take 跑 P3，打印 judge_json
  export <project>     导出细节包（md/json，默认只导 used 行）
  lines toggle <id>    勾选/取消一行（--used on|off；默认取反）
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from core import config as config_module
from core import db as db_module
from core.config import ConfigError
from core.models import ValidationError
from core.store import Store, StoreError

MIN_PYTHON = (3, 10)
EXPECTED_TABLES = set(db_module.TABLE_NAMES)


def _db_path(args: argparse.Namespace, cfg: dict) -> Path:
    if getattr(args, "db", None):
        return Path(args.db).expanduser().resolve()
    return config_module.resolve_path(cfg, "db", args.config)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="config.json 路径（默认仓库根或 SHIXIEJIAN_CONFIG）")
    parser.add_argument("--db", help="数据库路径（默认取 config.paths.db）")


def cmd_init(args: argparse.Namespace) -> int:
    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    conn = db_module.open_db(db_path)
    try:
        tables = db_module.table_names(conn)
        print(f"config: {config_module.config_path(args.config)}")
        print(f"db: {db_path}")
        print(f"schema_version: {db_module.user_version(conn)}")
        print(f"tables ({len(tables)}): {', '.join(tables)}")
    finally:
        conn.close()
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    ok = True
    version = sys.version_info
    version_text = platform.python_version()
    if version >= MIN_PYTHON:
        print(f"python: {version_text} (ok, requires >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})")
    else:
        ok = False
        print(f"python: {version_text} (FAIL, requires >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})")

    try:
        cfg = config_module.load_config(args.config)
        print(f"config: {config_module.config_path(args.config)} (ok)")
    except ConfigError as exc:
        ok = False
        print(f"config: FAIL ({exc})")
        cfg = None

    if cfg is not None:
        db_path = _db_path(args, cfg)
        try:
            conn = db_module.open_db(db_path)
            try:
                tables = set(db_module.table_names(conn))
                missing = EXPECTED_TABLES - tables
                extra = tables - EXPECTED_TABLES
                schema = db_module.user_version(conn)
                print(f"db: {db_path} (schema_version={schema})")
                print(f"tables ({len(tables)}): {', '.join(sorted(tables))}")
                if missing:
                    ok = False
                    print(f"db: FAIL missing tables: {', '.join(sorted(missing))}")
                if extra:
                    print(f"db: WARN unexpected tables: {', '.join(sorted(extra))}")
                if schema != db_module.SCHEMA_VERSION:
                    ok = False
                    print(
                        f"db: FAIL schema_version={schema}, expected {db_module.SCHEMA_VERSION}"
                    )
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - 环境损坏
            ok = False
            print(f"db: FAIL ({exc})")

    print("status: ok" if ok else "status: FAIL")
    return 0 if ok else 1


def cmd_parse(args: argparse.Namespace) -> int:
    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    if args.replace and not args.real:
        print("parse failed: --replace 只支持与 --real 一起使用", file=sys.stderr)
        return 1
    if args.real:
        return _parse_real(args, cfg, db_path)

    from apps.shixiejian.parse_chapter import parse_chapter

    try:
        parse_chapter(
            md_path=args.md,
            project_name=args.project,
            db_path=db_path,
            title=args.title,
        )
    except (FileNotFoundError, ValueError, ValidationError, StoreError) as exc:
        print(f"parse failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _parse_real(args: argparse.Namespace, cfg: dict, db_path: Path) -> int:
    """M3：调 P1 解析章纲并落库（可选替换 + 备份）。"""
    from apps.shixiejian.parse_chapter import read_outline
    from core.llm import LLMClient, LLMError
    from core.parse import (
        BeatApplyError,
        P1ParseError,
        apply_beats,
        backup_db,
        parse_outline,
    )

    try:
        outline = read_outline(args.md)

        # 先只读项目与角色卡，关闭连接后再调 LLM，避免长事务。
        conn = db_module.open_db(db_path)
        try:
            store = Store(conn)
            project = _find_project(store, args.project)
            if project is None:
                print(f"project not found: {args.project}", file=sys.stderr)
                return 1
            characters = store.list_characters(project.id)  # type: ignore[arg-type]
        finally:
            conn.close()

        if len(characters) < 2:
            print(
                f"parse failed: 项目角色 {len(characters)} 个，P1 至少需要 2 个角色卡",
                file=sys.stderr,
            )
            return 1

        llm = LLMClient.from_config(cfg, model_key="model_parse")
        beats = parse_outline(
            outline,
            characters,
            llm,
            project.id,  # type: ignore[arg-type]
            config=cfg,
        )

        backup_path = None
        if args.replace:
            backups_dir = config_module.resolve_path(cfg, "backups", args.config)
            backup_path = backup_db(db_path, backups_dir)

        conn = db_module.open_db(db_path)
        try:
            created = apply_beats(
                Store(conn), project.id, beats, replace=args.replace  # type: ignore[arg-type]
            )
        finally:
            conn.close()
    except (
        FileNotFoundError,
        ValueError,
        ValidationError,
        StoreError,
        LLMError,
        BeatApplyError,
        P1ParseError,
    ) as exc:
        print(f"parse failed: {exc}", file=sys.stderr)
        return 1

    print(f"parsed(real): {args.md}")
    print(f"project: {project.title} (id={project.id})")
    print(f"beats: {len(created)}")
    for beat in created:
        print(
            f"  seq={beat.seq} focus={beat.focus} tone={beat.tone} "
            f"present={len(beat.present)} silent={len(beat.silent)} "
            f"hard={len(beat.hard)} info_gap={len(beat.info_gap)} "
            f"target_len={beat.target_len}"
        )
    if backup_path is not None:
        print(f"backup: {backup_path}")
    print(f"replaced: {str(bool(args.replace)).lower()}")
    return 0


def cmd_voice_status(args: argparse.Namespace) -> int:
    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        project = _find_project(store, args.project)
        if project is None:
            print(f"project not found: {args.project}", file=sys.stderr)
            return 1
        profiles = store.list_voice_profiles(project.id)  # type: ignore[arg-type]
        print(f"project: {project.title} (id={project.id})")
        if not profiles:
            print(
                "voice_profiles: none "
                "(run: python3 cli.py voice extract <project> --chapters a.txt,b.txt)"
            )
            print("active_voice_profile_id: null")
            return 0
        for profile in profiles:
            print(
                f"voice_profile: id={profile.id} version={profile.version} "
                f"status={profile.status} created_at={profile.created_at}"
            )
        print(f"active_voice_profile_id: {project.active_voice_profile_id}")
    finally:
        conn.close()
    return 0


def cmd_voice_extract(args: argparse.Namespace) -> int:
    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    paths = [item.strip() for item in str(args.chapters).split(",") if item.strip()]
    if not paths:
        print("--chapters 不能为空", file=sys.stderr)
        return 1

    conn = db_module.open_db(db_path)
    try:
        project = _find_project(Store(conn), args.project)
    finally:
        conn.close()
    if project is None:
        print(f"project not found: {args.project}", file=sys.stderr)
        return 1

    from apps.shixiejian.voice_studio import extract_from_files
    from core.llm import LLMClient, LLMError
    from core.voice import VoiceExtractionError

    try:
        llm = LLMClient.from_config(cfg)
        profile = extract_from_files(
            project.id,  # type: ignore[arg-type]
            paths,
            db_path,
            llm,
            config=cfg,
            source_meta={"genre": project.genre},
        )
    except (VoiceExtractionError, LLMError, FileNotFoundError) as exc:
        print(f"voice extract failed: {exc}", file=sys.stderr)
        return 1

    characters = profile.profile.get("characters") or {}
    examples = sum(
        len(voice.get("examples") or [])
        for voice in characters.values()
        if isinstance(voice, dict)
    )
    print(f"project: {project.title} (id={project.id})")
    print(
        f"voice_profile: id={profile.id} version={profile.version} "
        f"status={profile.status}"
    )
    print(f"characters: {len(characters)}")
    print(f"examples: {examples}")
    print(f"source_chapters: {', '.join(profile.source.get('chapters') or [])}")
    return 0


def cmd_voice_calibrate(args: argparse.Namespace) -> int:
    """M2：为 draft/calibrating profile 生成 3 条 P2 校准样句。"""
    from core.calibration import CalibrationError, generate_calibration_samples
    from core.llm import LLMClient, LLMError

    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)

    # 先只读项目与候选 profile，关闭连接后再调 LLM。
    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        project = _find_project(store, args.project)
        if project is None:
            print(f"project not found: {args.project}", file=sys.stderr)
            return 1
        profiles = store.list_voice_profiles(int(project.id))  # type: ignore[arg-type]
    finally:
        conn.close()

    candidates = [item for item in profiles if item.status in ("draft", "calibrating")]
    if not candidates:
        print(
            "voice calibrate failed: 没有 draft/calibrating profile；"
            "先 voice extract <project> --chapters ...",
            file=sys.stderr,
        )
        return 1
    profile = max(candidates, key=lambda item: item.version)

    try:
        llm = LLMClient.from_config(cfg, model_key="model_turn")
        conn = db_module.open_db(db_path)
        try:
            samples = generate_calibration_samples(
                Store(conn), int(profile.id), args.character, llm, cfg  # type: ignore[arg-type]
            )
        finally:
            conn.close()
    except (CalibrationError, LLMError, ValueError) as exc:
        print(f"voice calibrate failed: {exc}", file=sys.stderr)
        return 1

    print(f"project: {project.title} (id={project.id})")
    print(
        f"voice_profile: id={profile.id} version={profile.version} "
        "status=calibrating"
    )
    print(f"character: {args.character}")
    for sample in samples:
        output = sample.get("output") or {}
        print(f"  {sample['id']}: {sample.get('situation', '')}")
        for field in ("action", "line", "narration", "thought"):
            if output.get(field):
                print(f"    {field}: {output[field]}")
    print(
        "next: python3 cli.py voice rate "
        f"{profile.id} --sample s1 --rating use|polish|reject"
    )
    return 0


def cmd_voice_rate(args: argparse.Namespace) -> int:
    """M2：给单条校准样句评级。"""
    from core.calibration import CalibrationError, calibration_counts, rate_calibration_sample

    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        try:
            sample = rate_calibration_sample(
                store,
                args.profile_id,
                args.sample,
                args.rating,
                note=args.note or "",
                edited_text=args.edited,
            )
        except CalibrationError as exc:
            print(f"voice rate failed: {exc}", file=sys.stderr)
            return 1
        profile = store.get_voice_profile(args.profile_id)
    finally:
        conn.close()

    assert profile is not None
    counts = calibration_counts(profile)
    print(
        f"profile: id={profile.id} version={profile.version} "
        f"status={profile.status}"
    )
    print(f"sample: {sample['id']} rating={sample['rating']} note={sample.get('note', '')}")
    print(
        f"ratings: use={counts['use']} polish={counts['polish']} "
        f"reject={counts['reject']} / {counts['samples']}"
    )
    return 0


def cmd_voice_apply(args: argparse.Namespace) -> int:
    """M2：应用评级，生成新的 active profile 版本。"""
    from core.calibration import CalibrationError, apply_calibration, calibration_counts

    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        try:
            created = apply_calibration(store, args.profile_id)
        except CalibrationError as exc:
            print(f"voice apply failed: {exc}", file=sys.stderr)
            return 1
        old = store.get_voice_profile(args.profile_id)
        project = store.get_project(int(created.project_id))  # type: ignore[arg-type]
    finally:
        conn.close()

    counts = calibration_counts(created)
    print(
        f"old_profile: id={args.profile_id} "
        f"version={old.version if old else '?'} "
        f"status={old.status if old else '?'}"
    )
    print(
        f"new_profile: id={created.id} version={created.version} "
        f"status={created.status}"
    )
    print(
        "active_voice_profile_id: "
        f"{project.active_voice_profile_id if project else '?'}"
    )
    print(
        f"calibrated_examples: {counts['calibrated_examples']} "
        f"calibrated_rejections: {counts['calibrated_rejections']}"
    )
    return 0


def _find_project(store: Store, ref: str):
    if ref.isdigit():
        project = store.get_project(int(ref))
        if project is not None:
            return project
    return store.get_project_by_title(ref)


def cmd_play(args: argparse.Namespace) -> int:
    """M5a：对单个 beat 跑 P2 推演 + P3 判定（需要 active voice profile）。"""
    from apps.shixiejian.play_scene import PlayError, play_beat
    from core.llm import LLMClient, LLMError

    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    judge_enabled = getattr(args, "judge", True)
    try:
        llm = LLMClient.from_config(cfg, model_key="model_turn")
        judge_llm = (
            LLMClient.from_config(cfg, model_key="model_judge")
            if judge_enabled
            else None
        )
        summary = play_beat(
            args.beat_id,
            takes=args.takes,
            db_path=db_path,
            llm=llm,
            config=cfg,
            judge_llm=judge_llm,
        )
    except (PlayError, ValidationError, StoreError, LLMError, ValueError) as exc:
        print(f"play failed: {exc}", file=sys.stderr)
        return 1

    print(f"beat: id={summary['beat_id']} seq={summary['beat_seq']}")
    print(f"project: {summary['project']}")
    print(f"voice_profile: id={summary['voice_profile_id']} (active)")
    print(f"max_turns: {summary['max_turns']}")
    print(f"judge: {'on' if judge_enabled else 'off'}")
    for take in summary["takes"]:
        print(
            f"take {take['take_index']}: id={take['id']} "
            f"status={take['status']} turns={len(take['turns'])}"
        )
        if take.get("error"):
            print(f"  error: {take['error']}")
        judge = take.get("judge")
        if judge:
            print(
                f"  judge: status={judge.get('status')} "
                f"reason={judge.get('reason', '')}"
            )
        for turn in take["turns"]:
            who = turn.get("speaker") or "-"
            bits = []
            for field in ("action", "line", "narration", "thought"):
                if turn.get(field):
                    bits.append(f"{field}={turn[field]}")
            verdict = f" verdict={turn['verdict']}" if turn.get("verdict") else ""
            print(f"  [{turn['idx']}] {who} | " + " | ".join(bits) + verdict)
    print(f"knowledge: {len(summary['knowledge'])} facts")
    for row in summary["knowledge"]:
        print(f"  #{row['id']} known_by={','.join(row['known_by'])}  {row['fact']}")
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    """M5a：对已有 take 跑 P3，写 takes.judge_json 并打印。"""
    from core.judge import JudgeError, judge_take
    from core.llm import LLMClient, LLMError

    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    try:
        llm = LLMClient.from_config(cfg, model_key="model_judge")
        conn = db_module.open_db(db_path)
        try:
            store = Store(conn)
            judge_take(store, args.take_id, llm, cfg)
            take = store.get_take(args.take_id)
        finally:
            conn.close()
    except (JudgeError, ValidationError, StoreError, LLMError, ValueError) as exc:
        print(f"judge failed: {exc}", file=sys.stderr)
        return 1

    assert take is not None
    print(json.dumps(take.judge, ensure_ascii=False, indent=2))
    if args.verbose:
        print(f"take: id={take.id} beat_id={take.beat_id} status={take.status}")
        print(
            f"judge: status={take.judge.get('status')} "
            f"model={take.judge.get('model')} "
            f"prompt_hash={take.judge.get('prompt_hash')}"
        )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """M6a：把 used 行导出为 md/json。"""
    from apps.shixiejian.export_pack import ExportError, export_pack

    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        project = _find_project(store, args.project)
    finally:
        conn.close()
    if project is None:
        print(f"export failed: 项目不存在: {args.project}", file=sys.stderr)
        return 1

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = str(config_module.resolve_path(cfg, "exports", args.config))

    try:
        result = export_pack(
            int(project.id),  # type: ignore[arg-type]
            db_path,
            fmt=args.format,
            only_used=args.only_used,
            order=args.order,
            out_dir=out_dir,
        )
    except (ExportError, StoreError, OSError) as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 1

    print(f"path: {result['path']}")
    print(f"count: {result['count']}")
    if result.get("warning"):
        print(f"warning: {result['warning']}")
    return 0


def cmd_lines_toggle(args: argparse.Namespace) -> int:
    """M6a：切换/设置 lines.used。"""
    from apps.shixiejian.export_pack import toggle_line

    cfg = config_module.load_config(args.config)
    db_path = _db_path(args, cfg)
    used = None
    if args.used == "on":
        used = True
    elif args.used == "off":
        used = False

    conn = db_module.open_db(db_path)
    try:
        store = Store(conn)
        line = toggle_line(store, args.line_id, used=used)
    except StoreError as exc:
        print(f"lines toggle failed: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    print(
        f"line: id={line.id} used={'on' if line.used else 'off'} "
        f"type={line.type} who={line.who}"
    )
    print(f"text: {line.text}")
    return 0


def cmd_not_implemented(args: argparse.Namespace) -> int:
    print(f"not implemented until {args.until}", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 cli.py", description="试写间 M0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="初始化数据库")
    _add_common(init)
    init.set_defaults(func=cmd_init)

    doctor = sub.add_parser("doctor", help="检查运行环境与数据库")
    _add_common(doctor)
    doctor.set_defaults(func=cmd_doctor)

    parse = sub.add_parser("parse", help="导入章纲（默认 M0 空壳；--real 走 P1）")
    parse.add_argument("md", help=".md/.txt 章纲路径")
    parse.add_argument("--project", required=True, help="项目名")
    parse.add_argument("--title", help="项目标题（默认同项目名）")
    parse.add_argument(
        "--real",
        action="store_true",
        help="用 P1（LLM，llm.model_parse）真实解析；默认写 placeholder beat",
    )
    parse.add_argument(
        "--replace",
        action="store_true",
        help="替换已有 beats（先把 app.db 备份到 data/backups/）；仅与 --real 同用",
    )
    _add_common(parse)
    parse.set_defaults(func=cmd_parse)

    voice = sub.add_parser("voice", help="voice profile 相关")
    voice_sub = voice.add_subparsers(dest="voice_command", required=True)

    calibrate = voice_sub.add_parser(
        "calibrate", help="用 P2 生成 3 条校准样句（M2）"
    )
    calibrate.add_argument("project", help="项目名或 id")
    calibrate.add_argument("--character", required=True, help="要校准的角色名")
    _add_common(calibrate)
    calibrate.set_defaults(func=cmd_voice_calibrate)

    rate = voice_sub.add_parser("rate", help="给校准样句评级")
    rate.add_argument("profile_id", type=int, help="voice_profile id")
    rate.add_argument("--sample", required=True, help="样句 id，如 s1/s2/s3")
    rate.add_argument(
        "--rating", required=True, choices=("use", "polish", "reject")
    )
    rate.add_argument("--note", help="作者备注")
    rate.add_argument("--edited", help="polish 时的改写文本")
    _add_common(rate)
    rate.set_defaults(func=cmd_voice_rate)

    apply = voice_sub.add_parser("apply", help="应用评级，生成 active profile")
    apply.add_argument("profile_id", type=int, help="voice_profile id")
    _add_common(apply)
    apply.set_defaults(func=cmd_voice_apply)

    status = voice_sub.add_parser("status", help="查看项目 voice 状态")
    status.add_argument("project", help="项目名或 id")
    _add_common(status)
    status.set_defaults(func=cmd_voice_status)

    extract = voice_sub.add_parser("extract", help="从 1–2 章正文提取 voice profile")
    extract.add_argument("project", help="项目名或 id")
    extract.add_argument(
        "--chapters",
        required=True,
        help="逗号分隔的正文文件路径（1–2 个）",
    )
    _add_common(extract)
    extract.set_defaults(func=cmd_voice_extract)

    play = sub.add_parser("play", help="运行 take（M5a：P2 生成 + P3 判定）")
    play.add_argument("beat_id", type=int, help="beat id")
    play.add_argument("--takes", type=int, default=3, help="take 数量（默认 3）")
    play.add_argument(
        "--judge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用 P3 判定（默认启用；用 --no-judge 关闭）",
    )
    _add_common(play)
    play.set_defaults(func=cmd_play)

    judge = sub.add_parser("judge", help="对已有 take 跑 P3，打印 judge_json")
    judge.add_argument("take_id", type=int, help="take id")
    judge.add_argument("--verbose", action="store_true", help="额外打印 take/model/prompt_hash")
    _add_common(judge)
    judge.set_defaults(func=cmd_judge)

    export = sub.add_parser("export", help="导出细节包（M6a）")
    export.add_argument("project", help="项目名或 id")
    export.add_argument("--format", choices=("md", "json"), default="md")
    usage = export.add_mutually_exclusive_group()
    usage.add_argument(
        "--only-used", dest="only_used", action="store_true", help="只导 used 行（默认）"
    )
    usage.add_argument(
        "--all", dest="only_used", action="store_false", help="导出全部行（含未勾选）"
    )
    export.add_argument(
        "--order", choices=("chronological", "type"), default="chronological"
    )
    export.add_argument("--out-dir", help="输出目录（默认 config.paths.exports）")
    _add_common(export)
    export.set_defaults(func=cmd_export, only_used=True)

    lines = sub.add_parser("lines", help="细节行勾选")
    lines_sub = lines.add_subparsers(dest="lines_command", required=True)
    toggle = lines_sub.add_parser("toggle", help="切换/设置行的 used")
    toggle.add_argument("line_id", type=int, help="line id")
    toggle.add_argument("--used", choices=("on", "off"), help="显式设置；缺省取反")
    _add_common(toggle)
    toggle.set_defaults(func=cmd_lines_toggle)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1
    except StoreError as exc:
        print(f"store error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
