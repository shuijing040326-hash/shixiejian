"""试写间 · 桌面启动入口（M9 打包用）。

目标：把「本地 Web 应用」打成一个不依赖系统 Python 的单文件程序。
运行时仍然零第三方依赖，只用标准库。

用法：
    python3 app_main.py                       # 默认端口 8765，数据目录 ~/.shixiejian
    python3 app_main.py --port 8799
    python3 app_main.py --data-dir /tmp/sxj --no-browser

行为：
- 确保 data_dir 存在；未设置 SHIXIEJIAN_CONFIG 时指向 <data_dir>/config.json，
  文件不存在则调用 core.config.load_config 生成默认配置（会写盘）。
- DB 默认 <data_dir>/app.db，导出默认 <data_dir>/exports。
- 端口被占用时自动改用系统分配的随机端口（port=0）。
- 单实例锁：flock <data_dir>/.lock，拿不到就提示「已在运行」并退出。
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import config as config_module  # noqa: E402
from web.server import create_server  # noqa: E402

DEFAULT_PORT = 8765
DEFAULT_DATA_DIR = Path.home() / ".shixiejian"
DATA_DIR_ENV = "SHIXIEJIAN_DATA_DIR"
LOCK_FILENAME = ".lock"


def resolve_data_dir(arg: str | None) -> Path:
    """显式参数 > SHIXIEJIAN_DATA_DIR > ~/.shixiejian。"""
    if arg:
        return Path(arg).expanduser().resolve()
    env_value = os.environ.get(DATA_DIR_ENV)
    if env_value:
        return Path(env_value).expanduser().resolve()
    return DEFAULT_DATA_DIR.expanduser().resolve()


def prepare_config(data_dir: Path) -> Path:
    """保证 data_dir 里有 config.json，并返回其路径。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    explicit = os.environ.get(config_module.CONFIG_ENV)
    if explicit:
        # 用户已经指定了配置，尊重它（load_config 会按该路径读取/生成）。
        return config_module.config_path()
    target = data_dir / config_module.CONFIG_FILENAME
    os.environ[config_module.CONFIG_ENV] = str(target)
    if not target.exists():
        # load_config 在文件缺失时按默认值写盘。
        config_module.load_config()
    return target


def acquire_lock(data_dir: Path):
    """尝试拿 data_dir/.lock 的排他锁；成功返回文件句柄，失败返回 None。"""
    try:
        import fcntl
    except ImportError:  # 非 POSIX 平台：跳过锁
        return True
    handle = open(data_dir / LOCK_FILENAME, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def open_when_ready(url: str, delay: float = 0.4) -> None:
    timer = threading.Timer(delay, lambda: webbrowser.open(url))
    timer.daemon = True
    timer.start()


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="试写间 · 本地 Web 应用（单文件版）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"端口（默认 {DEFAULT_PORT}；被占用则随机）")
    parser.add_argument("--data-dir", help=f"数据目录（默认 ${DATA_DIR_ENV} 或 ~/.shixiejian）")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args(list(argv) if argv is not None else None)

    data_dir = resolve_data_dir(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    lock = acquire_lock(data_dir)
    if lock is None:
        print(f"已在运行：{data_dir / LOCK_FILENAME} 被占用（同一数据目录只允许一个实例）。")
        return 1

    try:
        config_path = prepare_config(data_dir)
        db_path = data_dir / "app.db"
        export_dir = data_dir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)

        server = None
        port_conflict = False
        for port in (args.port, 0):
            try:
                server = create_server(
                    host="127.0.0.1",
                    port=port,
                    db_path=db_path,
                    data_dir=data_dir,
                    export_dir=export_dir,
                )
                break
            except OSError as exc:
                if port == 0:
                    raise
                port_conflict = True
                print(f"端口 {port} 不可用（{exc}），改用系统分配的随机端口。", flush=True)

        assert server is not None
        host, port = server.server_address[:2]
        url = f"http://{host}:{port}/"
        print("试写间已启动")
        print(f"url:      {url}")
        print(f"db:       {server.app.db_path}")
        print(f"data_dir: {server.app.data_dir}")
        print(f"config:   {config_path}")
        if port_conflict:
            print(f"note:     默认端口 {args.port} 被占用，已切换端口")
        print("Ctrl+C 退出", flush=True)

        if not args.no_browser:
            open_when_ready(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nbye")
        finally:
            server.server_close()
    finally:
        if lock not in (True, None):
            lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
