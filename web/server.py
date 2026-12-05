"""试写间 M6b：本地 Web 应用（标准库 http.server + 单页 UI）。

边界：
- 只用标准库；不联网（LLM / provider 连接都走注入的 callable，测试用 fake）。
- 绑定 127.0.0.1，无账号；数据直接读写现有 DB（Store）。
- 不修改 core/、apps/、cli.py、prompts/；本文件只做 HTTP 适配与 JSON 序列化。

启动：
    python3 -m web.server --port 8765
    python3 web/server.py --db data/app.db --data-dir ~/.shixiejian

生产 LLM：`LLMClient.from_config(config, model_key=...)`。
测试：`create_server(..., llm_factory=fake_factory)`，完全离线。
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import mimetypes
import re
import sys
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qs, quote, unquote, urlsplit

# 允许 `python3 web/server.py` 与 `python3 -m web.server` 两种启动方式。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.shixiejian.export_pack import ExportError, export_pack, toggle_line  # noqa: E402
from apps.shixiejian.play_scene import PlayError, play_beat  # noqa: E402
from apps.shixiejian import stage as stage_module  # noqa: E402
from core import calibration as calibration_module  # noqa: E402
from core import config as config_module  # noqa: E402
from core import db as db_module  # noqa: E402
from core import provider as provider_module  # noqa: E402
from core import voice as voice_module  # noqa: E402
from core.llm import LLMClient, LLMError  # noqa: E402
from core.models import Character, Project, ValidationError  # noqa: E402
from core.parse import BeatApplyError, P1ParseError, apply_beats, parse_outline  # noqa: E402
from core.secrets import FileSecretStore, SecretStore, SecretStoreError  # noqa: E402
from core.store import Store, StoreError  # noqa: E402
from shell.settings import AppSettings, SettingsError  # noqa: E402

INDEX_PATH = Path(__file__).resolve().parent / "index.html"
DEFAULT_DATA_DIR = Path.home() / ".shixiejian"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 64 * 1024 * 1024

LLM_TASKS = ("voice", "parse", "turn", "judge")
MODEL_KEYS = {
    "voice": "model_voice",
    "parse": "model_parse",
    "turn": "model_turn",
    "judge": "model_judge",
}


# ---------------------------------------------------------------- 序列化
def to_jsonable(value: Any) -> Any:
    """dataclass / list / dict → JSON 可编码结构。"""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def default_llm_factory(task: str) -> LLMClient:
    """生产默认：按任务读取 config.json 里的模型名。"""
    cfg = config_module.load_config()
    model_key = MODEL_KEYS.get(task, "model_voice")
    return LLMClient.from_config(cfg, model_key=model_key)


# ---------------------------------------------------------------- 应用上下文
class AppContext:
    """server 的共享依赖；所有处理函数都从这里取。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        data_dir: str | Path | None = None,
        llm_factory: Callable[[str], Any] | None = None,
        config: Mapping[str, Any] | None = None,
        export_dir: str | Path | None = None,
        secret_store: SecretStore | None = None,
        provider_transport: Callable[..., Any] | None = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.data_dir = Path(data_dir).expanduser().resolve() if data_dir else DEFAULT_DATA_DIR
        self.llm_factory = llm_factory
        self.config = dict(config) if config is not None else config_module.load_config()
        self.provider_transport = provider_transport
        self._export_dir = Path(export_dir).expanduser().resolve() if export_dir else None
        self.secret_store = secret_store or FileSecretStore(self.data_dir / "secrets.json")

    @property
    def export_dir(self) -> Path:
        if self._export_dir is not None:
            return self._export_dir
        return config_module.resolve_path(self.config, "exports")

    def llm(self, task: str) -> Any:
        if self.llm_factory is not None:
            client = self.llm_factory(task)
        else:
            client = self._production_llm(task)
        if client is None:
            raise RuntimeError(f"llm_factory 未返回 {task} 模型")
        return client

    # ------------------------------------------------------------ 生产 LLM
    def _production_llm(self, task: str) -> LLMClient:
        """按 Settings 页保存的 provider/model/key 构造客户端。

        之前这里只用 config.json，导致 Settings 保存后不生效；现在以
        `<data_dir>/app_settings.json` + `secrets.json` 为准。
        """
        try:
            settings = AppSettings.load(self.data_dir)
        except SettingsError as exc:
            raise RuntimeError(f"读取 Settings 失败: {exc}") from exc
        api_key = self.secret_store.get(_key_name(settings.provider_id))
        try:
            provider = settings.provider_config(api_key=api_key)
        except Exception as exc:  # ProviderConfigError / SettingsError
            raise RuntimeError(f"Settings 中的 provider 配置无效: {exc}") from exc
        if provider.requires_key and not api_key:
            raise RuntimeError(
                f"{provider.provider_id} 还没有 API key；先在 Settings 保存 key"
            )
        model = provider.model_mapping.get(task, "")
        if not model:
            raise RuntimeError(f"Settings 缺少 {task} 模型映射")
        llm_cfg = self.config.get("llm") if isinstance(self.config, Mapping) else None
        llm_cfg = llm_cfg if isinstance(llm_cfg, Mapping) else {}
        return LLMClient(
            base_url=provider.base_url,
            model=model,
            api_key=provider.api_key,
            timeout=float(llm_cfg.get("timeout", 60)),
            max_retries=int(llm_cfg.get("max_retries", 3)),
        )

    @contextmanager
    def store(self):
        conn = db_module.open_db(self.db_path)
        try:
            yield Store(conn)
        finally:
            conn.close()


def _key_name(provider_id: str) -> str:
    return f"provider:{provider_id}"


def _preset_payload() -> list[dict[str, Any]]:
    return [copy.deepcopy(provider_module.PROVIDER_PRESETS[key]) for key in provider_module.preset_ids()]


# ---------------------------------------------------------------- server
class ShixiejianHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: AppContext) -> None:
        self.app = app
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server_version = "Shixiejian/0.6b"
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------ HTTP 框架
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        # 本地应用：安静一点，避免把请求体/密钥写进日志。
        sys.stderr.write("[web] " + (fmt % args) + "\n")

    @property
    def app(self) -> AppContext:
        return self.server.app  # type: ignore[attr-defined]

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Allow", "GET, POST, PUT, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def _dispatch(self, method: str) -> None:
        try:
            self._route(method)
        except HTTPError as exc:
            self._send_error(exc.status, exc.message, exc.details)
        except (ValidationError, StoreError, SettingsError, SecretStoreError,
                calibration_module.CalibrationError, voice_module.VoiceExtractionError,
                P1ParseError, BeatApplyError, ExportError, PlayError,
                stage_module.StageError,
                provider_module.ProviderConfigError, ValueError, KeyError) as exc:
            self._send_error(400, f"{type(exc).__name__}: {exc}")
        except LLMError as exc:
            self._send_error(502, f"模型调用失败：{exc}")
        except Exception as exc:  # noqa: BLE001 - 本地服务不能因单个请求崩溃
            self._send_error(500, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ 工具
    def _path(self) -> tuple[str, dict[str, list[str]]]:
        parsed = urlsplit(self.path)
        return unquote(parsed.path), parse_qs(parsed.query)

    def _read_json(self) -> dict[str, Any]:
        length_text = self.headers.get("Content-Length") or "0"
        try:
            length = int(length_text)
        except ValueError as exc:
            raise HTTPError(400, f"Content-Length 非法: {length_text}") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise HTTPError(413, f"请求体过大（{length} 字节）")
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPError(400, f"请求体不是合法 JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HTTPError(400, "请求体顶层必须是 JSON 对象")
        return parsed

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(to_jsonable(payload), ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error(
        self,
        status: int,
        message: str,
        details: Any = None,
    ) -> None:
        payload: dict[str, Any] = {"error": str(message)}
        if details not in (None, [], ""):
            payload["details"] = to_jsonable(details)
        self._send_json(payload, status=status)

    # ------------------------------------------------------------ 路由
    def _route(self, method: str) -> None:
        path, query = self._path()

        if method == "GET" and path in ("/", "/index.html"):
            self._serve_index()
            return

        if path == "/api/health" and method == "GET":
            self._send_json({
                "ok": True,
                "app": "试写间",
                "milestone": "M6b",
                "db": str(self.app.db_path),
                "data_dir": str(self.app.data_dir),
            })
            return

        if path == "/api/projects":
            if method == "GET":
                self._list_projects()
            elif method == "POST":
                self._create_project()
            else:
                raise HTTPError(405, "只支持 GET/POST")
            return

        if path == "/api/settings":
            if method == "GET":
                self._get_settings()
            elif method == "POST":
                self._post_settings()
            else:
                raise HTTPError(405, "只支持 GET/POST")
            return

        if path == "/api/provider/test" and method == "POST":
            self._test_provider()
            return

        if path == "/api/voice/extract" and method == "POST":
            self._voice_extract()
            return

        if path == "/api/voice/calibrate" and method == "POST":
            self._voice_calibrate()
            return

        if path == "/api/voice/rate" and method == "POST":
            self._voice_rate()
            return

        if path == "/api/voice/apply" and method == "POST":
            self._voice_apply()
            return

        if path == "/api/parse" and method == "POST":
            self._parse()
            return

        if path == "/api/play" and method == "POST":
            self._play()
            return

        if path == "/api/stage/start" and method == "POST":
            self._stage_start()
            return

        if path == "/api/lines/toggle" and method == "POST":
            self._toggle_line()
            return

        match = re.fullmatch(r"/api/project/(\d+)", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._project_detail(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/project/(\d+)/characters", path)
        if match:
            if method != "POST":
                raise HTTPError(405, "只支持 POST")
            self._create_character(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/character/(\d+)", path)
        if match:
            if method != "PUT":
                raise HTTPError(405, "只支持 PUT")
            self._update_character(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/voice/profile/(\d+)", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._voice_profile(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/take/(\d+)", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._take_detail(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/stage/(\d+)", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._stage_detail(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/stage/(\d+)/continue", path)
        if match:
            if method != "POST":
                raise HTTPError(405, "只支持 POST")
            self._stage_continue(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/stage/(\d+)/next", path)
        if match:
            if method != "POST":
                raise HTTPError(405, "只支持 POST")
            self._stage_next(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/stage/(\d+)/act", path)
        if match:
            if method != "POST":
                raise HTTPError(405, "只支持 POST")
            self._stage_act(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/stage/(\d+)/skip", path)
        if match:
            if method != "POST":
                raise HTTPError(405, "只支持 POST")
            self._stage_skip(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/stage/(\d+)/inject", path)
        if match:
            if method != "POST":
                raise HTTPError(405, "只支持 POST")
            self._stage_inject(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/stage/(\d+)/stop", path)
        if match:
            if method != "POST":
                raise HTTPError(405, "只支持 POST")
            self._stage_stop(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/export/(\d+)", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._export(int(match.group(1)), query)
            return

        # UI 辅助：项目内 lines / takes 列表（不在 M6b 硬性端点里，但 Detail Pack 需要）。
        match = re.fullmatch(r"/api/project/(\d+)/lines", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._project_lines(int(match.group(1)), query)
            return

        match = re.fullmatch(r"/api/project/(\d+)/takes", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._project_takes(int(match.group(1)))
            return

        match = re.fullmatch(r"/api/project/(\d+)/stages", path)
        if match:
            if method != "GET":
                raise HTTPError(405, "只支持 GET")
            self._project_stages(int(match.group(1)))
            return

        raise HTTPError(404, f"没有这个接口：{method} {path}")

    # ------------------------------------------------------------ 静态 / 项目
    def _serve_index(self) -> None:
        if not INDEX_PATH.exists():
            raise HTTPError(500, f"index.html 不存在: {INDEX_PATH}")
        body = INDEX_PATH.read_bytes()
        self._send_bytes(200, body, "text/html; charset=utf-8")

    def _list_projects(self) -> None:
        with self.app.store() as store:
            projects = store.list_projects()
        self._send_json({"projects": [to_jsonable(item) for item in projects]})

    def _create_project(self) -> None:
        body = self._read_json()
        title = str(body.get("title") or "").strip()
        if not title:
            raise HTTPError(400, "title 不能为空")
        genre = str(body.get("genre") or "")
        pov = body.get("pov_character_id")
        if pov is not None:
            pov = int(pov)
        with self.app.store() as store:
            project = store.create_project(
                Project(title=title, genre=genre, pov_character_id=pov)
            )
        self._send_json({"project": to_jsonable(project)}, status=201)

    def _project_detail(self, project_id: int) -> None:
        with self.app.store() as store:
            project = store.get_project(project_id)
            if project is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            characters = store.list_characters(project_id)
            beats = store.list_beats(project_id)
            profiles = store.list_voice_profiles(project_id)
        self._send_json({
            "project": to_jsonable(project),
            "characters": to_jsonable(characters),
            "beats": to_jsonable(beats),
            "voice_profiles": to_jsonable(profiles),
        })

    def _create_character(self, project_id: int) -> None:
        body = self._read_json()
        name = str(body.get("name") or "").strip()
        if not name:
            raise HTTPError(400, "name 不能为空")
        with self.app.store() as store:
            if store.get_project(project_id) is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            if store.get_character_by_name(project_id, name) is not None:
                raise HTTPError(409, f"角色已存在: {name}")
            character = store.create_character(
                Character(
                    project_id=project_id,
                    name=name,
                    role=str(body.get("role") or ""),
                    persona=str(body.get("persona") or ""),
                    secret=str(body.get("secret") or ""),
                )
            )
        self._send_json({"character": to_jsonable(character)}, status=201)

    def _update_character(self, character_id: int) -> None:
        body = self._read_json()
        allowed = {"name", "role", "persona", "secret", "attitudes"}
        changes = {key: body[key] for key in allowed if key in body}
        if not changes:
            raise HTTPError(400, "没有可更新的字段（name/role/persona/secret/attitudes）")
        if "name" in changes:
            changes["name"] = str(changes["name"]).strip()
        with self.app.store() as store:
            if store.get_character(character_id) is None:
                raise HTTPError(404, f"character 不存在: {character_id}")
            character = store.update_character(character_id, **changes)
        self._send_json({"character": to_jsonable(character)})

    # ------------------------------------------------------------ voice
    def _voice_extract(self) -> None:
        body = self._read_json()
        project_id = int(body.get("project_id") or 0)
        if project_id <= 0:
            raise HTTPError(400, "project_id 必须是正整数")
        chapter_texts = body.get("chapter_texts")
        if not isinstance(chapter_texts, list) or not chapter_texts:
            raise HTTPError(400, "chapter_texts 必须是非空数组（1–2 章正文）")
        genre = body.get("genre")
        if genre is not None and not isinstance(genre, str):
            raise HTTPError(400, "genre 必须是字符串")

        llm = self.app.llm("voice")
        with self.app.store() as store:
            project = store.get_project(project_id)
            if project is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            characters = store.list_characters(project_id)
            if not characters:
                raise HTTPError(400, "项目还没有角色卡；先在 Projects 里加角色")
            profile = voice_module.extract_voice_profile(
                store,
                project_id,
                chapter_texts,
                characters,
                llm,
                source_meta={"genre": genre if genre is not None else project.genre},
                config=self.app.config,
            )
        self._send_json({"profile": to_jsonable(profile)}, status=201)

    def _voice_profile(self, project_id: int) -> None:
        with self.app.store() as store:
            project = store.get_project(project_id)
            if project is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            profiles = store.list_voice_profiles(project_id)
            active = voice_module.active_profile(store, project_id)
        drafts = [item for item in profiles if item.status in ("draft", "calibrating")]
        draft = max(drafts, key=lambda item: item.version) if drafts else None
        self._send_json({
            "active": to_jsonable(active),
            "draft": to_jsonable(draft),
            "profiles": to_jsonable(profiles),
        })

    def _resolve_profile(self, store: Store, project_id: int, explicit: Any) -> Any:
        if explicit is not None:
            profile = store.get_voice_profile(int(explicit))
            if profile is None:
                raise HTTPError(404, f"voice_profile 不存在: {explicit}")
            return profile
        candidates = [
            item for item in store.list_voice_profiles(project_id)
            if item.status in ("draft", "calibrating")
        ]
        if not candidates:
            raise HTTPError(400, "没有可校准的 draft/calibrating voice profile；先提取 voice")
        return max(candidates, key=lambda item: item.version)

    def _voice_calibrate(self) -> None:
        body = self._read_json()
        project_id = int(body.get("project_id") or 0)
        character = str(body.get("character") or "").strip()
        if project_id <= 0:
            raise HTTPError(400, "project_id 必须是正整数")
        if not character:
            raise HTTPError(400, "character 不能为空")
        llm = self.app.llm("turn")
        with self.app.store() as store:
            if store.get_project(project_id) is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            profile = self._resolve_profile(store, project_id, body.get("profile_id"))
            samples = calibration_module.generate_calibration_samples(
                store,
                int(profile.id),
                character,
                llm,
                self.app.config,
            )
        self._send_json({
            "profile_id": profile.id,
            "profile_version": profile.version,
            "samples": to_jsonable(samples),
        }, status=201)

    def _voice_rate(self) -> None:
        body = self._read_json()
        profile_id = int(body.get("profile_id") or 0)
        sample_id = str(body.get("sample_id") or "").strip()
        rating = str(body.get("rating") or "").strip()
        if profile_id <= 0:
            raise HTTPError(400, "profile_id 必须是正整数")
        if not sample_id:
            raise HTTPError(400, "sample_id 不能为空")
        with self.app.store() as store:
            sample = calibration_module.rate_calibration_sample(
                store,
                profile_id,
                sample_id,
                rating,
                str(body.get("note") or ""),
                body.get("edited_text"),
            )
        self._send_json({"sample": to_jsonable(sample)})

    def _voice_apply(self) -> None:
        body = self._read_json()
        profile_id = int(body.get("profile_id") or 0)
        if profile_id <= 0:
            raise HTTPError(400, "profile_id 必须是正整数")
        with self.app.store() as store:
            created = calibration_module.apply_calibration(store, profile_id)
            counts = calibration_module.calibration_counts(created)
        self._send_json({
            "profile": to_jsonable(created),
            "counts": counts,
            "active_voice_profile_id": created.id,
        })

    # ------------------------------------------------------------ parse / play
    def _parse(self) -> None:
        body = self._read_json()
        project_id = int(body.get("project_id") or 0)
        outline = body.get("outline")
        if project_id <= 0:
            raise HTTPError(400, "project_id 必须是正整数")
        if not isinstance(outline, str) or not outline.strip():
            raise HTTPError(400, "outline 不能为空")

        with self.app.store() as store:
            project = store.get_project(project_id)
            if project is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            characters = store.list_characters(project_id)
        if len(characters) < 2:
            raise HTTPError(400, "P1 至少需要 2 个角色卡；先在 Projects 里加角色")

        llm = self.app.llm("parse")
        beats = parse_outline(
            outline,
            characters,
            llm,
            project_id,
            config=self.app.config,
        )
        with self.app.store() as store:
            created = apply_beats(store, project_id, beats, replace=True)
        self._send_json({
            "project_id": project_id,
            "count": len(created),
            "beats": to_jsonable(created),
        })

    def _play(self) -> None:
        body = self._read_json()
        beat_id = int(body.get("beat_id") or 0)
        takes = body.get("takes", 1)
        if beat_id <= 0:
            raise HTTPError(400, "beat_id 必须是正整数")
        try:
            takes = int(takes)
        except (TypeError, ValueError) as exc:
            raise HTTPError(400, "takes 必须是整数") from exc
        if takes < 1 or takes > 5:
            raise HTTPError(400, "takes 必须在 1–5 之间")

        summary = play_beat(
            beat_id,
            takes=takes,
            db_path=self.app.db_path,
            llm=self.app.llm("turn"),
            config=self.app.config,
            judge_llm=self.app.llm("judge"),
        )
        self._send_json(summary)

    def _take_detail(self, take_id: int) -> None:
        with self.app.store() as store:
            take = store.get_take(take_id)
            if take is None:
                raise HTTPError(404, f"take 不存在: {take_id}")
            turns = store.list_turns(take_id)
            lines = store.list_lines(take_id)
        grouped: dict[int, list[dict[str, Any]]] = {}
        for line in lines:
            if line.turn_id is not None:
                grouped.setdefault(int(line.turn_id), []).append(to_jsonable(line))
        turn_payload = []
        for turn in turns:
            item = to_jsonable(turn)
            item["lines"] = grouped.get(int(turn.id), [])  # type: ignore[arg-type]
            turn_payload.append(item)
        self._send_json({
            "take": to_jsonable(take),
            "turns": turn_payload,
            "lines": to_jsonable(lines),
            "judge": to_jsonable(take.judge or {}),
        })

    # ------------------------------------------------------------ stage
    def _stage_limit(self, body: Mapping[str, Any]) -> int:
        value = body.get("max_turns", stage_module.DEFAULT_TURNS)
        try:
            limit = int(value)
        except (TypeError, ValueError) as exc:
            raise HTTPError(400, "max_turns 必须是整数") from exc
        if limit < 1 or limit > stage_module.MAX_TURNS_CAP:
            raise HTTPError(
                400, f"max_turns 必须在 1–{stage_module.MAX_TURNS_CAP} 之间"
            )
        return limit

    def _stage_budget(self, body: Mapping[str, Any]) -> dict[str, Any]:
        limits: dict[str, Any] = {}
        if body.get("max_calls") is not None:
            try:
                max_calls = int(body.get("max_calls"))
            except (TypeError, ValueError) as exc:
                raise HTTPError(400, "max_calls 必须是非负整数") from exc
            if max_calls < 0:
                raise HTTPError(400, "max_calls 必须是非负整数")
            limits["max_calls"] = max_calls
        if body.get("max_cost") is not None:
            try:
                max_cost = float(body.get("max_cost"))
            except (TypeError, ValueError) as exc:
                raise HTTPError(400, "max_cost 必须是非负数字") from exc
            if max_cost < 0:
                raise HTTPError(400, "max_cost 不能小于 0")
            limits["max_cost"] = max_cost
        return limits

    def _stage_start(self) -> None:
        body = self._read_json()
        try:
            beat_id = int(body.get("beat_id") or 0)
        except (TypeError, ValueError) as exc:
            raise HTTPError(400, "beat_id 必须是正整数") from exc
        if beat_id <= 0:
            raise HTTPError(400, "beat_id 必须是正整数")
        limit = self._stage_limit(body)
        budget = self._stage_budget(body)
        narrator_event = body.get("narrator_event")
        if narrator_event is not None:
            narrator_event = str(narrator_event)
        mode = str(body.get("mode") or "god")
        if mode not in ("god", "character"):
            raise HTTPError(400, "mode 只能是 god 或 character")
        if mode == "character":
            try:
                possess_id = int(body.get("possess_character_id") or 0)
            except (TypeError, ValueError) as exc:
                raise HTTPError(400, "possess_character_id 必须是正整数") from exc
            if possess_id <= 0:
                raise HTTPError(400, "possess_character_id 必须是正整数")
            summary = stage_module.start_character_stage(
                beat_id,
                possess_id,
                max_turns=limit,
                db_path=self.app.db_path,
                llm=self.app.llm("turn"),
                judge_llm=self.app.llm("judge"),
                config=self.app.config,
                narrator_event=narrator_event,
                **budget,
            )
        else:
            summary = stage_module.start_stage(
                beat_id,
                max_turns=limit,
                db_path=self.app.db_path,
                llm=self.app.llm("turn"),
                judge_llm=self.app.llm("judge"),
                config=self.app.config,
                narrator_event=narrator_event,
                **budget,
            )
        self._send_json(summary)

    def _stage_continue(self, take_id: int) -> None:
        body = self._read_json()
        limit = self._stage_limit(body)
        summary = stage_module.continue_stage(
            take_id,
            max_turns=limit,
            db_path=self.app.db_path,
            llm=self.app.llm("turn"),
            judge_llm=self.app.llm("judge"),
            config=self.app.config,
        )
        self._send_json(summary)

    def _stage_next(self, take_id: int) -> None:
        body = self._read_json()
        limit = self._stage_limit(body)
        summary = stage_module.next_scene(
            take_id,
            max_turns=limit,
            db_path=self.app.db_path,
            llm=self.app.llm("turn"),
            judge_llm=self.app.llm("judge"),
            config=self.app.config,
        )
        self._send_json(summary)

    def _stage_act(self, take_id: int) -> None:
        body = self._read_json()
        if body.get("skip"):
            summary = stage_module.skip_character_turn(
                take_id,
                db_path=self.app.db_path,
                llm=self.app.llm("turn"),
                judge_llm=self.app.llm("judge"),
                config=self.app.config,
            )
            self._send_json(summary)
            return
        summary = stage_module.submit_character_turn(
            take_id,
            action=str(body.get("action") or ""),
            line=str(body.get("line") or ""),
            thought=str(body.get("thought") or ""),
            narration=str(body.get("narration") or ""),
            subtext=str(body.get("subtext") or ""),
            db_path=self.app.db_path,
            llm=self.app.llm("turn"),
            judge_llm=self.app.llm("judge"),
            config=self.app.config,
        )
        self._send_json(summary)

    def _stage_skip(self, take_id: int) -> None:
        summary = stage_module.skip_character_turn(
            take_id,
            db_path=self.app.db_path,
            llm=self.app.llm("turn"),
            judge_llm=self.app.llm("judge"),
            config=self.app.config,
        )
        self._send_json(summary)

    def _stage_inject(self, take_id: int) -> None:
        body = self._read_json()
        text = str(body.get("text") or "").strip()
        if not text:
            raise HTTPError(400, "text 不能为空")
        result = stage_module.inject_narrator(
            take_id, text, db_path=self.app.db_path, config=self.app.config
        )
        self._send_json(result)

    def _stage_stop(self, take_id: int) -> None:
        result = stage_module.stop_stage(
            take_id, db_path=self.app.db_path, config=self.app.config
        )
        self._send_json(result)

    def _stage_detail(self, take_id: int) -> None:
        result = stage_module.get_stage(
            take_id, db_path=self.app.db_path, config=self.app.config
        )
        self._send_json(result)

    def _project_stages(self, project_id: int) -> None:
        result = stage_module.list_stages(
            project_id, db_path=self.app.db_path, config=self.app.config
        )
        self._send_json(result)

    # ------------------------------------------------------------ lines / export
    def _toggle_line(self) -> None:
        body = self._read_json()
        line_id = int(body.get("line_id") or 0)
        if line_id <= 0:
            raise HTTPError(400, "line_id 必须是正整数")
        used = body.get("used")
        if used is not None and not isinstance(used, bool):
            raise HTTPError(400, "used 必须是布尔值或省略")
        with self.app.store() as store:
            line = toggle_line(store, line_id, used)
        self._send_json({"line": to_jsonable(line)})

    def _project_lines(self, project_id: int, query: Mapping[str, list[str]]) -> None:
        only_used = str((query.get("only_used") or ["0"])[0]).lower() in ("1", "true", "yes")
        with self.app.store() as store:
            beats = store.list_beats(project_id)
            if store.get_project(project_id) is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            rows: list[dict[str, Any]] = []
            for beat in beats:
                for take in store.list_takes(int(beat.id)):  # type: ignore[arg-type]
                    turns = {
                        int(turn.id): turn
                        for turn in store.list_turns(int(take.id))  # type: ignore[arg-type]
                    }
                    for line in store.list_lines(int(take.id), only_used=only_used):  # type: ignore[arg-type]
                        turn = turns.get(int(line.turn_id)) if line.turn_id else None
                        item = to_jsonable(line)
                        item.update({
                            "beat_id": beat.id,
                            "beat_seq": beat.seq,
                            "take_id": take.id,
                            "take_index": take.take_index,
                            "turn_idx": turn.idx if turn else 0,
                        })
                        rows.append(item)
        self._send_json({"project_id": project_id, "lines": rows})

    def _project_takes(self, project_id: int) -> None:
        with self.app.store() as store:
            if store.get_project(project_id) is None:
                raise HTTPError(404, f"project 不存在: {project_id}")
            rows: list[dict[str, Any]] = []
            for beat in store.list_beats(project_id):
                for take in store.list_takes(int(beat.id)):  # type: ignore[arg-type]
                    item = to_jsonable(take)
                    item["beat_seq"] = beat.seq
                    rows.append(item)
        self._send_json({"project_id": project_id, "takes": rows})

    def _export(self, project_id: int, query: Mapping[str, list[str]]) -> None:
        fmt = str((query.get("format") or ["md"])[0]).lower()
        if fmt not in ("md", "json"):
            raise HTTPError(400, "format 只支持 md/json")
        only_used = str((query.get("only_used") or ["1"])[0]).lower() not in ("0", "false", "no")
        order = str((query.get("order") or ["chronological"])[0])
        result = export_pack(
            project_id,
            self.app.db_path,
            fmt=fmt,
            only_used=only_used,
            order=order,
            out_dir=self.app.export_dir,
        )
        path = Path(result["path"])
        if not path.exists():
            raise HTTPError(500, f"导出文件未生成: {path}")
        body = path.read_bytes()
        content_type = (
            "text/markdown; charset=utf-8" if fmt == "md"
            else "application/json; charset=utf-8"
        )
        ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "-", path.name) or f"export.{fmt}"
        disposition = (
            f"attachment; filename=\"{ascii_name}\"; "
            f"filename*=UTF-8''{quote(path.name)}"
        )
        self._send_bytes(
            200,
            body,
            content_type,
            headers={
                "Content-Disposition": disposition,
                # HTTP header 只能是 latin-1；中文路径用 percent-encoding。
                "X-Export-Path": quote(str(path), safe="/"),
                "X-Export-Count": str(result["count"]),
            },
        )

    # ------------------------------------------------------------ settings
    def _get_settings(self) -> None:
        settings = AppSettings.load(self.app.data_dir)
        payload = settings.to_dict()
        payload.update({
            "providers": _preset_payload(),
            "model_slots": list(provider_module.MODEL_SLOTS),
            "model_slot_labels": dict(provider_module.MODEL_SLOT_LABELS),
            "has_key": self.app.secret_store.exists(_key_name(settings.provider_id)),
            "key_storage": "FileSecretStore(0600)",
        })
        self._send_json(payload)

    def _post_settings(self) -> None:
        body = self._read_json()
        current = AppSettings.load(self.app.data_dir)
        provider_id = str(body.get("provider_id") or current.provider_id)
        preset = provider_module.PROVIDER_PRESETS.get(provider_id)
        base_url = str(body.get("base_url") or (preset or {}).get("base_url") or current.base_url)
        mapping = body.get("model_mapping")
        if not isinstance(mapping, Mapping):
            mapping = (preset or {}).get("default_models") or current.model_mapping
        price_overrides = body.get("price_overrides")
        if price_overrides is None:
            price_overrides = current.price_overrides

        settings = AppSettings(
            data_dir=str(self.app.data_dir),
            provider_id=provider_id,
            base_url=base_url,
            model_mapping=dict(mapping),
            price_overrides=dict(price_overrides),
            theme=str(body.get("theme") or current.theme),
            language=str(body.get("language") or current.language),
        ).validate()
        settings.save()

        key_saved = None
        if body.get("clear_key"):
            key_saved = self.app.secret_store.delete(_key_name(provider_id))
        api_key = body.get("api_key")
        if isinstance(api_key, str) and api_key.strip():
            self.app.secret_store.set(_key_name(provider_id), api_key.strip())
            key_saved = True

        payload = settings.to_dict()
        payload.update({
            "providers": _preset_payload(),
            "model_slots": list(provider_module.MODEL_SLOTS),
            "model_slot_labels": dict(provider_module.MODEL_SLOT_LABELS),
            "has_key": self.app.secret_store.exists(_key_name(provider_id)),
            "key_storage": "FileSecretStore(0600)",
            "key_saved": key_saved,
        })
        self._send_json(payload)

    def _test_provider(self) -> None:
        body = self._read_json()
        provider_id = str(body.get("provider_id") or "").strip()
        if not provider_id:
            raise HTTPError(400, "provider_id 不能为空")
        preset = provider_module.PROVIDER_PRESETS.get(provider_id)
        if preset is None:
            raise HTTPError(400, f"未知 provider: {provider_id}")
        base_url = str(body.get("base_url") or preset.get("base_url") or "")
        model = str(body.get("model") or "")
        api_key = body.get("api_key")
        if not isinstance(api_key, str) or not api_key.strip():
            api_key = self.app.secret_store.get(_key_name(provider_id))
        mapping = {
            slot: model or str((preset.get("default_models") or {}).get(slot) or "test-model")
            for slot in provider_module.MODEL_SLOTS
        }
        cfg = provider_module.ProviderConfig(
            provider_id=provider_id,
            base_url=base_url,
            model_mapping=mapping,
            api_key=api_key,
        )
        result = provider_module.test_connection(
            cfg,
            model=model or None,
            api_key=api_key,
            transport=self.app.provider_transport,
        )
        self._send_json(result)


class HTTPError(Exception):
    def __init__(self, status: int, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.details = details


# ---------------------------------------------------------------- 工厂 / CLI
def create_server(
    host: str = DEFAULT_HOST,
    port: int = 0,
    *,
    db_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    config: Mapping[str, Any] | None = None,
    export_dir: str | Path | None = None,
    secret_store: SecretStore | None = None,
    provider_transport: Callable[..., Any] | None = None,
) -> ShixiejianHTTPServer:
    cfg = dict(config) if config is not None else config_module.load_config()
    db = Path(db_path) if db_path else config_module.resolve_path(cfg, "db")
    app = AppContext(
        db,
        data_dir=data_dir,
        llm_factory=llm_factory,
        config=cfg,
        export_dir=export_dir,
        secret_store=secret_store,
        provider_transport=provider_transport,
    )
    # 确保 DB / 8 表存在，避免第一个请求才炸。
    conn = db_module.open_db(app.db_path)
    conn.close()
    return ShixiejianHTTPServer((host, int(port)), app)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="试写间本地 Web 应用（M6b）")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--db", help="SQLite 路径（默认 config.paths.db）")
    parser.add_argument("--data-dir", help="设置/密钥目录（默认 ~/.shixiejian）")
    parser.add_argument("--export-dir", help="导出目录（默认 config.paths.exports）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    server = create_server(
        args.host,
        args.port,
        db_path=args.db,
        data_dir=args.data_dir,
        export_dir=args.export_dir,
    )
    host, port = server.server_address[:2]
    print(f"试写间 M6b: http://{host}:{port}/")
    print(f"db: {server.app.db_path}")
    print(f"data_dir: {server.app.data_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
