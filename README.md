# 试写间（Shixiejian）· 本地 Web 应用

> 多作者网文「场景骨架」工具：作者给章纲和角色，角色按信息差演，系统输出对白/动作/旁白/内心，作者挑着用。
>
> 设计理念与取舍见 [DEVELOPMENT.md](DEVELOPMENT.md)。当前实现：P0 语感提取、P1 解析、P2 推演、P3 判定、语感工坊（Voice Studio）校准、导出、Web UI、Provider/Settings，以及上帝视角 / 角色视角舞台、多场景连演、预算守卫和 Linux 单文件打包。

## 现在能做什么

一条能点的流程：

1. **Settings**：选 provider / 填 base_url / API key / 四个模型 → 测试连接 → 保存。
2. **Projects**：建项目、加角色卡（至少 2 个）。
3. **语感工坊**：粘贴 1–2 章正文 → 提取语感档案 → 生成 3 条样句 → 采用/改写/不采用 → 应用为启用档案。
4. **场景**：粘贴章纲 → P1 解析 → 选场景 → 试演 1–3 条。
5. **Takes**：看每轮 speaker/action/line/thought/narration/verdict 和 judge 结果；勾选要用的行。
6. **Detail Pack**：按时间顺序导出 md / json。

## 启动

```bash
cd shixiejian
python3 -m web.server --port 8776
# 打开 http://127.0.0.1:8776/
```

默认端口是 8765；如果被别的服务占用，用 `--port 8776` 或别的端口。绑定 `127.0.0.1`，不对外。

## 打包与运行（Linux 单文件）

给不装 Python 的人用：PyInstaller 打成单文件，运行时仍然零第三方依赖。

```bash
cd shixiejian
./build_linux.sh          # 幂等构建，产物 dist/试写间（约 7.3 MB）
./dist/试写间             # 双击或命令行启动，自动开浏览器
```

入口是 `app_main.py`，参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--port` | `8765` | 端口被占用时自动改用系统分配的随机端口 |
| `--data-dir` | `~/.shixiejian` | 数据目录；环境变量 `SHIXIEJIAN_DATA_DIR` 也可覆盖 |
| `--no-browser` | 关 | 启动后不自动打开浏览器 |

数据目录里会生成：`app.db`（8 张表）、`config.json`（默认配置）、`exports/`（导出）、`app_settings.json` / `secrets.json`（Settings）。同一数据目录只允许一个实例（`<data_dir>/.lock` flock）；第二个实例会提示「已在运行」并退出。

构建说明：

- PyInstaller 装在 `/tmp/sxj-build/pylibs`（`pip install --target` 隔离安装），不改系统 Python、不污染其他 venv。
- `web/index.html` 与 `prompts/` 通过 `--add-data` 打进包里，`core` / `apps` / `web` / `shell` 用 `--collect-submodules` 收集。
- `build/`、`dist/`、`*.spec` 已在 `.gitignore`，不进仓库。

已知限制：

- 只验证过 Linux x86_64；Windows / macOS 需在各自平台构建（PyInstaller 不支持交叉编译）。
- 产物未做代码签名 / 公证，macOS 与 Windows 首次运行可能被系统拦截。
- 单文件首次启动会解压到临时目录（`_MEI*`），冷启动比源码方式慢 1–2 秒。

## License

MIT，见 [LICENSE](LICENSE)。

## 首次使用

- **API key**：Settings 页保存到 `~/.shixiejian/secrets.json`（0600），不写 `config.json`，不回显。
- **模型映射**：voice / parse / turn / judge 四个槽位分开；P0/P1 建议强模型，P2/P3 可以用便宜快的。
- **语感工坊**：P0 要求 1–2 章正文；示例台词必须是原文里的原句，编造的引语会被拒绝。
- **开始试演**：需要启用中的语感档案；没有就先去语感工坊应用。
- **成本**：每次试演会产生真实 API 调用；先用 1 条试演、1 个短场景试。

## CLI（调试/批处理）

| 命令 | 作用 |
| --- | --- |
| `python3 cli.py init` | 建库、8 张表 |
| `python3 cli.py doctor` | 检查 Python/config/DB |
| `python3 cli.py parse <md> --project P --real [--replace]` | P1 真实解析（`--replace` 先备份） |
| `python3 cli.py voice extract <project> --chapters a.txt,b.txt` | P0 提取 draft profile |
| `python3 cli.py voice calibrate <project> --character 都灵` | P2 生成 3 条校准样句 |
| `python3 cli.py voice rate <profile_id> --sample s1 --rating use` | 评级（polish 需 `--edited`） |
| `python3 cli.py voice apply <profile_id>` | 生成 active 版本 |
| `python3 cli.py play <beat_id> --takes 1` | 跑试演（默认带 P3） |
| `python3 cli.py judge <take_id>` | 重新判定 |
| `python3 cli.py lines toggle <line_id> --used on` | 勾选行 |
| `python3 cli.py export <project> --format md` | 导出细节包 |

## 数据与目录

- DB：`data/app.db`（8 张表；SQL 只在 `core/store.py`）
- 设置/密钥：`~/.shixiejian/app_settings.json` + `secrets.json`（0600）
- 导出：`data/exports/`
- 备份：`data/backups/`
- 全部本地；默认无遥测。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

当前 229 个测试全过；覆盖 P0/P1/P2/P3、语感工坊、导出、Provider/Settings、Web 端点（fake LLM，不联网）。

## 已实现 / 未实现

已实现：P0/P1/P2/P3、信息闸门、`no_new_facts`（P3 flags）、语感工坊校准、导出、Web UI、Provider/Settings。

未实现（下一步）：
- M5b：resume / branch / budget 熔断 / 并发 running 检查
- M7：第二本不同作者的通用性测试
- M9：PyInstaller 单文件 / 首启 Wizard 串联 / 三平台打包
- M2/M6 的进一步 UI 打磨（当前是功能版，不是成品视觉）

## 已知限制

- `play` 是同步请求；真实模型下 8 轮 × 3 条试演可能要等几十秒到几分钟。
- 校准 rating 允许覆盖；`apply` 要求 3 条全部评分。
- 导出默认只含 `used` 行；全未勾选会导出空壳并提示。
- 当前 `web/server.py` 的 Settings → LLM 已接通（AppSettings + secrets），旧 `config.json` 主要留给 CLI/路径配置。
