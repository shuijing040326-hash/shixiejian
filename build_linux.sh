#!/usr/bin/env bash
# 试写间 · Linux 单文件构建（PyInstaller）
#
# 用法：
#   ./build_linux.sh
#
# 产物：dist/试写间（单文件，可直接双击/命令行运行）
#
# 说明：
# - 构建依赖 PyInstaller，装在 /tmp/sxj-build/pylibs（隔离 target），
#   不修改系统 Python，也不污染其他 venv。
# - 运行时仍然零第三方依赖：只打包标准库 + 本项目代码 + web/prompts 数据。
# - 幂等：每次都重建 build/ 与 dist/。
set -euo pipefail
cd "$(dirname "$0")"

BUILD_ROOT="${SXJ_BUILD_ROOT:-/tmp/sxj-build}"
PYLIBS="$BUILD_ROOT/pylibs"
PIP="${PIP:-$HOME/.local/bin/pip}"
PYTHON="${PYTHON:-python3}"
PYINSTALLER_VERSION="${PYINSTALLER_VERSION:-6.22.3}"

if ! PYTHONPATH="$PYLIBS" "$PYTHON" -c "import PyInstaller" >/dev/null 2>&1; then
  echo "==> 安装 PyInstaller ${PYINSTALLER_VERSION} 到 $PYLIBS"
  mkdir -p "$PYLIBS"
  "$PIP" install --target "$PYLIBS" "pyinstaller==${PYINSTALLER_VERSION}"
fi

echo "==> 清理 build/ dist/"
rm -rf build dist

echo "==> 构建 dist/试写间"
PYTHONPATH="$PYLIBS" "$PYTHON" -m PyInstaller \
  --noconfirm --clean --onefile \
  --name 试写间 \
  --add-data "web/index.html:web" \
  --add-data "prompts:prompts" \
  --collect-submodules core \
  --collect-submodules apps \
  --collect-submodules web \
  --collect-submodules shell \
  app_main.py

echo "==> 产物"
ls -lh dist/试写间
echo "完成：$(pwd)/dist/试写间"
