#!/usr/bin/env bash
# One-click native launcher (Linux; macOS uses start.command which runs this).
#  - checks Python 3.12+ and Node.js 18+
#  - creates/reuses .venv and installs backend/requirements-portable*.txt
#  - builds frontend/dist when missing or older than the frontend sources
#  - copies .env.example -> .env when missing, loads .env
#  - starts the backend (python -m app; portable mode serves frontend/dist)
#  - opens the browser at http://APP_HOST:APP_PORT (default 127.0.0.1:8765)
# Options: --no-browser  --skip-install
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NO_BROWSER=0; SKIP_INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --no-browser) NO_BROWSER=1 ;;
    --skip-install) SKIP_INSTALL=1 ;;
    *) echo "Usage: ./start.sh [--no-browser] [--skip-install]" >&2; exit 2 ;;
  esac
done

info() { printf '\033[36m[VideoFactory]\033[0m %s\n' "$*"; }
fail() { printf '\033[31m[启动失败]\033[0m %s\n' "$*" >&2; exit 1; }
py_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; }
venv_ok() { [ -x "$1" ] && py_ok "$1" && "$1" -m pip --version >/dev/null 2>&1; }
OS="$(uname -s)"
case "$OS" in
  MINGW*|MSYS*|CYGWIN*) fail "Windows 请双击 start.bat（Git Bash 中的 .venv 布局不同，start.sh 不适用）" ;;
esac

# ---- Python 3.12+ ----------------------------------------------------------
VENV_PY="$ROOT/.venv/bin/python"
if ! venv_ok "$VENV_PY"; then
  BASE_PY=""
  for candidate in python3.13 python3.12 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && py_ok "$candidate"; then BASE_PY="$candidate"; break; fi
  done
  [ -n "$BASE_PY" ] || fail "需要 Python 3.12 或更高版本（Linux: 发行版包管理器或 pyenv；macOS: python.org 或 brew install python@3.12）"
  # Never delete an existing .venv automatically: it may belong to another OS
  # (e.g. a Windows checkout opened from WSL) or contain user packages.
  [ ! -e "$ROOT/.venv" ] || fail "现有 .venv 不可用（不是本系统的 Python 3.12+ 环境或缺少 pip）。确认后手动删除 $ROOT/.venv 再运行"
  info "创建虚拟环境 .venv（$BASE_PY）"
  "$BASE_PY" -m venv "$ROOT/.venv" || { rm -rf "$ROOT/.venv"; fail "创建 .venv 失败（Debian/Ubuntu 可能需要 apt install python3-venv）"; }
fi

# ---- Node.js 18+ ------------------------------------------------------------
command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 || fail "需要 Node.js 18 或更高版本（含 npm）：https://nodejs.org/"
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
[ "$NODE_MAJOR" -ge 18 ] || fail "Node.js 版本过低（$NODE_MAJOR），需要 18 或更高"

# ---- Backend dependencies ------------------------------------------------------
if [ "$OS" = Darwin ]; then REQ="$ROOT/backend/requirements-portable-macos.txt"; else REQ="$ROOT/backend/requirements-portable.txt"; fi
EXTRAS=(numpy 'opencv-python-headless>=4.10')
# Linux has no DPAPI/Keychain: secrets use the Fernet key-file backend.
[ "$OS" = Linux ] && EXTRAS+=('cryptography>=46')
STAMP="$ROOT/.venv/.video-factory-requirements"
WANTED="$(cat "$REQ" "$ROOT/backend/requirements.txt"; printf '%s;' "${EXTRAS[@]}")"
WANTED="$(printf '%s' "$WANTED" | "$VENV_PY" -c 'import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())')"
if [ "$SKIP_INSTALL" = 0 ] && { [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$WANTED" ]; }; then
  info "安装后端依赖（首次较慢）"
  "$VENV_PY" -m pip install --disable-pip-version-check -q --upgrade pip
  (cd "$ROOT/backend" && "$VENV_PY" -m pip install --disable-pip-version-check -r "$REQ" "${EXTRAS[@]}") || fail "后端依赖安装失败，请检查网络或 pip 镜像"
  printf '%s' "$WANTED" > "$STAMP"
fi

# ---- Frontend build ---------------------------------------------------------------
FRONTEND="$ROOT/frontend"
INDEX="$FRONTEND/dist/index.html"
need_build=0
if [ ! -f "$INDEX" ]; then
  need_build=1
elif [ -n "$(find "$FRONTEND/src" "$FRONTEND/public" "$FRONTEND"/package.json "$FRONTEND"/package-lock.json "$FRONTEND"/index.html \
        "$FRONTEND"/vite.config.ts "$FRONTEND"/tsconfig*.json -newer "$INDEX" -print -quit 2>/dev/null)" ]; then
  need_build=1
fi
if [ "$need_build" = 1 ]; then
  (
    cd "$FRONTEND"
    if [ ! -f node_modules/.package-lock.json ] || [ package-lock.json -nt node_modules/.package-lock.json ]; then
      info "安装前端依赖（npm ci）"; npm ci --no-audit --no-fund
    fi
    info "构建前端（npm run build）"; npm run build
  ) || fail "前端构建失败"
fi

# ---- .env -------------------------------------------------------------------------
if [ ! -f "$ROOT/.env" ]; then cp "$ROOT/.env.example" "$ROOT/.env"; info "已从 .env.example 创建 .env（可在其中配置模型路径与 GPU）"; fi
while IFS= read -r line || [ -n "$line" ]; do
  line="${line%$'\r'}"; line="${line#"${line%%[![:space:]]*}"}"
  case "$line" in ''|'#'*) continue ;; *=*) ;; *) continue ;; esac
  name="${line%%=*}"; value="${line#*=}"
  name="${name%"${name##*[![:space:]]}"}"; value="${value#"${value%%[![:space:]]*}"}"; value="${value%"${value##*[![:space:]]}"}"
  [[ "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
  if [ "${#value}" -ge 2 ]; then
    first="${value:0:1}"; last="${value: -1}"
    if [ "$first" = "$last" ] && { [ "$first" = '"' ] || [ "$first" = "'" ]; }; then value="${value:1:${#value}-2}"; fi
  fi
  [ -n "${!name+x}" ] || export "$name=$value"   # real environment wins over .env
done < "$ROOT/.env"
# Native mode: the Docker host alias does not resolve outside containers.
[ -n "${COMFYUI_BASE_URL:-}" ] && export COMFYUI_BASE_URL="${COMFYUI_BASE_URL//host.docker.internal/127.0.0.1}"
if [ "$OS" = Linux ] && [ -z "${VIDEO_FACTORY_SECRET_KEY_FILE:-}" ]; then
  KEY="$ROOT/data/.secrets/master.key"
  if [ ! -f "$KEY" ]; then
    mkdir -p "$(dirname "$KEY")"; chmod 700 "$(dirname "$KEY")"
    (umask 077; "$VENV_PY" -c 'from cryptography.fernet import Fernet; import sys; sys.stdout.write(Fernet.generate_key().decode())' > "$KEY")
    info "已创建本机密钥文件 $KEY（请与 data/ 一起备份）"
  fi
  chmod 600 "$KEY"; export VIDEO_FACTORY_SECRET_KEY_FILE="$KEY"
fi
export VIDEO_FACTORY_PORTABLE=1 PYTHONPATH="$ROOT/backend" PYTHONUTF8=1
export APP_HOST="${APP_HOST:-127.0.0.1}" APP_PORT="${APP_PORT:-8765}"
case "$APP_HOST" in 0.0.0.0|::) BROWSER_HOST=127.0.0.1 ;; *) BROWSER_HOST="$APP_HOST" ;; esac
URL="http://$BROWSER_HOST:$APP_PORT/"

# ---- Start ---------------------------------------------------------------------------
info "启动后端：$URL （按 Ctrl+C 停止）"
"$VENV_PY" -m app &
BACKEND=$!
trap 'kill "$BACKEND" 2>/dev/null || true' INT TERM EXIT
ready=0
for _ in $(seq 1 120); do
  kill -0 "$BACKEND" 2>/dev/null || { wait "$BACKEND" || code=$?; fail "后端已退出（代码 ${code:-0}），请查看上方日志"; }
  if "$VENV_PY" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=2)" "${URL}api/health" >/dev/null 2>&1; then ready=1; break; fi
  sleep 0.5
done
if [ "$ready" = 1 ]; then info "已就绪：$URL"; else info "后端仍在启动，请稍后手动打开 $URL"; fi
if [ "$ready" = 1 ] && [ "$NO_BROWSER" = 0 ] && [ "${VIDEO_FACTORY_NO_BROWSER:-0}" != 1 ]; then
  if [ "$OS" = Darwin ]; then open "$URL" || true
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1 || true
  fi
fi
wait "$BACKEND"
