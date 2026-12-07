#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  printf 'Missing dependency: python3. Install it, then run scripts/start.sh again.\n' >&2
  exit 1
fi

for command in node npm curl; do
  if ! command -v "$command" >/dev/null 2>&1; then
    printf 'Missing dependency: %s. Install it, then run scripts/start.sh again.\n' "$command" >&2
    exit 1
  fi
done
if ! [[ "$BACKEND_PORT" =~ ^[0-9]+$ && "$BACKEND_PORT" -ge 1 && "$BACKEND_PORT" -le 65535 && "$FRONTEND_PORT" =~ ^[0-9]+$ && "$FRONTEND_PORT" -ge 1 && "$FRONTEND_PORT" -le 65535 ]]; then
  printf 'BACKEND_PORT and FRONTEND_PORT must be between 1 and 65535.\n' >&2
  exit 1
fi
if [[ ! -f web/package.json ]]; then
  printf 'Missing web/package.json; run the script from the project checkout.\n' >&2
  exit 1
fi

"$PYTHON_BIN" -m scripts.check_runtime

port_open() {
  "$PYTHON_BIN" - "$1" <<'PY'
import socket, sys
with socket.socket() as client:
    client.settimeout(.25)
    try:
        client.connect(("127.0.0.1", int(sys.argv[1])))
    except OSError:
        raise SystemExit(1)
    raise SystemExit(0)
PY
}
for port in "$BACKEND_PORT" "$FRONTEND_PORT"; do
  if port_open "$port"; then
    printf 'Port %s is already in use. Set BACKEND_PORT and FRONTEND_PORT to unused ports.\n' "$port" >&2
    exit 1
  fi
done

mkdir -p data
backend_pid=""
frontend_pid=""
cleanup() {
  local pid
  for pid in "$frontend_pid" "$backend_pid"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      stop_tree "$pid"
    fi
  done
}
stop_tree() {
  local pid="$1" child
  if command -v pgrep >/dev/null 2>&1; then
    while IFS= read -r child; do
      [[ -n "$child" ]] && stop_tree "$child"
    done < <(pgrep -P "$pid" 2>/dev/null || true)
  fi
  kill -TERM -- -"$pid" 2>/dev/null || true
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

set -m
"$PYTHON_BIN" -m uvicorn agent.web.app:app --host 127.0.0.1 --port "$BACKEND_PORT" >data/server.stdout.log 2>data/server.stderr.log &
backend_pid=$!
(cd web && export VITE_API_TARGET="http://127.0.0.1:${BACKEND_PORT}" && exec npm run dev -- --host 127.0.0.1 --port "$FRONTEND_PORT") >data/web.stdout.log 2>data/web.stderr.log &
frontend_pid=$!
set +m

ready=0
for _ in $(seq 1 30); do
  if ! kill -0 "$backend_pid" 2>/dev/null || ! kill -0 "$frontend_pid" 2>/dev/null; then
    printf 'A service exited during startup. See data/server.stderr.log and data/web.stderr.log.\n' >&2
    exit 1
  fi
  if curl --noproxy '*' --fail --silent --max-time 2 "http://127.0.0.1:${BACKEND_PORT}/api/health" >/dev/null; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  printf 'Backend health check timed out. See data/server.stderr.log.\n' >&2
  exit 1
fi

printf 'Travel agent backend is ready at http://127.0.0.1:%s\n' "$BACKEND_PORT"
printf 'Frontend: http://127.0.0.1:%s (Ctrl+C stops only services started here)\n' "$FRONTEND_PORT"
if ! command -v ollama >/dev/null 2>&1; then
  printf 'Optional dependency ollama not found; local model status will be unavailable.\n' >&2
fi
while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$frontend_pid" 2>/dev/null; do sleep 1; done
printf 'A service stopped. See data/server.stderr.log and data/web.stderr.log.\n' >&2
exit 1
