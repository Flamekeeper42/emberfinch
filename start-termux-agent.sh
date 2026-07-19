#!/data/data/com.termux/files/usr/bin/bash
# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_SERVER_EXE="${LLAMA_SERVER_EXE:-}"
MODEL_PATH="${MODEL_PATH:-${1:-}}"
API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8081}"
CTX_SIZE="${CTX_SIZE:-8192}"
PYTHON_EXE="${PYTHON_EXE:-python}"

if [[ -z "$LLAMA_SERVER_EXE" || ! -x "$LLAMA_SERVER_EXE" ]]; then
    printf 'Set LLAMA_SERVER_EXE to an executable llama-server path.\n' >&2
    exit 1
fi
if [[ -z "$MODEL_PATH" || ! -f "$MODEL_PATH" ]]; then
    printf 'Set MODEL_PATH or pass a GGUF path as the first argument.\n' >&2
    exit 1
fi

BACKEND_HOST="$API_HOST"
[[ "$BACKEND_HOST" == "0.0.0.0" ]] && BACKEND_HOST="127.0.0.1"
AGENT_API_URL="http://${BACKEND_HOST}:${API_PORT}/completion"
HEALTH_URL="http://${BACKEND_HOST}:${API_PORT}/health"
export AGENT_API_URL AGENT_MODEL_PATH="$MODEL_PATH" AGENT_CONTEXT_TOKENS="$CTX_SIZE"

SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if ! curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    "$LLAMA_SERVER_EXE" -m "$MODEL_PATH" --host "$API_HOST" --port "$API_PORT" -c "$CTX_SIZE" &
    SERVER_PID=$!
    for _ in $(seq 1 90); do
        curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1 && break
        kill -0 "$SERVER_PID" 2>/dev/null || { printf 'llama-server exited early.\n' >&2; exit 1; }
        sleep 1
    done
    curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1 || { printf 'llama-server did not become healthy.\n' >&2; exit 1; }
fi

"$PYTHON_EXE" "$ROOT_DIR/local_agent.py" --api-url "$AGENT_API_URL" --no-vector-memory
