#!/usr/bin/env bash
# End-to-end Agent smoke test with the real C++ backend and real Agent service.
#
# Layout:
#   C++ API server     127.0.0.1:18080  (state dir in a temp dir)
#   Python Agent       127.0.0.1:18090  (uvicorn, loopback only)
#   Mock LLM           127.0.0.1:18091  (OpenAI-compatible, stdlib)
#
# The C++ and Agent processes are the real binaries/services; only the LLM is
# mocked. Checks cover the history-stats and logs read paths plus the end-to-end
# proxy -> Agent -> C++ "在线态势" chat path. Exits 77 when the CPU server
# binary is missing so CI can treat the smoke as skipped, not failed.
#
# Usage:
#   bash tests/smoke/agent_e2e.sh
#   SERVER_BIN=/path/to/ai_stream_server bash tests/smoke/agent_e2e.sh
#   AGENT_PYTHON=/path/to/venv/bin/python bash tests/smoke/agent_e2e.sh
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
API_PORT=18080
AGENT_PORT=18090
LLM_PORT=18091
API="http://127.0.0.1:${API_PORT}"
AGENT="http://127.0.0.1:${AGENT_PORT}"
LLM="http://127.0.0.1:${LLM_PORT}"
DEV_TOKEN=smoke-dev-token
IMPL_TOKEN=smoke-impl-token
MOCK_LLM_KEY=dummy-llm-key-not-a-real-secret

SERVER_BIN=${SERVER_BIN:-}
if [ -z "$SERVER_BIN" ]; then
  for cand in \
    "$ROOT/build-agent/examples/http_server/ai_stream_server" \
    "$ROOT/build/examples/http_server/ai_stream_server"; do
    if [ -f "$cand" ] && [ -x "$cand" ]; then SERVER_BIN=$cand; break; fi
  done
fi
if [ ! -f "${SERVER_BIN:-}" ] || [ ! -x "${SERVER_BIN:-}" ]; then
  echo "SKIP: ai_stream_server not found; build it or set SERVER_BIN" >&2
  exit 77
fi

mkdir -p /tmp/opencode
TMP=$(mktemp -d /tmp/opencode/agent_e2e.XXXXXX) || exit 1
API_PID=
AGENT_PID=
MOCK_PID=
FAIL=0

stop_pid() {
  local pid=${1:-}
  [ -n "$pid" ] || return 0
  kill "$pid" 2>/dev/null || return 0
  for _ in $(seq 1 50); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  kill -9 "$pid" 2>/dev/null || true
}

cleanup() {
  stop_pid "${AGENT_PID:-}"
  stop_pid "${MOCK_PID:-}"
  stop_pid "${API_PID:-}"
  rm -rf "$TMP"
}
trap cleanup EXIT INT TERM

# Never hijack a port that is already serving something.
for entry in \
  "${API_PORT}|${API}/health" \
  "${AGENT_PORT}|${AGENT}/agent/health" \
  "${LLM_PORT}|${LLM}/health"; do
  port=${entry%%|*}
  url=${entry#*|}
  if curl -s -m 1 -o /dev/null "$url" 2>/dev/null; then
    echo "FAIL: port $port already in use (refusing to kill it)" >&2
    exit 1
  fi
done

wait_http() {
  local url=$1 pid=$2 label=$3
  for _ in $(seq 1 200); do
    if curl -sf -m 1 -o /dev/null "$url"; then return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "FAIL: $label exited during startup" >&2
      return 1
    fi
    sleep 0.1
  done
  echo "FAIL: $label did not become ready" >&2
  return 1
}

request() {
  local name=$1 want=$2 out=$3
  shift 3
  local got
  got=$(curl -s -m 60 -o "$out" -w '%{http_code}' "$@" 2>/dev/null)
  if [ "$got" != "$want" ]; then
    echo "FAIL $name: got ${got:-<none>} want $want"
    head -c 400 "$out" 2>/dev/null
    echo
    FAIL=1
    return 1
  fi
  echo "ok $name"
  return 0
}

assert_body() {
  local name=$1 file=$2 needle=$3
  if grep -qF -- "$needle" "$file"; then
    echo "ok $name"
  else
    echo "FAIL $name: body missing '$needle'"
    head -c 400 "$file" 2>/dev/null
    echo
    FAIL=1
  fi
}

PYTHON_BIN=${AGENT_PYTHON:-$ROOT/.venv-agent/bin/python}
if [ -x "$PYTHON_BIN" ]; then
  HOST_PYTHON=$PYTHON_BIN
else
  HOST_PYTHON=$(command -v python3 || true)
  PYTHON_BIN=$HOST_PYTHON
fi
if [ -z "${HOST_PYTHON:-}" ]; then
  echo "FAIL: python3 is required for this smoke test" >&2
  exit 1
fi

# ---------------------------------------------------------------- C++ server
start_api() {
  mkdir -p "$TMP/api-cwd" "$TMP/state"
  (
    cd "$TMP/api-cwd" || exit 1
    exec env \
      AI_STREAM_API_TOKEN="$DEV_TOKEN" \
      AI_STREAM_IMPL_TOKEN="$IMPL_TOKEN" \
      AI_STREAM_STATE_DIR="$TMP/state" \
      AI_STREAM_AGENT_URL="$AGENT" \
      "$SERVER_BIN" 127.0.0.1 "$API_PORT"
  ) >"$TMP/api.log" 2>&1 &
  API_PID=$!
  wait_http "$API/health" "$API_PID" "C++ API server" || {
    cat "$TMP/api.log" >&2
    exit 1
  }
}

start_api
request health_anon 200 "$TMP/health.json" "$API/health"
assert_body health_status "$TMP/health.json" '"status":"healthy"'

# ------------------------------------------- history stats from JSONL on disk
NOW_MS=$("$HOST_PYTHON" -c 'import time; print(int(time.time() * 1000))')
DAY=$(date +%Y%m%d)
FROM_MS=$((NOW_MS - 3600000))
TO_MS=$((NOW_MS + 3600000))
cat > "$TMP/state/alerts-${DAY}.jsonl" <<EOF
{"uid":"p1#smoke-1","pipeline":"p1","ts":${NOW_MS},"type":"person_intrusion","level":"warn","proc":"new"}
{"uid":"p1#smoke-2","pipeline":"p1","ts":${NOW_MS},"type":"person_intrusion","level":"warn","proc":"new"}
EOF
request history_stats 200 "$TMP/history.json" \
  -H "Authorization: Bearer $DEV_TOKEN" \
  "$API/api/v1/alerts/history/stats?from=${FROM_MS}&to=${TO_MS}"
assert_body history_total "$TMP/history.json" '"total":2'
assert_body history_new "$TMP/history.json" '"new":2'
assert_body history_not_truncated "$TMP/history.json" '"truncated":false'
request history_stats_no_auth 401 "$TMP/history_no_auth.json" \
  "$API/api/v1/alerts/history/stats?from=${FROM_MS}&to=${TO_MS}"
request history_stats_bad_range 400 "$TMP/history_bad.json" \
  -H "Authorization: Bearer $DEV_TOKEN" \
  "$API/api/v1/alerts/history/stats?to=${TO_MS}"

# ------------------------------------------------------- impl-scoped log reads
# impl 现在只允许已知运行时管线；建一个空图管线作为已知 id（不启动，不加载模型）。
request pipeline_build 200 "$TMP/build.json" -X POST \
  -H "Authorization: Bearer $DEV_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"id":"p1","graph":{"nodes":[],"edges":[]}}' \
  "$API/api/v1/pipeline/build"
LOG_FILE=
for _ in $(seq 1 50); do
  LOG_FILE=$(find "$TMP/api-cwd/logs" -maxdepth 1 -type f -name '*.log' 2>/dev/null | head -1)
  [ -n "$LOG_FILE" ] && break
  sleep 0.1
done
if [ -z "$LOG_FILE" ]; then
  echo "FAIL log_file: server did not create logs/*.log"
  FAIL=1
else
  printf '%s\n' \
    '[2026-12-09 10:00:00.000] [info] [api_server.cpp:1900] [pipeline=p1][node=http] smoke impl log line' \
    '[2026-12-09 10:00:00.001] [info] [api_server.cpp:1901] smoke global line without pipeline' \
    '[2026-12-09 10:00:00.002] [info] [api_server.cpp:1902] [pipeline=p1][node=http] Authorization: Bearer smoke-secret password=hunter2' \
    >>"$LOG_FILE"
  request logs_impl 200 "$TMP/logs_impl.json" \
    -H "Authorization: Bearer $IMPL_TOKEN" \
    "$API/api/v1/logs?pipeline=p1&limit=50"
  assert_body logs_impl_pipeline "$TMP/logs_impl.json" '"pipeline":"p1"'
  assert_body logs_impl_line "$TMP/logs_impl.json" 'smoke impl log line'
  if grep -qF 'smoke global line without pipeline' "$TMP/logs_impl.json"; then
    echo "FAIL logs_impl_global_leak: impl response contains an untagged global line"
    FAIL=1
  else
    echo "ok logs_impl_global_leak"
  fi
  assert_body logs_impl_redacted "$TMP/logs_impl.json" '[redacted]'
  if grep -qF 'smoke-secret' "$TMP/logs_impl.json"; then
    echo "FAIL logs_impl_redaction: impl response leaked a bearer token"
    FAIL=1
  else
    echo "ok logs_impl_redaction"
  fi
  request logs_impl_no_pipeline 403 "$TMP/logs_impl_forbidden.json" \
    -H "Authorization: Bearer $IMPL_TOKEN" \
    "$API/api/v1/logs"
  request logs_impl_reserved_info 403 "$TMP/logs_impl_info.json" \
    -H "Authorization: Bearer $IMPL_TOKEN" \
    "$API/api/v1/logs?pipeline=info&limit=5"
  request logs_impl_reserved_http 403 "$TMP/logs_impl_http.json" \
    -H "Authorization: Bearer $IMPL_TOKEN" \
    "$API/api/v1/logs?pipeline=http&limit=5"
  request logs_dev_global 200 "$TMP/logs_dev.json" \
    -H "Authorization: Bearer $DEV_TOKEN" \
    "$API/api/v1/logs?limit=10"
fi

# ---------------------------------- real Agent + mock LLM through the C++ proxy
AGENT_SUPPORTED=0
if [ -x "$PYTHON_BIN" ] && "$PYTHON_BIN" -c 'import uvicorn, fastapi' >/dev/null 2>&1; then
  AGENT_SUPPORTED=1
fi

if [ "$AGENT_SUPPORTED" -eq 1 ]; then
  MOCK_LLM="$ROOT/agent/tests/e2e/mock_llm.py"
  if [ ! -f "$MOCK_LLM" ]; then
    echo "FAIL: mock LLM not found at $MOCK_LLM"
    FAIL=1
  else
    "$HOST_PYTHON" "$MOCK_LLM" "$LLM_PORT" >"$TMP/mock_llm.log" 2>&1 &
    MOCK_PID=$!
    wait_http "$LLM/health" "$MOCK_PID" "mock LLM" || {
      cat "$TMP/mock_llm.log" >&2
      exit 1
    }

    (
      cd "$ROOT" || exit 1
      exec env \
        PYTHONPATH="$ROOT" \
        AGENT_BACKEND_URL="$API" \
        AGENT_LLM_BASE_URL="$LLM/v1" \
        AGENT_LLM_API_KEY="$MOCK_LLM_KEY" \
        AGENT_LLM_MODEL=mock-tool-model \
        AGENT_AUDIT_DIR="$TMP/agent_state" \
        AGENT_TZ=UTC \
        "$PYTHON_BIN" -m uvicorn agent.main:app \
          --host 127.0.0.1 --port "$AGENT_PORT" --log-level warning
    ) >"$TMP/agent.log" 2>&1 &
    AGENT_PID=$!
    wait_http "$AGENT/agent/health" "$AGENT_PID" "Agent service" || {
      cat "$TMP/agent.log" >&2
      exit 1
    }

    request agent_health_proxy 200 "$TMP/agent_health.json" "$API/agent/health"
    assert_body agent_health_ok "$TMP/agent_health.json" '"ok":true'
    assert_body agent_health_backend "$TMP/agent_health.json" '"backend":"ok"'
    assert_body agent_health_llm "$TMP/agent_health.json" '"llm":"configured"'
    assert_body agent_health_tools "$TMP/agent_health.json" '"tool_calling":true'

    request agent_chat_situation 200 "$TMP/agent_chat.json" \
      -H "Authorization: Bearer $DEV_TOKEN" \
      -H 'Content-Type: application/json' \
      -d '{"message":"在线态势","context":{"view":"impl"}}' \
      "$API/agent/chat"
    assert_body agent_chat_card "$TMP/agent_chat.json" '"type":"situation"'
    assert_body agent_chat_trace "$TMP/agent_chat.json" '"tool":"get_situation"'
    assert_body agent_chat_reply "$TMP/agent_chat.json" 'mock situation reply'

    if grep -qF 'get_situation' "$TMP"/agent_state/audit-*.jsonl 2>/dev/null; then
      echo "ok agent_audit"
    else
      echo "FAIL agent_audit: get_situation not found in audit JSONL"
      FAIL=1
    fi
  fi
else
  echo "SKIP agent phase: uvicorn/fastapi unavailable in $PYTHON_BIN"
fi

echo
if [ "$FAIL" -ne 0 ]; then
  echo "RESULT: FAIL"
  exit 1
fi
echo "RESULT: PASS"
exit 0
