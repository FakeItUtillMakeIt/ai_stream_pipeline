#!/usr/bin/env bash
# /agent reverse-proxy smoke test.
#
# Starts a Python stdlib mock agent on 127.0.0.1:18090 and the C++ server on
# 127.0.0.1:18080, then exercises the proxy contract. Never touches a
# pre-existing 8080 server. Requires python3 + curl.
#
# Usage:
#   bash tests/smoke/agent_proxy_smoke.sh
#   SERVER_BIN=/path/to/ai_stream_server bash tests/smoke/agent_proxy_smoke.sh
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
API_PORT=18080
AGENT_PORT=18090
API="http://127.0.0.1:${API_PORT}"
AGENT="http://127.0.0.1:${AGENT_PORT}"

SERVER_BIN=${SERVER_BIN:-}
if [ -z "$SERVER_BIN" ]; then
  for cand in \
    "$ROOT/build-agent/examples/http_server/ai_stream_server" \
    "$ROOT/build/examples/http_server/ai_stream_server"; do
    if [ -x "$cand" ]; then SERVER_BIN=$cand; break; fi
  done
fi
if [ ! -x "${SERVER_BIN:-}" ]; then
  echo "FAIL: ai_stream_server not found; build it or set SERVER_BIN" >&2
  exit 1
fi

mkdir -p /tmp/opencode
TMP=$(mktemp -d /tmp/opencode/agent_proxy_smoke.XXXXXX) || exit 1
MOCK_PID=
SERVER_PID=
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
  stop_pid "${SERVER_PID:-}"
  stop_pid "${MOCK_PID:-}"
  rm -rf "$TMP"
}
trap cleanup EXIT INT TERM

# Refuse to hijack ports owned by someone else.
if curl -s -m 1 -o /dev/null "$API/health" 2>/dev/null; then
  echo "FAIL: port $API_PORT already in use (refusing to kill it)" >&2
  exit 1
fi
if curl -s -m 1 -o /dev/null "$AGENT/agent/health" 2>/dev/null; then
  echo "FAIL: port $AGENT_PORT already in use (refusing to kill it)" >&2
  exit 1
fi

wait_http() {
  local url=$1 pid=$2 label=$3
  for _ in $(seq 1 100); do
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

start_mock() {
  python3 "$TMP/mock_agent.py" "$TMP/agent_requests.jsonl" "$AGENT_PORT" \
    >"$TMP/mock.log" 2>&1 &
  MOCK_PID=$!
  wait_http "$AGENT/__ready" "$MOCK_PID" "mock agent" || {
    cat "$TMP/mock.log" >&2
    exit 1
  }
}

# start_server <tag> <env...>
start_server() {
  local tag=$1
  shift
  mkdir -p "$TMP/cwd-$tag"
  (
    cd "$TMP/cwd-$tag" || exit 1
    exec "$@" "$SERVER_BIN" 127.0.0.1 "$API_PORT"
  ) >"$TMP/server-$tag.log" 2>&1 &
  SERVER_PID=$!
  wait_http "$API/health" "$SERVER_PID" "server ($tag)" || {
    cat "$TMP/server-$tag.log" >&2
    exit 1
  }
}

# request <name> <want-status> <out-file> <curl args...>
request() {
  local name=$1 want=$2 out=$3
  shift 3
  local got
  got=$(curl -s -m 15 -o "$out" -w '%{http_code}' "$@" 2>/dev/null)
  if [ "$got" != "$want" ]; then
    echo "FAIL $name: got ${got:-<none>} want $want"
    head -c 300 "$out" 2>/dev/null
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
    head -c 300 "$file" 2>/dev/null
    echo
    FAIL=1
  fi
}

assert_status_in() {
  local name=$1 out=$2
  shift 2
  local got
  got=$(curl -s -m 15 -o "$out" -w '%{http_code}' "$@" 2>/dev/null)
  case "$got" in
    401|403) echo "ok $name" ;;
    *) echo "FAIL $name: got ${got:-<none>} want 401/403"; FAIL=1 ;;
  esac
}

# ---------------------------------------------------------------- mock agent
cat > "$TMP/mock_agent.py" <<'PY'
#!/usr/bin/env python3
"""Tiny stdlib mock of the future agent service (smoke only)."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG_PATH = sys.argv[1]
PORT = int(sys.argv[2])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _record(self, body):
        rec = {
            "method": self.command,
            "path": self.path,
            "authorization": self.headers.get("Authorization", ""),
            "content_type": self.headers.get("Content-Type", ""),
            "request_id": self.headers.get("X-Request-Id", ""),
            "body": body.decode("utf-8", "replace"),
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def _send(self, status, payload, content_type="application/json"):
        data = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path == "/__ready":  # smoke readiness probe, not recorded
            self._send(200, {"ready": True})
            return
        self._record(body)
        if self.command == "GET" and self.path == "/agent/health":
            self._send(200, {"ok": True, "mock": True})
        elif self.command == "POST" and self.path == "/agent/chat":
            if b"mock_status" in body:
                self._send(418, {"teapot": True},
                           content_type="application/vnd.mock+json")
            else:
                self._send(200, {"reply": "mock"})
        elif self.command == "POST" and self.path == "/agent/confirm":
            self._send(200, {"reply": "mock"})
        else:
            self._send(404, {"error": "not found"})

    do_GET = _handle
    do_POST = _handle

    def log_message(self, fmt, *args):  # keep smoke output quiet
        pass


server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
server.daemon_threads = True
server.serve_forever()
PY

start_mock

# ------------------------------------------- phase 1: auth enabled + upstream
start_server main env \
  AI_STREAM_API_TOKEN=yanfa \
  AI_STREAM_IMPL_TOKEN=shishi \
  AI_STREAM_AGENT_URL="$AGENT" \
  AI_STREAM_STATE_DIR="$TMP/state-main"

request health_anon 200 "$TMP/health.json" "$API/agent/health"
assert_body health_mock "$TMP/health.json" '"mock":true'

assert_status_in chat_anon "$TMP/chat_anon.json" \
  -H 'Content-Type: application/json' -d '{"message":"hi"}' "$API/agent/chat"
assert_status_in chat_bad_token "$TMP/chat_bad.json" \
  -H 'Authorization: Bearer nope' \
  -H 'Content-Type: application/json' -d '{"message":"hi"}' "$API/agent/chat"

request chat_dev 200 "$TMP/chat.json" \
  -H 'Authorization: Bearer yanfa' \
  -H 'Content-Type: application/json' -d '{"message":"hi"}' "$API/agent/chat"
assert_body chat_mock "$TMP/chat.json" '"reply":"mock"'

request confirm_impl 200 "$TMP/confirm.json" \
  -H 'Authorization: Bearer shishi' \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"s1","action_id":"a1","approve":true}' \
  "$API/agent/confirm"
assert_body confirm_mock "$TMP/confirm.json" '"reply":"mock"'

request unknown_get 404 "$TMP/unknown_get.json" "$API/agent/unknown"
request unknown_post 404 "$TMP/unknown_post.json" \
  -H 'Authorization: Bearer yanfa' \
  -H 'Content-Type: application/json' -d '{}' "$API/agent/unknown"

# Upstream status / content-type / body must be copied verbatim.
request upstream_status 418 "$TMP/upstream_status.json" \
  -D "$TMP/upstream_status.headers" \
  -H 'Authorization: Bearer yanfa' \
  -H 'Content-Type: application/json' -d '{"mock_status":418}' \
  "$API/agent/chat"
assert_body upstream_body "$TMP/upstream_status.json" '{"teapot":true}'
if grep -qi '^Content-Type: application/vnd.mock+json' \
    "$TMP/upstream_status.headers"; then
  echo "ok upstream_content_type"
else
  echo "FAIL upstream_content_type: upstream content-type not forwarded"
  FAIL=1
fi

# >1MB body must be rejected before reaching the upstream.
python3 - "$TMP/big.json" <<'PY'
import sys
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write('{"message":"' + "x" * (1024 * 1024 + 1) + '"}')
PY
request body_too_large 413 "$TMP/big.out" \
  -H 'Authorization: Bearer yanfa' \
  -H 'Content-Type: application/json' --data-binary @"$TMP/big.json" \
  "$API/agent/chat"

# Forwarded method/path/headers/body, generated X-Request-Id.
python3 - "$TMP/agent_requests.jsonl" <<'PY'
import json
import sys

records = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")
           if line.strip()]
errors = []

health = [r for r in records
          if r["method"] == "GET" and r["path"] == "/agent/health"]
if not health:
    errors.append("no GET /agent/health reached upstream")
for r in health:
    if not r["request_id"].startswith("req_"):
        errors.append("health missing generated X-Request-Id")

chat = [r for r in records
        if r["method"] == "POST" and r["path"] == "/agent/chat"]
dev = [r for r in chat
       if r["authorization"] == "Bearer yanfa"
       and r["body"] == '{"message":"hi"}']
if not dev:
    errors.append("no POST /agent/chat with dev Authorization + body")
else:
    r = dev[-1]
    if r["content_type"] != "application/json":
        errors.append("chat Content-Type not forwarded: %r"
                      % r["content_type"])
    if not r["request_id"].startswith("req_"):
        errors.append("chat missing generated X-Request-Id")

confirm = [r for r in records
           if r["method"] == "POST" and r["path"] == "/agent/confirm"
           and r["authorization"] == "Bearer shishi"]
if not confirm:
    errors.append("no POST /agent/confirm with impl Authorization")
elif confirm[-1]["body"] != '{"session_id":"s1","action_id":"a1","approve":true}':
    errors.append("confirm body not forwarded verbatim")

if [r for r in records if r["path"] == "/agent/unknown"]:
    errors.append("/agent/unknown reached upstream")
if [r for r in records if r["authorization"] == "Bearer nope"]:
    errors.append("bad token reached upstream")
if any(len(r["body"]) > 1024 * 1024 for r in records):
    errors.append("oversized body reached upstream")

if errors:
    print("FAIL forwarding: " + "; ".join(errors))
    sys.exit(1)
print("ok forwarding_headers_body")
PY
[ $? -eq 0 ] || FAIL=1

# No token/body leakage in the C++ server logs.
for secret in yanfa shishi '"message":"hi"'; do
  if grep -qF -- "$secret" "$TMP/server-main.log"; then
    echo "FAIL log_leak: found '$secret' in server log"
    FAIL=1
  fi
done
echo "ok no_body_token_logging"

# -------------------------------------------------- phase 2: upstream is down
stop_pid "$MOCK_PID"
MOCK_PID=
request agent_down 503 "$TMP/down.json" \
  -H 'Authorization: Bearer yanfa' \
  -H 'Content-Type: application/json' -d '{"message":"hi"}' \
  "$API/agent/chat"
assert_body agent_down_code "$TMP/down.json" '"code":"agent_unavailable"'

# ------------------------------------- phase 3: auth disabled -> dev convention
stop_pid "$SERVER_PID"
SERVER_PID=
start_server noauth env -u AI_STREAM_API_TOKEN -u AI_STREAM_IMPL_TOKEN \
  AI_STREAM_AGENT_URL="$AGENT" \
  AI_STREAM_STATE_DIR="$TMP/state-noauth"

start_mock
request health_noauth 200 "$TMP/health_noauth.json" "$API/agent/health"
request chat_noauth 200 "$TMP/chat_noauth.json" \
  -H 'Content-Type: application/json' -d '{"message":"hi"}' "$API/agent/chat"
assert_body chat_noauth_mock "$TMP/chat_noauth.json" '"reply":"mock"'

# ------------------------------------- phase 4: AI_STREAM_AGENT_URL unset -> 404
stop_pid "$SERVER_PID"
SERVER_PID=
start_server nourl env \
  AI_STREAM_API_TOKEN=yanfa \
  AI_STREAM_IMPL_TOKEN=shishi \
  AI_STREAM_STATE_DIR="$TMP/state-nourl"

request health_no_url 404 "$TMP/no_url_health.json" "$API/agent/health"
request chat_no_url 404 "$TMP/no_url_chat.json" \
  -H 'Authorization: Bearer yanfa' \
  -H 'Content-Type: application/json' -d '{"message":"hi"}' \
  "$API/agent/chat"
request unknown_no_url 404 "$TMP/no_url_unknown.json" "$API/agent/unknown"

echo
if [ "$FAIL" -ne 0 ]; then
  echo "RESULT: FAIL"
  exit 1
fi
echo "RESULT: PASS"
exit 0
