#!/usr/bin/env bash
# JP72 runtime 镜像 Agent 打包冒烟测试。
#
# 必须在 aarch64 + JetPack 7.2 主机上执行；其它架构只打印 SKIP 并返回 0。
# 本脚本不访问真实 LLM：dummy base URL 故意不可达，/agent/health 仍应返回 200。
#
# 用法：
#   docker/jp72/agent-smoke.sh                 # 构建 dev + runtime 镜像后执行冒烟
#   SKIP_BUILD=1 docker/jp72/agent-smoke.sh    # 复用已有镜像
#
# 检查项：
#   1. runtime 镜像内 agent/、agent-venv/、agent_state/ 与 venv 依赖可用；
#   2. AGENT_ENABLED=0 时 http_server 正常、8090 不监听、/agent/health=503；
#   3. AGENT_ENABLED=1 + 假 LLM 配置时，8080 代理与 8090 直连的 health 都可达；
#   4. audit 写入 bind mount 的 agent_state，容器重启后仍在。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEV_IMAGE="${DEV_IMAGE:-ai_stream_pipeline:jp72}"
RUNTIME_IMAGE="${RUNTIME_IMAGE:-ai_stream_pipeline:jp72-runtime}"
SKIP_BUILD="${SKIP_BUILD:-0}"
NAME="ai-stream-agent-smoke-$$"
STATE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ai-stream-agent-state.XXXXXX")"
DUMMY_KEY="agent-smoke-dummy-key"

cleanup() {
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    rm -rf "$STATE_DIR"
}
trap cleanup EXIT INT TERM

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

skip() {
    echo "SKIP: $*"
    exit 0
}

dump_logs() {
    echo "--- docker logs $NAME ---" >&2
    docker logs "$NAME" >&2 2>&1 || true
    echo "--- /opt/ai_stream/logs/agent.log ---" >&2
    docker exec "$NAME" tail -n 50 /opt/ai_stream/logs/agent.log >&2 2>&1 || true
    echo "--- /opt/ai_stream/logs/mediamtx.log ---" >&2
    docker exec "$NAME" tail -n 20 /opt/ai_stream/logs/mediamtx.log >&2 2>&1 || true
}

wait_http() {
    local url="$1" deadline="${2:-60}" i
    for i in $(seq 1 $((deadline * 2))); do
        if curl -sf -m 1 -o /dev/null "$url"; then
            return 0
        fi
        if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
            dump_logs
            fail "$NAME 在 $url 就绪前退出"
        fi
        sleep 0.5
    done
    dump_logs
    fail "等待 $url 超时（${deadline}s）"
}

if [ "$(uname -m)" != "aarch64" ]; then
    skip "需要 aarch64 JP72 主机（当前 $(uname -m)）；请到 JP72 上执行镜像构建/运行冒烟"
fi
command -v docker >/dev/null 2>&1 || fail "docker 未安装"
command -v curl >/dev/null 2>&1 || fail "curl 未安装"

# 避免顶掉已经在运行的 ai_stream / agent。
for port in 8080 8090; do
    if curl -s -m 1 -o /dev/null "http://127.0.0.1:${port}/" 2>/dev/null; then
        fail "端口 ${port} 已被占用；请先停止现有 ai_stream/agent"
    fi
done

if [ "$SKIP_BUILD" != "1" ]; then
    "$ROOT/docker/jp72/build.sh"
    "$ROOT/docker/jp72/build-runtime.sh"
fi
docker image inspect "$RUNTIME_IMAGE" >/dev/null 2>&1 \
    || fail "缺少运行镜像 $RUNTIME_IMAGE（先执行 docker/jp72/build.sh 与 build-runtime.sh）"

GPU_ARGS=()
if docker info -f '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
    GPU_ARGS=(--runtime nvidia)
else
    GPU_ARGS=(--gpus all)
fi

GPU_LIB_MOUNT=()
if [ -f /opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1 ]; then
    GPU_LIB_MOUNT=(-v /opt/nvidia/l4t-gpu-libs/nvgpu:/opt/nvidia/l4t-gpu-libs/nvgpu:ro)
fi

DETACH_ARGS=(-d --name "$NAME" --net host --ipc host --pid host
             --user "$(id -u):$(id -g)" -e HOME=/tmp
             "${GPU_ARGS[@]}" "${GPU_LIB_MOUNT[@]}")

echo "==> 1/4 检查 runtime 镜像内 Agent 布局与 venv"
docker run --rm --entrypoint /bin/sh "$RUNTIME_IMAGE" -c '
    set -e
    test -x /opt/ai_stream/bin/http_server
    test -f /opt/ai_stream/agent/main.py
    test -x /opt/ai_stream/agent-venv/bin/python
    test -f /opt/ai_stream/agent/requirements.txt
    test -d /opt/ai_stream/agent_state
'
docker run --rm --entrypoint /opt/ai_stream/agent-venv/bin/python "$RUNTIME_IMAGE" \
    -c 'import fastapi, httpx, pydantic, uvicorn, agent.main'
echo "PASS: agent/agent-venv/agent_state 与依赖可用"

echo "==> 2/4 http_server --help（AGENT_ENABLED=0）"
docker run --rm --net host -e AGENT_ENABLED=0 "$RUNTIME_IMAGE" \
    /opt/ai_stream/bin/http_server --help >/dev/null
echo "PASS: http_server 可执行"

echo "==> 3/4 AGENT_ENABLED=0：主服务正常、Agent 不启动"
docker run "${DETACH_ARGS[@]}" -e AGENT_ENABLED=0 "$RUNTIME_IMAGE" \
    /usr/local/bin/start-ai-stream >/dev/null
wait_http "http://127.0.0.1:8080/health"
code="$(curl -s -m 3 -o /dev/null -w '%{http_code}' \
    http://127.0.0.1:8080/agent/health || true)"
[ "$code" = "503" ] || fail "AGENT_ENABLED=0 时 /agent/health 期望 503，实际 $code"
if curl -sf -m 1 -o /dev/null http://127.0.0.1:8090/agent/health; then
    fail "AGENT_ENABLED=0 时 8090 不应监听"
fi
docker rm -f "$NAME" >/dev/null
echo "PASS: 8080 可用，8090 关闭，/agent/health=503"

echo "==> 4/4 AGENT_ENABLED=1：health 可达、audit 持久化"
docker run "${DETACH_ARGS[@]}" \
    -e AGENT_ENABLED=1 \
    -e AGENT_LLM_BASE_URL=http://127.0.0.1:9/v1 \
    -e AGENT_LLM_API_KEY="$DUMMY_KEY" \
    -e AGENT_LLM_MODEL=smoke-model \
    -e AGENT_AUDIT_DIR=/opt/ai_stream/agent_state \
    -v "$STATE_DIR:/opt/ai_stream/agent_state" \
    "$RUNTIME_IMAGE" /usr/local/bin/start-ai-stream >/dev/null
wait_http "http://127.0.0.1:8080/agent/health" 90
health="$(curl -sf -m 3 http://127.0.0.1:8080/agent/health)"
grep -Eq '"ok"[[:space:]]*:[[:space:]]*true' <<<"$health" \
    || fail "health 缺少 ok:true: $health"
grep -Eq '"enabled"[[:space:]]*:[[:space:]]*true' <<<"$health" \
    || fail "health 未标记 enabled:true: $health"
if grep -q "$DUMMY_KEY" <<<"$health"; then
    fail "health 响应泄漏了 AGENT_LLM_API_KEY"
fi
curl -sf -m 3 -o /dev/null http://127.0.0.1:8090/agent/health \
    || fail "Agent 未直接监听 127.0.0.1:8090"
echo "PASS: 8080 /agent/health 代理 + 8090 直连均可用，未泄漏 key"

docker exec "$NAME" /opt/ai_stream/agent-venv/bin/python -c \
    'from agent.audit import AuditLogger; AuditLogger("/opt/ai_stream/agent_state").log(tool="smoke", status="ok")'
audit_file="$(find "$STATE_DIR" -type f -name 'audit-*.jsonl' -print -quit)"
[ -n "$audit_file" ] || fail "agent_state 中未生成 audit-*.jsonl"
grep -Eq '"tool"[[:space:]]*:[[:space:]]*"smoke"' "$audit_file" \
    || fail "audit 内容不符合预期: $audit_file"
docker restart "$NAME" >/dev/null
wait_http "http://127.0.0.1:8080/agent/health" 90
[ -s "$audit_file" ] || fail "重启后 audit 文件丢失: $audit_file"
grep -Eq '"tool"[[:space:]]*:[[:space:]]*"smoke"' "$audit_file" \
    || fail "重启后 audit 内容丢失"
echo "PASS: 重启后 agent_state/audit 仍保留"

echo "ALL PASS: JP72 Agent 打包冒烟"
