#!/usr/bin/env bash
# 启动 HTTP 服务 + Web 前端（+ 内置 mediamtx，可选同容器 Agent 服务）
# 镜像 CMD 默认执行本脚本；run-jp72.sh 传入命令时会覆盖。
set -e

HOST="${AI_STREAM_HOST:-0.0.0.0}"
PORT="${AI_STREAM_PORT:-8080}"
MEDIAMTX_CONF="${MEDIAMTX_CONF:-/etc/mediamtx.yml}"

# C++ 的 /agent/* 反向代理目标；Agent 未启用时请求会得到 503。
# Agent 只监听回环地址，不直接暴露到宿主机网络。
export AI_STREAM_AGENT_URL="${AI_STREAM_AGENT_URL:-http://127.0.0.1:8090}"
export AGENT_AUDIT_DIR="${AGENT_AUDIT_DIR:-/opt/ai_stream/agent_state}"

mkdir -p /opt/ai_stream/logs

if command -v mediamtx >/dev/null 2>&1 && [ -f "$MEDIAMTX_CONF" ]; then
    mediamtx "$MEDIAMTX_CONF" >>/opt/ai_stream/logs/mediamtx.log 2>&1 &
    echo "[start-ai-stream] mediamtx started (rtmp:1935 hls:8888)"
    sleep 1
fi

# Agent 服务：AGENT_ENABLED=1/true/yes/on 时后台启动；默认关闭。
# run-jp72.sh 在 AGENT_LLM_BASE_URL/API_KEY/MODEL 齐全时会自动置 1。
# 启动失败不会影响主服务（http_server 继续运行，/agent/* 返回 503）。
agent_enabled="$(printf '%s' "${AGENT_ENABLED:-0}" | tr '[:upper:]' '[:lower:]')"
case "$agent_enabled" in
    1|true|yes|on)
        AGENT_VENV=/opt/ai_stream/agent-venv
        AGENT_LOG=/opt/ai_stream/logs/agent.log
        if [ -x "$AGENT_VENV/bin/python" ] && [ -f /opt/ai_stream/agent/main.py ]; then
            (
                cd /opt/ai_stream
                exec /opt/ai_stream/agent-venv/bin/python -m uvicorn agent.main:app --host 127.0.0.1 --port 8090
            ) >>"$AGENT_LOG" 2>&1 &
            echo "[start-ai-stream] agent started on 127.0.0.1:8090 (log: $AGENT_LOG)"
        else
            echo "[start-ai-stream] WARN: AGENT_ENABLED=$AGENT_ENABLED but $AGENT_VENV is missing; agent not started" >&2
        fi
        ;;
    *)
        echo "[start-ai-stream] agent disabled (AGENT_ENABLED=$agent_enabled)"
        ;;
esac

exec /opt/ai_stream/bin/http_server "$HOST" "$PORT" "$@"
