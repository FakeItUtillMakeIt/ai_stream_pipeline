#!/usr/bin/env bash
# 启动 ai_stream_pipeline JetPack 5.1.3（L4T r35.5）容器
#
# 用法：
#   docker/jp5/run.sh                                  # 进入默认 CMD
#   docker/jp5/run.sh /opt/ai_stream/bin/http_server 0.0.0.0 8080
#   docker/jp5/run.sh /opt/ai_stream/bin/simple_detection config/pipelines/xxx.json
#
# 环境变量：
#   IMAGE        镜像名，默认 ai_stream_pipeline:jp5
#                slim 运行镜像可用 ai_stream_pipeline:jp5-runtime
#   REPO_ROOT    要挂载的源码/工作目录，默认本仓库根目录
#                挂载到容器内相同绝对路径，这样管道 JSON 里的绝对模型路径不用改
#   DOCKER_USER  容器内 UID:GID，默认当前用户
#   NO_MOUNT=1   不挂载仓库，完全使用镜像内置的 /opt/ai_stream
#   HW_CODEC=1   硬解/硬编兼容模式：--privileged -v /dev:/dev，并额外只读挂载
#                宿主机 tegra/tegra-egl 用户态库（保留镜像内 OpenCV 4.2）
#   AGENT_ENABLED            是否启动同容器 Agent；默认在 LLM 三项齐全时自动为 1，否则 0
#   AGENT_LLM_BASE_URL       OpenAI 兼容 LLM 地址（仅环境变量，不写入镜像）
#   AGENT_LLM_API_KEY        LLM 密钥（仅环境变量，不写入镜像/日志）
#   AGENT_LLM_MODEL          支持 tool calling 的模型名
#   AGENT_STATE_DIR          宿主持久化目录，默认 <repo>/agent_state（已 gitignore）
#   AGENT_AUDIT_DIR          容器内审计目录，默认 /opt/ai_stream/agent_state
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
IMAGE="${IMAGE:-ai_stream_pipeline:jp5}"
DOCKER_USER="${DOCKER_USER:-$(id -u):$(id -g)}"

GPU_ARGS=()
if docker info -f '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
    # Jetson 常见：l4t 的 nvidia runtime 不支持 --gpus
    GPU_ARGS=(--runtime nvidia)
else
    GPU_ARGS=(--gpus all)
fi

# 进程 GPU 专用内存（NvMap）统计：把 debugfs 子树只读挂进来，
# 非 root 也能读取 /run/nvmap/iovmm/clients（对齐 jtop 口径）。
NVMAP_ARGS=()
NVMAP_MOUNT="${NVMAP_MOUNT:-auto}"
if [ "$NVMAP_MOUNT" != "0" ]; then
    if [ "$NVMAP_MOUNT" = "1" ] || [ -f /etc/nv_tegra_release ]; then
        NVMAP_ARGS=(-v /sys/kernel/debug/nvmap:/run/nvmap:ro)
    fi
fi

# 组权限：/dev/nvmap 等属于 video 组；容器内组名可能不全，用宿主 GID 添加
GROUP_ARGS=()
for g in video render; do
    gid=$(getent group "$g" 2>/dev/null | cut -d: -f3 || true)
    [ -n "$gid" ] && GROUP_ARGS+=(--group-add "$gid")
done

# JP5 的 nvidia runtime 只有在 NVIDIA_VISIBLE_DEVICES=all 时才会挂载
# /usr/lib/aarch64-linux-gnu/tegra、tegra-egl 和 /dev/nvhost*。
ENV_ARGS=(-e HOME=/tmp
          -e NVIDIA_VISIBLE_DEVICES=all
          -e NVIDIA_DRIVER_CAPABILITIES=all)
[ -n "${VLM_API_KEY:-}" ] && ENV_ARGS+=(-e "VLM_API_KEY=$VLM_API_KEY")
[ -n "${AI_STREAM_API_TOKEN:-}" ] && ENV_ARGS+=(-e "AI_STREAM_API_TOKEN=$AI_STREAM_API_TOKEN")
[ -n "${AI_STREAM_IMPL_TOKEN:-}" ] && ENV_ARGS+=(-e "AI_STREAM_IMPL_TOKEN=$AI_STREAM_IMPL_TOKEN")
[ -n "${AI_STREAM_STATE_DIR:-}" ] && ENV_ARGS+=(-e "AI_STREAM_STATE_DIR=$AI_STREAM_STATE_DIR")
[ -n "${TZ:-}" ] && ENV_ARGS+=(-e "TZ=$TZ")

# Agent 服务：LLM 配置齐全时默认启用；显式 AGENT_ENABLED 优先。
# key 只在运行时通过 docker 环境变量注入，不写入镜像或脚本。
AGENT_ENABLED="${AGENT_ENABLED:-}"
if [ -z "$AGENT_ENABLED" ]; then
    if [ -n "${AGENT_LLM_BASE_URL:-}" ] && [ -n "${AGENT_LLM_API_KEY:-}" ] \
        && [ -n "${AGENT_LLM_MODEL:-}" ]; then
        AGENT_ENABLED=1
    else
        AGENT_ENABLED=0
    fi
fi
ENV_ARGS+=(-e "AGENT_ENABLED=$AGENT_ENABLED")
for var in AGENT_LLM_BASE_URL AGENT_LLM_API_KEY AGENT_LLM_MODEL; do
    [ -n "${!var:-}" ] && ENV_ARGS+=(-e "$var=${!var}")
done

# 审计持久化：容器内 AGENT_AUDIT_DIR 绑定到宿主 AGENT_STATE_DIR。
AGENT_AUDIT_DIR="${AGENT_AUDIT_DIR:-/opt/ai_stream/agent_state}"
case "$AGENT_AUDIT_DIR" in
    /*) ;;
    *) echo "ERROR: AGENT_AUDIT_DIR 必须是容器内绝对路径: $AGENT_AUDIT_DIR" >&2; exit 1 ;;
esac
if [ -n "${AGENT_STATE_DIR:-}" ]; then
    :
elif [ -n "${AI_STREAM_STATE_DIR:-}" ]; then
    AGENT_STATE_DIR="$AI_STREAM_STATE_DIR/agent_state"
else
    AGENT_STATE_DIR="$REPO_ROOT/agent_state"
fi
mkdir -p "$AGENT_STATE_DIR"
AGENT_STATE_DIR="$(cd "$AGENT_STATE_DIR" && pwd)"
ENV_ARGS+=(-e "AGENT_AUDIT_DIR=$AGENT_AUDIT_DIR")
AGENT_STATE_MOUNT=(-v "$AGENT_STATE_DIR:$AGENT_AUDIT_DIR")

# 额外挂载目录（同一路径）。例如视频素材在仓库外：
#   MOUNT_DIR=/home/nvidia/lj docker/jp5/run.sh ...
MOUNT_ARGS=()
[ -n "${MOUNT_DIR:-}" ] && MOUNT_ARGS+=(-v "$MOUNT_DIR:$MOUNT_DIR")

# HW_CODEC=1：使用宿主机 tegra/tegra-egl 用户态库（仅这两个目录），
# 保留镜像内 focal OpenCV 4.2，避免宿主 4.5 库覆盖导致 ABI 不匹配。
HW_CODEC="${HW_CODEC:-0}"
if [ "$HW_CODEC" = "1" ]; then
    EXTRA_ARGS=(--privileged -v /dev:/dev)
    for d in /usr/lib/aarch64-linux-gnu/tegra /usr/lib/aarch64-linux-gnu/tegra-egl; do
        [ -d "$d" ] && EXTRA_ARGS+=(-v "$d:$d:ro")
    done
    ENV_ARGS+=(-e "LD_LIBRARY_PATH=/opt/ai_stream/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra-egl")
else
    EXTRA_ARGS=()
fi

# Jetson 编解码设备（存在才挂载；HW_CODEC=1 时已整体挂载 /dev）
DEV_ARGS=()
if [ "$HW_CODEC" != "1" ]; then
    for dev in /dev/v4l2-nvdec /dev/v4l2-nvenc /dev/nvmap; do
        if [ -e "$dev" ]; then
            DEV_ARGS+=(--device "$dev")
        fi
    done
    if [ -d /dev/dma_heap ]; then
        DEV_ARGS+=(--device /dev/dma_heap)
    fi
    if [ -d /dev/dri ]; then
        DEV_ARGS+=(--device /dev/dri)
    fi
fi

# NO_MOUNT=1：不挂载仓库，完全使用镜像内置的 /opt/ai_stream
if [ "${NO_MOUNT:-0}" = "1" ]; then
    WORKDIR=/opt/ai_stream
    REPO_MOUNT=()
else
    WORKDIR="$REPO_ROOT"
    REPO_MOUNT=(-v "$REPO_ROOT:$REPO_ROOT")
fi

echo "==> 镜像:     $IMAGE"
if [ "${NO_MOUNT:-0}" = "1" ]; then
    echo "==> 挂载:     (NO_MOUNT，使用镜像内置资源)"
else
    echo "==> 挂载:     $REPO_ROOT -> $REPO_ROOT"
fi
echo "==> 用户:     $DOCKER_USER"
echo "==> Agent:    enabled=$AGENT_ENABLED state=$AGENT_STATE_DIR -> $AGENT_AUDIT_DIR"
[ "${#DEV_ARGS[@]}" -gt 0 ] && echo "==> 设备:     ${DEV_ARGS[*]}"

exec docker run -itd --name ai_stream \
    "${GPU_ARGS[@]}" \
    --net host \
    --ipc host \
    --pid host \
    --user "$DOCKER_USER" \
    "${GROUP_ARGS[@]}" \
    "${DEV_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "${ENV_ARGS[@]}" \
    "${MOUNT_ARGS[@]}" \
    "${NVMAP_ARGS[@]}" \
    "${AGENT_STATE_MOUNT[@]}" \
    "${REPO_MOUNT[@]}" \
    -w "$WORKDIR" \
    "$IMAGE" "$@"
