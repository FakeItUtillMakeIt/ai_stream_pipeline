#!/usr/bin/env bash
# 启动 ai_stream_pipeline JetPack 7.2 容器
#
# 用法：
#   docker/run-jp72.sh                                  # 进入 bash
#   docker/run-jp72.sh /opt/ai_stream/bin/http_server 0.0.0.0 8080
#   docker/run-jp72.sh /opt/ai_stream/bin/simple_detection config/pipelines/xxx.json
#
# 环境变量：
#   IMAGE        镜像名，默认 ai_stream_pipeline:jp72
#   REPO_ROOT    要挂载的源码/工作目录，默认本仓库根目录
#                挂载到容器内相同绝对路径，这样管道 JSON 里的绝对模型路径不用改
#   DOCKER_USER  容器内 UID:GID，默认当前用户
#   HW_CODEC=1   硬解硬编模式：挂载宿主机 /usr/lib/aarch64-linux-gnu 和 /dev，
#                使用宿主同版本的 L4T/TRT/GStreamer 用户态库（需要 --privileged）
#   AGENT_ENABLED            是否启动同容器 Agent；默认在 LLM 三项齐全时自动为 1，否则 0
#   AGENT_LLM_BASE_URL       OpenAI 兼容 LLM 地址（仅环境变量，不写入镜像）
#   AGENT_LLM_API_KEY        LLM 密钥（仅环境变量，不写入镜像/日志）
#   AGENT_LLM_MODEL          支持 tool calling 的模型名
#   AGENT_STATE_DIR          宿主持久化目录，默认 <repo>/agent_state（已 gitignore）
#   AGENT_AUDIT_DIR          容器内审计目录，默认 /opt/ai_stream/agent_state
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
IMAGE="${IMAGE:-ai_stream_pipeline:jp72}"
DOCKER_USER="${DOCKER_USER:-$(id -u):$(id -g)}"

GPU_LIB_MOUNT=()
if [ -f /opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1 ]; then
    GPU_LIB_MOUNT=(-v /opt/nvidia/l4t-gpu-libs/nvgpu:/opt/nvidia/l4t-gpu-libs/nvgpu:ro)
fi

GPU_ARGS=()
if docker info -f '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
    # Jetson 常见：l4t 的 nvidia runtime 不支持 --gpus
    GPU_ARGS=(--runtime nvidia)
else
    GPU_ARGS=(--gpus all)
fi

# 进程 GPU 专用内存（NvMap）统计：把 debugfs 子树只读挂进来，
# 非 root 也能读取 /run/nvmap/iovmm/clients（对齐 jtop 口径）。
# 注意：普通用户无法 stat /sys/kernel/debug/nvmap（debugfs 根目录 0700），
# 不能用 [ -d ] 判断；Jetson 上默认挂载，NVMAP_MOUNT=0 可关闭。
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

ENV_ARGS=(-e HOME=/tmp)
# Docker 从环境继承，避免密钥进入命令行。
for var in VLM_API_KEY AI_STREAM_API_TOKEN AI_STREAM_IMPL_TOKEN AI_STREAM_STATE_DIR TZ \
           AI_STREAM_BATCH_INFERENCE AI_STREAM_BATCH_MAX AI_STREAM_BATCH_WAIT_MS \
           AI_STREAM_WARN_CPU AI_STREAM_WARN_GPU AI_STREAM_WARN_RAM AI_STREAM_WARN_VRAM AI_STREAM_WARN_DISK; do
    [ -n "${!var:-}" ] && ENV_ARGS+=(-e "$var")
done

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
    [ -n "${!var:-}" ] && ENV_ARGS+=(-e "$var")
done

# 审计持久化：容器内 AGENT_AUDIT_DIR 绑定到宿主 AGENT_STATE_DIR。
# 默认 <repo>/agent_state；也可用 AI_STREAM_STATE_DIR/agent_state。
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
#   MOUNT_DIR=/home/nvidia/lj docker/run-jp72.sh ...
MOUNT_ARGS=()
[ -n "${MOUNT_DIR:-}" ] && MOUNT_ARGS+=(-v "$MOUNT_DIR:$MOUNT_DIR")

# HW_CODEC=1：使用宿主机用户态库（NVIDIA/L4T/TRT/OpenCV/GStreamer 插件），
# 容器内 nvv4l2 硬解硬编才能和宿主驱动版本完全匹配。
# 代价：与宿主机用户态强耦合，镜像内自带的同名库会被覆盖。
HW_CODEC="${HW_CODEC:-0}"
if [ "$HW_CODEC" = "1" ]; then
    EXTRA_ARGS=(--privileged -v /dev:/dev
                -v /usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu:ro)
    ENV_ARGS+=(-e "LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/nvidia:/opt/ai_stream/lib:/usr/local/cuda/lib64:/opt/nvidia/l4t-gpu-libs/nvgpu:/usr/lib/aarch64-linux-gnu/tegra-egl")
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

# NO_MOUNT=1：不挂载仓库，完全使用镜像内置的 /opt/ai_stream（源码/模型/前端/视频）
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

command=(run -itd)
# 仅 deploy-jp72.sh 使用，先创建候选容器，待旧服务停止后再启动。
if [[ -n "${DEPLOYMENT_NAME:-}" ]]; then
    : "${AI_STREAM_DATA_DIR:?}" "${CONTAINER_NAME:?}"
    command=(create --label "ai-stream.deployment=$DEPLOYMENT_NAME"
             --label "ai-stream.data=$AI_STREAM_DATA_DIR"
             --health-interval 5s --health-timeout 4s --health-retries 3 --health-start-period 90s
             --health-cmd 'python3 -c "import urllib.request as u,json,sys; r=u.build_opener(u.ProxyHandler({})).open(\"http://127.0.0.1:8080/health\",timeout=3); d=json.load(r); sys.exit(d.get(\"status\")!=\"healthy\" or d.get(\"recovery\",{}).get(\"status\",\"ready\")!=\"ready\")"')
    # 集中采集日志的主机可沿用 Docker daemon 的日志配置。
    if [[ "${AI_STREAM_LOCAL_LOGS:-1}" != 0 ]]; then
        command+=(--log-driver local --log-opt max-size=10m --log-opt max-file=3)
    fi
    for dir in api_state logs evidence alerts draw_snapshot; do
        mkdir -p "$AI_STREAM_DATA_DIR/$dir"
        MOUNT_ARGS+=(-v "$AI_STREAM_DATA_DIR/$dir:/opt/ai_stream/$dir")
    done
fi
exec docker "${command[@]}" --name "${CONTAINER_NAME:-ai_stream}" \
    "${GPU_ARGS[@]}" \
    --net host \
    --ipc host \
    --pid host \
    --user "$DOCKER_USER" \
    "${GROUP_ARGS[@]}" \
    "${GPU_LIB_MOUNT[@]}" \
    "${DEV_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "${ENV_ARGS[@]}" \
    "${MOUNT_ARGS[@]}" \
    "${NVMAP_ARGS[@]}" \
    "${AGENT_STATE_MOUNT[@]}" \
    "${REPO_MOUNT[@]}" \
    -w "$WORKDIR" \
    "$IMAGE" "$@"
