#!/usr/bin/env bash
# 构建 ai_stream_pipeline JetPack 5.1.3（L4T r35.5）镜像
#
# 用法（任意目录）：
#   docker/jp5/build.sh
#   IMAGE=my/ai_stream:jp5 JOBS=8 docker/jp5/build.sh
#   CMAKE_ARGS="-DWITH_FTP=OFF" docker/jp5/build.sh
#   UBUNTU_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports docker/jp5/build.sh
#   WITH_RUNTIME=1 docker/jp5/build.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-ai_stream_pipeline:jp5}"
DOCKERFILE="${DOCKERFILE:-$SCRIPT_DIR/Dockerfile}"
BASE_IMAGE="${BASE_IMAGE:-ubuntu:20.04}"

# 暂存模型/mediamtx/测试视频到 docker/assets（不提交 git）
"$REPO_ROOT/docker/stage-assets.sh"

args=(build -f "$DOCKERFILE" -t "$IMAGE"
      --build-arg "BASE_IMAGE=$BASE_IMAGE")
[ -n "${JOBS:-}" ] && args+=(--build-arg "JOBS=$JOBS")
[ -n "${CMAKE_ARGS:-}" ] && args+=(--build-arg "CMAKE_ARGS=$CMAKE_ARGS")
[ -n "${NPM_REGISTRY:-}" ] && args+=(--build-arg "NPM_REGISTRY=$NPM_REGISTRY")
[ -n "${PIP_INDEX_URL:-}" ] && args+=(--build-arg "PIP_INDEX_URL=$PIP_INDEX_URL")
[ -n "${UBUNTU_MIRROR:-}" ] && args+=(--build-arg "UBUNTU_MIRROR=$UBUNTU_MIRROR")
[ -n "${PYTHON_SOURCE_URL:-}" ] && args+=(--build-arg "PYTHON_SOURCE_URL=$PYTHON_SOURCE_URL")
[ -n "${NODE_DIST_URL:-}" ] && args+=(--build-arg "NODE_DIST_URL=$NODE_DIST_URL")
[ -n "${CUDA_ARCH:-}" ] && args+=(--build-arg "CUDA_ARCH=$CUDA_ARCH")
[ -n "${CUDA_FLAGS:-}" ] && args+=(--build-arg "CUDA_FLAGS=$CUDA_FLAGS")
[ -n "${TRT_PKG_VERSION:-}" ] && args+=(--build-arg "TRT_PKG_VERSION=$TRT_PKG_VERSION")
[ -n "${CUDNN_PKG_VERSION:-}" ] && args+=(--build-arg "CUDNN_PKG_VERSION=$CUDNN_PKG_VERSION")
args+=("$REPO_ROOT")

echo "==> docker ${args[*]}"
docker "${args[@]}"
echo "==> 镜像已生成：$IMAGE"

# 可选：继续产出 slim 运行镜像
if [ "${WITH_RUNTIME:-0}" = "1" ]; then
    DEV_IMAGE="$IMAGE" "$SCRIPT_DIR/build-runtime.sh"
fi
