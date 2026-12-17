#!/usr/bin/env bash
# 基于已构建的 dev 镜像产出 JetPack 5 slim 运行镜像
#
# 用法：
#   docker/jp5/build-runtime.sh
#   DEV_IMAGE=ai_stream_pipeline:jp5 RUNTIME_IMAGE=my/ai_stream:jp5-runtime \
#       docker/jp5/build-runtime.sh
#   UBUNTU_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports \
#       docker/jp5/build-runtime.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEV_IMAGE="${DEV_IMAGE:-ai_stream_pipeline:jp5}"
RUNTIME_IMAGE="${RUNTIME_IMAGE:-ai_stream_pipeline:jp5-runtime}"
DOCKERFILE="${DOCKERFILE:-$SCRIPT_DIR/Dockerfile.runtime}"
BASE_IMAGE="${BASE_IMAGE:-ubuntu:20.04}"

if ! docker image inspect "$DEV_IMAGE" >/dev/null 2>&1; then
    echo "ERROR: 未找到 dev 镜像 $DEV_IMAGE，请先执行 docker/jp5/build.sh" >&2
    exit 1
fi

args=(build -f "$DOCKERFILE" -t "$RUNTIME_IMAGE"
      --build-arg "BUILDER_IMAGE=$DEV_IMAGE"
      --build-arg "BASE_IMAGE=$BASE_IMAGE")
[ -n "${UBUNTU_MIRROR:-}" ] && args+=(--build-arg "UBUNTU_MIRROR=$UBUNTU_MIRROR")
[ -n "${TRT_PKG_VERSION:-}" ] && args+=(--build-arg "TRT_PKG_VERSION=$TRT_PKG_VERSION")
[ -n "${CUDNN_VERSION:-}" ] && args+=(--build-arg "CUDNN_VERSION=$CUDNN_VERSION")
[ -n "${CUDA_CUDART_VERSION:-}" ] && args+=(--build-arg "CUDA_CUDART_VERSION=$CUDA_CUDART_VERSION")
[ -n "${LIBCUBLAS_VERSION:-}" ] && args+=(--build-arg "LIBCUBLAS_VERSION=$LIBCUBLAS_VERSION")
[ -n "${CUDA_NVRTC_VERSION:-}" ] && args+=(--build-arg "CUDA_NVRTC_VERSION=$CUDA_NVRTC_VERSION")
[ -n "${LIBCUDLA_VERSION:-}" ] && args+=(--build-arg "LIBCUDLA_VERSION=$LIBCUDLA_VERSION")
[ -n "${OPENCV_PKG_VERSION:-}" ] && args+=(--build-arg "OPENCV_PKG_VERSION=$OPENCV_PKG_VERSION")
args+=("$REPO_ROOT")

echo "==> docker ${args[*]}"
docker "${args[@]}"
echo "==> 运行镜像已生成：$RUNTIME_IMAGE"
