#!/usr/bin/env bash
# 构建 ai_stream_pipeline JetPack 7.2 镜像
#
# 用法（任意目录）：
#   docker/jp72/build.sh
#   IMAGE=my/ai_stream:jp72 JOBS=8 docker/jp72/build.sh
#   CMAKE_ARGS="-DWITH_FTP=OFF" docker/jp72/build.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-ai_stream_pipeline:jp72}"
DOCKERFILE="${DOCKERFILE:-$SCRIPT_DIR/Dockerfile}"

# 暂存模型/mediamtx/测试视频到 docker/assets（不提交 git）
"$REPO_ROOT/docker/stage-assets.sh"

args=(build -f "$DOCKERFILE" -t "$IMAGE")
[ -n "${JOBS:-}" ] && args+=(--build-arg "JOBS=$JOBS")
[ -n "${CMAKE_ARGS:-}" ] && args+=(--build-arg "CMAKE_ARGS=$CMAKE_ARGS")
[ -n "${NPM_REGISTRY:-}" ] && args+=(--build-arg "NPM_REGISTRY=$NPM_REGISTRY")
args+=("$REPO_ROOT")

echo "==> docker ${args[*]}"
docker "${args[@]}"
echo "==> 镜像已生成：$IMAGE"

# 可选：继续产出 slim 运行镜像
if [ "${WITH_RUNTIME:-0}" = "1" ]; then
    DEV_IMAGE="$IMAGE" "$SCRIPT_DIR/build-runtime.sh"
fi
