#!/usr/bin/env bash
# 构建 ai_stream_pipeline JetPack 7.2 镜像
#
# 用法（任意目录）：
#   docker/build-jp72.sh
#   IMAGE=my/ai_stream:jp72 JOBS=8 docker/build-jp72.sh
#   CMAKE_ARGS="-DWITH_FTP=OFF" docker/build-jp72.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-ai_stream_pipeline:jp72}"
DOCKERFILE="${DOCKERFILE:-$REPO_ROOT/docker/Dockerfile.jp72}"

# 暂存模型/mediamtx/测试视频到 docker/assets（不提交 git）
"$REPO_ROOT/docker/stage-assets.sh"

revision=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
version=$(git -C "$REPO_ROOT" describe --tags --always --dirty 2>/dev/null || echo unknown)
args=(build -f "$DOCKERFILE" -t "$IMAGE"
      --label "org.opencontainers.image.revision=$revision"
      --label "org.opencontainers.image.version=$version")
[ -n "${JOBS:-}" ] && args+=(--build-arg "JOBS=$JOBS")
[ -n "${CMAKE_ARGS:-}" ] && args+=(--build-arg "CMAKE_ARGS=$CMAKE_ARGS")
[ -n "${NPM_REGISTRY:-}" ] && args+=(--build-arg "NPM_REGISTRY=$NPM_REGISTRY")
args+=("$REPO_ROOT")

echo "==> docker ${args[*]}"
docker "${args[@]}"
echo "==> 镜像已生成：$IMAGE"

# 可选：继续产出 slim 运行镜像
if [ "${WITH_RUNTIME:-0}" = "1" ]; then
    DEV_IMAGE="$IMAGE" "$REPO_ROOT/docker/build-jp72-runtime.sh"
fi
