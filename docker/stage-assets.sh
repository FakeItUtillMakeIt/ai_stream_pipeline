#!/usr/bin/env bash
# 把运行所需的大文件（模型/mediamtx）暂存到 docker/assets/，供 Dockerfile COPY。
# 这些文件不提交到 git（见 .gitignore），但必须存在于构建机上：
#   - 模型：优先使用 main 新目录（yolo_detect/yolo_pose/action/relation），
#     同时兼容旧目录；先 git lfs pull，工作区里必须是真实文件而不是 LFS 指针
#   - mediamtx：可用 MEDIAMTX_BIN 指定，或放到 docker/assets/mediamtx；
#     缺失时按 MEDIAMTX_VER 从 GitHub release 下载
#
# 缺失的可选模型/引擎只会打印 WARN 并跳过，不会中断构建（demo 配置里引用的
# yoloe/scene_nms/relation/action 引擎在当前仓库可能没有真实文件）。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS="$REPO_ROOT/docker/assets"
MEDIAMTX_VER="${MEDIAMTX_VER:-1.1.0}"

mkdir -p "$ASSETS/models/yolo_detect" "$ASSETS/models/yolo_pose" \
         "$ASSETS/models/relation" "$ASSETS/models/action"

warn() {
    echo "WARN: $*" >&2
}

# stage <目标路径> <候选源路径>...
# 依次尝试候选源；文件不存在或是 Git LFS 指针时跳过该候选。
stage() {
    local dst="$1"; shift
    local src size
    for src in "$@"; do
        if [ ! -f "$src" ]; then
            continue
        fi
        size=$(stat -c%s "$src")
        # 大模型文件小于 1KB 基本可以断定是 Git LFS 指针；JSON 等小配置
        # 文件本身就可能只有几百字节，不做这个检查。
        case "$src" in
            *.engine|*.onnx|*.pt|*.pth)
                if [ "$size" -lt 1024 ]; then
                    warn "$src 只有 $size 字节，疑似 Git LFS 指针；请先 git lfs pull（已跳过）"
                    continue
                fi
                ;;
        esac
        mkdir -p "$(dirname "$dst")"
        ln -f "$src" "$dst" 2>/dev/null || cp -f "$src" "$dst"
        echo "  $dst ($size bytes)"
        return 0
    done
    warn "缺少可选资产：$dst（候选：$*）；已跳过"
    return 0
}

echo "==> 暂存模型（优先 main 新目录，兼容旧目录）"
# 9 类检测引擎：当前仓库只有带 .trt85 后缀的真实文件，而 demo 配置引用
# 无后缀的 .engine；镜像内会再补一个 .trt85.engine -> .engine 的软链。
stage "$ASSETS/models/yolo_detect/20260921_sevnce_9_cls_nms_trans_640.engine" \
      "$REPO_ROOT/models/yolo_detect/20260921_sevnce_9_cls_nms_trans_640.engine" \
      "$REPO_ROOT/models/yolo_detect/20260921_sevnce_9_cls_nms_trans_640.trt85.engine" \
      "$REPO_ROOT/models/sevncevision/20260921_sevnce_9_cls_nms_trans_640.engine"
stage "$ASSETS/models/yolo_detect/yoloe_v8s_child_wall_gate.engine" \
      "$REPO_ROOT/models/yolo_detect/yoloe_v8s_child_wall_gate.engine" \
      "$REPO_ROOT/models/yoloe/yoloe_v8s_child_wall_gate.engine"
stage "$ASSETS/models/yolo_detect/scene_nms.engine" \
      "$REPO_ROOT/models/yolo_detect/scene_nms.engine" \
      "$REPO_ROOT/models/sevncevision/scene_nms.engine"
stage "$ASSETS/models/yolo_detect/20260509_sevnce_14_cls_nms.engine" \
      "$REPO_ROOT/models/yolo_detect/20260509_sevnce_14_cls_nms.engine" \
      "$REPO_ROOT/models/sevncevision/20260509_sevnce_14_cls_nms.engine"
stage "$ASSETS/models/yolo_detect/20260624_sevnce_18cls_nms_640.engine" \
      "$REPO_ROOT/models/yolo_detect/20260624_sevnce_18cls_nms_640.engine"
# 类别名/说明文件（小文件，便于排查）
stage "$ASSETS/models/yolo_detect/yoloe_v8s_child_wall_gate.names.json" \
      "$REPO_ROOT/models/yolo_detect/yoloe_v8s_child_wall_gate.names.json"

stage "$ASSETS/models/yolo_pose/yolov8n_pose.trans.engine" \
      "$REPO_ROOT/models/yolo_pose/yolov8n_pose.trans.engine"

stage "$ASSETS/models/relation/relateanything.engine" \
      "$REPO_ROOT/models/relation/relateanything.engine" \
      "$REPO_ROOT/models/relateanything/relateanything.engine"
for f in predicate_bank.json calibration.json thresholds.json relateanything.json; do
    stage "$ASSETS/models/relation/$f" \
          "$REPO_ROOT/models/relation/$f"
done

stage "$ASSETS/models/action/action_recognition.rebuild.engine" \
      "$REPO_ROOT/models/action/action_recognition.rebuild.engine" \
      "$REPO_ROOT/models/action_recognition/action_recognition.rebuild.engine"
stage "$ASSETS/models/action/action_recognition.json" \
      "$REPO_ROOT/models/action/action_recognition.json"
stage "$ASSETS/models/action/class_mapping.json" \
      "$REPO_ROOT/models/action/class_mapping.json"

# 旧目录不再进入镜像；清掉之前构建遗留的暂存文件（只删 assets 内的硬链接/副本）
rm -rf "$ASSETS/models/yoloe" "$ASSETS/models/sevncevision" \
       "$ASSETS/models/relateanything" "$ASSETS/models/action_recognition"

echo "==> 测试视频"
if [ ! -f "$ASSETS/child_on_wall.mp4" ]; then
    VIDEO="${TEST_VIDEO:-/home/nvidia/lj/child_on_wall.mp4}"
    if [ -f "$VIDEO" ]; then
        cp -f "$VIDEO" "$ASSETS/child_on_wall.mp4"
    else
        echo "ERROR: 缺少测试视频，请放 docker/assets/child_on_wall.mp4 或设置 TEST_VIDEO" >&2
        exit 1
    fi
fi

echo "==> mediamtx"
if [ ! -x "$ASSETS/mediamtx" ]; then
    if [ -n "${MEDIAMTX_BIN:-}" ] && [ -x "$MEDIAMTX_BIN" ]; then
        cp -f "$MEDIAMTX_BIN" "$ASSETS/mediamtx"
    elif [ -x /home/nvidia/lj/pkg/mediamtx ]; then
        cp -f /home/nvidia/lj/pkg/mediamtx "$ASSETS/mediamtx"
    elif command -v mediamtx >/dev/null 2>&1; then
        cp -f "$(command -v mediamtx)" "$ASSETS/mediamtx"
    else
        url="https://github.com/bluenviron/mediamtx/releases/download/v${MEDIAMTX_VER}/mediamtx_v${MEDIAMTX_VER}_linux_arm64v8.tar.gz"
        echo "  下载 $url"
        tmp=$(mktemp -d)
        curl -fsSL "$url" | tar xz -C "$tmp"
        cp -f "$tmp/mediamtx" "$ASSETS/mediamtx"
        [ -f "$ASSETS/mediamtx.yml" ] || cp -f "$tmp/mediamtx.yml" "$ASSETS/mediamtx.yml"
        rm -rf "$tmp"
    fi
    chmod +x "$ASSETS/mediamtx"
fi

chmod +x "$ASSETS"/*.sh "$ASSETS/mediamtx"
echo "==> 资源已就绪：$ASSETS"
echo "    模型：$(find "$ASSETS/models" -type f | wc -l) 个文件"
