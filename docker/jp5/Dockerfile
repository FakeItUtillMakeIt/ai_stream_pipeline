# ==============================================================================
# ai_stream_pipeline — JetPack 5.1.3 (L4T r35.5 / Xavier NX) 开发 + 运行镜像
#
# 构建（在仓库根目录执行，或使用 docker/jp5/build.sh）：
#   docker/jp5/build.sh
#   IMAGE=my/ai_stream:jp5 JOBS=8 docker/jp5/build.sh
#
# 说明：
#   - 基础镜像 ubuntu:20.04（focal），NVIDIA 组件来自 Jetson 官方 apt 源
#     common + t194（r35.5），CUDA 11.4 / TensorRT 8.5.2 / cuDNN 8.6；
#   - OpenCV 固定 Ubuntu 20.04 的 4.2（带 contrib/freetype，中文面板需要），
#     并 pin 版本防止 NVIDIA 源的 4.5.4 抢占（4.5.4 不含 freetype）；
#     镜像只安装项目用到的 OpenCV 模块，避免拉入 VTK/Qt/Java 整棵开发依赖树；
#   - Ubuntu 20.04 自带 Python 3.8，Agent 依赖要求 >=3.10；这里从源码编译
#     Python 3.10 到 /opt/python3.10，再创建 /opt/ai_stream/agent-venv；
#   - Node 20 只装进 dev 镜像用于前端构建，slim runtime 不包含 Node/npm；
#   - 镜像内保留 /src 源码和完整工具链，可在容器里直接增量编译；
#   - 模型不入镜像（.dockerignore 已排除根 models/），由 stage-assets.sh
#     暂存到 docker/assets/models（优先 main 新目录，兼容旧目录）。
#
# 运行容器时必须让 NVIDIA runtime 挂载宿主机的 Jetson 库和设备：
#   NVIDIA_VISIBLE_DEVICES=all
# 镜像已设置该 ENV；docker/jp5/run.sh 也会显式传入。
# ==============================================================================
ARG BASE_IMAGE=ubuntu:20.04
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG NVIDIA_REPO=https://repo.download.nvidia.com/jetson
ARG L4T_MAJOR=35
ARG L4T_MINOR=5
ARG CUDA_ARCH=72
# CMake 3.16（focal）不支持 CMAKE_CUDA_ARCHITECTURES；留空时按 CUDA_ARCH
# 生成 -gencode arch=compute_72,code=sm_72。可显式覆盖。
ARG CUDA_FLAGS=
ARG TRT_PKG_VERSION=8.5.2-1+cuda11.4
ARG CUDNN_PKG_VERSION=8.6.0.166-1+cuda11.4
ARG OPENCV_PKG_VERSION=4.2.0+dfsg-5
# 可选：替换 Ubuntu 源（如 https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports）
ARG UBUNTU_MIRROR=
ARG PYTHON_VERSION=3.10.15
ARG PYTHON_SOURCE_URL=https://mirrors.huaweicloud.com/python/3.10.15/Python-3.10.15.tgz
ARG NODE_VERSION=20.18.0
ARG NODE_DIST_URL=https://nodejs.org/dist
ARG NPM_REGISTRY=https://registry.npmjs.org
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG JOBS=
# 传给 CMake 的额外参数（含空格），例如：
#   --build-arg CMAKE_ARGS="-DWITH_FTP=OFF -DWITH_VLM=OFF"
ARG CMAKE_ARGS="-DWITH_CUDA=ON -DWITH_TENSORRT=ON -DBUILD_TESTS=OFF"

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CUDA_HOME=/usr/local/cuda \
    OpenCV_DIR=/usr/lib/aarch64-linux-gnu/cmake/opencv4 \
    CUDA_ARCH=${CUDA_ARCH} \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all

# ---------------------------------------------------------------------------
# 1. Ubuntu（可选镜像源）+ NVIDIA Jetson apt 源（CUDA / TensorRT / cuDNN / L4T）
# ---------------------------------------------------------------------------
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates wget gnupg; \
    if [ -n "${UBUNTU_MIRROR}" ]; then \
        sed -i \
            -e "s|http://ports.ubuntu.com/ubuntu-ports|${UBUNTU_MIRROR}|g" \
            -e "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
            -e "s|http://security.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
            /etc/apt/sources.list; \
        apt-get update; \
    fi; \
    wget -qO /usr/share/keyrings/jetson-ota-public.asc \
        "${NVIDIA_REPO}/jetson-ota-public.asc"; \
    for c in common t194; do \
        echo "deb [arch=arm64 signed-by=/usr/share/keyrings/jetson-ota-public.asc] ${NVIDIA_REPO}/$c r${L4T_MAJOR}.${L4T_MINOR} main"; \
    done > /etc/apt/sources.list.d/nvidia-jetson.list; \
    apt-get update

# ---------------------------------------------------------------------------
# 2. 版本 pin
#
# - OpenCV 固定 focal 的 4.2.0+dfsg-5（NVIDIA 源的 libopencv 是 4.5.4 且无
#   freetype）；用版本 pin 而不是 origin pin，便于配合 UBUNTU_MIRROR。
# - TensorRT/cuDNN 与宿主 JetPack 5.1.3 完全一致，避免 engine 反序列化失败。
# ---------------------------------------------------------------------------
RUN printf 'Package: libopencv*\nPin: version %s\nPin-Priority: 1001\n\nPackage: libnvinfer*\nPin: version %s\nPin-Priority: 1001\n\nPackage: libnvonnxparsers*\nPin: version %s\nPin-Priority: 1001\n\nPackage: libcudnn8*\nPin: version %s\nPin-Priority: 1001\n' \
        "${OPENCV_PKG_VERSION}" "${TRT_PKG_VERSION}" "${TRT_PKG_VERSION}" "${CUDNN_PKG_VERSION}" \
        > /etc/apt/preferences.d/jetson-pin \
    && mkdir -p /opt/nvidia/l4t-packages \
    && touch /opt/nvidia/l4t-packages/.nv-l4t-disable-boot-fw-update-in-preinstall

# ---------------------------------------------------------------------------
# 3. 编译 + 运行依赖
#
# CUDA 组件只装编译/链接实际用到的子集，避免 cuda-toolkit 元包带入
# samples/documentation/nsight 等大块内容。
# ---------------------------------------------------------------------------
RUN set -eux; \
    rm -rf /var/lib/apt/lists/*; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config git curl unzip tzdata \
        cuda-nvcc-11-4 cuda-cuobjdump-11-4 cuda-cudart-dev-11-4 \
        cuda-driver-dev-11-4 cuda-nvrtc-dev-11-4 \
        libcublas-dev-11-4 libcusolver-dev-11-4 libnpp-dev-11-4 libcudla-dev-11-4 \
        libnvinfer-dev libnvinfer-plugin-dev libnvonnxparsers-dev libnvinfer-bin \
        nvidia-l4t-gstreamer nvidia-l4t-jetson-multimedia-api \
        libfreetype-dev \
        libopencv-core-dev libopencv-imgproc-dev libopencv-imgcodecs-dev \
        libopencv-videoio-dev libopencv-dnn-dev \
        libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev \
        libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
        gstreamer1.0-tools \
        libssl-dev libcurl4-openssl-dev zlib1g-dev libbz2-dev libreadline-dev \
        libsqlite3-dev libffi-dev liblzma-dev libncurses-dev uuid-dev \
        ffmpeg python3 python3-venv python3-pip; \
    rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# 3b. OpenCV freetype 模块
#
# Ubuntu 20.04 把 freetype 放在 libopencv-contrib-dev/-contrib4.2 中，但直接
# 安装 contrib 会带入整套 contrib/VTK 运行库。这里只提取项目需要的头文件、
# 30KB 的 libopencv_freetype.so 和软链，配合 docker/jp5/OpenCVConfig.cmake
# 使用。
# ---------------------------------------------------------------------------
RUN set -eux; \
    rm -rf /var/lib/apt/lists/*; \
    apt-get update; \
    mkdir -p /tmp/opencv-debs /tmp/opencv-extract; \
    cd /tmp/opencv-debs; \
    apt-get download libopencv-contrib-dev libopencv-contrib4.2; \
    for f in ./*.deb; do dpkg-deb -x "$f" /tmp/opencv-extract; done; \
    install -m644 /tmp/opencv-extract/usr/include/opencv4/opencv2/freetype.hpp \
        /usr/include/opencv4/opencv2/; \
    install -m644 /tmp/opencv-extract/usr/lib/aarch64-linux-gnu/libopencv_freetype.so.4.2.0 \
        /usr/lib/aarch64-linux-gnu/; \
    ln -sfn libopencv_freetype.so.4.2.0 /usr/lib/aarch64-linux-gnu/libopencv_freetype.so.4.2; \
    ln -sfn libopencv_freetype.so.4.2 /usr/lib/aarch64-linux-gnu/libopencv_freetype.so; \
    rm -rf /tmp/opencv-debs /tmp/opencv-extract /var/lib/apt/lists/*

# 仅导入项目实际安装的 OpenCV 模块，并裁剪 opencv_modules.hpp
COPY docker/jp5/OpenCVConfig.cmake /usr/lib/aarch64-linux-gnu/cmake/opencv4/OpenCVConfig.cmake
COPY docker/jp5/opencv_modules.hpp /usr/include/opencv4/opencv2/opencv_modules.hpp

# ---------------------------------------------------------------------------
# 4. CUDA / EGL 路径
# ---------------------------------------------------------------------------
RUN set -eux; \
    ln -sfn /usr/local/cuda-11.4 /usr/local/cuda; \
    if [ ! -e /usr/lib/aarch64-linux-gnu/libcuda.so ] \
       && [ -e /usr/local/cuda/lib64/stubs/libcuda.so ]; then \
        ln -sfn /usr/local/cuda/lib64/stubs/libcuda.so \
            /usr/lib/aarch64-linux-gnu/libcuda.so; \
    fi; \
    mkdir -p /etc/ld.so.conf.d; \
    printf '/usr/local/cuda-11.4/targets/aarch64-linux/lib\n' \
        > /etc/ld.so.conf.d/cuda-11-4.conf; \
    ldconfig; \
    mkdir -p /usr/share/glvnd/egl_vendor.d /usr/lib/aarch64-linux-gnu/tegra-egl; \
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# ---------------------------------------------------------------------------
# 5. Python 3.10（Agent 依赖要求 >=3.10；focal 自带的 3.8 不满足）
#
# 编译成共享库并写入 rpath + ld.so.conf，runtime 镜像拷贝 /opt/python3.10
# 后 venv 可直接使用。源码默认走华为云镜像（python.org 在国内常超时），
# 可用 PYTHON_SOURCE_URL 覆盖。
# ---------------------------------------------------------------------------
RUN set -eux; \
    mkdir -p /tmp/python-build; \
    cd /tmp/python-build; \
    curl -fsSL "${PYTHON_SOURCE_URL}" -o Python.tgz; \
    tar -xzf Python.tgz --strip-components=1; \
    ./configure \
        --prefix=/opt/python3.10 \
        --enable-shared \
        --with-ensurepip=install \
        LDFLAGS="-Wl,-rpath,/opt/python3.10/lib"; \
    make -j"${JOBS:-$(nproc)}"; \
    make install; \
    printf '/opt/python3.10/lib\n' > /etc/ld.so.conf.d/python310.conf; \
    ldconfig; \
    /opt/python3.10/bin/python3 -c 'import ssl, sqlite3, ctypes, bz2, lzma, zlib'; \
    cd /; \
    rm -rf /tmp/python-build

ENV PATH=/opt/python3.10/bin:/usr/local/cuda/bin:${PATH}

# ---------------------------------------------------------------------------
# 6. Agent 服务（Python 3.10 venv）
#
# 构建期装好 fastapi/uvicorn 等依赖，运行期不联网；venv 的 home 固定在
# /opt/python3.10，runtime 镜像会整体拷贝该解释器和 venv。
# ---------------------------------------------------------------------------
COPY agent/requirements.txt /opt/ai_stream/agent/requirements.txt
RUN set -eux; \
    /opt/python3.10/bin/python3 -m venv /opt/ai_stream/agent-venv; \
    /opt/ai_stream/agent-venv/bin/pip install --no-cache-dir \
        --index-url "${PIP_INDEX_URL}" --upgrade pip; \
    /opt/ai_stream/agent-venv/bin/pip install --no-cache-dir \
        --index-url "${PIP_INDEX_URL}" \
        -r /opt/ai_stream/agent/requirements.txt

COPY agent /opt/ai_stream/agent
RUN set -eux; \
    rm -rf /opt/ai_stream/agent/.pytest_cache \
           /opt/ai_stream/agent/__pycache__ \
           /opt/ai_stream/agent/*.egg-info; \
    chmod -R a+rX /opt/ai_stream/agent

# 镜像内编译辅助脚本
COPY docker/build-in-container.sh /usr/local/bin/build-ai-stream
RUN chmod +x /usr/local/bin/build-ai-stream

# ---------------------------------------------------------------------------
# 7. Node 20（仅 dev 镜像用于构建前端，slim runtime 不包含）
# ---------------------------------------------------------------------------
RUN set -eux; \
    arch="$(dpkg --print-architecture)"; \
    case "$arch" in \
        arm64) node_arch=arm64 ;; \
        amd64) node_arch=x64 ;; \
        *) echo "unsupported arch: $arch" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "${NODE_DIST_URL}/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${node_arch}.tar.xz" \
        | tar -xJ -C /usr/local --strip-components=1; \
    node --version; \
    npm --version; \
    npm config set registry "${NPM_REGISTRY}"; \
    npm config set replace-registry-host always

# ---------------------------------------------------------------------------
# 8. 构建前端静态资源
#
# http_server 会用 AI_STREAM_WEB_ROOT（默认 ./web/pipeline-editor/dist）挂载
# 静态目录；把 dist 打进镜像后，运行时只启动一个 http_server 即可同时提供
# API 和前端页面。
# ---------------------------------------------------------------------------
COPY web/ /src/web/
RUN set -eux; \
    cd /src/web/pipeline-editor; \
    npm ci --no-audit --no-fund; \
    npm run build; \
    mkdir -p /opt/ai_stream/web; \
    cp -r dist/. /opt/ai_stream/web/

# ---------------------------------------------------------------------------
# 9. 编译源码并安装到 /opt/ai_stream
# ---------------------------------------------------------------------------
WORKDIR /src
COPY CMakeLists.txt ./
COPY cmake/ ./cmake/
COPY src/ ./src/
COPY include/ ./include/
COPY 3rd_party/ ./3rd_party/
COPY examples/ ./examples/
COPY tests/ ./tests/
COPY tools/ ./tools/
COPY utils/ ./utils/
COPY config/ ./config/
COPY resources/ ./resources/

RUN set -eux; \
    cuda_flags="${CUDA_FLAGS:-}"; \
    if [ -z "$cuda_flags" ]; then \
        cuda_flags="-gencode arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}"; \
    fi; \
    rm -rf /tmp/build; \
    cmake -S /src -B /tmp/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/ai_stream \
        -DCMAKE_INSTALL_RPATH='$ORIGIN;$ORIGIN/../lib' \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DCMAKE_CUDA_FLAGS="$cuda_flags" \
        -DOpenCV_DIR="${OpenCV_DIR}" \
        ${CMAKE_ARGS}; \
    cmake --build /tmp/build -j"${JOBS:-$(nproc)}"; \
    cmake --install /tmp/build; \
    mkdir -p /opt/ai_stream/bin; \
    cp -f /tmp/build/examples/simple_detection/simple_detection /opt/ai_stream/bin/ 2>/dev/null || true; \
    cp -f /tmp/build/tools/benchmark/bench /opt/ai_stream/bin/ 2>/dev/null || true; \
    rm -rf /tmp/build

# ---------------------------------------------------------------------------
# 10. 运行时目录与资源
# ---------------------------------------------------------------------------
RUN set -eux; \
    cd /opt/ai_stream; \
    ln -sfn share/ai_stream_pipeline/config config; \
    mkdir -p resources logs api_state evidence draw_snapshot alerts agent_state assets; \
    cp -f /src/resources/ai.ttf resources/ 2>/dev/null || true; \
    cp -f /src/resources/logo.png resources/ 2>/dev/null || true; \
    chmod -R a+rwX logs api_state evidence draw_snapshot alerts agent_state

# ---------------------------------------------------------------------------
# 11. 内置运行资源（不挂载仓库时直接可用）
#
# 模型/mediamtx 由 docker/stage-assets.sh 暂存到 docker/assets/（不入库）；
# 测试视频、demo 管道配置、mediamtx.yml、启动脚本随仓库提供。
# 注意：当前仓库可能缺少 demo 引用的 yoloe/relation/action 引擎，缺失时
# 构建只告警不失败，便于先产出 slim 镜像。
# ---------------------------------------------------------------------------
COPY docker/assets/models/ /opt/ai_stream/models/
COPY docker/assets/child_on_wall.mp4 /opt/ai_stream/assets/
COPY docker/assets/config/child_intrusion_fighting_fusion.demo.json \
     /opt/ai_stream/share/ai_stream_pipeline/config/pipelines/
COPY docker/assets/mediamtx.yml /etc/mediamtx.yml
COPY docker/assets/mediamtx /usr/local/bin/mediamtx
COPY docker/assets/start-ai-stream.sh /usr/local/bin/start-ai-stream
COPY docker/assets/run-demo.sh /usr/local/bin/run-demo
COPY scripts/ /opt/ai_stream/scripts/

RUN set -eux; \
    for f in \
        /opt/ai_stream/models/yolo_detect/20260921_sevnce_9_cls_nms_trans_640.engine \
        /opt/ai_stream/models/yolo_detect/yoloe_v8s_child_wall_gate.engine \
        /opt/ai_stream/models/yolo_detect/scene_nms.engine \
        /opt/ai_stream/models/yolo_pose/yolov8n_pose.trans.engine \
        /opt/ai_stream/models/relation/relateanything.engine \
        /opt/ai_stream/models/action/action_recognition.rebuild.engine; do \
        if [ ! -f "$f" ]; then \
            echo "WARN: optional model missing: $f"; \
            continue; \
        fi; \
        size=$(stat -c%s "$f"); \
        if [ "$size" -le 1000000 ]; then \
            echo "WARN: skip tiny/invalid engine (LFS pointer?): $f ($size bytes)" >&2; \
            rm -f "$f"; \
        fi; \
    done; \
    if [ -f /opt/ai_stream/models/yolo_detect/20260921_sevnce_9_cls_nms_trans_640.engine ]; then \
        ln -sfn 20260921_sevnce_9_cls_nms_trans_640.engine \
            /opt/ai_stream/models/yolo_detect/20260921_sevnce_9_cls_nms_trans_640.trt85.engine; \
    fi; \
    chmod +x /usr/local/bin/mediamtx /usr/local/bin/start-ai-stream /usr/local/bin/run-demo; \
    chmod -R a+rX /opt/ai_stream/models /opt/ai_stream/scripts

WORKDIR /opt/ai_stream

ENV AI_STREAM_WEB_ROOT=/opt/ai_stream/web \
    AI_STREAM_AGENT_URL=http://127.0.0.1:8090 \
    AGENT_AUDIT_DIR=/opt/ai_stream/agent_state \
    LD_LIBRARY_PATH=/opt/ai_stream/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra-egl

# 允许普通用户挂载源码后在容器内 cmake --install 到 /opt/ai_stream
RUN chmod -R a+rwX /opt/ai_stream

# 时区对齐北京时间（日志/证据文件时间戳）
ENV TZ=Asia/Shanghai
RUN ln -sfn /usr/share/zoneinfo/Asia/Shanghai /etc/localtime \
    && echo "Asia/Shanghai" > /etc/timezone

# 默认启动 mediamtx + http_server（前端与 API 同源 8080）
CMD ["/usr/local/bin/start-ai-stream"]
