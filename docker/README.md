# docker — JetPack 镜像（JP5.1.3 / JP7.2）

本目录提供两套构建与运行镜像，源码对应当前 `main` 分支：

- **JetPack 5.1.3（L4T r35.5 / Xavier NX）**：`jp5/Dockerfile` / `jp5/Dockerfile.runtime`
- **JetPack 7.2（L4T r39.2 / Orin）**：`jp72/Dockerfile` / `jp72/Dockerfile.runtime`

| 文件 | 说明 |
|---|---|
| `jp5/Dockerfile` | Ubuntu 20.04 + Jetson r35.5 源（CUDA 11.4 / TensorRT 8.5.2 / cuDNN 8.6）+ OpenCV 4.2 + FFmpeg + GStreamer，编译并安装到 `/opt/ai_stream` |
| `jp5/Dockerfile.runtime` | 基于 JP5 dev 镜像的 slim 运行镜像（多阶段） |
| `jp5/build.sh` / `jp5/build-runtime.sh` | JP5 dev / slim 运行镜像构建脚本 |
| `jp5/run.sh` | 启动 JP5 容器（GPU、编解码设备、源码挂载、Agent 环境变量与状态目录） |
| `jp5/` | JP5 使用的 OpenCV 4.2 最小 CMake 配置与模块头 |
| `jp72/Dockerfile` | Ubuntu 24.04 + Jetson apt 源（CUDA 13.2 / TensorRT 10.16 / cuDNN）+ OpenCV 4.6 + FFmpeg + GStreamer，编译并安装到 `/opt/ai_stream` |
| `jp72/Dockerfile.runtime` | 基于 JP72 dev 镜像的 slim 运行镜像（多阶段） |
| `jp72/build.sh` / `jp72/build-runtime.sh` | JP72 dev / slim 运行镜像构建脚本（自动执行 stage-assets） |
| `jp72/run.sh` | 启动 JP72 容器（GPU、编解码设备、源码挂载、Agent 环境变量与状态目录） |
| `jp72/agent-smoke.sh` | JP72 上的 Agent 打包冒烟（镜像布局、health、持久化） |
| `stage-assets.sh` | 把模型/mediamtx 暂存到 `docker/assets/`（JP5/JP72 共用，不入库） |
| `assets/` | 测试视频、demo 管道配置、mediamtx 配置、启动脚本（JP5/JP72 共用） |
| `build-in-container.sh` | 容器内 `build-ai-stream` 命令：对挂载的源码增量编译（共用） |

目录结构：

```text
docker/
├── README.md
├── assets/                 # 共享运行资产（测试视频、demo 配置、mediamtx、启动脚本）
├── stage-assets.sh         # 暂存模型/mediamtx 到 assets/（JP5/JP72 共用）
├── build-in-container.sh   # 容器内 build-ai-stream 增量编译脚本（共用）
├── jp5/                    # JetPack 5.1.3 专用
│   ├── Dockerfile / Dockerfile.runtime
│   ├── build.sh / build-runtime.sh / run.sh
│   └── OpenCVConfig.cmake / opencv_modules.hpp
└── jp72/                   # JetPack 7.2 专用
    ├── Dockerfile / Dockerfile.runtime
    ├── build.sh / build-runtime.sh / run.sh
    └── agent-smoke.sh
```

## JetPack 5.1.3（L4T r35.5 / Xavier NX）

适用于当前板子（Xavier NX 16GB，JetPack 5.1.3 / L4T 35.5.0）。基础镜像为
Ubuntu 20.04（focal），NVIDIA 组件来自 Jetson r35.5 apt 源（`common` + `t194`）：

| 组件 | 镜像内版本 |
|---|---|
| CUDA | 11.4（`cuda-cudart-11-4` 11.4.298） |
| TensorRT | 8.5.2（`8.5.2-1+cuda11.4`） |
| cuDNN | 8.6.0.166（`8.6.0.166-1+cuda11.4`） |
| OpenCV | Ubuntu focal 4.2.0+dfsg-5（contrib/freetype） |
| Python | 3.10.15（源码编译到 `/opt/python3.10`） |
| Node | 20.18.0（仅 dev 镜像，用于构建前端） |

> OpenCV 固定为 Ubuntu focal 的 4.2，而不是 NVIDIA 源的 4.5.4：focal 的
> `libopencv-contrib4.2` 带 `opencv_freetype`，中文面板需要；NVIDIA 4.5.4 未编
> freetype。镜像只安装项目用到的 `core/imgproc/imgcodecs/videoio/dnn` 模块，
> freetype 头文件和 30KB 运行库从 contrib deb 中提取，避免拉入整套
> VTK/Qt/Java 开发依赖。

### 构建

```bash
# dev 镜像（含 Node/npm、CUDA Toolkit、trtexec，可在容器内增量编译）
docker/jp5/build.sh

# slim 运行镜像（基于 dev 镜像，不含编译器/Toolkit/源码/Node）
docker/jp5/build-runtime.sh
# 或一次完成：
WITH_RUNTIME=1 docker/jp5/build.sh

# 国内网络可替换 Ubuntu/npm/PyPI/Node 源
IMAGE=my/ai_stream:jp5 JOBS=6 \
UBUNTU_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports \
NPM_REGISTRY=https://registry.npmmirror.com \
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple \
NODE_DIST_URL=https://npmmirror.com/mirrors/node \
    docker/jp5/build.sh

# 直接用 docker build 时，先暂存资产：
docker/stage-assets.sh
docker build -f docker/jp5/Dockerfile -t ai_stream_pipeline:jp5 .
```

`docker/jp5/build.sh` 会自动执行 `stage-assets.sh`。当前仓库缺少 demo 引用的
`yoloe_v8s_child_wall_gate.engine`、`scene_nms.engine`、`relateanything.engine`、
`action_recognition.rebuild.engine` 时只会 **WARN 跳过**，不会中断构建；对应
功能在运行时会报错，完整 demo 需补齐真实 engine（Git LFS 文件先 `git lfs pull`）。
检测功能可用当前已有的 9 类引擎
`20260921_sevnce_9_cls_nms_trans_640` 验证。

### 运行

```bash
# slim 运行镜像 + 镜像内置资源（推荐）
IMAGE=ai_stream_pipeline:jp5-runtime NO_MOUNT=1 docker/jp5/run.sh

# dev 镜像 + 挂载仓库源码，容器内增量编译
IMAGE=ai_stream_pipeline:jp5 docker/jp5/run.sh bash
# 容器内：
SRC="$PWD" build-ai-stream

# 自定义入口
docker/jp5/run.sh /opt/ai_stream/bin/http_server 0.0.0.0 8080
```

> JP5 的 nvidia runtime 只有设置 `NVIDIA_VISIBLE_DEVICES=all` 时才会挂载宿主的
> `/usr/lib/aarch64-linux-gnu/tegra`、`tegra-egl` 和 `/dev/nvhost*`；镜像和
> `docker/jp5/run.sh` 都已设置。`HW_CODEC=1` 只额外挂载 `tegra`/`tegra-egl` 两个目录，
> 不会像 JP7.2 那样挂载整个 `/usr/lib/aarch64-linux-gnu`，避免宿主 OpenCV 4.5
> 覆盖镜像内 4.2 导致程序无法启动。

> **slim 镜像不能在容器内编译，也不能用 trtexec 生成 engine**；这些操作请用
> `ai_stream_pipeline:jp5`（dev 镜像）。

### 手动启动（不使用 docker/jp5/run.sh，以 slim 运行为例）

JP5 的手动启动流程与 JP72 基本一致，但 GPU/编解码参数有三处关键区别：
必须设置 `NVIDIA_VISIBLE_DEVICES=all`；只挂载宿主的 `tegra`/`tegra-egl`
两个目录（整目录挂载 `/usr/lib/aarch64-linux-gnu` 会用宿主 OpenCV 4.5 覆盖
镜像内 4.2）；JP5 没有 `/opt/nvidia/l4t-gpu-libs/nvgpu`。

下面的命令等价于 `NO_MOUNT=1 HW_CODEC=1 docker/jp5/run.sh`，使用镜像内置的
程序、模型、前端和 demo 配置：

```bash
cd /home/mic-710ailx/ai_stream_pipeline
mkdir -p agent_state

# 先清掉同名容器（如果存在）
docker rm -f ai_stream 2>/dev/null || true

VIDEO_GID="$(getent group video | cut -d: -f3)"
RENDER_GID="$(getent group render | cut -d: -f3)"

docker run -d --name ai_stream \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  --user "$(id -u):$(id -g)" \
  --group-add "${VIDEO_GID:-44}" --group-add "${RENDER_GID:-103}" \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra:ro \
  -v /usr/lib/aarch64-linux-gnu/tegra-egl:/usr/lib/aarch64-linux-gnu/tegra-egl:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -v "$PWD/agent_state:/opt/ai_stream/agent_state" \
  -e HOME=/tmp \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e LD_LIBRARY_PATH=/opt/ai_stream/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra-egl \
  -e AI_STREAM_API_TOKEN=yanfa \
  -e AI_STREAM_IMPL_TOKEN=shishi \
  -e AGENT_AUDIT_DIR=/opt/ai_stream/agent_state \
  ai_stream_pipeline:jp5-runtime
```

说明：

- `--runtime nvidia`、`NVIDIA_VISIBLE_DEVICES=all`、`/dev` 和宿主
  `tegra`/`tegra-egl` 库是硬解/硬编/EGL 必需的，等价于 `docker/jp5/run.sh` 的
  `HW_CODEC=1`；`NVIDIA_DRIVER_CAPABILITIES=all` 让 runtime 挂载完整
  CUDA/视频能力。
- **不要**像 JP72 那样挂载整个 `/usr/lib/aarch64-linux-gnu:ro`，否则宿主
  OpenCV 4.5.4 会覆盖镜像内 4.2 的 `libopencv_*.so`，程序无法启动。
- 组 GID 用 `getent group video render` 查本机实际值（本机 Xavier NX 为
  video=44、render=103；JP72 的 render 是 993，不要照抄）。
- `--pid host` 用于页面上的进程 CPU / NvMap GPU 内存统计；`nvmap` 只读挂载
  用于显示 GPU 专用内存。
- 不挂载仓库：模型从镜像 `/opt/ai_stream/models/{yolo_detect,yolo_pose,action,relation}`
  读取，demo 配置和测试视频也来自镜像。
- 默认 CMD 是 `/usr/local/bin/start-ai-stream`，会依次启动 mediamtx、
  （`AGENT_ENABLED=1` 时）Agent、`http_server`。

#### 以 root 用户启动（JP5）

如果不需要在容器内保留普通用户身份，也可以直接以 root 运行：去掉
`--user`、`--group-add` 和 `-e HOME=/tmp`，root 自带设备访问权限，
`HOME` 默认为可写的 `/root`。不挂载 `agent_state` 时审计只保存在容器内；
如果挂载宿主机目录，生成的文件会属于 root。

```bash
docker rm -f ai_stream 2>/dev/null || true

docker run -d --name ai_stream \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra:ro \
  -v /usr/lib/aarch64-linux-gnu/tegra-egl:/usr/lib/aarch64-linux-gnu/tegra-egl:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e LD_LIBRARY_PATH=/opt/ai_stream/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra-egl \
  -e AI_STREAM_API_TOKEN=yanfa \
  -e AI_STREAM_IMPL_TOKEN=shishi \
  ai_stream_pipeline:jp5-runtime
```

`run-demo` 方式同理，去掉 `--user`、`--group-add` 和 `-e HOME=/tmp`
即可用 root 运行：

```bash
docker run -d --rm --name ai_stream_demo \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra:ro \
  -v /usr/lib/aarch64-linux-gnu/tegra-egl:/usr/lib/aarch64-linux-gnu/tegra-egl:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e LD_LIBRARY_PATH=/opt/ai_stream/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra-egl \
  --entrypoint /usr/local/bin/run-demo \
  ai_stream_pipeline:jp5-runtime
```

启动后检查：

```bash
docker logs --tail 30 ai_stream

# 前端（应返回 200）
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/

# 健康检查
curl -s http://127.0.0.1:8080/health

# 模型列表（可用分类）
for c in detect pose action relation; do
  echo "== $c"
  curl -s -H "Authorization: Bearer yanfa" \
    "http://127.0.0.1:8080/api/v1/models?category=$c" \
    | python3 -c "import sys,json;d=json.load(sys.stdin);print([f['name'] for f in d.get('files',[])])"
done

# Agent 未启用时预期 503；启用后应为 200
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/agent/health
```

启用 Agent 时，在上述 `docker run` 中追加：

```bash
  -e AGENT_ENABLED=1 \
  -e AGENT_LLM_BASE_URL=https://your-llm/v1 \
  -e AGENT_LLM_API_KEY=sk-xxx \
  -e AGENT_LLM_MODEL=gpt-xxx \
```

只跑 demo（不启动 Web/API，内部会拉起 mediamtx）：

```bash
VIDEO_GID="$(getent group video | cut -d: -f3)"
RENDER_GID="$(getent group render | cut -d: -f3)"
docker run -d --rm --name ai_stream_demo \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  --user "$(id -u):$(id -g)" \
  --group-add "${VIDEO_GID:-44}" --group-add "${RENDER_GID:-103}" \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra:ro \
  -v /usr/lib/aarch64-linux-gnu/tegra-egl:/usr/lib/aarch64-linux-gnu/tegra-egl:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -e HOME=/tmp \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e LD_LIBRARY_PATH=/opt/ai_stream/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra-egl \
  --entrypoint /usr/local/bin/run-demo \
  ai_stream_pipeline:jp5-runtime
```

> 跑 `run-demo` 前先确保没有别的容器占用 1935/8888；它会自己拉起 mediamtx。

开发时如要挂载仓库，使用 dev 镜像并追加：

```bash
  -v /home/mic-710ailx/ai_stream_pipeline:/home/mic-710ailx/ai_stream_pipeline \
  -w /home/mic-710ailx/ai_stream_pipeline
```

并把镜像名换成 `ai_stream_pipeline:jp5`；可在容器内执行 `build-ai-stream`
增量编译（同样需要 `--privileged`/`/dev` 等硬解参数时加上即可）。

停止：

```bash
docker rm -f ai_stream          # Web 服务
docker rm -f ai_stream_demo     # demo（如果启动了）
```

直接跑内置 demo 管道（同时拉起 mediamtx）：

```bash
IMAGE=ai_stream_pipeline:jp5-runtime NO_MOUNT=1 HW_CODEC=1 docker/jp5/run.sh /usr/local/bin/run-demo
```

## JetPack 7.2（L4T r39.2 / Orin）

以下为原有的 JP72 构建/运行说明。

## 前提

- aarch64 主机（Orin 等），已安装 Docker 与 NVIDIA Container Runtime
- 主机 JetPack 7.2 驱动正常（`nvidia-smi` 可用）
- 需要能访问 Ubuntu ports、NVIDIA Jetson apt 源（r39.2）以及 npm registry
  （用于构建前端；可用 `--build-arg NPM_REGISTRY=https://registry.npmmirror.com` 切换）
- 模型文件需先 `git lfs pull`（`stage-assets.sh` 会校验是否为真实文件而不是 LFS 指针）
- mediamtx 二进制默认从 `/home/nvidia/lj/pkg/mediamtx` 复制，缺失时按
  `MEDIAMTX_VER=1.1.0` 从 GitHub release 下载
- **源码依赖已内置**：`3rd_party/spdlog`、`3rd_party/httplib/httplib.h`，
  CMake 配置阶段不再访问 GitHub

## 离线部署

网络受限环境建议在联网机器上构建一次，再分发镜像：

```bash
# 联网机器
docker/jp72/build.sh
docker save ai_stream_pipeline:jp72 | gzip > ai_stream_jp72.tar.gz

# 目标机器
gunzip -c ai_stream_jp72.tar.gz | docker load
```

目标机器只需运行容器（`docker/jp72/run.sh`），无需联网或重新编译。

## 构建

```bash
# 在仓库根目录
docker/jp72/build.sh

# 自定义镜像名 / 并行度 / CMake 参数
IMAGE=my/ai_stream:jp72 JOBS=8 docker/jp72/build.sh
CMAKE_ARGS="-DWITH_CUDA=ON -DWITH_TENSORRT=ON -DWITH_FTP=OFF -DWITH_VLM=OFF" \
    docker/jp72/build.sh
```

首次构建会下载 CUDA Toolkit 等依赖，耗时较长（Orin 上约 20–40 分钟），镜像约 10+ GB。

> 直接用 `docker build -f docker/jp72/Dockerfile .` 时，需要先执行
> `docker/stage-assets.sh` 准备模型与 mediamtx；`docker/jp72/build.sh` 会自动执行。

## Slim 运行镜像

在 dev 镜像基础上再产出一个只含运行依赖的镜像（约 **6.6 GB**，dev 镜像 28 GB）：

```bash
docker/jp72/build-runtime.sh
# 指定新 tag（例如 main 适配版）：
RUNTIME_IMAGE=ai_stream_pipeline:jp72-slim-v2 docker/jp72/build-runtime.sh
# 或构建 dev 时一并产出：
WITH_RUNTIME=1 docker/jp72/build.sh
```

- 镜像：`ai_stream_pipeline:jp72-runtime`（或 `RUNTIME_IMAGE` 指定的 tag）
- 包含：程序库、模型、前端 dist、mediamtx、Agent 服务（`agent/` + 构建期
  `agent-venv`，含 fastapi/uvicorn 等依赖）、运行库（CUDA Runtime/TensorRT/cuDNN/OpenCV/FFmpeg/GStreamer/L4T 插件）
- 不含：编译器、CUDA Toolkit、TensorRT builder resources/静态库、源码 `/src`、node/npm
- 因此 slim 镜像**不能在容器内编译，也不能用 trtexec 生成 engine**；
  这些操作请用 `ai_stream_pipeline:jp72`（dev 镜像）

运行：

```bash
IMAGE=ai_stream_pipeline:jp72-runtime \
AI_STREAM_API_TOKEN=yanfa AI_STREAM_IMPL_TOKEN=shishi \
NO_MOUNT=1 HW_CODEC=1 docker/jp72/run.sh
```

## 运行（不挂载仓库，镜像已自包含）

镜像内置：

- 模型统一放在 main 新目录：`models/{yolo_detect,yolo_pose,action,relation}/`
  - `yolo_detect/`：`yoloe_v8s_child_wall_gate`、`20260921_sevnce_9_cls_nms_trans_640`、
    `scene_nms`、`20260509_sevnce_14_cls_nms`、`20260624_sevnce_18cls_nms_640`
  - `yolo_pose/`：`yolov8n_pose.trans.engine`
  - `relation/`：`relateanything.engine`、`predicate_bank.json`、`calibration.json`、
    `thresholds.json`、`relateanything.json`
  - `action/`：`action_recognition.rebuild.engine`
- 镜像不再保留 `yoloe/`、`sevncevision/`、`relateanything/`、`action_recognition/`
  这些旧模型目录；`resources/ai.ttf`、`logo.png` 保留
- `scripts/`、demo 管道配置、测试视频 `child_on_wall.mp4`
- `mediamtx`（RTMP 1935 / HLS 8888；`http_server` 会在 8080 上把 `/live/*` 反向代理到它，
  浏览器只需访问 8080）
- 前端 dist（`/opt/ai_stream/web`）
- Agent 服务：`/opt/ai_stream/agent` + `/opt/ai_stream/agent-venv`（构建期装好依赖），
  审计默认写 `/opt/ai_stream/agent_state`

默认 CMD 会同时启动 mediamtx 和 http_server（前端与 API 同源 8080）；
设置 `AGENT_ENABLED=1` 时还会在后台启动 Agent（仅监听回环 127.0.0.1:8090，
由 `http_server` 反向代理 `/agent/*`）：

```bash
# 不需要挂载任何东西（带接口鉴权 token）
AI_STREAM_API_TOKEN=yanfa AI_STREAM_IMPL_TOKEN=shishi \
    NO_MOUNT=1 HW_CODEC=1 docker/jp72/run.sh

# 不使用 docker/jp72/run.sh 的完整 docker run 命令见下一节「手动启动」。
```

> 页面指标口径：
> - **CPU**：进程 CPU，显示为“核数”（100% = 1 核，可超过 8）
> - **GPU 专用内存**：本进程 NvMap（与 jtop 一致），来自 `/run/nvmap/iovmm/clients`；
>   需要 `--pid host` 才能把容器 PID 映射到 debugfs 里的宿主 PID（run 脚本已带），
>   没有挂载 debugfs 时显示 `—`

浏览器访问 `http://<IP>:8080/`。

### 手动启动（不使用 docker/jp72/run.sh，以 slim-v2 为例）

`slim-v2` 镜像可以直接用一条 `docker run` 启动，不依赖仓库里的脚本。
它等价于 `NO_MOUNT=1 HW_CODEC=1`：使用镜像内置的程序、模型、前端和 demo 配置。

```bash
cd /home/nvidia/lj/ai_stream_pipeline
mkdir -p agent_state

# 先清掉同名容器（如果存在）
docker rm -f ai_stream 2>/dev/null || true

docker run -d --name ai_stream \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  --user "$(id -u):$(id -g)" --group-add 44 --group-add 993 \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu:ro \
  -v /opt/nvidia/l4t-gpu-libs/nvgpu:/opt/nvidia/l4t-gpu-libs/nvgpu:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -v "$PWD/agent_state:/opt/ai_stream/agent_state" \
  -e HOME=/tmp \
  -e LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/nvidia:/opt/ai_stream/lib:/usr/local/cuda/lib64:/opt/nvidia/l4t-gpu-libs/nvgpu:/usr/lib/aarch64-linux-gnu/tegra-egl \
  -e AI_STREAM_API_TOKEN=yanfa \
  -e AI_STREAM_IMPL_TOKEN=shishi \
  -e AGENT_AUDIT_DIR=/opt/ai_stream/agent_state \
  ai_stream_pipeline:jp72-slim-v2
```

说明：

- `--runtime nvidia`、`/dev`、宿主 `/usr/lib/aarch64-linux-gnu` 和
  `LD_LIBRARY_PATH` 里的 `tegra-egl` 是硬解/硬编/EGL 必需的，等价于
  `docker/jp72/run.sh` 的 `HW_CODEC=1`。
- `--group-add 44/993` 对应 Jetson 的 `video`/`render` 组；其他系统用
  `getent group video render` 查实际 GID。
- `--pid host` 用于页面上的进程 CPU / NvMap GPU 内存统计。
- 不挂载仓库：模型从镜像 `/opt/ai_stream/models/{yolo_detect,yolo_pose,action,relation}`
  读取，demo 配置和测试视频也来自镜像。
- 默认 CMD 是 `/usr/local/bin/start-ai-stream`，会依次启动 mediamtx、
  （`AGENT_ENABLED=1` 时）Agent、`http_server`。

#### 以 root 用户启动（JP72）

也可以去掉 `--user`、`--group-add` 和 `-e HOME=/tmp`，直接以 root 运行
（root 自带设备访问权限，HOME 为可写的 `/root`；如挂载宿主机 `agent_state`
等目录，生成的文件会属于 root）：

```bash
docker rm -f ai_stream 2>/dev/null || true

docker run -d --name ai_stream \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu:ro \
  -v /opt/nvidia/l4t-gpu-libs/nvgpu:/opt/nvidia/l4t-gpu-libs/nvgpu:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -e LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/nvidia:/opt/ai_stream/lib:/usr/local/cuda/lib64:/opt/nvidia/l4t-gpu-libs/nvgpu:/usr/lib/aarch64-linux-gnu/tegra-egl \
  -e AI_STREAM_API_TOKEN=yanfa \
  -e AI_STREAM_IMPL_TOKEN=shishi \
  ai_stream_pipeline:jp72-slim-v2
```

`run-demo` 方式同样可以去掉 `--user`、`--group-add` 和 `-e HOME=/tmp`
以 root 运行：

```bash
docker run -d --rm --name ai_stream_demo \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu:ro \
  -v /opt/nvidia/l4t-gpu-libs/nvgpu:/opt/nvidia/l4t-gpu-libs/nvgpu:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -e LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/nvidia:/opt/ai_stream/lib:/usr/local/cuda/lib64:/opt/nvidia/l4t-gpu-libs/nvgpu:/usr/lib/aarch64-linux-gnu/tegra-egl \
  --entrypoint /usr/local/bin/run-demo \
  ai_stream_pipeline:jp72-slim-v2
```

启动后检查：

```bash
docker logs --tail 30 ai_stream

# 前端（应返回 200）
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/

# 模型列表（四个 category）
for c in detect pose action relation; do
  echo "== $c"
  curl -s -H "Authorization: Bearer yanfa" \
    "http://127.0.0.1:8080/api/v1/models?category=$c" \
    | python3 -c "import sys,json;d=json.load(sys.stdin);print([f['name'] for f in d.get('files',[])])"
done

# Agent 未启用时预期 503；启用后应为 200
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/agent/health
```

启用 Agent 时，在上述 `docker run` 中追加：

```bash
  -e AGENT_ENABLED=1 \
  -e AGENT_LLM_BASE_URL=https://your-llm/v1 \
  -e AGENT_LLM_API_KEY=sk-xxx \
  -e AGENT_LLM_MODEL=gpt-xxx \
```

只跑 demo（不启动 Web/API，内部会启动 mediamtx）：

```bash
docker run -d --rm --name ai_stream_demo \
  --runtime nvidia --privileged \
  --net host --ipc host --pid host \
  --user "$(id -u):$(id -g)" --group-add 44 --group-add 993 \
  -v /dev:/dev \
  -v /usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu:ro \
  -v /opt/nvidia/l4t-gpu-libs/nvgpu:/opt/nvidia/l4t-gpu-libs/nvgpu:ro \
  -v /sys/kernel/debug/nvmap:/run/nvmap:ro \
  -e HOME=/tmp \
  -e LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/nvidia:/opt/ai_stream/lib:/usr/local/cuda/lib64:/opt/nvidia/l4t-gpu-libs/nvgpu:/usr/lib/aarch64-linux-gnu/tegra-egl \
  --entrypoint /usr/local/bin/run-demo \
  ai_stream_pipeline:jp72-slim-v2
```

> 跑 `run-demo` 前先确保没有别的容器占用 1935/8888；它会自己拉起 mediamtx。

开发时如要挂载仓库，追加：

```bash
  -v /home/nvidia/lj/ai_stream_pipeline:/home/nvidia/lj/ai_stream_pipeline \
  -w /home/nvidia/lj/ai_stream_pipeline
```

此时模型/配置会优先使用仓库内容，而不是镜像内置资源。

停止：

```bash
docker rm -f ai_stream          # Web 服务
docker rm -f ai_stream_demo     # demo（如果启动了）
```

直接跑内置 demo 管道（同时拉起 mediamtx）：

```bash
NO_MOUNT=1 HW_CODEC=1 docker/jp72/run.sh /usr/local/bin/run-demo
```

## 运行（挂载仓库 / 开发）

```bash
# 进入容器 shell（仓库挂载在宿主相同绝对路径）
docker/jp72/run.sh bash

# 挂载仓库并启动服务
docker/jp72/run.sh /usr/local/bin/start-ai-stream
```

`docker/jp72/run.sh` 会：

- `--gpus all`，并挂载 JP7 的 `/opt/nvidia/l4t-gpu-libs/nvgpu`（若存在）
- 挂载 `/dev/v4l2-nvdec`、`/dev/v4l2-nvenc`、`/dev/nvmap`、`/dev/dri`（存在才挂）
- 把仓库根目录挂到容器内**相同路径**，这样管道 JSON 里的绝对模型路径无需修改
- 以当前用户 UID/GID 运行，避免在挂载目录生成 root 属主文件
- `--net host`，方便 RTSP/RTMP/HTTP 访问

可覆盖的环境变量：`IMAGE`、`REPO_ROOT`、`DOCKER_USER`，以及透传
`VLM_API_KEY`、`AI_STREAM_API_TOKEN`、`AI_STREAM_STATE_DIR`；Agent 相关
`AGENT_ENABLED`、`AGENT_LLM_BASE_URL`、`AGENT_LLM_API_KEY`、`AGENT_LLM_MODEL`、
`AGENT_STATE_DIR`、`AGENT_AUDIT_DIR` 见下文。

如果管道引用的视频/模型不在仓库目录内（例如 `file:///home/nvidia/lj/child_on_wall.mp4`），
用 `MOUNT_DIR` 额外挂载该目录（容器内保持相同绝对路径）：

```bash
MOUNT_DIR=/home/nvidia/lj HW_CODEC=1 docker/jp72/run.sh \
    /opt/ai_stream/bin/simple_detection \
    /home/nvidia/lj/ai_stream_pipeline/build/api_state/templates/child_intrusion_fighting_fusion.json
```

## 模型与配置

- 镜像内置 main 新目录模型（`yolo_detect`、`yolo_pose`、`action`、`relation`）
  及 relation 的 `predicate_bank.json` 等配置，路径统一为
  `/opt/ai_stream/models/<category>/...`；不再保留旧 `yoloe/`、`sevncevision/`、
  `relateanything/`、`action_recognition/` 目录。
- 测试视频：`/opt/ai_stream/assets/child_on_wall.mp4`。
- demo 管道：`/opt/ai_stream/config/pipelines/child_intrusion_fighting_fusion.demo.json`
  （已把所有绝对路径改成 `/opt/ai_stream/...`，并关闭 VLM/上报以便离线运行）。
- 挂载仓库时，仓库里的 `models/` 会覆盖/补充镜像内资源；修改管道 JSON 即可使用
  仓库里的其它模型。
- 程序按**当前工作目录**读取 `config/`；`NO_MOUNT=1` 时工作目录是 `/opt/ai_stream`，
  挂载仓库时是仓库根目录。

## 容器内重新编译

```bash
# 挂载仓库后
docker/jp72/run.sh bash
# 容器内（编译挂载进来的仓库，产物安装到 /opt/ai_stream）：
SRC="$PWD" build-ai-stream
SRC="$PWD" build-ai-stream -DWITH_FTP=OFF   # 追加参数
```

不挂载仓库时也可以直接编译镜像自带的 `/src`：`build-ai-stream`。

## 中文面板字体

镜像内 OpenCV 固定为 Ubuntu 24.04 的 **4.6**（自带 `opencv_freetype`），
`freetype` 可用，`resources/ai.ttf` 能正常渲染中文；不会被 Jetson 源的
OpenCV 4.8（无 contrib）抢占。

## Web 流水线编辑器

### 运行（不挂载仓库，推荐）

镜像在构建时已执行 `npm ci && npm run build`，产物在 `/opt/ai_stream/web`，
并设置 `AI_STREAM_WEB_ROOT=/opt/ai_stream/web`。`http_server` 会**同源托管**
前端页面，因此只需要启动一个进程：

```bash
# 默认 CMD 就是 start-ai-stream（mediamtx + http_server + 前端）
NO_MOUNT=1 HW_CODEC=1 docker/jp72/run.sh
```

浏览器直接访问 `http://<设备IP>:8080/`，前端与 `/api` 同源，无需 npm。

### 开发（挂载仓库）

镜像内保留 `/src` 源码、完整编译工具链、Node 18/npm 9 和前端 `node_modules`。
挂载仓库后可以编译后端：

```bash
docker/jp72/run.sh bash -lc 'cd "$PWD" && SRC="$PWD" build-ai-stream'
```

前端热更新（可选）：

```bash
docker/jp72/run.sh bash -lc \
  'cd "$PWD/web/pipeline-editor" && npm run dev -- --host 0.0.0.0'
```

浏览器访问 5173；Vite 会把 `/api` 代理到 `127.0.0.1:8080`。

- 挂载仓库时前端依赖直接复用仓库里的 `node_modules`；没有则 `npm install`。
- 使用镜像内自带的源码/依赖（不挂载仓库）时，路径是 `/src/web/pipeline-editor`。
- 构建镜像时可用 `NPM_REGISTRY=https://registry.npmmirror.com` 切换 npm 源：
  `docker build --build-arg NPM_REGISTRY=...`。

## Agent 服务（悬浮球）

Agent 与 C++ 主服务、前端在**同一个 runtime 镜像**里交付：

- `/opt/ai_stream/agent`：FastAPI 代码
- `/opt/ai_stream/agent-venv`：构建期创建的 Python venv（fastapi/uvicorn/httpx/pydantic），
  运行期不需要联网安装
- `/opt/ai_stream/agent_state`：审计 JSONL 的默认目录，运行时绑定宿主目录持久化

`start-ai-stream` 启动顺序：mediamtx → （`AGENT_ENABLED=1` 时）后台启动 Agent →
`exec http_server`。Agent 只监听 `127.0.0.1:8090`，外部统一经 8080 访问：

```bash
curl http://127.0.0.1:8080/agent/health
```

Agent 挂掉或未启用不影响主服务：`/agent/*` 返回 503（C++ 代理的
`AI_STREAM_AGENT_URL` 未配置时才是 404）。

### 配置

`docker/jp72/run.sh` 在 `AGENT_LLM_BASE_URL`、`AGENT_LLM_API_KEY`、`AGENT_LLM_MODEL`
三项都非空时自动启用 Agent；缺任一项默认关闭（`AGENT_ENABLED=0`）。
也可以显式设置 `AGENT_ENABLED=1` 强制启动（health 会标记 LLM 未配置）。

| 变量 | 默认 | 说明 |
|---|---|---|
| `AGENT_ENABLED` | 由 LLM 三项推导 | `1` 启动，`0` 关闭 |
| `AGENT_LLM_BASE_URL` | 空 | OpenAI 兼容 LLM 地址（如 `https://www.juapi.net/v1`） |
| `AGENT_LLM_API_KEY` | 空 | LLM 密钥，只在运行时注入，不写入镜像/仓库 |
| `AGENT_LLM_MODEL` | 空 | 必须支持 tool calling 的模型名 |
| `AGENT_STATE_DIR` | `<repo>/agent_state` | 宿主持久化目录，run 脚本绑定到容器内审计路径 |
| `AGENT_AUDIT_DIR` | `/opt/ai_stream/agent_state` | 容器内审计目录 |
| `AI_STREAM_AGENT_URL` | `http://127.0.0.1:8090` | 镜像 ENV，C++ 的 `/agent/*` 代理目标 |

`docker/jp72/run.sh` 识别 `AGENT_ENABLED`、`AGENT_LLM_*`，并用 `AGENT_STATE_DIR`
（宿主持久化目录）/`AGENT_AUDIT_DIR`（容器内审计目录）做绑定挂载。其余
`AGENT_BACKEND_URL`、`AGENT_TZ`、`AGENT_SESSION_TTL_MIN`、
`AGENT_PENDING_TTL_S`、`AGENT_MAX_TOOL_CALLS`、`AGENT_MAX_MODEL_TURNS`、
`AGENT_LLM_TIMEOUT_S`、`AGENT_LLM_MAX_TOKENS` 等完整配置见 `agent/README.md`；
需要覆盖时请直接 `docker run -e ...` 或自行扩展 run 脚本。

示例（不挂载仓库，镜像自包含）：

```bash
AGENT_ENABLED=1 \
AGENT_LLM_BASE_URL=https://www.juapi.net/v1 \
AGENT_LLM_API_KEY=sk-... \
AGENT_LLM_MODEL=<tool-capable-model> \
AI_STREAM_API_TOKEN=yanfa AI_STREAM_IMPL_TOKEN=shishi \
NO_MOUNT=1 HW_CODEC=1 docker/jp72/run.sh
```

挂载仓库时同样生效；审计写到宿主 `<repo>/agent_state`（已 `.gitignore`），
容器重启后保留。若要放到别处：

```bash
AGENT_STATE_DIR=/data/ai_stream_agent_state docker/jp72/run.sh ...
```

### 安全与数据出域

- **密钥**：`AGENT_LLM_API_KEY` 只通过运行时环境变量注入；不写入镜像层、仓库、
  `agent_state/`、health 响应或 `logs/agent.log`。审计只记录 token 的 SHA-256 hash，
  不记录原文；Agent 日志也不打印 Authorization 或密钥。
- **网络边界**：Agent 只监听容器内 `127.0.0.1:8090`，外部统一走 8080 的
  `/agent/*` 代理；不要额外映射 8090。启用接口 token 时，`/agent/chat`、
  `/agent/confirm` 要求 `dev`/`impl`，`/agent/health` 匿名。
- **数据出域（重要）**：助手会把**脱敏后的**问题、工具摘要、告警文本/日志/管线
  状态发往 `AGENT_LLM_BASE_URL` 指向的 OpenAI 兼容网关。默认不发送图片、token、
  API key、RTSP/FTP 密码；但脱敏不等于合规审批，接入外部网关前请确认数据范围。
  不能出域时把 `AGENT_LLM_BASE_URL` 换成内网 vLLM/网关。
- **持久化**：只有审计 JSONL 落盘（按天分文件，字段含角色/token hash/工具/动作/
  确认结果，不含完整对话或完整日志）；会话只在内存，重启后前端重新开始。
  删除宿主 `AGENT_STATE_DIR` 即清空历史；容器重建不会丢审计。
- **故障隔离**：Agent 未启动/崩溃时主服务照常运行，`/agent/*` 返回 503
  （`AI_STREAM_AGENT_URL` 未配置时才是 404）；LLM 探测失败只会让 health 标记
  `tool_calling=false` 并隐藏悬浮球。

### 冒烟

在 JP72（aarch64 + Docker）主机上：

```bash
docker/jp72/agent-smoke.sh                  # 先构建 dev + runtime，再冒烟
SKIP_BUILD=1 docker/jp72/agent-smoke.sh     # 复用已有镜像
```

脚本会检查 runtime 镜像内的 agent/venv/agent_state、`http_server --help`、
`AGENT_ENABLED=0` 时 8090 关闭、启用后 8080 `/agent/health` 与 8090 直连可达，
以及 audit 在容器重启后仍保留。非 aarch64 主机只打印 `SKIP` 并返回 0。

## 关于 nvv4l2 硬解/硬编

镜像通过 Jetson `common` + `som` 源安装：

- `nvidia-l4t-gstreamer`：提供 `nvv4l2decoder` / `nvvidconv` / `nvv4l2h264enc`
- `nvidia-l4t-jetson-multimedia-api`：提供 `v4l2_nv_extensions.h`（裸 V4L2 解码后端）

安装前会创建 `/opt/nvidia/l4t-packages/.nv-l4t-disable-boot-fw-update-in-preinstall`，
跳过 `nvidia-l4t-core` 对 `/proc/device-tree/compatible` 的检查。

注意：L4T 用户态库必须与宿主驱动版本严格匹配。默认模式下若无法初始化，
使用 **HW_CODEC 模式**（挂载宿主机的 `/usr/lib/aarch64-linux-gnu` 与 `/dev`）：

```bash
HW_CODEC=1 docker/jp72/run.sh /opt/ai_stream/bin/simple_detection \
    /home/nvidia/lj/ai_stream_pipeline/build/api_state/templates/child_intrusion_fighting_fusion.json
```

该模式会：

- `--privileged -v /dev:/dev`
- `-v /usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu:ro`
- `LD_LIBRARY_PATH` 优先使用宿主的 `nvidia` 用户态库

代价是与宿主机用户态强耦合（镜像内同名库被覆盖），适合“同型号 Jetson 整机部署”。
默认模式（不设 `HW_CODEC`）只挂载必要设备，编解码不可用时自动回退软解/软编。

> TensorRT 已按宿主 JetPack 固定为 **10.16.2.10**（`TRT_PKG_VERSION` 可覆盖），
> 避免 som 源的 11.x 导致宿主机导出的 engine 无法在容器内反序列化。

## 备注

- 时区默认 `TZ=Asia/Shanghai`（`/etc/localtime` 指向上海），日志与证据文件名均为北京时间；
  如需覆盖：`TZ=UTC docker/jp72/run.sh ...`（run 脚本会透传 `TZ`）。
- 本镜像仅适用于 aarch64 + JetPack 7.2；x86 请直接在宿主机编译。
- 日志、证据、`api_state/` 写在挂载目录，持久化在宿主机。
