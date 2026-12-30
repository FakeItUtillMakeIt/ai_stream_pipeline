# docker — JetPack 7.2 镜像

本目录提供基于 **JetPack 7.2（L4T r39.2 / Orin）** 的构建与运行镜像，源码来自本地构建时的工作树。

| 文件 | 说明 |
|---|---|
| `Dockerfile.jp72` | Ubuntu 24.04 + Jetson apt 源（CUDA 13.2 / TensorRT 10.16 / cuDNN）+ OpenCV 4.6 + FFmpeg + GStreamer，编译并安装到 `/opt/ai_stream` |
| `build-jp72.sh` | 构建镜像的封装脚本（自动执行 stage-assets） |
| `stage-assets.sh` | 把模型/mediamtx 暂存到 `docker/assets/`（不入库） |
| `run-jp72.sh` | 启动容器（GPU、编解码设备、源码挂载、Agent 环境变量与状态目录） |
| `deploy-jp72.sh` | 从本地镜像执行托管部署，持久化状态，升级失败时重新启动旧容器 |
| `agent-smoke.sh` | JP72 上的 Agent 打包冒烟（镜像布局、health、持久化） |
| `assets/` | 测试视频、demo 管道配置、mediamtx 配置、启动脚本 |
| `build-in-container.sh` | 容器内 `build-ai-stream` 命令：对挂载的源码增量编译 |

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

## 托管部署与升级

在 JP72 主机的仓库根目录执行。先确认模型和 MediaMTX 资源齐全。用提交号区分镜像版本，构建前确认工作树干净。开发镜像写入 OCI 的 `org.opencontainers.image.revision` 和 `org.opencontainers.image.version`，运行镜像继承开发镜像的这两个标签。

```bash
revision=$(git rev-parse --short=12 HEAD)
export RUNTIME_IMAGE="ai_stream_pipeline:jp72-runtime-$revision"
IMAGE="ai_stream_pipeline:jp72-$revision" WITH_RUNTIME=1 docker/build-jp72.sh
docker image inspect --format '{{json .Config.Labels}}' "$RUNTIME_IMAGE"
```

部署只使用已存在于本机的镜像，离线场景可提前 `docker load`。要求宿主安装 `flock`，为当前用户准备可写的独立目录。生产环境从密钥管理服务注入令牌，以下命令也可交互输入。按需提前设置下文的 Agent 和编解码环境变量。

```bash
export AI_STREAM_DATA_DIR="$HOME/ai-stream-data"
read -rsp '研发令牌 ' AI_STREAM_API_TOKEN && echo
read -rsp '实施令牌（可留空） ' AI_STREAM_IMPL_TOKEN && echo
export AI_STREAM_API_TOKEN AI_STREAM_IMPL_TOKEN
docker/deploy-jp72.sh "$RUNTIME_IMAGE"
docker inspect --format '{{.State.Health.Status}} {{.Image}}' ai_stream
curl -fsS http://127.0.0.1:8080/health
```

- 使用宿主网络和镜像内置程序。API 默认监听 `0.0.0.0:8080`，请限制外部访问。检查 8080、MediaMTX 和可选 Agent 端口有无冲突。Docker 管理员可查看容器环境变量。
- `AI_STREAM_DATA_DIR` 下的 `api_state`、`agent_state`、`logs`、`alerts`、`evidence`、`draw_snapshot` 跨版本保留。不要同时设置 `AI_STREAM_STATE_DIR`、`AGENT_STATE_DIR` 或 `AGENT_AUDIT_DIR`。自定义输出路径需另外挂载。由旧版手动容器迁移时，先备份和迁移数据、释放同名容器及端口。脚本会拒绝接管未打部署标签的同名容器。
- 托管部署的新容器使用 Docker 的 `local` 日志驱动，单个文件 10 MiB，最多 3 个。继续使用 `docker logs` 查看。如需沿用宿主的集中日志驱动，部署时设 `AI_STREAM_LOCAL_LOGS=0`。此设置仅作用于容器标准输出和错误，挂载目录的[应用日志与证据容量](../docs/production_checks.md)单独管理。
- 升级前记录 `docker inspect --format '{{.Image}}' ai_stream`，对数据目录做一致性快照，保留原环境配置。更换镜像后重复部署命令。脚本先创建候选容器，随后停止并重命名旧容器，启动新服务，最多等待 90 秒。切换期间会短暂停机。健康检查每 5 秒访问一次 `/health`。新服务需同时满足 API 存活和 `recovery.status=ready`。恢复中或恢复失败时不会通过检查，超时进入回退。旧镜像没有 `recovery` 字段时仅检查 API 存活。通过后才启用 `unless-stopped`。还应验证摄像头、推流、告警和可选的 `/agent/health`。
- 切换失败时脚本退出非零，有旧容器时尝试恢复原名并启动它。用 `docker ps -a` 查找 `.previous-` 和 `.failed-` 容器，用 `docker logs` 排查。脚本保留旧容器与数据。部署成功后也可用 `docker/deploy-jp72.sh <旧镜像ID>` 手动回退。**回退只切换容器**，如有不兼容的数据迁移，应停服后从升级前的快照恢复数据。

在普通 Linux 上可运行 `python3 tests/smoke/deploy_jp72.py`，模拟升级和失败回退。实机还需验证 NVIDIA 运行时、设备挂载和编解码。

## 离线部署

网络受限环境建议在联网机器上构建一次，再分发镜像：

```bash
# 联网机器
docker/build-jp72.sh
docker save ai_stream_pipeline:jp72 | gzip > ai_stream_jp72.tar.gz

# 目标机器
gunzip -c ai_stream_jp72.tar.gz | docker load
```

目标机器只需运行容器（`docker/run-jp72.sh`），无需联网或重新编译。

## 构建

```bash
# 在仓库根目录
docker/build-jp72.sh

# 自定义镜像名 / 并行度 / CMake 参数
IMAGE=my/ai_stream:jp72 JOBS=8 docker/build-jp72.sh
CMAKE_ARGS="-DWITH_CUDA=ON -DWITH_TENSORRT=ON -DWITH_FTP=OFF -DWITH_VLM=OFF" \
    docker/build-jp72.sh
```

首次构建会下载 CUDA Toolkit 等依赖，耗时较长（Orin 上约 20–40 分钟），镜像约 10+ GB。

> 直接用 `docker build -f docker/Dockerfile.jp72 .` 时，需要先执行
> `docker/stage-assets.sh` 准备模型与 mediamtx；`docker/build-jp72.sh` 会自动执行。

## Slim 运行镜像

在 dev 镜像基础上再产出一个只含运行依赖的镜像（约 **6.6 GB**，dev 镜像 28 GB）：

```bash
docker/build-jp72-runtime.sh
# 指定新 tag（例如 main 适配版）：
RUNTIME_IMAGE=ai_stream_pipeline:jp72-slim-v2 docker/build-jp72-runtime.sh
# 或构建 dev 时一并产出：
WITH_RUNTIME=1 docker/build-jp72.sh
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
NO_MOUNT=1 HW_CODEC=1 docker/run-jp72.sh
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
    NO_MOUNT=1 HW_CODEC=1 docker/run-jp72.sh

# 不使用 run-jp72.sh 的完整 docker run 命令见下一节「手动启动」。
```

> 页面指标口径：
> - **CPU**：进程 CPU，显示为“核数”（100% = 1 核，可超过 8）
> - **GPU 专用内存**：本进程 NvMap（与 jtop 一致），来自 `/run/nvmap/iovmm/clients`；
>   需要 `--pid host` 才能把容器 PID 映射到 debugfs 里的宿主 PID（run 脚本已带），
>   没有挂载 debugfs 时显示 `—`

浏览器访问 `http://<IP>:8080/`。

### 手动启动（不使用 docker/run-jp72.sh，以 slim-v2 为例）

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
  `run-jp72.sh` 的 `HW_CODEC=1`。
- `--group-add 44/993` 对应 Jetson 的 `video`/`render` 组；其他系统用
  `getent group video render` 查实际 GID。
- `--pid host` 用于页面上的进程 CPU / NvMap GPU 内存统计。
- 不挂载仓库：模型从镜像 `/opt/ai_stream/models/{yolo_detect,yolo_pose,action,relation}`
  读取，demo 配置和测试视频也来自镜像。
- 默认 CMD 是 `/usr/local/bin/start-ai-stream`，会依次启动 mediamtx、
  （`AGENT_ENABLED=1` 时）Agent、`http_server`。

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
NO_MOUNT=1 HW_CODEC=1 docker/run-jp72.sh /usr/local/bin/run-demo
```

## 运行（挂载仓库 / 开发）

```bash
# 进入容器 shell（仓库挂载在宿主相同绝对路径）
docker/run-jp72.sh bash

# 挂载仓库并启动服务
docker/run-jp72.sh /usr/local/bin/start-ai-stream
```

`run-jp72.sh` 会：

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
MOUNT_DIR=/home/nvidia/lj HW_CODEC=1 docker/run-jp72.sh \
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
docker/run-jp72.sh bash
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
NO_MOUNT=1 HW_CODEC=1 docker/run-jp72.sh
```

浏览器直接访问 `http://<设备IP>:8080/`，前端与 `/api` 同源，无需 npm。

### 开发（挂载仓库）

镜像内保留 `/src` 源码、完整编译工具链、Node 18/npm 9 和前端 `node_modules`。
挂载仓库后可以编译后端：

```bash
docker/run-jp72.sh bash -lc 'cd "$PWD" && SRC="$PWD" build-ai-stream'
```

前端热更新（可选）：

```bash
docker/run-jp72.sh bash -lc \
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

`run-jp72.sh` 在 `AGENT_LLM_BASE_URL`、`AGENT_LLM_API_KEY`、`AGENT_LLM_MODEL`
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

`run-jp72.sh` 识别 `AGENT_ENABLED`、`AGENT_LLM_*`，并用 `AGENT_STATE_DIR`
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
NO_MOUNT=1 HW_CODEC=1 docker/run-jp72.sh
```

挂载仓库时同样生效；审计写到宿主 `<repo>/agent_state`（已 `.gitignore`），
容器重启后保留。若要放到别处：

```bash
AGENT_STATE_DIR=/data/ai_stream_agent_state docker/run-jp72.sh ...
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
  `tool_calling=false`。登录后点击灰色助手球可查看[连接诊断](../docs/startup.md#检查-agent)并重新检测。

### 冒烟

在 JP72（aarch64 + Docker）主机上：

```bash
docker/agent-smoke.sh                  # 先构建 dev + runtime，再冒烟
SKIP_BUILD=1 docker/agent-smoke.sh     # 复用已有镜像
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
HW_CODEC=1 docker/run-jp72.sh /opt/ai_stream/bin/simple_detection \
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
  如需覆盖：`TZ=UTC docker/run-jp72.sh ...`（run 脚本会透传 `TZ`）。
- 本镜像仅适用于 aarch64 + JetPack 7.2；x86 请直接在宿主机编译。
- 日志、证据、`api_state/` 写在挂载目录，持久化在宿主机。
