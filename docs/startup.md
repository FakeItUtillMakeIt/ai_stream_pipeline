# 启动方式（后端 + Agent + 前端）

只需复制本机启动命令时，见 [README 手动启动](../readme.md#手动启动)。本页说明从新环境构建、启用助手、托管静态页面和排查端口问题的方法。

下文使用 Bash。各独立命令块从仓库根目录执行，带 `export` 的配置与所启动的进程要在同一终端里执行。使用本机示例令牌 `yanfa` 和 `shishi` 时仅监听回环地址。部署到其他环境前请更换令牌。

## 1. 进程与端口

| 进程 | 端口 | 说明 |
|---|---|---|
| `ai_stream_server` | `8080` | C++ 后端、静态前端、`/api/*`、`/agent/*` 代理 |
| Python Agent | `8090` | FastAPI：`/agent/chat`、`/agent/confirm`、`/agent/health` |
| mediamtx | `1935` / `8888` | RTMP 推流 / HLS；需要推流播放时启动 |
| Vite dev | `5173` | 前端开发服务器，`/api` 和 `/agent` 代理到 8080 |

## 2. 启动顺序

1. 如需推流和播放，启动 MediaMTX，检查推流地址与播放路径是否匹配。
2. 启动 C++ 服务。启用助手时设置 `AI_STREAM_AGENT_URL=http://127.0.0.1:8090`，该地址指向 Python 进程。
3. 如需助手，在另一终端启动 Python 服务，设置 `AGENT_BACKEND_URL=http://127.0.0.1:8080`，该地址指向 C++ 进程。
4. 开发时另起 Vite，打开 5173。使用[静态页面](#静态页面)时，先构建前端再启动 C++ 服务，直接打开 8080。

Agent 可后启动。刷新 Web 页面或等待下一次健康检查即可。停止时对每个前台进程按 `Ctrl+C`。

## 3. C++ 后端

### 构建（已有可用二进制时跳过）

参考 [README 首次构建](../readme.md#首次构建)选择 GPU 配置。下列命令适用于无需 CUDA 的本机测试，使用独立的构建目录。若使用该产物，下文的 `cd build` 也要改为 `cd build-cpu`。不同工作目录默认使用各自的运行状态。

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DWITH_CUDA=OFF -DWITH_TENSORRT=OFF
cmake --build build-cpu --target ai_stream_server -j4
```

JP72/Jetson 的 CUDA 和 TensorRT 构建见 [Docker 指南](../docker/README.md)。

### 本地开发

使用 [README 的后端命令](../readme.md#手动启动)启动。使用 Vite 时无需准备 `dist`。以下说明适用于两种启动方式。

| 变量 | 用途 |
|---|---|
| `AI_STREAM_API_TOKEN` / `AI_STREAM_IMPL_TOKEN` | 研发 / 实施登录令牌 |
| `AI_STREAM_AGENT_URL` | Python Agent 基址，示例为 `http://127.0.0.1:8090`，不附加 `/agent` |
| `AI_STREAM_WEB_ROOT` | 静态页面目录，应包含 `index.html` 和 `assets/` |
| `AI_STREAM_STATE_DIR` | 运行状态和告警持久化目录，默认相对于进程工作目录的 `./api_state` |
| `AI_STREAM_BATCH_INFERENCE` | `1` 默认开启跨路检测合批，节点配置可覆盖 |
| `AI_STREAM_BATCH_MAX` / `AI_STREAM_BATCH_WAIT_MS` | 每批最大帧数和等待上限，示例为 8 帧和 25 毫秒 |
| `AI_STREAM_HLS_UPSTREAM` | 后端 `/live/*` 代理的目标，默认 `127.0.0.1:8888`，格式为主机加端口 |

默认使用同步模式。需要异步构建和启停时，在启动命令末尾追加 `--async`，客户端收到 HTTP 202 后需要轮询实际状态。

### 静态页面

不运行 Vite 时，从仓库根目录构建前端并启动后端。可复用已经安装好的依赖，首次安装执行 `npm --prefix web/pipeline-editor ci`。如果已有后端占用 8080，先停止旧进程。需要助手时保留下面的代理配置并按第 4 节另启 Agent，单独提供页面时可删掉 `AI_STREAM_AGENT_URL` 这一行。

```bash
npm --prefix web/pipeline-editor run build
cd build
AI_STREAM_WEB_ROOT="$PWD/../web/pipeline-editor/dist" \
AI_STREAM_API_TOKEN=yanfa \
AI_STREAM_IMPL_TOKEN=shishi \
AI_STREAM_AGENT_URL=http://127.0.0.1:8090 \
AI_STREAM_BATCH_INFERENCE=1 \
AI_STREAM_BATCH_MAX=8 \
AI_STREAM_BATCH_WAIT_MS=25 \
./examples/http_server/ai_stream_server 127.0.0.1 8080
```

打开 [静态页面](http://127.0.0.1:8080/)。显式指定 `AI_STREAM_WEB_ROOT` 后，服务直接读取仓库里的构建产物，无需把文件复制到 `build/web`。前端改动后重新构建并刷新浏览器。

### MediaMTX（可选）

需要 RTMP/HLS 时，在单独终端运行 MediaMTX。以下示例假设可执行文件已在 PATH 中，请根据安装位置调整配置文件路径。已有媒体服务时可跳过。

```bash
mediamtx /etc/mediamtx.yml
```

## 4. Python Agent

### 安装依赖

项目已有 `.venv-agent` 时可直接用；新机器：

```bash
python3 -m venv .venv-agent
.venv-agent/bin/python -m pip install -r agent/requirements.txt
# 跑测试额外安装：
# .venv-agent/bin/pip install -e "./agent[dev]"
```

### 配置模型并启动

将网关地址和模型名替换为实际值，执行后在终端输入模型密钥。三个 `AGENT_LLM_*` 变量均需非空。下例假设已有兼容模型网关监听 8000，启动 Agent 不会同时启动模型服务。

```bash
export AGENT_ENABLED=1
export AGENT_BACKEND_URL=http://127.0.0.1:8080
export AGENT_LLM_BASE_URL='http://127.0.0.1:8000/v1'
export AGENT_LLM_MODEL='your-model-id'
read -rsp '模型 API Key: ' AGENT_LLM_API_KEY && echo
export AGENT_LLM_API_KEY

.venv-agent/bin/python -m uvicorn agent.main:app --host 127.0.0.1 --port 8090
```

使用 [OpenCode Go](https://opencode.ai/docs/console/go/) 订阅时，将 `AGENT_LLM_BASE_URL` 设为 `https://opencode.ai/inference/go/openai/v1`，`AGENT_LLM_MODEL` 填写订阅支持的模型 ID。Agent 会自动添加客户端标识和 `x-opencode-session`。健康探测使用独立标识，同一对话的多轮请求共用一个标识。切换网关或更新 Agent 代码后，重启上面的 Uvicorn 进程，再点击助手面板的 **重新检测**。

| 变量 | 默认 | 说明 |
|---|---|---|
| `AGENT_BACKEND_URL` | `http://127.0.0.1:8080` | Agent 调用 C++ API 的地址 |
| `AGENT_LLM_BASE_URL` | 空 | OpenAI 兼容网关基址 |
| `AGENT_LLM_API_KEY` | 空 | 只放服务端 env，不入库、不进前端 |
| `AGENT_LLM_MODEL` | 空 | 实际模型 ID，必须支持工具调用 |
| `AGENT_AUDIT_DIR` | `./agent_state` | 审计 JSONL 目录；需可写 |
| `AGENT_TZ` | `Asia/Shanghai` | “今天”的时区 |
| `AGENT_ENABLED` | `1` | 0 时服务仍可启动，但 chat/confirm 返回 disabled |
| `AGENT_SESSION_TTL_MIN` | `30` | 内存会话 TTL |
| `AGENT_PENDING_TTL_S` | `120` | 待确认动作过期秒数 |

Agent 调用后端时使用**当前登录用户的 token**，不使用服务账号；所以 UI 的 token 必须能访问 C++ 8080。

Agent 只需监听回环地址。生产同镜像里由 `start-ai-stream.sh` 根据配置启动。

### 检查 Agent

```bash
curl --noproxy '*' -s http://127.0.0.1:8090/agent/health
curl --noproxy '*' -s http://127.0.0.1:8080/agent/health
```

期望：

```json
{"ok":true,"version":"0.1.0","enabled":true,"backend":"ok",
 "llm":"configured","model":"your-model-id","tool_calling":true}
```

登录后点击右下角的灰色助手球，按提示检查助手服务、后端连接、模型配置和工具调用。点击 **重新检测** 可刷新健康状态。页面可见时每分钟检测一次，窗口重新聚焦也会触发检查。当前抽屉在服务恢复后自动返回对话，未发送的草稿会保留。修改环境变量后要重启读取该变量的进程。

- `tool_calling:false` 表示工具探测未通过。失败结果会缓存 30 秒，具体原因见 `tool_error`。例如 `http_404` 表示模型网关返回 404，检查模型名和 `AGENT_LLM_BASE_URL`。Agent 会自动拼接 `/chat/completions`，请勿重复填写这个后缀。
- 8080 返回 404：C++ 启动时没有 `AI_STREAM_AGENT_URL`，重启后端并带上。
- 8080 返回 503：8090 没启动或不可达。
- `backend:"unreachable"` 表示 Agent 无法访问后端的 `/health`，请检查 `AGENT_BACKEND_URL`。Agent 访问 `127.0.0.1`、`localhost`、`::1` 上的后端会绕过环境代理。其他主机可按需加入 `NO_PROXY`。

## 5. 前端

### 开发（5173）

```bash
cd web/pipeline-editor
# 首次安装依赖时先执行 npm ci
npm run dev
```

打开 `http://127.0.0.1:5173`，用 token 登录（示例 `yanfa`）。
Vite 会把 `/api`、`/agent`、`/health` 代理到 8080；可用 `VITE_API_TARGET` 覆盖后端地址。

开发环境中 `/live/*` 由 Vite 直接代理到 `http://127.0.0.1:8888`。可在前端目录通过环境变量指定目标。

```bash
cd web/pipeline-editor
VITE_API_TARGET=http://127.0.0.1:8080 VITE_LIVE_TARGET=http://127.0.0.1:8888 npm run dev
```

## 6. 验证清单

```bash
# C++ 基础
curl -s http://127.0.0.1:8080/health

# 检查模型列表接口
curl -s -H 'Authorization: Bearer yanfa' \
  'http://127.0.0.1:8080/api/v1/models?category=detect'

# Agent 直连与经 C++ 代理
curl --noproxy '*' -s http://127.0.0.1:8090/agent/health
curl --noproxy '*' -s http://127.0.0.1:8080/agent/health

# 角色
curl -s -H 'Authorization: Bearer yanfa' http://127.0.0.1:8080/api/v1/whoami
```

前端：
- 编辑器 → 推理节点 → 模型字段应出现下拉（“模型 ▾ 上传”）；
- 登录后右下角应出现助手球，灰色时点击查看诊断，恢复后可发送问题。

## 7. Docker / JP72 单镜像

镜像中 C++ 和 Agent 同容器运行。先在宿主机导出第 4 节中的三个 `AGENT_LLM_*` 变量。三项齐全时 `run-jp72.sh` 默认启用 Agent，显式设置的 `AGENT_ENABLED` 优先。

```bash
docker/build-jp72.sh
WITH_RUNTIME=1 docker/build-jp72.sh

IMAGE=ai_stream_pipeline:jp72-runtime \
AI_STREAM_API_TOKEN=yanfa \
AI_STREAM_IMPL_TOKEN=shishi \
AGENT_AUDIT_DIR=/opt/ai_stream/agent_state \
NO_MOUNT=1 HW_CODEC=1 docker/run-jp72.sh
```

- `agent_state` 需要持久卷/挂载，审计才能跨容器重启保留；
- 不要把 key 写进镜像；`run-jp72.sh` 从环境变量透传；
- 首次在 JP72 上构建后跑 `docker/agent-smoke.sh` 验证 8080/8090/健康/审计持久化。

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 8080 的 `/health` 正常，但根路径返回 404 | 使用 Vite 时打开 5173。静态部署时检查 `AI_STREAM_WEB_ROOT/index.html` 是否存在，并在构建后重启后端 |
| 5173 打不开或 API 返回 502 | 确认 Vite 输出的实际端口、`VITE_API_TARGET` 以及 8080 的 `/health` |
| 画面无法播放 | 检查推流地址、MediaMTX 的 RTMP 和 HLS 端口，以及 `/live/*` 代理目标 |
| 没有模型下拉 | 检查 `/api/v1/models` 与前端构建版本 |
| 有下拉但为空 | `/api/v1/models?category=...` 失败或模型目录为空；检查 `models/yolo_detect` 等目录和 token |
| 助手球灰色或未显示 | 灰色时点击查看诊断。若未显示，请检查登录角色、抽屉是否已打开及前端构建版本 |
| `AI_STREAM_AGENT_URL` 填 8080 | 会自己代理自己；改成 `http://127.0.0.1:8090` |
| Agent 401/403 | UI token 与 8080 的 token 不一致；确认登录 token 是后端配置的 dev/impl token |
| backend 为 `unreachable` | 检查 `AGENT_BACKEND_URL` 和后端健康接口 |
| 改了前端但页面没变 | 确认访问的是开发页面或目标 dist，静态部署需重新构建并强制刷新 |
| `/agent/health` 正常但聊天报模型错误 | 网关 key/model/额度或 tool calling 不兼容；看 Agent 日志 |
| 审计文件没有 | `AGENT_AUDIT_DIR` 不可写；容器内 `agent_state` 没挂持久卷 |
