# 启动方式（后端 + Agent + 前端）

日期：2026-12-09
适用分支：`feat/sevnce-agent`（包含 PR #6 的模型下拉/模型管理）

本文档覆盖本机开发启动和视频平台后端启动；Agent 是独立的 Python 服务，必须和 C++ 后端分别启动。
Docker/JP72 单镜像启动见最后一节或 `docker/README.md`。

## 1. 进程与端口

| 进程 | 端口 | 说明 |
|---|---|---|
| `ai_stream_server` | `8080` | C++ 后端、静态前端、`/api/*`、`/agent/*` 代理 |
| Python Agent | `8090` | FastAPI：`/agent/chat`、`/agent/confirm`、`/agent/health` |
| mediamtx | `1935` / `8888` | RTMP 推流 / HLS；需要推流播放时启动 |
| Vite dev | `5173` | 前端开发服务器，`/api` 和 `/agent` 代理到 8080 |

C++ 的 `AI_STREAM_AGENT_URL` 必须指向 **8090**，不能指向 8080（否则自己代理自己）。

## 2. 启动顺序

推荐：

1. mediamtx（需要推流/HLS 时）
2. C++ 后端 8080（带 `AI_STREAM_AGENT_URL=http://127.0.0.1:8090`）
3. Python Agent 8090
4. 前端：5173 开发，或直接用 8080 的新 dist

Agent 先起也可以；它的 health 会实时探测后端，后端起来后会自动变成 `backend:"ok"`。

## 3. C++ 后端

### 3.1 构建（已构建可跳过）

```bash
cd /home/sevnce/project/ai_stream_pipeline
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ai_stream_server -j"$(nproc)"
```

JP72/Jetson 的 CUDA/TensorRT 构建用项目 Docker/工具链，产物同为
`build/examples/http_server/ai_stream_server`。

CPU 测试构建可以用：

```bash
cmake -B build-agent -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
cmake --build build-agent -j"$(nproc)"
```

### 3.2 准备前端 dist

开发用 5173 可跳过本节；直接访问 8080 时必须准备新 dist，否则模型下拉/悬浮球代码是旧包：

```bash
cd web/pipeline-editor
npm install
npm run build
rsync -a --delete dist/ ../../build/web/pipeline-editor/dist/
```

### 3.3 启动

```bash
cd /home/sevnce/project/ai_stream_pipeline/build

AI_STREAM_API_TOKEN=yanfa \
AI_STREAM_IMPL_TOKEN=shishi \
AI_STREAM_AGENT_URL=http://127.0.0.1:8090 \
AI_STREAM_WEB_ROOT="$PWD/web/pipeline-editor/dist" \
AI_STREAM_BATCH_INFERENCE=1 \
AI_STREAM_BATCH_MAX=8 \
AI_STREAM_BATCH_WAIT_MS=25 \
./examples/http_server/ai_stream_server
```

默认是同步模式；需要异步生命周期（`starting/stopping/load_failed`）时加 `--async`。

常用环境变量：

| 变量 | 说明 |
|---|---|
| `AI_STREAM_API_TOKEN` | 研发 token；不设置则后端开放（角色视为 dev） |
| `AI_STREAM_IMPL_TOKEN` | 实施 token；只能使用实施接口/按管线日志 |
| `AI_STREAM_AGENT_URL` | Agent 地址，必须是 `http://127.0.0.1:8090` |
| `AI_STREAM_WEB_ROOT` | 静态前端目录；指向新 dist |
| `AI_STREAM_STATE_DIR` | 运行态目录，默认 `./api_state` |
| `AI_STREAM_BATCH_INFERENCE` | 开启多路 batch 推理 |
| `AI_STREAM_BATCH_MAX` | 最大 batch，当前示例 8 |
| `AI_STREAM_BATCH_WAIT_MS` | 组 batch 等待，当前示例 25ms |

### 3.4 mediamtx（可选）

需要 RTMP/HLS 时先启动 mediamtx；Docker 启动脚本会自动带起。本机已有 1935/8888 在监听时可跳过。

```bash
mediamtx /etc/mediamtx.yml
```

## 4. Python Agent

### 4.1 安装依赖

项目已有 `.venv-agent` 时可直接用；新机器：

```bash
cd /home/sevnce/project/ai_stream_pipeline
python3 -m venv .venv-agent
.venv-agent/bin/pip install -r agent/requirements.txt
# 跑测试额外安装：
# .venv-agent/bin/pip install -e "./agent[dev]"
```

### 4.2 环境变量

```bash
cd /home/sevnce/project/ai_stream_pipeline

export AGENT_BACKEND_URL=http://127.0.0.1:8080
export AGENT_LLM_BASE_URL=https://www.juapi.net/v1
export AGENT_LLM_API_KEY='<你的 key>'
export AGENT_LLM_MODEL=gpt-6-sol
export AGENT_AUDIT_DIR=/tmp/opencode/agent_state
export AGENT_TZ=Asia/Shanghai
export AGENT_ENABLED=1
```

| 变量 | 默认 | 说明 |
|---|---|---|
| `AGENT_BACKEND_URL` | `http://127.0.0.1:8080` | Agent 调用 C++ API 的地址 |
| `AGENT_LLM_BASE_URL` | 空 | OpenAI 兼容网关基址 |
| `AGENT_LLM_API_KEY` | 空 | 只放服务端 env，不入库、不进前端 |
| `AGENT_LLM_MODEL` | 空 | **必须支持 tool calling**；例如 `gpt-6-sol` |
| `AGENT_AUDIT_DIR` | `./agent_state` | 审计 JSONL 目录；需可写 |
| `AGENT_TZ` | `Asia/Shanghai` | “今天”的时区 |
| `AGENT_ENABLED` | `1` | 0 时服务仍可启动，但 chat/confirm 返回 disabled |
| `AGENT_SESSION_TTL_MIN` | `30` | 内存会话 TTL |
| `AGENT_PENDING_TTL_S` | `120` | 待确认动作过期秒数 |

Agent 调用后端时使用**当前登录用户的 token**，不使用服务账号；所以 UI 的 token 必须能访问 C++ 8080。

### 4.3 启动

```bash
cd /home/sevnce/project/ai_stream_pipeline
.venv-agent/bin/python -m uvicorn agent.main:app \
  --host 127.0.0.1 --port 8090
```

生产同镜像里由 `start-ai-stream.sh` 启动，监听 `127.0.0.1:8090`；不要暴露到公网。

### 4.4 检查 Agent

```bash
curl -s http://127.0.0.1:8090/agent/health
curl -s http://127.0.0.1:8080/agent/health
```

期望：

```json
{"ok":true,"version":"0.1.0","enabled":true,"backend":"ok",
 "llm":"configured","model":"gpt-6-sol","tool_calling":true}
```

- `tool_calling:false`：模型不支持 tools，悬浮球会隐藏；换一个支持 tool calling 的模型或检查网关。
- 8080 返回 404：C++ 启动时没有 `AI_STREAM_AGENT_URL`，重启后端并带上。
- 8080 返回 503：8090 没启动或不可达。
- `backend:"down"`：Agent 到了，但它调用 8080 失败（后端没起、地址错或 token 问题）。

## 5. 前端

### 5.1 开发（5173）

```bash
cd /home/sevnce/project/ai_stream_pipeline/web/pipeline-editor
npm install
npm run dev
```

打开 `http://127.0.0.1:5173`，用 token 登录（示例 `yanfa`）。
Vite 会把 `/api`、`/agent`、`/health` 代理到 8080；可用 `VITE_API_TARGET` 覆盖后端地址。

### 5.2 8080 静态页面

1. 按 3.2 构建并同步 dist；
2. 重启 8080；
3. 打开 `http://127.0.0.1:8080`，用 token 登录。

改了前端后浏览器要强制刷新（Ctrl+F5），否则会继续加载旧 dist。

## 6. 验证清单

```bash
# C++ 基础
curl -s http://127.0.0.1:8080/health

# 模型下拉数据源（必须 200；404 说明后端还是旧包/没合并 PR #6）
curl -s -H 'Authorization: Bearer yanfa' \
  'http://127.0.0.1:8080/api/v1/models?category=detect'

# Agent 直连与经 C++ 代理
curl -s http://127.0.0.1:8090/agent/health
curl -s http://127.0.0.1:8080/agent/health

# 角色
curl -s -H 'Authorization: Bearer yanfa' http://127.0.0.1:8080/api/v1/whoami
```

前端：
- 编辑器 → 推理节点 → 模型字段应出现下拉（“模型 ▾ 上传”）；
- 右下角应出现悬浮球；隐藏时先看 `/agent/health` 的 `ok/enabled/tool_calling`。

## 7. Docker / JP72 单镜像

镜像里 C++ 和 Agent 同容器，`start-ai-stream.sh` 会启动 mediamtx、Agent（8090）和 C++（8080）；`AI_STREAM_AGENT_URL` 由镜像/启动脚本指向 `127.0.0.1:8090`。

```bash
docker/jp72/build.sh
WITH_RUNTIME=1 docker/jp72/build.sh

IMAGE=ai_stream_pipeline:jp72-runtime \
AI_STREAM_API_TOKEN=yanfa \
AI_STREAM_IMPL_TOKEN=shishi \
AGENT_LLM_BASE_URL=https://www.juapi.net/v1 \
AGENT_LLM_API_KEY='<你的 key>' \
AGENT_LLM_MODEL=gpt-6-sol \
AGENT_AUDIT_DIR=/opt/ai_stream/agent_state \
NO_MOUNT=1 HW_CODEC=1 docker/jp72/run.sh
```

- `agent_state` 需要持久卷/挂载，审计才能跨容器重启保留；
- 不要把 key 写进镜像；`docker/jp72/run.sh` 从环境变量透传；
- 首次在 JP72 上构建后跑 `docker/jp72/agent-smoke.sh` 验证 8080/8090/健康/审计持久化。

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 没有模型下拉 | 8080 没有 `/api/v1/models`（旧二进制/未包含 PR #6），或 8080 还是旧 dist；重编后端 + 同步 dist + 强刷 |
| 有下拉但为空 | `/api/v1/models?category=...` 失败或模型目录为空；检查 `models/yolo_detect` 等目录和 token |
| 没有悬浮球 | Agent `/agent/health` 的 `ok/enabled/tool_calling` 不全为 true；404=后端没配 `AI_STREAM_AGENT_URL`，503=8090 没起，false=模型不支持 tools |
| `AI_STREAM_AGENT_URL` 填 8080 | 会自己代理自己；改成 `http://127.0.0.1:8090` |
| Agent 401/403 | UI token 与 8080 的 token 不一致；确认登录 token 是后端配置的 dev/impl token |
| Agent 能起但 backend down | `AGENT_BACKEND_URL` 错、8080 没起，或后端 token/权限问题 |
| 改了前端但页面没变 | 没重新 build/同步 dist，或浏览器缓存；Ctrl+F5 |
| `/agent/health` 正常但聊天报模型错误 | 网关 key/model/额度或 tool calling 不兼容；看 Agent 日志 |
| 审计文件没有 | `AGENT_AUDIT_DIR` 不可写；容器内 `agent_state` 没挂持久卷 |
