# ai_stream_pipeline

基于 C++ 的多路视频分析框架。通过 Web 编辑器或 HTTP API 组合节点、启停管道，完成视频解码、AI 推理、告警、取证和推流。可选的 Python Agent 支持用自然语言查询运行状态、诊断断流和请求执行操作。

[手动启动](#手动启动) · [首次构建](#首次构建) · [生产运维](#生产运维) · [架构详解](./docs/architecture.md) · [启动与排障](./docs/startup.md) · [文档目录](#文档目录)

## 总体架构图

```mermaid
flowchart TB
    UI["流程编辑器 / 实施台 / 监控大屏 / 告警中心"]
    Dev["Vite 开发服务器 · 5173"]
    API["ai_stream_server · 8080"]
    Agent["Python Agent · 8090"]
    LLM["支持工具调用的模型服务"]
    Pipe["RTSP / 文件输入<br/>解码 · 推理 · 告警 · 编码"]
    Media["MediaMTX<br/>RTMP 1935 · HLS 8888"]
    Store["配置、告警与证据文件"]

    UI -->|开发模式| Dev
    UI -->|静态部署| API
    Dev -->|"/api、/health、/ready、/agent"| API
    API -->|"/agent/*"| Agent
    Agent -->|按登录角色调用 API| API
    Agent -->|对话与工具选择| LLM
    API -->|构建和启停| Pipe
    API -->|每 5 秒采样| History["资源历史与预警 · 内存保留 1 小时"]
    History -->|趋势和近 5 分钟摘要| API
    Pipe -->|运行指标| API
    API -->|读写配置和告警| Store
    Pipe -->|告警与取证| Store
    Pipe -->|RTMP 推流| Media
    Dev -.->|"/live/* 预览"| Media
    API -.->|"/live/* 预览"| Media

    classDef core fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef optional fill:#ecfdf5,stroke:#047857,color:#064e3b
    class API,Pipe core
    class Agent,LLM,Media optional
```

图中蓝色为 C++ 后端及视频管道，绿色为可选服务。视频分析可独立运行。需要 RTMP 推流和 HLS 预览时，先启动 MediaMTX 或配置已有媒体服务。处理节点如何分流、合并和复用编码包，见[视频数据流](./docs/architecture.md#视频数据流)。

## 手动启动

以下命令使用 Bash，每个终端都从**仓库根目录**开始。已有 `build/examples/http_server/ai_stream_server` 和前端依赖就可以直接启动。新环境先做[首次构建](#首次构建)。

| 使用方式 | 需要启动的服务 | 浏览器入口 |
|---|---|---|
| 本地开发 | 终端 1 和 2 | [打开开发页面](http://127.0.0.1:5173/) |
| 开发并使用助手 | 终端 1 启用代理，再启动终端 2 和 3 | [打开开发页面](http://127.0.0.1:5173/) |
| 后端托管已构建的页面 | [构建静态页面并启动后端](./docs/startup.md#静态页面)，助手可选 | [打开静态页面](http://127.0.0.1:8080/) |

### 终端 1 · C++ 后端

**需要助手时**，先在本终端执行这一行。已运行的后端需要重启才能读取新配置。

```bash
export AI_STREAM_AGENT_URL=http://127.0.0.1:8090
```

启动后端。示例令牌仅用于本机开发，部署前请更换。

```bash
cd build
AI_STREAM_API_TOKEN=yanfa \
AI_STREAM_IMPL_TOKEN=shishi \
AI_STREAM_BATCH_INFERENCE=1 \
AI_STREAM_BATCH_MAX=8 \
AI_STREAM_BATCH_WAIT_MS=25 \
./examples/http_server/ai_stream_server 127.0.0.1 8080
```

这组参数默认开启跨路检测合批，每批最多 8 帧，等待上限为 25 毫秒。实际批量还受模型和输入速率限制。按此目录启动时，默认运行状态保存在 `build/api_state/`。

开启跨路合批后，从监控大屏查看实际批量和等待时间，从实施台的“设备详情 → 性能指标”查看每路完成 FPS、入流至检测 P95 和失败数。建议等默认 10 秒预热结束后再比较 8 路吞吐。详见[指标说明](./docs/api_reference.md)。

### 终端 2 · Web 前端

```bash
cd web/pipeline-editor
npm run dev
```

打开 **[http://127.0.0.1:5173/](http://127.0.0.1:5173/)**，研发角色输入 `yanfa`，实施角色输入 `shishi`。API 地址留空即可。Vite 默认将请求转给本机 8080。若 5173 已占用，请使用终端打印的地址。

### 终端 3 · Python Agent（可选）

需要 Python 3.10+ 和支持 OpenAI 兼容 `tools` / `tool_calls` 的模型服务。已有可用的 `.venv-agent` 时跳过安装。

```bash
python3 -m venv .venv-agent
.venv-agent/bin/python -m pip install -r agent/requirements.txt
```

将下面的网关地址和模型名换成实际值。启动时按提示输入模型密钥，输入内容不会回显。Agent 会在基址后追加 `/chat/completions`。

```bash
export AGENT_ENABLED=1
export AGENT_BACKEND_URL=http://127.0.0.1:8080
export AGENT_LLM_BASE_URL='http://127.0.0.1:8000/v1'
export AGENT_LLM_MODEL='your-model-id'
read -rsp '模型 API Key: ' AGENT_LLM_API_KEY && echo
export AGENT_LLM_API_KEY

.venv-agent/bin/python -m uvicorn agent.main:app --host 127.0.0.1 --port 8090
```

登录后点击右下角的助手，试着问“哪些管道正在重连？”。启动、停止管道或确认告警需要在页面上再次确认。模型密钥只提供给 Agent，Web 登录仍使用后端令牌。若管道另有 VLM 告警复核节点，按 [VLM 指南](./docs/vlm_alert_gate.md)在终端 1 单独配置 `VLM_API_KEY`。

### 检查启动结果

在另一个终端执行。第三条检查开发页面的代理，若使用静态页面请将 5173 改为 8080。最后一条只在启用助手时使用。

```bash
curl -fsS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/ready
curl -fsS -H 'Authorization: Bearer yanfa' http://127.0.0.1:5173/api/v1/whoami
curl -fsS http://127.0.0.1:8080/agent/health | python3 -m json.tool
```

助手可用时，`ok`、`enabled`、`tool_calling` 都应为 `true`，`backend` 应为 `"ok"`。登录后若右下角助手球为灰色，点击查看故障原因和排查建议，修复后点击 **重新检测**。详见[助手连接诊断](./docs/startup.md#检查-agent)。各终端按 `Ctrl+C` 可停止对应服务。

## Web 页面

- **流程编辑器** 供研发用户编排管道、发布模板。启动成功后打开该管道的运行概览。
- **实施台** 管理设备。点 **详情** 查看单路视频、状态、性能指标、日志和关联告警。
- **监控大屏** 支持 1、4、8、9、16 路布局和多页轮巡，点击告警可定位对应画面。
- **告警中心** 集中处理告警、查找证据和查看统计分析。

旧预览链接仍可使用。各标签的直达链接、筛选范围和播放配置见[页面导航与运行排查](./docs/pipeline_editor.md#7-页面导航与运行排查)。

## 生产运维

用 `python3 scripts/check_runtime.py` 巡检本机服务。可选检查设备推理进度、日志与证据目录容量。开启鉴权时先在当前终端设置 `AI_STREAM_API_TOKEN`。Linux 用户服务、日志轮转、8 路与 16 路 GPU 压测及故障恢复命令见[生产巡检与多路稳定性验证](./docs/production_checks.md)。

- `/health` 中的 `alert_storage.ok` 表示本地告警存储状态。异常时检查磁盘、状态目录权限和日志。详见[告警历史](./docs/api_reference.md#告警历史记录--检索--确认)和 [Webhook 投递与补发](./docs/vlm_alert_gate.md#投递与补发)。
- `/health` 检查 API 存活，`/ready` 检查历史管道的启动恢复结果。`starting` 表示仍在恢复，`degraded` 时检查服务器日志中的 `[Recover]` 记录。部署验证以 `ready` 为准。
- 多人编辑时，版本冲突会保留本地修改并阻止本次写入。外部调用方请按[版本冲突说明](./docs/api_reference.md#多人编辑与版本冲突)传入版本字段。
- 在 Web 顶栏或大屏点击 **资源趋势**，可查看最近 5、15 或 60 分钟的 CPU、GPU、内存、显存和根分区使用率。服务端独立采样，刷新页面后仍能查看。服务重启后重新积累。预警阈值和 Prometheus 指标见 [API 文档](./docs/api_reference.md#资源历史与预警)。
- 需要在摄像头离线时保持管道运行，可将 `rtsp_source` 的 **自动恢复间隔** 设为 30 秒。默认值 0 关闭此功能。进入 `recovering` 后先检查网络和账号，收到关键帧后恢复。手动停止会取消等待。
- 启用 Agent 后可问“最近五分钟哪些资源有预警？”或“检查 cam1 的拉流和推理帧率”。详情卡展示流状态、累计丢包率、推理目标与实测值，并给出排查建议。
- 在 **实施台 → 详情 → 设备自检** 检查证据目录所在分区的可用空间。证据按保留时间清理，磁盘预警不会提前删除文件。详见[自检与存储](./docs/api_reference.md#get-apiv1selfcheckidid)。
- 服务读取工作目录下的 `config/logging/logging.json`。默认单个日志文件上限 5 MiB，同一日期的日志最多保留 5 个轮转备份。跨日期归档和清理由部署环境安排。
- JetPack 7.2 的镜像版本、持久化、健康检查及失败回退见 [部署手册](./docker/README.md#托管部署与升级)。升级前备份数据目录，安排短暂停机窗口。

Web 回归在 `web/pipeline-editor` 中执行。浏览器测试使用构建后的页面和模拟 API，覆盖登录、资源预警、助手确认、批量操作范围和请求次数、旧链接跳转、告警加载失败、日志响应乱序、大屏轮巡、后台恢复和 Agent 上下文。

```bash
npm ci
npm run typecheck && npm run test:unit && npm run build
npx playwright-core install --with-deps chromium
npm run test:browser
```

## 首次构建

安装[编译依赖](./docs/compile.md)后，在仓库根目录选择一组 CMake 配置。

```bash
# NVIDIA GPU
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWITH_CUDA=ON -DWITH_TENSORRT=ON
```

```bash
# Intel / AMD 视频加速，配合 OpenVINO 检测
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWITH_VAAPI=ON -DWITH_OPENVINO=ON \
  -DOPENVINO_ROOT=/opt/intel/openvino/runtime
```

编译后端并安装前端依赖，然后按[手动启动](#手动启动)运行。

```bash
cmake --build build --target ai_stream_server -j4
npm --prefix web/pipeline-editor ci
```

## 多路视频的内存设置

在使用 glibc 的 Linux 环境中，若反复启停管线后进程内存持续升高，可以在原后端启动命令前加上 `MALLOC_ARENA_MAX=4`。
该变量限制 glibc 的内存分配区数量，影响整个后端进程。较小的上限可能增加线程竞争，建议对照相同路数的 FPS、丢包数和停流后的 RSS。去掉变量并重启即可恢复系统默认值。

使用 NVDEC 且下游不需要主存 NV12 时，可在 FFmpeg 解码节点打开“输出NV12”和“仅保留 GPU NV12”，关闭“输出BGR”。已有管线默认保留主存输出。详见[解码与画面叠加配置](docs/api_reference.md#nvdec-解码和画面叠加)。

## 支持的平台后端

| 后端 | CMake 选项 | 说明 |
|---|---|---|
| TensorRT | `WITH_TENSORRT` | NVIDIA 推理引擎（.engine 模型） |
| CUDA / NPP | `WITH_CUDA` | GPU 解码/预处理/绘制加速 |
| VAAPI | `WITH_VAAPI` | Intel/AMD 核显/独显硬件解码/编码（默认 ON） |
| OpenVINO | `WITH_OPENVINO` | Intel CPU/iGPU/NPU 检测推理（ONNX/IR） |
| RKNN | `WITH_RKNN` | 瑞芯微 RK3588 推理 |
| Ascend CANN | `WITH_ASCEND` | 华为昇腾：ACL 检测/动作识别/姿态/关系推理（.om）+ DVPP H264/H265 硬解 + VENC 硬编 + VPC resize |
| 地平线 BPU / VPU | `WITH_HORIZON` | 地平线 RDK S100P：BPU 推理 + VPU 硬解/硬编 |
| CPU fallback | `WITH_CPU_FALLBACK` | 无 GPU 时 CPU 实现（默认开启） |

所有后端通过 HAL（硬件抽象层，`src/hal/`）统一接口，缺失的可选依赖自动降级禁用，
文本渲染在无 OpenCV freetype 模块时自动回退到 `cv::putText`。

## 文档目录

| 文档 | 内容 |
|---|---|
| [startup.md](./docs/startup.md) | 手动启动、静态页面、MediaMTX、Agent、Docker 和常见问题 |
| [Agent README](./agent/README.md) | 模型接入、工具权限、操作确认和审计 |
| [architecture.md](./docs/architecture.md) | 架构设计说明：核心概念（Node/Packet/Pipeline）、库划分、数据流 |
| [structure.md](./docs/structure.md) | 项目目录结构：源码布局、HAL 硬件抽象层、各模块职责 |
| [compile.md](./docs/compile.md) | 编译规则：CMake 选项、平台配置组合、构建产物、测试 |
| [deployment.md](./docs/deployment.md) | 部署指南：依赖清单、运行 HTTP 服务、安装与集成、优雅退出 |
| [api_reference.md](./docs/api_reference.md) | HTTP API 参考（同步/异步模式、管道 JSON 格式） |
| [adding_new_node.md](./docs/adding_new_node.md) | 自定义节点开发指南 |
| [pipeline_editor.md](./docs/pipeline_editor.md) | 流水线可视化编辑器（DAG 拖拽配置 + 调 API） |
| [alert_rules.md](./docs/alert_rules.md) | 9cls 类别、岗位区域、告警配置迁移与现场验收 |
| [action_recognition_guide.md](./docs/action_recognition_guide.md) | 动作识别（VideoMAE）使用指南 |
| [relation_chain.md](./docs/relation_chain.md) | 儿童靠近边界：YOLOE+RelateAnything 关系检测链路与调参 |
| [vlm_alert_gate.md](./docs/vlm_alert_gate.md) | VLM 告警闸门与上报（判真才推、报警图 base64 上传、mock 联调） |
| [hal_capability.md](./docs/hal_capability.md) | HAL 能力矩阵：各能力×厂商实现状态、注册与选择、roadmap |
