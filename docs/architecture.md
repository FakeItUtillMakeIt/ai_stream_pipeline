# 架构设计说明

## 1. 总体架构

[总体架构图](../readme.md#总体架构图)展示浏览器、C++ 服务、Agent 和媒体服务器的连接方式。[启动指南](./startup.md)给出端口、环境变量和检查步骤。下面分别说明控制请求和视频数据如何流转。

### Web 页面与管道上下文

```mermaid
flowchart LR
    Editor["流程编辑器"] -->|启动成功| Detail["管道详情"]
    Impl["实施台"] -->|选择设备| Detail
    Wall["监控大屏"] -->|选择画面| Detail
    Wall -->|告警详情| Records["告警记录"]
    Detail -->|关联告警| Records
    Detail -->|查看证据| Evidence["证据库"]
    subgraph Center["告警中心"]
        Records
        Evidence
        Stats["统计分析"]
    end
    Records -->|选择管道| Detail
```

前端根据 URL 中的管道 ID 打开详情，按当前设备筛选节点指标。告警中心切换分区时沿用选中的管道。助手发起查询时会携带所在页面、选中的设备和告警标识。旧预览链接由前端转换，详见[页面导航](./pipeline_editor.md#7-页面导航与运行排查)。

### 控制请求与 Agent

Web 开发服务器（5173）将 `/api`、`/health`、`/ready` 和 `/agent` 转发给 C++ 服务（8080）。托管静态页面时，浏览器直接访问 8080。编排、启停和指标查询都可以直接使用 C++ API。启用助手时，C++ 只代理 `/agent/health`、`/agent/chat` 和 `/agent/confirm`。

```mermaid
sequenceDiagram
    actor User as Web 用户
    participant API as C++ 服务 8080
    participant Bot as Agent 8090
    participant Model as 模型网关
    User->>API: POST /agent/chat
    API->>Bot: 转发请求和用户令牌
    Bot->>API: 查询用户角色
    Bot->>Model: 发送对话上下文和可用工具
    Model-->>Bot: 请求调用工具
    Bot->>API: 按权限查询管道、指标或告警
    API-->>Bot: 当前状态
    Bot-->>API: 查询结果或待确认操作
    API-->>User: 展示结果和操作目标
    opt 用户确认写操作
        User->>API: POST /agent/confirm
        API->>Bot: 转发确认请求
        Bot->>API: 复核目标状态后提交操作
        API-->>Bot: 成功、无需重复或冲突
        Bot-->>API: 返回操作结果
        API-->>User: 显示执行结果
    end
```

- C++ 通过 `AI_STREAM_AGENT_URL` 找到 Agent。Agent 通过 `AGENT_BACKEND_URL` 调用 C++ 业务接口，沿用当前登录令牌。模型网关密钥仅由 Python 服务读取。
- 查询管线详情时，Agent 使用已部署的配置和运行指标。启动管道、停止管道、确认告警需要用户确认。若告警在确认期间被他人处理，后端在写入时检查 `expected_proc`，状态冲突返回 HTTP 409。
- 会话和待确认操作保存在 Agent 进程内。审计记录写入 `AGENT_AUDIT_DIR`。具体工具权限见 [Agent 文档](../agent/README.md)。

### 视频数据流

下图对应 [media_ai_plane_demo.json](../config/pipelines/media_ai_plane_demo.json)。媒体分支负责画面输出，分析分支可以按目标帧率采样。实际节点和连线由部署的管道图决定。

```mermaid
flowchart TB
    Tee["文件解码与色彩转换<br/>frame_tee 分流"]
    Tee -->|媒体帧| Merge["latest_overlay_merge<br/>合并有效的分析结果"]
    Tee -->|分析帧| Infer["采样 · 预处理 · 检测<br/>融合 · 跟踪 · 告警"]
    Infer -->|overlay_publish| Merge
    Merge --> Draw["绘制与编码<br/>osd_draw → rtmp_sink"]
    Draw -->|RTMP| Live["媒体服务器"]
    Draw -->|编码包| Evidence["取证 · evidence_recorder"]
    Infer -->|告警事件| Evidence
    Evidence --> Gate["复核与上报<br/>vlm_gate → report"]
    Gate --> History["本地告警历史与滚动统计"]
    Gate --> Outbox["持久化待发队列"]
    Outbox -->|独立线程发送与补发| Webhook["平台 Webhook"]

    classDef media fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef ai fill:#ecfdf5,stroke:#047857,color:#064e3b
    class Tee,Merge,Draw,Live media
    class Infer ai
```

1. **实时画面**。媒体帧到达 `latest_overlay_merge` 时，节点取各分析分支已到达且未过期的结果。分析较慢时，推流仍能继续。
2. **跨路检测**。`ai_sampler` 先选帧，`resize_normalize` 只预处理选中的帧。开启合批后，配置兼容的检测节点可以共享推理 worker。批量上限、等待时间和模型能力共同决定每批帧数。[API 参考](./api_reference.md)列出了合批参数和指标。
3. **告警取证**。`evidence_recorder` 同时接收告警与编码包，复用已编码的视频。示例在取证后接入 [VLM 复核与上报](./vlm_alert_gate.md)。这里的 `VLM_API_KEY` 与聊天助手的 `AGENT_LLM_API_KEY` 分开配置。

### 核心库与服务

| 库 | 内容 |
|---|---|
| `ai_stream_core` | Node/Packet/Pipeline 核心抽象、QueuedNode、BoundedQueue、Metrics、AsyncPipelineManager |
| `ai_stream_hal` | 硬件抽象层：推理引擎/图像加速/编解码接口 + 各平台后端实现（动态库 SHARED） |
| `ai_stream_nodes` | 全部具体节点实现 + 节点工厂注册 |
| `alert_rules` / `alert_node` | 告警规则与告警节点（对象库，并入 ai_stream_nodes） |
| `gate_node` / `report_node` | VLM 告警闸门 / 上报节点（对象库，并入 ai_stream_nodes，需 libcurl） |
| `ai_stream_server` / `http_server` | 共用 `ApiServer`，提供 REST API、静态页面和代理 |
| `agent.main:app` | 独立的 FastAPI 服务，负责对话、工具调用、确认和审计 |

依赖方向：`ai_stream_nodes → ai_stream_core / ai_stream_hal`，
节点只面向 HAL 接口编程，不直接耦合具体平台 SDK。

## 2. 核心概念

### 2.1 Packet（数据包）

所有数据继承自 `core::BasePacket`（`include/ai_stream/core/packet.h`）：

| 类型 | 说明 |
|---|---|
| `RawVideoPacket` | 编码码流（H264/H265 NALU + extradata） |
| `VideoFramePacket` | 解码帧（CPU `cv::Mat` 和/或 GPU 指针 `d_ptr`，含 letterbox 参数） |
| `InferenceResultPacket` | 推理结果（检测框/关键点/动作识别/告警结果），携带 `source_frame` 供画框使用 |
| `STREAM_END` | 流结束信号，沿图向下传播，节点收到后自停并转发 |

公共字段：`stream_id`（多流区分）、`frame_id`、`timestamp_ms`、`cost_time_map`（各节点耗时打点）。

### 2.2 Node（节点，推模式）

`core::Node`（`include/ai_stream/core/node.h`）：

- `pushData(packet)`：上游同步调用，节点处理后通过 `broadcast()` 推给所有下游
- `configure(node_id, params)`：管道构建时由 Pipeline 调用，节点自行解析 JSON 参数（含模型加载等初始化），返回 false 则管道构建失败
- `start()/stop()`：生命周期；`broadcast()` 同时负责指标打点与失效下游清理

### 2.3 QueuedNode（背压基类）

`core::QueuedNode<Base>`（`include/ai_stream/core/queued_node.h`）是模板混入：
`class Foo : QueuedNode<IXxxNode>`。

- `pushData()` 只入队立即返回，专属 worker 线程串行执行 `processPacket()`，
  避免重处理阻塞上游
- 原 `start()/stop()` 逻辑迁移到 `onStartup()/onShutdown()` 钩子
- `onIdle()` 在队列空闲（pop 超时）时回调，用于周期性任务（fusion 超时合并、
  推理节点的批次超时 flush）；派生类可用 `setPollTimeout()` / `setQueueCapacity()`
  调整空闲轮询间隔与队列容量
- 满队列策略（JSON `"queue"` 字段配置）：

```json
"queue": { "capacity": 64, "drop_policy": "drop_newest", "push_timeout_ms": 10 }
```

| drop_policy | 行为 |
|---|---|
| `drop_newest`（默认） | 丢弃新包，直播场景 |
| `drop_oldest` | 丢最旧包保最新 |
| `block` | 阻塞至超时后丢弃 |

丢包计入 `MetricsCollector.dropped_packets`。STREAM_END 是控制包：入队时**无视丢帧策略强制入队**
（必要时挤掉最旧数据），由 worker 线程调用 `processPacket()` 处理（派生类在此广播 STREAM_END），
基类随后统一 `stop()` 并调用 `onShutdown()`；worker 内自停已做 join 死锁防护，自停后可直接再次 `start()`。

### 2.4 Pipeline（管道）

`core::Pipeline`（`include/ai_stream/core/pipeline.h` + `src/core/pipeline_manager.cpp`）：

- `buildFromJson`：工厂创建节点 → `node->configure()` → 连边 → **Kahn 算法拓扑排序 + 环检测**
- `start()`：**逆拓扑序**启动（下游先就绪，source 最后），避免数据到达未启动节点；
  STREAM_END 级联自停后可直接再次 `start()`，内部自动回收残留线程并按完整拓扑重启
- `stop()`：**拓扑序**停止（source 先停），阻止新数据进入，下游自然排空；`stop()` 幂等，
  自停状态下调用仍会回收节点资源；启动失败时同序回滚

### 2.5 节点工厂

`REGISTER_NODE("type", ClassName)`（`src/nodes/registry/node_factory.h`）静态注册，
支持同一 .cpp 注册多个类型。Pipeline 按 JSON 中的 `type` 字符串创建实例。
告警规则同理：`REGISTER_ALERT_RULE("type", ClassName)`（`src/rules/alert/alert_rule_factory.h`）。

### 2.6 HAL（硬件抽象层）

`src/hal/` 将平台相关实现收敛到统一接口（接口定义在 `include/ai_stream/hal/`）：

| 接口 | 职责 | 后端 |
|---|---|---|
| `IInferenceEngine` / `IDetectionInferenceEngine` | 通用/检测推理 | TensorRT、RKNN、Ascend、地平线 BPU、OpenVINO（Intel） |
| `IActionRecognition` | 动作识别推理 | TensorRT (VideoMAE)、RKNN、Ascend（VideoMAE `.om`） |
| `IPoseEstimationEngine` | 姿态估计推理（host/设备输入/GPU 端到端三路径） | TensorRT (YOLO-Pose)、RKNN、Ascend (YOLO-Pose `.om`) |
| `IRelationEngine` | 视觉关系推理（图像 + 候选框 → 关系三元组） | TensorRT、Ascend (RelateAnything `.om`) |
| `IImageAccelerator` | 预处理/绘制/NMS 加速 | CUDA、NPP、RGA、DVPP（Ascend resize）、CPU |
| `IVideoDecoder` | 视频解码 | FFmpeg、NVDEC、VAAPI（Intel/AMD）、MPP、DVPP（Ascend）、地平线 VPU(sp 硬解) |
| `IVideoEncoder` | 视频编码 | FFmpeg、VAAPI（Intel/AMD）、MPP、DVPP VENC（Ascend H.264）、地平线 VPU |

各 `*_factory.cpp` 按编译期宏（`WITH_TENSORRT` / `WITH_RKNN` / `WITH_ASCEND` / `WITH_HORIZON` /
`WITH_OPENVINO` / `WITH_VAAPI` / `WITH_CUDA` / `WITH_CPU_FALLBACK`）选择可用后端；可选依赖缺失时自动降级
（如无 GPU 回退 CPU 实现）。OSD 绘制的中文渲染依赖 OpenCV freetype 模块，
缺失时通过 `HAVE_OPENCV_FREETYPE` 宏回退到 `cv::putText`。

后端专有能力通过**可选能力接口**（`include/ai_stream/hal/i_detection_capabilities.h`）暴露：
`IGraphCapturable`（TensorRT 的 CUDA Graph / 设备 workspace）、`INv12Input`（地平线 BPU 的 NV12
直通）。通用 `IDetectionInferenceEngine` 不再包含这些厂商专有方法，调用方（如 `detection_infer`）
用 `dynamic_cast` 探测，不支持时自动降级。

## 3. 节点清单与线程模型

| 节点 | type | 线程模型 |
|---|---|---|
| RTSPSourceNode | `rtsp_source` | 自持拉流线程 |
| FileSourceNode | `file_source` | 自持读文件线程（loop/realtime 可选） |
| FFmpegDecodeNode | `ffmpeg_decode` | QueuedNode |
| MediaColorNode / FrameTeeNode | `media_color` / `frame_tee` | QueuedNode，准备画面并分流 |
| AiSamplerNode | `ai_sampler` | QueuedNode，在预处理前执行采样 |
| OverlayPublishNode | `overlay_publish` | QueuedNode，发布带分支标识的分析结果 |
| LatestOverlayMergeNode | `latest_overlay_merge` | MultiInputQueuedNode，接收 `frame` 和 `overlay` 两类输入 |
| ResizeNormalizeNode | `resize_normalize` | QueuedNode，通过 HAL 图像加速器选择 CPU/RGA/DVPP/NPP 路径 |
| DetectionInferNode | `detection_infer` | QueuedNode，可使用共享 worker 跨路合批 |
| PoseInferNode | `pose_infer` | QueuedNode（推理走 HAL `IPoseEstimationEngine`，TensorRT/RKNN/Ascend 后端） |
| RelationRecognitionNode | `relation_recognition` | QueuedNode（推理走 HAL `IRelationEngine`，TensorRT/Ascend `.om`） |
| ActionRecognitionVideoMAENode | `action_recognition_videomae` | QueuedNode |
| DetectionPostProcessNode | `detection_post` | QueuedNode，NMS 通过 HAL 图像加速器执行 |
| TrackerNode（OCSort/ByteTrack） | `tracker` | QueuedNode |
| AlertNode | `alert` | QueuedNode（规则经常驻线程池并行执行，`process_type: parallel\|sequence`） |
| FusionNodeImpl | `fusion` | QueuedNode（双模式见下） |
| OSDDrawNode | `osd_draw` | QueuedNode（矩形框经 HAL drawBoxes 路由，GPU 数据自动走 NPP；文字/关键点/面板 CPU 绘制，中文需 OpenCV freetype，缺失时英文回退 `cv::putText`） |
| EvidenceNode | `evidence` | QueuedNode（双输入：告警触发 + 画框帧；内部 FrameBuffer/VideoRecorder/FtpUploader 各自带队列；落告警快照后把事件回挂 `snapshot_path` 并转发下游 gate/report，但不透传实时帧） |
| EvidenceRecorderNode | `evidence_recorder` | QueuedNode，复用编码包录制告警片段 |
| RTMPSinkNode / MP4SaveNode | `rtmp_sink` / `mp4_save` | QueuedNode，RTMP 网络发送与重连在独立发布线程执行 |
| VlmGateNode | `vlm_gate` | QueuedNode（读 evidence 标注快照→base64→OpenAI 兼容 VLM 判真伪，仅判真放行；去重冷却 + 审计 JSONL；见 `docs/vlm_alert_gate.md`） |
| ReportSinkNode | `report` | QueuedNode 负责本地记录与入队，ReportOutbox 负责异步发送与[故障补发](./vlm_alert_gate.md#投递与补发) |

> 源节点（`rtsp_source` / `file_source`）是生产者、自持读流线程，不使用 QueuedNode。
> 原生 RKNN 检测节点已并入 `detection_infer`（经 HAL `IDetectionInferenceEngine` 选择 RKNN 后端）。

> 跟踪匹配说明：TrackerNode 将检测框关联到轨迹时，优先按轨迹绑定的 `class_name`
> 匹配（轨迹诞生时按 IoU 绑定类别名），名称缺失时回退 `class_id` 比较；
> 当 `name` 与 `class_id` **同时变化**时允许类别跃迁（如 `person → fall_down`）并保持同一 track_id，
> 而多推理源融合下仅名称冲突（class_id 不冲突）则拒绝跨类继承。
> 此外 **轨迹 ID 缝合**（`stitch`）会在目标短暂丢失后，按时空邻近性把新出现的轨迹 ID
> 归并回原 ID，抑制跌倒等框形剧变场景下的 ID 跳变（详见 §5.1）。

## 4. 多推理源融合（Fusion）

FusionNode 支持两种模式（`params.mode`）：

**`action`（默认，原有行为）**：缓存动作识别结果，按时间戳阈值附加到检测包。

**`object_level`**：在 `action` 基础上，动作只附加到含匹配 `track_id` 的目标帧（`ActionResult.track_id`）；
无匹配目标的动作不附加（等待匹配帧）。动作结果被**一次性消费**，避免同一次动作重复附加到多帧。
`action_source` 可指定唯一动作来源节点（`producer_id`），非该来源的动作包原样透传、不进入缓存。

**`detection_merge`**：同一视频流喂给多个推理节点时，按 `(stream_id, frame_id)`
配对合并多路检测框：

```json
{
  "mode": "detection_merge",
  "detection_sources": ["infer1", "infer2"],
  "class_offsets": { "infer2": 14 },
  "wait_timeout_ms": 200,
  "cross_nms": false
}
```

- **来源识别**：依赖 `BasePacket.producer_id`（Node::broadcast 自动打戳为节点名，
  Pipeline 构建时节点名统一为配置 id）
- **帧配对**：全部来源到齐立即合并广播；超时（默认 200ms）广播部分合并，不阻塞后续帧
- **类别处理**：`class_offsets` 可选（默认不重映射）；class_name 始终保留。
  跟踪与告警均按 class_name 匹配，id 冲突不影响正确性；仅当下游有按 class_id
  消费的环节（draw class_filter / detection_post NMS / pose_infer）时才需配置偏移
- **跨源 NMS**：`cross_nms` 开关（默认关），同名类别框按 IoU 去重
- 兼容动作融合：合并结果仍会附加时间戳匹配的动作识别缓存
- STREAM_END：排空所有待合并帧后自停并转发

## 5. 告警规则体系

- `IAlertRule`（`include/ai_stream/rules/i_alert_rule.h`）：`initialize/process/reset/getStatistics`，
  支持多区域（`rule_zones`）与动作识别双模式（姿态/模型）
- `AlertNode` 通过 JSON `rules` 数组从工厂装配规则；`process_type: parallel|sequence`
  控制规则并行/串行执行
- 告警事件 `AlertEvent` 带状态机（occur/last/end），`toJson()` 可序列化上报
- 具体规则 20+ 种（人员入侵、安全帽、吸烟、攀爬、打架、火焰/烟雾/结晶等场景识别），
  位于 `src/rules/alert/`，复杂检测器在 `src/rules/alert/detector/`
- 规则统一继承 `AlertRuleBase`（`src/rules/alert/alert_rule_base.h`）：基类实现 `process()`
  模板（加锁 → `onPreProcess()` 每帧钩子 → 逐 zone 调 `rule_logic()` → 事件聚合/状态机衰减）
  以及 `parseZones()` / `updateZoneEvent()`；派生类只需实现 `rule_logic()`（特征判定）与
  `initialize()`；有状态检测器在 `onPreProcess()` 中**每帧仅运行一次**，避免多区域下重复推进状态机

### 5.1 跌倒相关规则（`fall_down` vs `falling`）

| 注册键 | 规则 | 判定方式 |
|---|---|---|
| `fall_down` | `FallDownRule` | **静态**：当前帧存在 `fall_down` 类别框并持续 `alert_duration_ms` |
| `falling` | `FallingRule` | **过程**：基于 track_id 追踪 `person → down` 类别转移，且 down 状态持续 `down_confirm_ms` |

`falling` 依赖 TrackerNode 在类别跃迁时保持同一 track_id（见 §3）以及 ID 缝合（抑制跌倒时
tracker 重建轨迹导致 ID 跳变）。配置示例：

```json
{
  "type": "falling",
  "params": {
    "name": "falling1",
    "person_class": "person",
    "down_class": ["fall_down"],
    "down_confirm_ms": 1000,
    "track_timeout_ms": 5000,
    "rule_zones": []
  }
}
```

- `person_class` 默认 `"person"`，`down_class` 默认 `["down"]`；**需按检测模型实际类别名配置**
  （如本仓库 14 类模型输出 `fall_down`，须写 `"down_class": ["fall_down"]`）
- `down_class` 支持字符串或字符串数组；`down_confirm_ms` 为 down 状态需持续的毫秒数
- 未观测到 `person` 直接出现的 down 不触发；down 过程中恢复为 person 则取消本次判定
- 告警类型复用 `AlertType::FALL_DOWN`，`object_ids` 携带跌倒目标 track_id

## 6. 证据链（Evidence）

使用上图中的 `evidence_recorder` 时，告警事件决定取证时间，视频来自编码包。另一种配置是把画框帧交给 `evidence` 节点录制。

`EvidenceNode` 接收告警结果与画框帧：
- `FrameBuffer`：前 N 帧环形缓冲（pre_frames）
- `VideoRecorder`：告警触发录制 pre+post 帧证据视频（BoundedQueue，停止时排空残留帧）
- `VideoRollover`：按保留时长清理
- `FtpUploader`：证据上传（BoundedQueue 阻塞策略，证据不丢弃，带重试）

## 7. 指标与监控

`MetricsCollector` 单例（`include/ai_stream/core/metrics.h`）：
- 每节点 total/dropped/latency(min/max/avg/last)/fps 窗口统计
- 系统级 GPU 显存、CPU 和管道数由异步管道管理器或同步模式的 HTTP 服务采集。
- JSON、Prometheus 和历史查询在一秒内复用主机内存、根分区、CPU 核数和开机时长的采样。节点流状态和管道计数按请求读取。
- `ApiServer` 每 5 秒读取一次系统快照。`ResourceHistory` 保留最近一小时，计算 5 分钟摘要和带回差的资源预警。Web 打开趋势窗口后才请求历史序列，Agent 使用指标摘要。
- 输出：`/metrics`（Prometheus）、`/api/v1/metrics`（JSON）、`/api/v1/metrics`（POST 按管道查询）

RTSP 拉流和 RTMP 网络推流分别上报连接状态、距上次成功收发的时间、重连次数和连续失败次数。重连时 FPS 立即归零。已连接的节点连续 3 秒无数据时显示 `stalled`。低帧率输入也可能触发这个状态，诊断时需结合采样间隔和重连次数。Web 和 Agent 读取同一份指标，管道处于 `running` 时仍可能出现流异常。

RTSP 输入可用 `recovery_interval_s` 开启低频探测。首次离线或常规重试耗尽后，源节点进入 `recovering`，保留下游和原管道资源。收到有效关键帧才回到 `connected` 并重置重试次数。手动停止可中断等待。长期离线的管道仍可能占用编解码和推理资源。

## 8. HTTP 服务（双模式）

`ApiServer`（`src/http/api_server.*`）构造时选择模式（`http_server [host] [port] [--async]`）：

- **同步模式**（默认）：请求线程内直接构建/启停，响应即最终结果
- **异步模式**：委托 `AsyncPipelineManager`（任务队列 + worker 线程），
  build/start/stop 返回 `202 accepted`，生命周期状态
  `loading / load_failed / stopped / running` 通过 status 接口轮询；
  支持 `optimization.auto_batch` 按 GPU 显存自动设置推理 batch_size

详见 [api_reference.md](api_reference.md)。
