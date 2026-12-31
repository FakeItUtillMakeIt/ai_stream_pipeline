# HTTP API 参考

服务启动：`http_server [host] [port] [--async]`（默认 `0.0.0.0:8080` 同步模式）。

管道配置格式（build 请求体）：

```json
{
  "id": "my_pipeline",
  "graph": {
    "nodes": [
      { "id": "src1", "type": "rtsp_source", "params": { "url": "rtsp://..." } },
      { "id": "decode1", "type": "ffmpeg_decode", "params": { "output_bgr": true } }
    ],
    "edges": [
      { "from": "src1", "to": "decode1" }
    ]
  }
}
```

节点 `params` 由各节点 `configure()` 自行解析；QueuedNode 节点额外支持可选队列配置：

```json
"queue": { "capacity": 64, "drop_policy": "drop_newest|drop_oldest|block", "push_timeout_ms": 10 }
```

三种策略都优先接收流结束包（`STREAM_END`）。队列已满时会淘汰最早的包，为结束包腾出位置。
结束包入队后，节点拒绝后续写入，消费者按顺序处理剩余数据。重启节点后队列重新接收数据。

### 鉴权与角色（研发 / 实施）

- **可选鉴权**：`AI_STREAM_API_TOKEN`=研发/管理员 token；`AI_STREAM_IMPL_TOKEN`=实施 token。设置任一即启用；所有 `/api/` 接口需带 `Authorization: Bearer <token>`，否则 `401`。都不设置则视为开放（角色=dev，向后兼容）。
- **角色判定**：`GET /api/v1/whoami` → `{role: dev|impl|anon, auth_enabled}`。匹配 admin token→`dev`，匹配 impl token→`impl`。
- **权限矩阵**：
  - `impl` 允许：`pipeline/build|start|stop|delete|list|status|get-config`、`alerts/*`、`evidence/*`、`logs`（必须带 `pipeline`）、`selfcheck`、`templates`(list/get)。即实施可实例化/启停/查历史，但**不能改模板与保存配置**，也不能查全局日志。
  - **dev-only（impl 调用返回 403）**：`pipeline/save-config`、`templates/save`、`templates/delete`。
- 前端：`whoami` 返回非 dev 时，界面锁在实施台（进不去 `#/editor`，隐藏"发布为模板/保存到服务器"）；后端 403 为最终防线。
- 请求体上限 **16 MB**，读超时 10s，写超时 60s。
- 错误码约定：

| 状态码 | 含义 |
|---|---|
| 400 | 参数缺失 / JSON 解析失败 / 配置非法 |
| 401 | 未通过 token 鉴权 |
| 403 | 角色权限不足（impl 调 dev-only 接口） |
| 404 | 管道不存在 |
| 409 | 管道 id 已存在 |
| 413 | 请求体超过上限 |
| 500 | 内部错误 |

- 服务默认监听 `0.0.0.0`，生产环境建议绑定内网/回环地址并开启 token。

### 可用节点类型

| type | 节点 | 说明 |
|---|---|---|
| `rtsp_source` | RTSPSourceNode | RTSP 拉流 |
| `file_source` | FileSourceNode | 文件源（loop/realtime 可选） |
| `ffmpeg_decode` | FFmpegDecodeNode | FFmpeg 解码 |
| `media_color` | MediaColorNode | 在分路前将 GPU NV12 转为共享的 GPU BGR |
| `resize_normalize` | 预处理 | 通过 HAL 图像加速器选择 CPU/RGA/DVPP/NPP 路径 |
| `ai_sampler` | AI 采样器 | 在 preprocess 之前标记本帧是否推理；不丢视频帧 |
| `detection_infer` | DetectionInferNode | 目标检测（HAL：TensorRT/RKNN/BPU；动态 batch） |
| `pose_infer` | 姿态估计 | 推理走 HAL `IPoseEstimationEngine`（CPU/CUDA/RKNN） |
| `action_recognition_videomae` | ActionRecognitionVideoMAENode | VideoMAE 动作识别 |
| `detection_post` | 后处理（NMS） | 通过 HAL 图像加速器执行 |
| `tracker` | TrackerNode | OCSort/ByteTrack 跟踪（类别跃迁 + ID 缝合） |
| `alert` | AlertNode | 告警规则容器 |
| `fusion` | FusionNodeImpl | 多推理源融合 |
| `frame_tee` | FrameTeeNode | 媒体/AI 显式分叉，所有帧原样广播 |
| `overlay_publish` | OverlayPublishNode | 给 AI 结果打 branch_id，发布到 overlay 端口 |
| `latest_overlay_merge` | LatestOverlayMergeNode | 双输入：媒体帧 + 最新 overlay；按 (stream, branch) 合并后给 draw |
| `osd_draw` | OSD 绘制（CPU/GPU 自适应，框绘制走 HAL） | 中文绘制需 OpenCV freetype |
| `evidence` | EvidenceNode | 证据链录制/上传；落告警快照后转发事件给下游（见下） |
| `evidence_recorder` | EvidenceRecorderNode | 消费 `ENCODED_FRAME` + `META_DATA`，复用编码包写事件片段 MP4，不再二次编码 |
| `relation_recognition` | RelationRecognitionNode | 视觉关系三元组检测（YOLOE+RelateAnything，见 `relation_chain.md`） |
| `vlm_gate` | VlmGateNode | VLM 告警核验闸门：判真才放行（需 `WITH_VLM`，见 `vlm_alert_gate.md`） |
| `report` | ReportSinkNode | 告警上报 webhook，附带 base64 报警图（需 `WITH_VLM`） |
| `rtmp_sink` / `mp4_save` | 推流/存盘 | 编码输出 |
| `video_encode` | 规划中（Phase 1b） | 只编码、输出 `ENCODED_FRAME`，与 `rtmp_publish` 拆分 |

> 具体节点参数请参考各节点的 `configure()` 实现及
> `config/pipelines/` 下的示例管道 JSON。

### RTSP 断流恢复与抽帧

在 `rtsp_source` 的 `params` 中设置以下参数。首次连接失败仍会返回启动失败，方便调用方发现地址或权限配置错误。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `io_timeout_ms` | 10000 | 连接、探测、等待视频分别计时，范围 500 至 300000 毫秒。建议大于关键帧间隔，并留出网络抖动余量。 |
| `reconnect_attempts` | 10 | 断流后最多重试次数，支持 0 至 1000000。0 跳过常规重试，-1 持续重试。 |
| `recovery_interval_s` | 0 | 0 关闭自动恢复。设为 1 至 3600 的整数，首次打开失败或常规重试耗尽后每隔指定秒数重新拉流。 |
| `skip_frames` | 1 | 配合 `ffmpeg_decode` 每解码 N 帧输出一帧。仍拉取并解码完整参考帧，降低下游推理和绘制负载。 |

断流后的常规重试按 0.5、1、2、4、5 秒退避，之后保持 5 秒上限。每路根据流编号和重试轮次提前 0～20% 发起连接，分散同时掉线后的请求。低频自动恢复在配置间隔上增加 0～20% 的错峰时间，最多增加 1 秒。收到新连接的有效关键帧后重置次数。
重连保留原有的 `stream_id`，帧号继续递增，时间戳保留断流间隔。解码器丢弃旧连接的延迟帧，使用新连接的编码参数重新初始化。
默认情况下，首次打开失败会导致启动失败，断流后用尽重试次数会发送 `STREAM_END`。
启用自动恢复时，上述两种情况会进入 `recovering`，管道的 `running` 可以为真，表示后台仍在等待。每次尝试结束后重新计时。手动停止可中断等待。
若 `reconnect_attempts=-1`，成功启动后断流会一直走常规重试。

### NVDEC 解码和画面叠加

如果所有下游都能消费 GPU 帧，可在 `ffmpeg_decode` 的 `params` 中启用纯 GPU NV12 输出。

```json
{
  "hw_decoder": true,
  "output_bgr": false,
  "output_nv12": true,
  "gpu_nv12_only": true
}
```

`gpu_nv12_only` 默认关闭。开启后，仅在 NVDEC 能够保留设备上的 NV12 帧且无需输出 CPU BGR 时跳过下载。
其他情况沿用原来的主存输出路径。需要紧凑主存 NV12 的节点应保留默认设置。

媒体和 AI 分路时，建议把 `media_color` 放在 `frame_tee` 之前，让预处理和绘制共用转换结果。
若下游还需要 CPU BGR，可在 `media_color` 设置 `ensure_cpu_bgr=true`。
`osd_draw` 默认开启告警面板，设为 `{"panel":{"enabled":false}}` 可隐藏面板，保留检测框和标签。
绘制后的图像仍会传回主存，供编码器或快照使用。

### AI 采样前移（`ai_sampler`）

新图可以把采样决策放在预处理之前：

```text
decode → ai_sampler → resize_normalize → detection_infer
```

```json
{
  "id": "ai_sample",
  "type": "ai_sampler",
  "params": {
    "detector_node": "infer_yolov8",
    "enabled": true,
    "queue": {"capacity": 64, "drop_policy": "drop_oldest"}
  }
}
```

- `ai_sampler` 调用 detection 节点的 scheduler 目标，写入
  `VideoFramePacket.ai_sample_decided/ai_sample`；
- 采样间隔按媒体时间戳计算。时间戳缺失、停滞或回退时，改用帧到达间隔，保留原始时间戳。
- **不丢帧**：每个视频帧仍会继续传给 draw/sink，只把“是否推理”前移；
- detection 对已决策帧直接使用标志，不再重复调用 scheduler；旧图没有
  sampler 时仍走原有门控；
- CPU BGR 帧在 `ai_sample=false` 时直接跳过 resize/normalize；
- GPU NV12-only 帧仍需要 preprocess 生成媒体 BGR，供 draw/sink 使用；
  真正的 preprocess 旁路要等 Phase 3 双平面/overlay 接入后再做。

### 多输入端口与最新 Overlay 合并（Phase 3）

边可以指定下游输入端口：

```json
{"from": "frame_tee", "to": "latest_overlay_merge", "to_port": "frame"}
{"from": "overlay_publish", "to": "latest_overlay_merge", "to_port": "overlay"}
```

- 编辑器选中连线后可在右侧“目标端口”选择 `in` / `frame` / `overlay`；
- `overlay_publish`：把 `InferenceResultPacket` 打上 `branch_id` 后发布；
- `latest_overlay_merge`：按 `(stream_id, branch_id)` 保存最新 AI 结果；
  媒体帧到达时，把未超过 `overlay_ttl_ms` 的各分支 detections/pose/action/
  relations/alert_result 合并成一个结果，供 draw 使用；
- 合并时优先比较帧号，缺少帧号时比较时间戳。提前到达的结果等到对应帧再使用，
  迟到的旧结果不会覆盖同一分支的新结果。每个分支只缓存一份结果。
- overlay 端口容量足够吸收多模型分支的同一轮结果；frame 端口保持低延迟；
- 所有端口都收到 `STREAM_END` 后节点才停止。
- 完整双平面示例见 `config/pipelines/media_ai_plane_demo.json`：
  `decode → frame_tee` 分媒体/分析两路，分析路经 `ai_sampler` 后推理，
  媒体路经 `latest_overlay_merge → draw → sink`，证据由 sink 编码包复用。
- 该 demo 使用 CPU BGR 解码（`hw_decoder=false, output_bgr=true`），因为当前
  draw 需要 CPU/GPU BGR；GPU NV12-only 媒体帧还需要一个 GPU 色彩转换/OSD
  节点，暂不在本阶段。demo 只使用 `evidence_recorder`，不挂旧 evidence 节点。

### RTMP 推流恢复（`rtmp_sink`）

`rtmp://` 和 `rtmps://` 输出在独立线程中发送。管道启动成功表示节点已就绪，首次握手在收到编码关键帧后进行。
推流服务离线时，推理和本地 `evidence_recorder` 仍可继续运行，编码器继续占用原有会话。
本地 FLV 文件仍在编码线程中写入。

- `io_timeout_ms` 默认 5000，允许 500 至 300000 毫秒，限制连接和单次写入的等待时间。
- 连接或写入失败后，下一次尝试前依次等待 0.5、1、2、4 秒，此后每次等待 5 秒。重连从关键帧开始，新的推流时间戳从零开始。
- 发送队列最多保留 25 个压缩包，排队超过 1 秒的包会被跳过。丢包后等待新的关键帧，断线期间的视频不会补推。
- 已知目标分辨率时可设置 `output_width` 和 `output_height`，让编码器在节点启动时初始化。两者留空时按首帧分辨率初始化。
- 手动停止会中断网络等待。自然结束时会先排空编码和发送队列，再通知下游。

### 编码包复用证据（`evidence_recorder`）

`rtmp_sink` 在编码后会把 `EncodedFramePacket` 广播给下游。新增的
`evidence_recorder` 直接消费这些编码包，按关键帧对齐保存事件片段，
不再为证据单独打开第二个编码器/NVENC 会话。

```json
{
  "id": "evid_rec",
  "type": "evidence_recorder",
  "params": {
    "output_dir": "./evidence_event",
    "ring_seconds": 8,
    "pre_seconds": 1,
    "post_seconds": 2,
    "filename_prefix": "event",
    "max_ring_packets": 1024,
    "retention_hours": 24,
    "check_interval_min": 10,
    "queue": {"capacity": 256}
  }
}
```

- 输入：`ENCODED_FRAME`（来自 `rtmp_sink` 的编码包 tap）和 `META_DATA`
  （含 `alert_result` 的告警事件）。
- **事件契约**：只有 `alert_events` 里出现 `ALERT_STATUS_OCCUR` 才开新片段；
  录制中收到 `ALERT_STATUS_LAST` 会延长 post-roll。`alert_result` 非空但
  `alert_events` 为空是每帧都有的规则容器，不能触发录制；`inference_skipped`
  帧上的缓存告警也会被忽略。
- `ring_seconds`：编码包 ring 长度，必须 ≥ `pre_seconds`；配置小于时会自动
  抬到 `pre_seconds`。`max_ring_packets` 默认 1024，防止时间戳异常导致内存增长。
- `retention_hours`：证据保留小时数，默认 24；`0` 表示不清理。
  `check_interval_min` 控制清理周期。旧 `evidence` 节点使用 `rollover.retention_hours`，设为 0 或关闭 `rollover.enabled` 都会停用清理。
  启用时在启动和周期检查中清理视频目录的过期 `.mp4` 和快照目录的过期 `.jpg`。仅处理本层普通文件，跳过符号链接。请为证据使用专用目录，避免混放同扩展名的其他文件。
- 事件触发后从最近的 IDR 开始写 pre-roll + post-roll，输出 MP4。文件名使用
  `<alert_name>_YYYYMMDD_HHMMSS_mmm.mp4`（无告警名时用 `filename_prefix`），
  与既有证据 UI 解析一致；同毫秒冲突时时间戳递增 1ms，避免覆盖历史证据。
- 编码包时间戳会按片段首包归零，MP4 `start_time` 不会继承编码器运行时长。
- 证据分辨率/码率/OSD 与推流完全一致，因为用的是同一份编码包。
- 图连接：`alert → evidence_recorder`（`META_DATA`）和
  `rtmp_sink → evidence_recorder`（`ENCODED_FRAME`）。
- 新图中旧 `evidence` 节点建议设置 `video.enabled=false`，只保留快照、
  VLM 和上报；视频片段交给 `evidence_recorder`。

`tracker` 可选配置（轨迹 ID 缝合，抑制跌倒等框形剧变导致的 ID 跳变）：

```json
{
  "tracker_type": "ocsort",
  "sub_stream_id": "src1",
  "ocsort_config": { "iou_threshold": 0.3, "inertia": 0.2, "max_age": 30 },
  "stitch": { "enabled": true, "gap_frames": 15, "dist_ratio": 0.5, "memory_frames": 300 }
}
```

> `falling` 告警规则的 `down_class` 省略或为空数组时使用默认 `["down"]`；
> 显式配置字符串或数组会替换默认值，可加入模型自定义倒地类别。匹配使用
> `canonicalLabel` 归一化，配置值中的 `down` 与 `fall_down` 始终互通。

---

## POST /api/v1/pipeline/build — 构建管道

请求体见上文。`graph.nodes` 至少需要一个节点。设置 `replace=true` 可覆盖已有管道。
新图构建并保存成功后，旧实例停止，新实例进入待启动状态，需要另行调用 `start`。
如果构建或保存失败，旧管道及其重启配置保持不变。切换前两份模型资源可能同时驻留，需预留内存和显存。

**同步模式**：构建完成才返回（含模型加载，可能耗时较长）。

```json
200 {"status": "ok", "id": "my_pipeline", "message": "Pipeline built successfully"}
400 {"error": "Invalid pipeline configuration"}   // 配置错误/构建失败
409 {"error": "Pipeline id already exists"}
```

**异步模式**：提交构建任务立即返回，状态轮询 `/api/v1/pipeline/status`。

```json
202 {"status": "accepted", "id": "my_pipeline", "state": "loading",
     "message": "Pipeline build submitted, poll /api/v1/pipeline/status for progress"}
```

异步模式下，`202` 只表示任务已入队。同一 ID 有未完成的构建或删除任务时，再次构建返回 `409`。
首次构建失败时，状态为 `load_failed`，修正配置后可直接重试。覆盖失败时，状态反映原管道的运行情况，
本次失败原因见 `last_error`。轮询应先检查 `last_error`，再确认状态为 `stopped` 后启动。
异步接口也兼容顶层 `nodes`、`edges` 格式，读取时统一返回 `graph`。

## POST /api/v1/pipeline/start — 启动管道

请求体：`{"id": "my_pipeline"}`

- 同步：`200 {"status":"ok","id":"...","running":true}`；启动失败 `500`
- 异步：`202 {"status":"accepted","id":"...","state":"starting"}`
- 管道不存在时返回 `404`。异步构建已失败且没有可用实例、或正在删除时返回 `409`。
- 异步模式允许在构建期间提交启动请求。若这次构建失败，该请求不会启动保留下来的旧图。

## POST /api/v1/pipeline/stop — 停止管道

请求体：`{"id": "my_pipeline"}`

- 同步：`200 {"status":"ok","id":"...","running":false}`
- 异步：`202 {"status":"accepted","id":"...","state":"stopping"}`
- 不存在：`404`

## DELETE /api/v1/pipeline/delete — 销毁管道

请求体：`{"id": "my_pipeline"}`（先停止再从管理器移除）

- 同步：`200 {"status":"ok","id":"...","message":"Pipeline destroyed"}`
- 异步：`202 {"status":"accepted","id":"...","message":"Pipeline destroy submitted"}`
- 不存在：`404`

## GET /api/v1/pipeline/list — 管道列表

同步和异步列表均可返回字符串 `config_revision`。部署成功或服务恢复时生成新版本，保存草稿不改变版本。客户端可按管道 ID 和版本复用 `deployed=1` 的配置，切换服务或凭据时清空缓存。缺少版本时仍需重新拉取配置。

```json
// 同步模式
{"pipelines": [{"id": "my_pipeline", "running": true, "play_url": "...", "evidence_dirs": ["evidence"]}]}

// 异步模式（多 state 字段）
{"pipelines": [{"id": "my_pipeline", "state": "running", "running": true, "play_url": "...", "evidence_dirs": ["evidence"]}]}
```

`play_url` / `evidence_dirs` 由 build 时从管道图抽取，供管道详情、大屏和证据库使用。
- `play_url`：输出侧 sink 节点（`rtmp_sink`/`mp4_save`/`hls_sink`）`params.play_url`，即媒体服务器转出的 HLS(.m3u8)/WebRTC 播放地址；未配置为空串。
- `evidence_dirs`：`evidence` 节点 `video.output_dir` 与 `snapshot.output_dir` 之和（相对程序运行目录）。

## POST /api/v1/pipeline/status — 管道状态

请求体：`{"id": "my_pipeline"}`

```json
// 同步模式
{"id": "my_pipeline", "running": true}

// 异步模式：state ∈ loading | load_failed | stopped | running
{"id": "my_pipeline", "state": "running", "running": true}
```

不存在：`404 {"status":"error","message":"Pipeline not found","id":"..."}`

> 注：
> - 节点收到 STREAM_END（如文件播放完毕）会级联自停，此时 `running` 以节点实际状态为准
> - 自停后的管道可直接再次调用 start 重启，无需先 stop

## GET /health 与 GET /ready

`/health` 用于确认 API 存活。原有的 `status`、`mode`、`timestamp` 和 `checks` 保持兼容。`checks.mediamtx_hls` 和 `checks.mediamtx_rtmp` 分别检查本机 8888、1935 端口。新增的 `recovery` 与 `/ready` 返回相同的启动恢复摘要。两个接口均可匿名读取，摘要只给计数，不列出设备名称或路径。

| `/ready` 状态 | HTTP | 含义 |
|---|---|---|
| `starting` | 503 | 正在读取恢复记录，或异步加载、启动仍有任务待完成 |
| `degraded` | 503 | 恢复已结束，存在配置缺失、构建失败或启动失败的管道 |
| `ready` | 200 | 启动恢复完成，包括首次启动没有历史管道的情况 |

例如有一路配置文件缺失时，`/health` 仍可返回 `status=healthy`，`/ready` 返回以下内容。

```json
{"status":"degraded","pending":0,"failed":1}
```

在服务日志中搜索 `[Recover]` 排查失败项。补齐配置后重启，或重新构建对应管道。成功的人工操作会更新该管道的恢复目标。最后记录是删除操作的管道无需恢复。就绪检查只针对启动恢复，持续运行中的断流、帧率和推理状态请查询 `/api/v1/metrics`。

## GET /metrics — Prometheus 指标

返回 `text/plain` Prometheus 格式：各节点处理量/丢包/延迟/FPS + 系统 GPU 显存/GPU 利用率/进程内存/CPU/管道数 + 推理调度目标/实际 FPS + 共享批量推理 worker 指标（`ai_stream_batch_worker_frames_total`、`ai_stream_batch_worker_batches_total`、`ai_stream_batch_worker_avg_batch`、`ai_stream_batch_worker_avg_wait_ms`、`ai_stream_batch_worker_avg_infer_ms`）。worker 指标只在同一组 `HELP/TYPE` 下输出一次，多个 worker 以 `model` 标签区分；未启用合批时只保留空指标元数据。

### 资源历史与预警

`GET /api/v1/metrics/history?minutes=15` 使用与全量指标相同的鉴权。时间范围为 1 至 60 的整数分钟，默认 15，越界或格式错误返回 400。以最新一次采样为窗口终点，按时间升序返回最近的样本。同步和异步模式均每 5 秒采样，内存最多保留 720 个点，服务重启或系统时钟回拨后重新积累。

```json
{"interval_seconds":5,"samples":[{"timestamp_ms":1798531853686,"cpu":37,"ram":49,"disk":32}]}
```

`timestamp_ms` 是 Unix 毫秒时间戳。资源值为百分比。缺测时省略对应字段，均值、峰值只统计有效样本。显存沿用系统指标的数据源，Jetson 可用 NvMap 时优先统计进程占用。

| 资源 | 字段 | 环境变量 | 默认阈值 |
|---|---|---|---|
| 系统 CPU | `cpu` | `AI_STREAM_WARN_CPU` | 95 |
| GPU 利用率 | `gpu` | `AI_STREAM_WARN_GPU` | 98 |
| 系统内存 | `ram` | `AI_STREAM_WARN_RAM` | 90 |
| 显存 | `vram` | `AI_STREAM_WARN_VRAM` | 95 |
| 根分区 | `disk` | `AI_STREAM_WARN_DISK` | 90 |

启动时读取阈值，0 关闭对应预警，1 至 100 生效，非法值沿用默认值。连续 3 个样本达到阈值触发，连续 2 个样本回落到阈值减 5 个百分点或更低时解除，解除线最低为 0%。缺测会清除该项预警并重新计数。
`GET /metrics` 对当前可测的资源输出 `ai_stream_resource_warning{resource="ram"}` 等 Prometheus 指标，1 表示预警，0 表示无预警。

## GET /api/v1/metrics — 全量 JSON 指标

`resources` 包含最新采样时间 `timestamp_ms`、采样间隔 `interval_seconds`、摘要窗口 `window_seconds`（300 秒）和当前预警字段名列表 `warnings`。各资源包含 `limit`、有效样本数 `samples`，有数据时附带 `current`、`avg` 和 `peak`。预警中附带触发时间 `since_ms`。

节点连续 3 秒没有处理主数据包时，查询返回的 `fps` 归零。低帧率输入可能短暂显示无数据，判断断线时还应查看连接状态。单路指标接口也返回以下字段。

| 字段 | 含义 |
|---|---|
| `last_packet_age_ms` | 距最近一次处理主数据包的毫秒数，尚无记录时为 -1 |
| `stream_state` | RTSP 源或 RTMP 网络推流的状态，可为 `connecting`、`connected`、`reconnecting`、`recovering`、`stalled`、`failed`、`stopped`。其他节点为空字符串 |
| `reconnect_attempts` | 本次启动以来实际发起的重连次数 |
| `consecutive_failures` | 当前连续失败次数，流恢复后清零 |

`stalled` 表示已连接但连续 3 秒无数据。重连期间 FPS 立即归零。性能指标页用 `dropped_packets / (total_packets + dropped_packets)` 估算累计丢弃比例。

节点 `total_packets` / `fps` 统计的是该节点的**主数据流**，不是所有输入旁路：

- `latest_overlay_merge`：只统计输出的媒体帧，不重复统计 overlay 输入；
- `rtmp_sink` 的网络输出按成功写入的编码包计数，延迟从进入发送队列算起。丢包数包含输入队列溢出、发送队列溢出、过期、等待关键帧和推流失败。文件输出按成功编码的输入帧计数。证据旁路不重复计数。
- `evidence_recorder`：只统计 `ENCODED_FRAME`，不把同一视频周期的告警事件再算一次；
- 辅助事件仍可继续广播给下游，但使用不记 FPS 的广播接口。

```json
{
  "pipelines": {
    "my_pipeline": [
      {"node_name": "DetectionInfer", "total_packets": 2624, "dropped_packets": 0,
       "min_latency_ms": 0, "max_latency_ms": 0, "fps": 310.7}
    ]
  },
  "system": {
    "gpu_memory_mb": 0, "gpu_memory_total_mb": 0, "gpu_util_percent": 0,
    "cpu_percent": 0, "process_cpu_percent": 0,
    "memory_mb": 0, "memory_total_mb": 0, "memory_used_mb": 0,
    "disk_total_gb": 0, "disk_used_gb": 0, "cpu_cores": 0,
    "uptime_s": 0, "device_model": "",
    "active_pipelines": 1, "total_pipelines": 1
  },
  "inference": {
    "active_nodes": 1,
    "gpu_util_percent": 0,
    "load": 0.12,
    "constrained": false,
    "nodes": [
      {
        "pipeline": "my_pipeline", "node": "infer_yolov8",
        "min_fps": 2, "max_fps": 0, "priority": 1,
        "target_fps": 0, "admitted_fps": 24.8, "actual_fps": 24.8, "skip_fps": 0,
        "completed_count": 100, "failed_count": 0,
        "ingress_samples": 100, "ingress_avg_ms": 16.1, "ingress_p95_ms": 19.2,
        "latency_ms": 12.4, "infer_count": 100, "skip_count": 0
      }
    ],
    "batch_workers": [
      {
        "label": "models/yolov8n/yolov8n.engine#1a2b3c4d5e6f7788",
        "model_path": "models/yolov8n/yolov8n.engine",
        "max_batch": 8, "wait_ms": 25, "queue_depth": 0,
        "active_clients": 4, "effective_wait_ms": 20,
        "effective_max_batch": 4, "capacity_fps": 83.7,
        "scheduling_capacity_fps": 227.5, "max_throughput_fps": 242.2,
        "batches": 12, "frames": 34, "failed_batches": 0,
        "recent_batches": 12, "recent_avg_batch": 2.83,
        "recent_avg_wait_ms": 3.2, "recent_p95_wait_ms": 5.6,
        "recent_avg_infer_ms": 11.7, "recent_p95_infer_ms": 14.6,
        "avg_batch": 2.83, "avg_wait_ms": 3.2, "avg_infer_ms": 11.7
      }
    ]
  }
}
```

`target_fps` 是调度预算，0 表示不限速。预算可能高于输入帧率。例如 25 FPS 视频分到 95 FPS 预算时，持续完成 25 FPS 说明已处理全部输入。
检测节点默认按帧到达时刻采样。启用 `ai_sampler` 时，按媒体时间和单调到达时间推进采样时钟。遇到 B 帧导致的短暂 PTS 回退时，只累计超出此前最大 PTS 的增量。
当采样时刻落在两帧之间时，调度器会在下一个周期补偿最多半个周期的误差。
例如，25 FPS 输入采样到 2 FPS 时可以交替间隔 13 帧和 12 帧。
跳过推理的帧仍会送往绘制和输出节点，调度跳帧与队列丢包分开统计。

每个 `inference.nodes` 条目按管道和检测节点分开计数。

| 字段 | 含义 |
|---|---|
| `admitted_fps`、`infer_count` | 当前采样周期的调度放行速率、累计放行帧数 |
| `actual_fps`、`completed_count` | 成功完成推理的速率和累计帧数。空检测结果计入，失败与跳帧复用的结果不计入。旧版 `actual_fps` 的放行语义移至 `admitted_fps` |
| `failed_count` | 已提交检测但推理失败或未取到结果的累计帧数 |
| `skip_fps`、`skip_count` | 调度器主动跳过的速率和累计帧数 |
| `ingress_avg_ms`、`ingress_p95_ms` | 最近最多 128 个有效样本的平均耗时和第 95 百分位耗时，单位为毫秒。计时从源节点读出并交付编码包到检测结果返回，包含解码、预处理和排队。按解码器返回的帧号匹配，不含摄像头采集、上游网络和浏览器播放 |
| `ingress_samples` | 以上计时样本数。0 表示无有效样本。延迟样本会保留到被新样本替换或节点停止 |

`inference.batch_workers` 为共享批量推理 worker 快照，未启用合批时为空数组。
`label` 由模型路径和配置哈希组成，用于 Prometheus series 区分；`avg_batch`
为每批平均帧数，`avg_wait_ms` 为请求平均排队等待（按请求统计），`avg_infer_ms`
为每批平均推理耗时，`queue_depth` 为当前排队请求数。
`recent_avg_batch`、`recent_avg_infer_ms` 和 `recent_p95_infer_ms` 统计最近最多 128 个已返回的批次，`recent_batches` 为样本数。`recent_avg_wait_ms` 与 `recent_p95_wait_ms` 按最近最多 128 个请求计算。全部客户端退出后再次启动会清空这些短期样本。`failed_batches` 累计失败或结果不完整的批次。

Prometheus 可采集 `ai_stream_inference_ingress_p95_ms`、`ai_stream_batch_worker_recent_p95_wait_ms`、`ai_stream_batch_worker_recent_p95_infer_ms` 和 `ai_stream_batch_worker_failed_batches_total`。

`wait_ms` 是配置上限，`effective_wait_ms` 是当前凑批窗口。从首个请求入队开始计时，
前一批推理占用的时间也计入窗口。若前一批推理时间已经超过窗口，线程处理完前一批后
直接合并队列中已有的请求。此时 `avg_wait_ms` 可能高于窗口。

单路无需等待。三路及以上时，至少积累四个成功批次后，如果近期平均批量低于
`effective_max_batch` 的 90%，线程会把窗口缩短到约两次平均推理的耗时。
动态调整保留 5 ms 的余量，用户配置的更短上限仍然生效。负载回升后可恢复完整窗口。

合批 worker 提供三种速率，单位均为帧/秒。

| 指标 | 含义 |
|---|---|
| `capacity_fps` | 本次连续活跃期间的平均实际吞吐，受输入帧率、等待和限频影响 |
| `scheduling_capacity_fps` | 近期成功批次的平滑帧数除以平滑推理用时，排除空闲和凑批等待。最后一路退出时清零 |
| `max_throughput_fps` | 累计帧数除以累计推理用时，供性能分析 |

同一 worker 的客户端角色相同时，少于或等于 4 路且没有显式上限时默认不限速。
超过 4 路时，预热结束后按 `0.9 × scheduling_capacity_fps / 活跃路数` 分配，
并受每路 `min_fps` 和非零 `max_fps` 约束。混合角色优先给推流和录像分配保底帧率，
其余预算分配给纯分析任务。估算处理能力可能高于输入速率，实际吞吐请查看帧数增量。

非 detection 重模型（relation/action/pose）也会按活跃路数动态隔帧：

| 活跃路数 | 动态 stride |
|---|---|
| `1~4` | `1`（按配置原速率） |
| `5~8` | `2` |
| `9~16` | `4` |
| `>16` | `6` |

relation 节点额外做了两项保护：
- **共享模型实例**：同模型路径/精度/阈值配置的多路复用同一个关系引擎，避免每路
  加载一份大模型把显存打满；推理在共享锁内串行执行。
- **异步推理**：packet 路径只提交最新一帧任务（旧任务被替换），并复用最近
  1.5s 内的关系结果；关系推理在独立线程执行，sink 不再等待关系模型。
  因此关系 FPS 降低不会再拖慢视频输出。

### 16 路容量实测（RTX 5060 8GB + i5-14400）

仅保留 YOLO 检测、关闭 relation/action/pose、关闭 evidence 视频录制、所有节点
`queue.capacity=8` 时，16 路 1280x720 可稳定在约 **22~28 FPS**：

- 进程 RSS 约 `4.0GB`，GPU 显存约 `6.1~6.4GB`，进程 CPU 约 `260~470%`；
- YOLO 每路 `detector_config.inference.min_fps=6` 时，实测每路约
  `4.2~5.3 FPS`（合计 `68~86 FPS`），视频 sink 仍保持约 `24 FPS`；
  `min_fps=7` 可到每路约 `4.5~6.0 FPS`，但 sink 偶发掉到 `20 FPS`；
  `min_fps=8` 开始出现队列积压，sink 会掉到 `16~20 FPS`，不建议；
- 关键限制不是显存，而是 **GeForce NVENC 并发会话数**：本机最多 12 路
  `h264_nvenc`，第 13 路开始出现 `OpenEncodeSessionEx failed: incompatible
  client key (21)`，自动回退 `libx264`；
- 软编回退必须使用 `preset=ultrafast`、`tune=zerolatency`、`threads=2`
  （`encoder_base.cpp` 已内置）；默认 `medium` 会吃满 CPU，把全部通道拖到
  `1~4 FPS`；
- evidence 视频录制会为每路再开一个编码器，等于翻倍消耗 NVENC 会话；16 路
  部署建议关闭 evidence 视频或只在事件触发时启动；
- 若要 16 路全部硬编，需要 Quadro/数据中心卡或解除 NVENC 会话限制的驱动。

部署 16 路时还应结合 `AI_STREAM_MAX_PIPELINES`、`AI_STREAM_MIN_FREE_GPU_MB`
做准入。

资源指标位于 `system` 对象中。

| 字段 | 统计范围和单位 |
|---|---|
| `cpu_percent` | 系统所有逻辑核的平均使用率，取值 0 到 100。 |
| `process_cpu_percent` | 后端进程占用的 CPU 时间，100 对应 1 个逻辑核。例如 196 表示约 1.96 核。 |
| `gpu_util_percent` | 设备利用率，取值 0 到 100，-1 表示不可读。Jetson 使用 sysfs，x86 优先动态加载 NVML。 |
| `gpu_memory_mb` | 显存占用，单位 MiB。优先读取本进程的 NvMap 数据。在无 NvMap 的 CUDA 设备上使用设备总显存减去可用显存，包含其他进程占用。-1 表示不可读。 |

调度器、监控大屏和实施台分别使用这些字段。缺少进程数据时，无法从系统平均使用率推算出后端进程的占用核数。

### 角色化推理调度

`detector_config.inference` 增加 `role`：

```json
{
  "detector_config": {
    "inference": {
      "enabled": true,
      "role": "stream",
      "min_fps": 4,
      "priority": 1
    }
  }
}
```

- `stream` / `record`：视频/证据关键路，AI 先拿 `min_fps` 保底；
- `analyze`：只做分析的纯 AI 路，使用视频路保底后的剩余容量；
- 缺省 `role="stream"`，旧图行为不变；
- 推理配置相同时，不同角色可以共享同一个模型和 worker。

混合角色时，scheduler 按 worker 计算：

```text
budget = capacity * 0.9
video_floor = Σ(stream/record.min_fps)
analyze_target = (budget - video_floor) / analyze_clients
video_target = min_fps
```

容量连 `video_floor` 都不够时，`analyze` 降到 `0.01 FPS`（近似暂停，不能用
`0`，因为 `0` 在 scheduler 表示“不限制”），视频路按 `budget/video_clients`
比例降。sink 视频 FPS 不受 AI 降级影响，因为双平面已经解耦。

### 推理调度相关环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `AI_STREAM_MAX_PIPELINES` | `16` | 容量准入的最大并行路数；`<=0` 关闭路数限制 |
| `AI_STREAM_MALLOC_TRIM_INTERVAL_S` | `300` | glibc 定期归还空闲内存页的间隔（秒）。监控线程观测到运行中的管线数降至零时额外回收一次。`<=0` 同时关闭两种回收。 |
| `MALLOC_ARENA_MAX` | 由 glibc 决定 | glibc 启动时读取的进程级分配区数量上限。若频繁启停多路视频后 RSS 持续升高，可试用 `4`，同时观察吞吐量和队列丢包。 |
| `AI_STREAM_MAX_NVENC_SESSIONS` | `12` | sink 硬件编码会话预算；`<=0` 不限制。超出后 sink 自动降级 libx264，不抢占已启动路 |
| `AI_STREAM_MIN_FREE_GPU_MB` | `0` | 启动新管道要求的最小 GPU 空闲显存；`0` 默认关闭，GPU 部署建议设为 `512` |
| `AI_STREAM_SHARE_MODELS` | `0` | 设为 `1` 时同配置的检测模型多路复用引擎（P3 共享模型池，覆盖 detection_infer）；会串行推理并关闭 CUDA Graph。relation 模型不依赖该开关，始终按模型配置进程内共享 |
| `AI_STREAM_BATCH_INFERENCE` | `0` | 设为 `1` 时所有检测节点默认开启跨路合批推理；节点 `detector_config.batch_inference` 配置优先 |
| `AI_STREAM_BATCH_MAX` | `8` | 合批最大帧数，限制在 `1..32`。TensorRT 还受当前优化配置（profile）的批量上限约束。 |
| `AI_STREAM_BATCH_WAIT_MS` | `25` | 凑批等待上限（毫秒），限制在 `0..200`。单路直接派发，2 路最多等 5 ms，3～4 路 20 ms，5～8 路 25 ms，更多路 30 ms。 |
| `AI_STREAM_BATCH_WARMUP_MS` | `10000` | 同一 worker 超过 4 路时，预热期内每路最多 2 FPS，之后按容量和节点配置分配。设为 `0` 可关闭预热 |
| `AI_STREAM_GPU_LOAD_PATH` | 空 | 覆盖 Jetson GPU 负载 sysfs 路径 |

单节点也可在 `detector_config.inference` 中配置：
`{"enabled":true,"min_fps":2,"max_fps":0,"priority":1}`，其中 `max_fps=0`
表示单路低负载不限制、多路/高负载时按 15 FPS 自动上限。`detector_config.share_model`
可对单个节点开启共享模型池。`detector_config.batch_inference`（默认 `false`）
开启跨路合批：同模型多路共享一个引擎并按 batch 推理，默认最大 batch 为 `8`、
凑批等待上限为 `25ms`，可通过上述环境变量覆盖。

`detector_config.class_thresholds` 可按类别覆盖全局 `conf_threshold`，如
`{"person":0.4,"helmet":0.6}`。共享合批时，每组不同的阈值配置会分别创建
worker 和推理引擎，可能增加显存占用。仅调整类别阈值的书写顺序不影响复用。

## POST /api/v1/metrics — 单管道节点指标

请求体：`{"id": "my_pipeline"}`

```json
{
  "pipeline_id": "my_pipeline",
  "nodes": [
    {"node_name": "DetectionInfer", "total_packets": 2624, "dropped_packets": 0,
     "latency_ms": {"avg": 3, "min": 2, "max": 9, "last": 3}, "fps": 310.7}
  ]
}
```

无指标：`404 {"error": "No metrics found for pipeline"}`

---

## GET /api/v1/alert-catalog — 告警场景目录

返回告警场景分类、规则严重级别和模型依赖，供研发/实施页面分组与校验：

```json
{
  "categories": [{"id": "ITEM_PERSON_BEHAVIOR", "label": "人员行为", "order": 1}],
  "rules": {
    "fighting": {
      "label": "打架",
      "category": "ITEM_ACTION_RECOGNITION",
      "severity": "P0",
      "required_models": ["person_behavior_det", "action"],
      "required_classes": ["person"],
      "required_labels": ["fighting"]
    }
  }
}
```

推理节点通过 `model_role` + `model_categories` 声明能力（detection 节点写在 `detector_config` 内，relation/action 节点写在 params 顶层）。构建/启动时会按每个告警节点的上游可达子图校验已启用规则；缺失或空的 `edges` 等价于无连接。缺少模型角色、类别或动作标签时拒绝构建。`falling`、`moving_phone_call`、`person_loitering`、`rising` 以及 `pose` 模式的动作规则始终要求上游可达 tracker；`absence` 仅在未配置 `rule_zones` 时要求 tracker，配置岗位区域后不强制。`model` 模式动作规则配置非空 `rule_zones` 会拒绝，局部区域需显式配置 `action_recongnition_mode: "pose"` 并接入 tracker。

## GET /api/v1/pipeline/get-config?id=<id>
默认优先返回 `save-config` 保存的编辑稿，没有编辑稿时返回上次构建成功的配置。
使用 `?id=<id>&deployed=1` 可只取已部署配置。实施台、Agent 管线详情和自检使用已部署配置。
- 无配置：`404 {"error":"config not found","id":"..."}`。
> 编辑器"同步服务器"按钮 + 每 6s 静默轮询：拉 `list` 刷新运行态，并把"服务器有、本地无"的管道用本接口导入。实施台通过 `list` 同步设备列表，按配置版本更新设备信息。

## POST /api/v1/pipeline/save-config — 保存编辑稿

仅研发角色可用。请求体包含 `id` 和 `graph`。保存不会构建或启停管道，也不改变重启恢复配置。
### 多人编辑与版本冲突

在读取配置时加 `with_revision=1`，响应会附带 `config_revision` 和 `draft_revision`。空字符串表示对应版本不存在。版本号只用于相等比较，服务重启或重新构建后请重新读取部署版本。

| 提交来源 | `build` 或 `save-config` 请求字段 | 草稿处理 |
|---|---|---|
| 实施台 | 读取 `deployed=1` 后将 `config_revision` 作为 `expected_revision` | 重建时保留研发草稿 |
| 流程编辑器 | 传入 `expected_revision` 和 `expected_draft_revision` | 保存时更新草稿，构建成功后清除已核对的草稿 |
| 旧版调用方 | 可省略版本字段 | 省略的字段不参与比较，研发角色旧版构建成功后沿用原有的草稿清除行为 |

版本不符时返回 HTTP 409 和 `code=revision_conflict`，保留当前配置和草稿。客户端应先备份本地编辑，再读取并核对新版本。请勿自动重试覆盖。首次创建可传入空字符串，明确要求尚无对应版本。版本检查与 `replace` 独立，替换已有管道仍需要 `replace=true`。

构建响应中的 `config_revision` 表示本次候选版本。异步模式需等 `status` 确认成功后再采用。仅保存草稿的响应会同时返回两个版本。默认不带 `with_revision` 的配置读取保持原有结构。

## GET /api/v1/selfcheck?id=<id>
实施页环境自检：后端真实探测该管道健康度，返回结构化 `checks`（每项 `key/label/level/detail`，`level ∈ ok|warn|err|idle`）。
探测项：
- `state` 运行状态（running/stopped/load_failed/…）
- `source` 拉流地址：`file://` 查文件是否存在；`rtsp/rtmp` 做 TCP 连通探测
- `model` 引擎/模型：递归扫描节点参数里的 `.engine/.onnx/.pth/.npz` 路径，按服务器 CWD 解析后查存在
- `push` RTMP 推流：解析 `rtmp_sink.output_url` 的 host:port 做 TCP 探测（mediamtx 是否可达）
- `play` 播放地址：对 `play_url` 发 HTTP(HEAD)，200→可播、404→无 publisher、连不上→err（CORS 属浏览器侧，服务端探不出）
- `evidence` 检查每个证据目录所在的文件系统，显示可用 MiB 和已用比例。每个目录最多检查 1000 个条目，超过时标注“部分统计”。目录全部不可用或任一分区可用空间为零时返回 `err`。目录为空、部分不可用或达到 `AI_STREAM_WARN_DISK` 时返回 `warn`。该阈值默认 90%，设为 0 关闭比例预警。自检只报告当前情况，不触发清理。
```json
{"id":"p1","checks":[{"key":"play","label":"播放地址","level":"warn","detail":"404 无 publisher（流没推上/路径不对）：http://…"}]}
```
> 自检包含网络探测。实施台每 6 秒的常规刷新会跳过自检，批量操作结束后统一刷新列表和自检，最多同时检查 4 台设备。

## 模板系统（研发发布 / 实施选用）
模板存于 `<AI_STREAM_STATE_DIR>/templates/<name>.json`，结构：
```json
{ "name":"周界入侵", "version":"3", "description":"…",
  "doc": { "id":"…", "graph": { "nodes":[…], "edges":[…] } },
  "overrides": {
    "source_url": { "node":"src1", "path":"params.url", "label":"拉流地址" },
    "push":       { "node":"rtmp_sink", "label":"是否推流" },
    "alerts":     { "node":"alert", "types":["person_intrusion","fighting"], "label":"告警项" }
  } }
```
`overrides` 声明"暴露给实施"的字段，其余参数锁定；实施台从模板实例化时只按 overrides 渲染控件并注入值。

- `GET /api/v1/templates` → `{"templates":[{name,version,description}]}`
- `GET /api/v1/templates/get?name=<name>` → 完整模板 JSON；不存在 `404`
- `POST /api/v1/templates/save` → 发布/更新（body 为模板对象，需 `name` + `doc.graph`）；名含 `/ \ ..` 或空 → `400`
- `POST /api/v1/templates/delete` → body `{name}`；不存在 `404`

> 前端：研发编辑器「发布为模板」（自动探测 源/rtmp_sink/alert 节点生成 overrides）；实施台「新增一路」从模板库选择并实例化。

## 告警历史（记录 / 检索 / 确认）
**分层记录**，按 `uid = pipeline#alert_id` merge 归并（同一告警一行，前后对比）：
- **闸门之前**（`evidence` 节点，`pre_gate`）：所有触发的告警都记（不受 VLM 闸门判决影响），含 `triggered/alert_name/snapshot`。
- **闸门之后**（`vlm_gate` 节点，`post_gate`）：判决 `decision(PUSH|HOLD|DROP|PASSTHROUGH)/verdict/confidence/reason/error/pushed/latency_ms/model/snapshot`。
- `report` 节点在告警 PUSH 到平台时也会补 `snapshot/vlm`（可选，无 gate 时兜底）。

事件按天追加到 `<state>/alerts-YYYYMMDD[.N].jsonl`，处理状态保存在 `<state>/alert_proc.json`。
同一天的文件超过 `AI_STREAM_ALERT_MAX_FILE_MB` 后切片。重启时按日期和切片编号从小到大合并记录，继续写入当天最后一个切片。
服务启动时及运行期间每小时清理超过 `AI_STREAM_ALERT_RETENTION_DAYS` 天、符合事件文件命名规则的普通文件。处理状态按 UID 同步清理，保留仍有事件引用的状态。缩短加载天数时，无法判定归属的旧状态会保留。
写入失败时会尝试恢复目录并重试一次。若仍失败，内存保留上一次成功写入的版本，失败事件不会进入统计。文件写入成功表示操作系统接受了数据，未提供断电持久性保证。
`/health` 和 `/api/v1/metrics` 返回 `alert_storage`，`ok` 为当前存储状态，`errors` 为进程累计错误数。若提示异常，请检查磁盘空间、目录权限和服务日志。若启动时处理状态文件损坏，请先备份并修复 `alert_proc.json`，再重启服务。
启动时从最近 `AI_STREAM_ALERT_LOAD_DAYS` 个有记录的日期恢复明细。第一遍为每个 UID 记录时间和文件位置，第二遍只合并最新 **500 条**的完整内容。明细列表、确认和 `/alerts/stats` 都使用这 500 条全局缓存。
`uid/pipeline/ts/type/level/description/proc/pre_gate/post_gate/snapshot/vlm/alert` 为主要记录字段。

> 环境变量：`AI_STREAM_ALERT_RETENTION_DAYS`(默认90)、`AI_STREAM_ALERT_MAX_FILE_MB`(默认50)、`AI_STREAM_ALERT_LOAD_DAYS`(默认90)。

- `GET /api/v1/alerts?pipeline=&type=&proc=&decision=&from=&to=&q=&limit=&offset=` → `{total, items[]}`（新→旧）
  - `proc ∈ all|new|ack|dismiss|resolve`；`decision ∈ all|PUSH|HOLD|DROP|PASSTHROUGH|none`（`none`=无 post_gate）；`from/to` epoch 毫秒；`q` 匹配 描述/类型/管道；`limit/offset` 分页。
- `POST /api/v1/alerts/ack` 接收 `{uid, proc, note?, by?, expected_proc?}`。建议携带上次读到的 `expected_proc`（`new`、`ack`、`resolve` 或 `dismiss`）。若当前状态已改变，服务端返回 `409` 并保留已有结果，请刷新后重新判断。省略该字段时兼容旧客户端。字段类型错误或处理状态无效时返回 `400`，缓存中找不到该告警时返回 `404`。状态文件写入失败时返回 `500`，保留原处理状态。
- `GET /api/v1/alerts/recent` 以管道 ID 为键，返回最近告警的 `ts/type/level`、滚动 24 小时数量 `count24h` 和服务器本地当天数量 `countToday`。独立的时间窗口按 UID 去重，重复回填同一 UID 时采用最后写入的时间戳。即使明细只加载一天，仍会读取统计窗口覆盖的前一天切片。
- `GET /api/v1/alerts/stats?pipeline=` → `{new,ack,dismiss,resolve,total,types,decisions,daily}`（`daily` 为最近 7 天日期/数量，`types` 为告警类型分布）
- `GET /api/v1/alerts/file?path=` → 取告警快照（限服务器运行目录内，越界 `403`；Range 由 httplib 处理）

> 前端 `#/alerts`：时间线 + 过滤(管道/类型/处理状态/**闸门判决**/时间/搜索) + 每行显示「① 触发(证据) / ② 闸门(PUSH/HOLD/DROP+conf)」前后对比 + 缩略图 + 确认/误报/已解决 + 详情 JSON。
> 注：需 `evidence` 节点记录闸门之前；有 `vlm_gate` 才有 `post_gate`。这样即使闸门 HOLD/DROP（report 收不到）也能在历史里看到并对比。

### GET /api/v1/alerts/history/stats — 历史告警聚合（JSONL）

只读，`dev`/`impl` 均可访问（仍受全局 token 鉴权保护）。用于长区间报告和
“总数必须准确”的统计；数据源是落盘的 `alerts-*.jsonl`，不是内存明细缓存。

查询参数（均为 query string）：

| 参数 | 必填 | 说明 |
|---|---|---|
| `from` | 是 | epoch 毫秒，必须 `> 0` |
| `to` | 是 | epoch 毫秒，必须 `>= from`；`to - from <= 31 天` |
| `pipeline` | 否 | 管线 id；空表示全部 |
| `type` | 否 | 告警类型；空表示全部 |

```json
{"total":123,"by_status":{"new":40,"ack":50,"dismiss":3,"resolve":30},
 "by_type":{"person_intrusion":80},"by_pipeline":{"media_ai_demo":123},
 "by_day":[{"date":"2026-12-08","total":123}],
 "from_ms":1796600000000,"to_ms":1796686400000,"truncated":false}
```

- 扫描 `<AI_STREAM_STATE_DIR>/alerts-YYYYMMDD[.N].jsonl`，按 `uid` 去重（同一告警的
  多次 append 以最新记录为准），并合并 `alert_proc.json` 的当前处理状态；没有处理
  记录时按 `new` 计。
- 仅返回聚合，不含告警明细、描述、快照或证据路径。
- `by_status` 四个键始终存在；`by_day` 按服务器本地时区（C++ 进程 `TZ`）的自然日统计。
- JSONL 坏行跳过，不影响其它记录；超过 200000 条去重记录时停止累加并返回
  `truncated=true`，调用方应标注“部分数据”。
- 缺少/非法 `from`、`to`，或 `to < from`、跨度超过 31 天：`400`。

```json
400 {"error":"from/to required and must be > 0"}
400 {"error":"to must be >= from and span must be <= 31 days"}
```

> 与 `GET /api/v1/alerts/stats` 的区别：后者统计当前内存中的告警缓存，适合 UI 当前
> 状态；历史总数/31 天报告必须用本接口，避免内存裁剪导致静默少算。

## 证据与预览

浏览器通过媒体服务器播放视频。将 `rtmp_sink` 推送的流交给 MediaMTX 等服务转成 HLS，再把对应的 `.m3u8` 地址填入节点的 `play_url`。实施台、管道详情和监控大屏使用该地址播放。告警中心的证据库按管道查询证据文件。C++ 后端无需为页面转码。

### GET /api/v1/evidence/list?pipeline=<id>&limit=&offset=&kind=&q=&from=&to=
分页列出该管道 `evidence_dirs` 内的证据文件（快照图 / 录像片段），按 `mtime_ms` 新→旧：
```json
{"pipeline": "my_pipeline", "play_url": "...", "total": 76, "has_more": true, "retention_hours": 24,
 "files": [
  {"dir_index": 0, "name": "alert_1.jpg", "kind": "image", "size": 88123, "mtime_ms": 1795417200000},
  {"dir_index": 0, "name": "fight_2.mp4", "kind": "video", "size": 456789, "mtime_ms": 1795417260000}
]}
```
- `limit=0`/缺省返回全部；前端默认每页 60。
- `category` 可选 `event`、`snapshot`、`video` 或 `all`，表示目录来源。`kind` 可选 `image`、`video`、`other` 或 `all`，表示文件类型。
- `q` 支持文件名和中文告警名称，例如“人员入侵”匹配 `person_intrusion_` 开头的文件。`from/to` 为修改时间的毫秒时间戳，包含边界。
- 所有筛选先于分页执行，`total` 为筛选后的总数。修改时间相同时按目录索引、文件名升序排列。无效的来源、时间区间或分页参数返回 HTTP 400。
- `retention_hours` 取自 evidence rollover 配置；`0` 表示未配置/不清理。
- `files` 为空也可能是当前筛选无结果。

### GET /api/v1/evidence/file?pipeline=<id>&dir=<idx>&name=<filename>
取回单个证据文件的字节（`dir` 是 `evidence/list` 返回的 `dir_index`）。
- 安全：`name` 不得含 `/ \ ..`，且解析后必须仍位于该 `dir_index` 对应目录内，否则 `400/403`；文件不存在 `404`。
- `Content-Type` 按扩展名给出（image/jpeg、image/png、video/mp4、video/webm）。
- 支持 **HTTP Range**（`Accept-Ranges: bytes` + `206 Partial Content`），`<video>` 播放/拖动定位正常。

## GET /api/v1/logs — 服务日志

读取最新的 `logs/*.log` 尾部（最多 4 MB），按级别/管线过滤，返回结构化行。
启用 token 鉴权时需要 Bearer token；未启用鉴权时按 `dev` 处理。

| 参数 | 默认 | 说明 |
|---|---|---|
| `pipeline` | 空 | 管线 id。**`impl` 必须提供、非空且为已知运行时管线，否则 403**；`dev` 可省略查全局 |
| `levels` | `info,warn,error` | 逗号分隔；支持 `info/warn/error`（`warning`、`err`、`critical` 做别名） |
| `since` | 空 | spdlog 时间戳字符串，只返回 `ts >= since` 的行 |
| `limit` | `500` | 返回行数；`<=0` 按 500，最大 5000 |

```json
{
  "file": "ai_stream_20261208.log",
  "dir": "/app/logs",
  "pipeline": "media_ai_demo",
  "levels": "info,warn,error",
  "since": "",
  "matched": 128,
  "lines": [
    {"ts": "2026-12-08 14:03:11.123", "level": "info", "src": "api_server.cpp:42",
     "pipeline": "media_ai_demo", "node": "http", "msg": "pipeline built"}
  ]
}
```

- 有 MDC `[pipeline=...][node=...]` 标签时按管线精确匹配；旧日志无标签时 `dev` 仍按
  token 边界匹配。`impl` 只接受精确 `[pipeline=<id>]` 标签，不会用 `[info]`/`[node=http]`
  等 spdlog 片段回退匹配，也不会返回无标签的全局行。
- `impl` 的 `pipeline` 必须是当前运行时已知管线（`/api/v1/pipeline/list` 或异步管理器中的
  id）；未知/保留 token（如 `info`、`http`）返回 `403`。
- 未找到日志文件：`404 {"error":"log file not found","dir":"..."}`。
- `impl` 的响应会脱敏凭据形状（`sk-*`、Bearer、`password=`、URL userinfo 等）；直接调用
  本接口的客户端也应做同等保护，不要把原始日志转发到不可信系统。

## Agent 助手代理（`/agent/*`）

Agent 是与主服务同容器的 Python FastAPI 服务，生产只监听 `127.0.0.1:8090`。
浏览器**只访问 C++ 8080**，由 C++ 反向代理，不需要暴露 8090。

- 代理目标：环境变量 `AI_STREAM_AGENT_URL`（如 `http://127.0.0.1:8090`）。
  为空时只有白名单的三个 `/agent/*` 路径返回
  `404 {"error":{"code":"agent_not_configured",...}}`；其他 `/agent/*` 始终返回
  `404 not_found`。
- 白名单只有三个路径：`GET /agent/health`、`POST /agent/chat`、`POST /agent/confirm`；
  其余 `/agent/*` 一律 404。
- `health` 匿名；启用 token 鉴权时，`chat`/`confirm` 要求 `dev` 或 `impl`，否则
  `401 {"error":{"code":"unauthorized",...}}`。未启用鉴权时按 `dev` 处理；鉴权启用时
  空/缺失 Bearer 在 C++ `whoami` 返回 `anon`，Agent 仍失败关闭。
- 代理转发 `Authorization` 和 `Content-Type`，但 `X-Request-Id` 始终由代理生成并覆盖
  （格式 `req_<ms>_<seq>`，不接受客户端传入值）；请求体上限 **1 MB**（超出 413），
  连接超时 2s、读写超时 **90s**。
- 上游不可达/超时：`503 {"error":{"code":"agent_unavailable",...}}`；上游返回的
  状态码、`Content-Type`、body 原样透传（包括非 2xx）。
- 代理只透传/生成请求 ID 与业务响应，不记录请求体或 token；启动时仅记录一次上游地址。
- 错误统一为 `{"error":{"code":"...","message":"..."}}`。

### GET /agent/health

无需登录。前端根据健康结果切换对话和离线诊断。正常响应如下。

```json
{"ok":true,"version":"0.1.0","enabled":true,"backend":"ok",
 "llm":"configured","model":"<tool-capable-model>","tool_calling":true}
```

- `backend`：`ok|unreachable`（对 C++ `/health` 的探测）；
- `llm`：`configured|unconfigured`；
- `tool_calling`：配置了 LLM 时为工具调用探测结果 `true/false`，未配置时为 `null`；
- `tool_error` 仅在工具探测失败时返回。可能值为 `http_400`、`http_401`、`http_402`、`http_403`、`http_404`、`http_422`、`http_429`、`gateway_error`、`timeout`、`llm_unreachable`、`bad_json`、`bad_response` 或 `probe_failed`。失败后健康检查最多每 30 秒重新探测一次，成功结果在进程内缓存。
- 接口不返回模型网关错误正文、API key、token 或配置对象。

### POST /agent/chat

请求（`context` 必填；`session_id` 首次可省略）：

```json
{"session_id":"optional","message":"现在哪几路没跑？",
 "context":{"view":"impl","pipeline_id":"media_ai_demo","alert_uid":null}}
```

响应（v1 非流式，完成后一次性返回）：

```json
{"session_id":"s_...","request_id":"r_...",
 "reply":"当前 16 路中 14 路运行，2 路停止：...",
 "cards":[{"type":"situation","title":"在线态势","data":{},"actions":[]}],
 "pending_action":null,
 "trace":[{"tool":"get_situation","status":"ok","ms":42}],
 "usage":{"prompt_tokens":1234,"completion_tokens":210}}
```

- 消息 trim 后不能为空，最长 4000 字符；`session_id` 必须属于当前 token，否则 403。
- 每会话限 20 次/分钟、全局并发 4、单轮硬超时 45s；超限返回 429，
  超时返回 503 `request_timeout`。
- 写操作只会返回 `pending_action`（不执行）：
  `{"action_id":"act_...","tool":"stop_pipeline","target":"media_ai_demo",
  "title":"停止管线 media_ai_demo","detail":"...","expires_at":1796697000000}`。
  聊天文字里的“确认/可以”不算确认。
- 常见错误（非穷举）：400 `invalid_request`、401 `unauthorized`、
  403 `agent_disabled|invalid_session`、429 `rate_limited|concurrency_limited`、
  502 `model_error`（工具循环内的意外失败）、
  503 `model_error|tool_calling_unsupported|request_timeout`；单个工具失败通常由助手
  在回复中解释，不改变 HTTP 状态。

### POST /agent/confirm

只接受以下三个字段（`extra="forbid"`，不能改动作参数/目标）：

```json
{"session_id":"s_...","action_id":"act_...","approve":true}
```

成功/取消响应：

```json
{"ok":true,"card":{"type":"action_result","title":"操作结果：...","data":{}},
 "message":"已发送停止指令"}
```

- `approve:false` 取消动作，返回 `ok:true`、状态 `cancelled`。
- 动作 120s 过期、单次使用，绑定会话 + token hash + 角色；确认时重新检查目标当前
  状态，已是目标状态则返回 `noop`，不重复调用后端。
- 执行失败时 `ok:false`，结果卡 `card.data.status=failed`；过期/已取消/越权等
  请求级拒绝直接返回下面的 4xx/5xx，不返回结果卡。请求级错误：
  `401 unauthorized`、`403 invalid_session|action_forbidden`、`404 action_not_found`、
  `409 action_expired|action_cancelled|action_in_progress|action_already_used`、
  `503 action_unavailable|audit_failed`。`audit_failed` 表示执行前审计记录无法落盘，
  操作不会调用任何后端写接口。
- Agent 未启用（`AGENT_ENABLED=0`）时 chat/confirm 返回 403 `agent_disabled`；
  若容器入口因此根本没有启动 Agent 进程，经 8080 `/agent/*` 则是 503
  `agent_unavailable`（见 `agent/README.md`）。

> 工具清单、角色矩阵、审计格式、数据出域与 mock 测试见 `agent/README.md`；
> Docker 环境变量与持久化见 `docker/README.md`。

## 异步模式典型调用序列

```bash
# 1. 提交构建
curl -X POST :8080/api/v1/pipeline/build -d @pipeline.json
# 2. 轮询直到 stopped。出现 last_error 或 load_failed 时停止并检查配置
curl -X POST :8080/api/v1/pipeline/status -d '{"id":"my_pipeline"}'
# 3. 启动并轮询 running
curl -X POST :8080/api/v1/pipeline/start -d '{"id":"my_pipeline"}'
# 4. 停止 / 销毁
curl -X POST :8080/api/v1/pipeline/stop -d '{"id":"my_pipeline"}'
curl -X DELETE :8080/api/v1/pipeline/delete -d '{"id":"my_pipeline"}'
```

---

## 请求持久化与掉线/重启自动恢复

程序掉线或板子重启后，服务会依据历史请求自动把管道恢复到崩溃前的状态，无需平台重发。

### 状态目录

- 默认 `./api_state/`，可用环境变量 `AI_STREAM_STATE_DIR` 覆盖。
- 结构：
  - `api_state/requests.log` —— 历史文本，**每行一条 JSON 记录**，最新在最后一行：
    ```
    {"ts":1791776804425,"action":"build","id":"pipeB","config":"api_state/pipelines/pipeB~0.json"}
    ```
    `action` ∈ `build | start | stop | delete`。
  - `api_state/pipelines/<编码后的 ID>~0.json` 和 `~1.json` 交替保存构建配置。空格等字符按字节转义，避免不同 ID 写入同一文件。当前版本以日志中的 `config` 路径为准。
  - `api_state/drafts/<编码后的 ID>.json` 保存编辑稿，不参与恢复。
  - 旧日志引用的配置仍可读取。文件中 ID 与请求 ID 不匹配时会跳过该配置，避免启动错误的视频源。

### 记录时机

构建成功后写入候选配置并追加 `build` 记录，成功提交后切换实例。`start/stop/delete` 复用已部署配置路径。异步操作由任务线程记录，提交请求时不预写成功记录。

### 恢复规则（按每个 pipeline 的最后状态独立恢复）

服务启动、就绪后读取 `requests.log`，对**每个 id 取其最后一条记录**决定：

| 末态 action | 恢复动作 |
|---|---|
| `build` | 重建管道（**不启动**）——build 过就恢复其"已构建待命"状态 |
| `start` | 重建 + 启动 |
| `stop` | 重建（不启动） |
| `delete` | 跳过（不复活） |
| 配置文件缺失/坏行 | 跳过并告警 |

即：**只有处于 `start` 末态的管道会被重新拉起运行**；`build`/`stop` 末态只重建到"待命"；`delete` 不恢复。多管道各自独立恢复（不是只看全局最后一行）。

同步恢复与手动启动执行相同的路数和显存检查，超限时保留待启动实例。异步模式在加载时检查容量，计入已加载的待命管道，排队中的任务和被替换实例不会重复计数。

### 恢复日志

```
[Recover] 'pipeA' 末态=build → 重建（不启动）
[Recover] 'pipeB' 末态=start → 重建+启动
[Recover] 'pipeC' 末态=stop  → 重建（不启动）
[Recover] 'pipeD' 末态 delete，跳过
[Recover] 完成：重建 3（含启动 1），跳过 1
```

### 注意

- 恢复是"尽力而为"：重建会重新加载模型，若资源不可用会记 `重建失败/启动失败` 并继续处理其余管道。
- 想清空恢复状态：删除 `api_state/` 即可（下次起服务视为无历史，等待平台下发）。
- `delete` 目前只记历史、不删配置文件；如需彻底清理，手动删 `api_state/pipelines/<id>.json`。
