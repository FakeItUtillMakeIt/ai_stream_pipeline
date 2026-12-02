# 媒体面 / AI 面解耦设计（纯 DAG 多输入节点）

- 日期：2026-12-02
- 状态：待评审
- 分支：`feat/media-ai-plane`
- 关联：`2026-12-01-batched-inference-design.md`

## 1. 背景与目标

当前 pipeline 是一条线性 DAG：

```text
decode → preprocess → detect → fusion → tracker → alert → draw → sink
                                                              ├→ evidence
                                                              └→ vlm/report
```

推理节点和 draw/evidence/sink 共享 CPU/GPU、队列和 NVENC 会话。实测结果：

- 只保留 `decode → preprocess → detect` 时，16 路每路约 22~27 FPS，合计约 380~400 FPS；
- 加回 draw/sink/evidence 后，16 路推理被压到每路 4~6 FPS；
- evidence 每路再开一个编码器，sink + evidence 需要 2 个 NVENC 会话/路；
- 本机 RTX 5060 最多 12 个 NVENC 会话，16 路必然有 4 路回退 libx264。

目标不是“让 draw/evidence 少抢一点”，而是把一条 pipeline 拆成**共享解码、资源独立的媒体面和 AI 面**，并让证据复用媒体面的编码包。

## 2. 目标与非目标

### 目标

1. 媒体面（draw/encode/publish/evidence）不等待 AI；AI 慢不影响视频输出。
2. AI 面（sampler/preprocess/detect/track/alert）不被 draw/evidence 反压。
3. evidence 事件片段复用媒体面编码包，不再二次编码。
4. 支持按路角色：
   - `stream`：推流；
   - `analyze`：只分析，不推流/不编码；
   - `record`：不推流，但保存证据；
   - `stream + record`：推流并保存证据。
5. 保持 DAG 节点化：所有数据流仍然是节点和边，包括 overlay。
6. 16 路容量可控：NVENC 会话、显存、CPU 有准入和降级策略。

### 非目标

- 本设计不实现多机/多卡调度；只预留接口。
- 本设计不处理音频。
- 本设计不改变现有告警规则语义。
- 本设计不要求一次性替换旧 graph；旧 `rtmp_sink` / `evidence` 节点继续可用。

### 反目标

- 为了“纯 DAG”把 overlay 做成帧流，导致 draw 等待 AI。
- 为了兼容旧图，让新链路继续在线性 DAG 里串行。
- 让 evidence 再开第二个编码器，继续消耗 NVENC 会话。
- 让媒体面在 AI 掉帧时停住。

## 3. 优先级契约（已选 C）

按路分级 + 全局配额：

- `stream` / `record` 路：视频/证据 deadline 优先；AI 只拿保底 + 剩余容量。
- `analyze` 路：没有视频 deadline，优先使用剩余推理容量。
- 全局按 NVENC 会话、GPU 显存、CPU 配额做准入。
- 当资源不足时：
  1. 先降低 `analyze` 路推理 FPS；
  2. 再降低 `stream` / `record` 路推理 FPS；
  3. 视频本身不因 AI 降级而停；只有编码器/显存/CPU 不足时才降级视频。

## 4. 方案选择

### 方案 A：单进程双平面 + 编码包复用（选中）

```text
decode → tee ─┬→ media: draw → video_encode ─┬→ rtmp_publish
              │                              └→ evidence_recorder
              └→ ai: sampler → preprocess → detect → ... → overlay_publish
                                                   ↓
                                          latest_overlay_merge
                                                   ↓
                                                 draw
```

- 单进程、共享帧、无 IPC 拷贝；
- 编码一次，推流和证据都消费编码包；
- overlay 通过纯 DAG 多输入节点合并；
- 改造成本中等，适合当前代码库。

### 方案 B：进程隔离（未选）

媒体进程 + 推理进程，共享内存/DMA-BUF，cgroup/MPS 隔离。

- 隔离最强，但跨进程帧传递、生命周期、调试成本高；
- 单机 8GB 仍然共享 GPU/NVENC，硬件上限不变；
- 留作多卡/多机阶段。

### 方案 C：静态角色 + 准入控制（作为第一阶段）

保留线性 DAG，先做角色元数据、evidence 懒启动/编码包复用、sampler 前移、NVENC 准入。

- 改动小，可快速落地；
- 但 draw 仍与推理共享资源，不能真正解耦；
- 作为 A 的迁移第一步。

**结论：目标架构选 A；落地顺序按 C → A。**

## 5. 目标架构

### 5.1 总体数据流

```text
媒体面：
src → decode → frame_tee → latest_overlay_merge → draw → video_encode
                                                           ├→ rtmp_publish → RTMP
                                                           └→ evidence_recorder（encoded）

AI 面（支持单路多模型，多分支并行）：
frame_tee → ai_sampler/det1 → preprocess_det1 → detect1 → fusion1 → tracker1 → alert1
                                                                              ├→ overlay_publish(branch=det1)
                                                                              ├→ evidence_recorder（event）
                                                                              └→ evidence（仅快照）→ vlm/report

          → ai_sampler/det2 → preprocess_det2 → detect2 → fusion2 → tracker2 → alert2
                                                                              └→ overlay_publish(branch=det2)

overlay_publish(*) → latest_overlay_merge（overlay 端口，按 stream+branch 保存）
```

说明：

- `frame_tee` 把同一帧同时给媒体面和 AI 面；
- `latest_overlay_merge` 是双输入：媒体帧 + 最新 overlay；
- `alert` 仍然保留，继续驱动快照、VLM、report；
- 旧 `evidence` 节点保留，但关闭视频录制，只做快照；
- `evidence_recorder` 是双输入节点：`encoded`（编码包）+ `event`（告警事件）；
- draw 面板所需的 `alert_result` 随 overlay 一起发布。

- `frame_tee` 把同一帧共享给媒体面和 AI 面；
- `ai_sampler` 在 preprocess 之前按目标 FPS 丢帧；
- `latest_overlay_merge` 是纯 DAG 双输入节点，把最新 overlay 附到媒体帧；
- `video_encode` 只编码，不 mux；
- `rtmp_publish` 和 `evidence_recorder` 都是编码包的下游。

### 5.2 纯 DAG 多输入节点

当前节点只有单一输入队列。新增端口化输入：

```cpp
// 兼容旧节点
virtual void pushData(std::shared_ptr<BasePacket> packet);          // 默认端口 "in"
// 新节点
virtual void pushData(const std::string& port,
                      std::shared_ptr<BasePacket> packet);          // 端口化
```

- 边配置新增可选 `to_port`：
  ```json
  {"from":"overlay_publish","to":"latest_overlay_merge","to_port":"overlay"}
  {"from":"frame_tee","to":"latest_overlay_merge","to_port":"frame"}
  ```
- 缺省 `to_port="in"`，旧图不变。
- 节点声明输入端口、每个端口的队列容量/丢弃策略。
- 新增 `MultiInputQueuedNode` 基类：
  - 每个端口一个 `BoundedQueue`；
  - worker 优先处理 frame 端口，非阻塞 drain overlay 端口；
  - 所有端口收到 `STREAM_END` 后停止，或超时兜底；
  - 指标按端口记录 processed/dropped。
- 图编辑器增加端口标签和校验。

### 5.3 `latest_overlay_merge` 语义

输入：

- `frame`：`VideoFramePacket` / `InferenceResultPacket`（媒体帧，每帧）
- `overlay`：`InferenceResultPacket`（AI 结果，可能低于帧率；可来自多条模型分支）

状态：

```text
per (stream_id, branch_id):
  latest_overlay: detections/tracks/relations/alert_result
  overlay_ts_ms
```

`branch_id` 来自 `overlay_publish` 配置（如 `det1`、`det2`）。  
同一个 `overlay` 端口可以接多条模型分支的 `overlay_publish` 边；merge 按 `(stream_id, branch_id)` 分别保存最新值。

处理：

1. overlay 端口收到包：更新对应 `(stream_id, branch_id)` 的最新值，不产生输出；
2. frame 端口收到包：
   - 对每个 branch，若 `now - overlay_ts_ms <= overlay_ttl_ms`，把该 branch 的结果加入输出；
   - 过期的 branch 跳过（或标记 stale）；
   - 立即输出。
3. overlay 队列容量建议 `1`，`drop_oldest`；frame 队列容量 `4~8`。
4. draw 可通过 `draw_branches` 过滤要绘制的分支；默认绘制全部。

输出：`InferenceResultPacket`，包含 `source_frame` + 合并后的 overlay（各分支 detections/relations/alert_result），供 draw 使用。

### 5.4 节点清单

| 节点 | 职责 |
|---|---|
| `frame_tee` | decode 后分媒体/AI；两个下游独立队列策略 |
| `ai_sampler` | 在 preprocess 前按角色目标 FPS 丢帧 |
| `overlay_publish` | 把 AI 结果发布到 overlay 端口 |
| `latest_overlay_merge` | 双输入；按 stream 保存最新 overlay 并附着到媒体帧 |
| `video_encode` | 只编码；输出 `ENCODED_FRAME` 包 |
| `rtmp_publish` | 消费编码包，FLV/RTMP 输出 |
| `evidence_recorder` | 双输入：`encoded` 编码包 + `event` 告警事件；写事件片段 MP4 |
| `file_mux` | 可选；消费编码包，连续 MP4 |
| `evidence`（旧） | 保留；只做快照，视频录制关闭 |

### 5.5 包类型

新增：

```cpp
enum class PacketType : uint8_t {
    ...
    ENCODED_FRAME,   // 编码后的 H.264/H.265 包
};
```

`ENCODED_FRAME` 携带：

- `codec`、`extradata`（SPS/PPS）
- `pts`、`dts`、`keyframe`
- `payload`（AnnexB 或 AVCC，按 muxer 约定）
- `stream_id`、`timestamp_ms`

overlay 继续使用 `META_DATA` / `InferenceResultPacket`，不新增类型。

### 5.6 编码与证据

#### 编码一次

```text
draw → video_encode ─┬→ rtmp_publish
                     └→ evidence_recorder
```

- `video_encode` 使用 HAL `IVideoEncoder`，输出编码包；
- `rtmp_publish` 只做 FLV mux + RTMP；
- `evidence_recorder` 只做 MP4 mux + 事件逻辑；
- 每路最多 1 个编码器。

#### 事件片段（已选 A：与推流完全一致）

- 编码器常驻，持续输出 `ENCODED_FRAME`；
- `evidence_recorder` 维护每路编码包 ring：
  - 默认保留 `max(pre_roll, 2*GOP)`，建议 5~8 秒；
  - 记录 keyframe 标记；
- 事件触发：
  - 从 ring 中找 `event_ts - pre_roll` 之前最近的 IDR；
  - 写 SPS/PPS + pre-roll 包；
  - 持续追加 post-roll 包；
  - post-roll 结束后关闭 MP4。
- 重叠事件：
  - 同一路在 post-roll 内再次触发，延长当前片段；
  - 超出 post-roll 后触发新片段。
- 证据分辨率/码率/OSD 与推流完全一致，因此不需要第二次编码。

#### 告警事件与现有消费者

- `alert` 保持现状，继续产生告警结果；
- 分支：
  - `alert → overlay_publish`：让 draw 面板看到最新告警；
  - `alert → evidence_recorder(event)`：触发事件片段；
  - `alert → evidence（旧，video.enabled=false）→ vlm_gate/report`：保留快照、VLM、上报；
- `evidence_recorder` 是双输入节点：
  - `encoded` 端口：`ENCODED_FRAME` 编码包；
  - `event` 端口：`InferenceResultPacket`（含 `alert_result`）。
- 时间对齐使用 **源帧的 `timestamp_ms`**：
  - `ENCODED_FRAME.timestamp_ms` 从输入帧复制；
  - `alert_result` 继承同一帧的 `timestamp_ms`；
  - 编码包 ring 用 `timestamp_ms` 定位事件位置；
  - MP4 muxer 用 `pts/dts` 写文件时间轴。
- 多事件并发：
  - 每路一个 recorder；
  - 同一路的事件在 post-roll 内合并；
  - 不同路互不影响。

#### 16 路证据的编码器预算

- `stream` 或 `record` 每路需要 1 个编码器；
- 16 路 record = 16 个编码会话；
- 本机 12 个 NVENC：12 路硬编 + 4 路 libx264；
- 4 路软编使用：
  - `preset=ultrafast`
  - `tune=zerolatency`
  - `threads=2`
  - 720p25 或更低；
- 准入时按角色优先级选择哪 4 路降级：优先 `record-only` 路，其次低优先级 `stream` 路；
- 如果 CPU/显存仍不足，拒绝新路，不做无限降级。

### 5.7 角色与调度

pipeline 元数据：

```json
{
  "role": "stream | analyze | record | stream_record",
  "stream": true,
  "evidence": "off | event"
}
```

调度规则：

1. 统计 `video_routes = stream || record`；
2. 预留每路 AI 保底 `video_ai_min_fps`（默认 4，可配 1~6）；
3. 剩余 worker 容量按权重分给 `analyze` 路；
4. 容量不足时先降 `analyze`，再降 `video` 的 AI 保底；
5. 视频 deadline 与 AI target 解耦，AI 降频不改变媒体面帧率。

单路多模型：

- 每条模型分支有独立的 `branch_id`、`worker_key` 和 `branch_weight`（默认 1）；
- 路级 AI 预算先按 branch_weight 分摊到各分支；
- 每个分支的 `ai_sampler` 使用自己的目标 FPS；
- 不同模型可能落在不同 worker，剩余容量按 worker 分别计算，不假设全局共享；
- 若某分支关闭，其预算按权重回补给同路其他分支。

`ai_sampler` 使用同一 scheduler 目标；detection 节点在新图中不再做时间门控，避免双重丢帧。旧图保留 detection 节点门控。

### 5.8 准入与降级

启动前检查：

- NVENC 会话：
  - `required_encoders = count(stream || record)`；
  - `>12` 时标记 overflow 路；
- GPU 显存：预留模型 + 编码器 + 队列；
- CPU：按软编路数和分辨率估算；
- 队列/帧缓冲：每路媒体队列 4~8，AI 队列 4，overlay 队列 1。

运行时准入（v1 决策）：

- 进程内维护 `EncoderBudget`，在 `video_encode` 启动时申请；
- 有硬件会话则硬编，否则按 CPU 预算分配软编；
- 软编预算也不足时拒绝该路启动，不做无上限降级；
- **v1 不做运行中抢占/迁移**：已启动的编码器不因为新路启动而被换掉；
- 角色和优先级在启动时确定，运行中修改角色不做热迁移；
- 同优先级按启动顺序分配；
- 需要抢占/迁移时作为 v2 的运行时资源管理器再设计。

降级顺序：

1. overflow 路软编；
2. 降低软编分辨率/帧率；
3. 降低 `analyze` 路推理；
4. 拒绝新路。

### 5.9 失败处理

- AI 面异常：媒体面继续输出，overlay 过期后不画框；
- draw 变慢：v1 不做逐帧 deadline bypass，媒体 FPS 会下降；AI 面不受影响；draw 异常/失败时直通未绘制帧，媒体面继续；
- `video_encode` 失败：该路媒体面停止并告警，不影响其他路；
- `rtmp_publish` 断开：不影响 `evidence_recorder`；
- `evidence_recorder` 磁盘满/写失败：停止该路证据，保留直播；
- overlay 队列满：丢最旧，不阻塞 frame；
- frame 队列满：丢最旧，媒体面保持低延迟。

## 6. 场景

### 6.1 部分推流、部分只分析

```text
stream 路：decode → tee → draw → encode → rtmp
                         └→ ai_sampler → detect → overlay
analyze 路：decode → ai_sampler → detect → overlay（无 draw/encode）
```

- `analyze` 路不占 NVENC；
- scheduler 先保证 `stream` 路的 AI 保底，剩余容量给 `analyze`；
- `analyze` 路可跑更高推理 FPS，具体由剩余容量决定。

### 6.2 全部保存证据、不推流

```text
record 路：decode → tee → draw → video_encode → evidence_recorder
                         └→ ai_sampler → detect → overlay
```

- 与推流路共用同一套媒体面节点；
- 只是没有 `rtmp_publish`；
- 证据与“如果推流”完全一致（分辨率/码率/OSD）；
- 16 路仍然受 12 NVENC 限制，4 路软编或第二张 GPU。

### 6.3 推流 + 证据

```text
draw → video_encode ─┬→ rtmp_publish
                     └→ evidence_recorder
```

- 编码一次，两个下游；
- 证据不增加 NVENC 会话。

## 7. 迁移阶段

### 阶段 1：编码拆分与证据复用（最高优先）

这一阶段就要把编码和推流拆开，否则 evidence 仍然会开第二个编码器，拿不到 NVENC 收益：

- 新增 `ENCODED_FRAME`；
- `rtmp_sink` 拆成 `video_encode` + `rtmp_publish`；
- 新增 `evidence_recorder`（`encoded` + `event` 双输入）；
- 编码包 ring + 关键帧对齐 + 事件片段 MP4；
- 旧 `evidence` 节点关闭视频，只保留快照/VLM/report；
- 旧 `rtmp_sink` 保留兼容，新图使用拆分节点；
- 角色元数据和 NVENC 准入可以同时在这一阶段落最小版本。

### 阶段 2：AI 采样前移

- 新增 `ai_sampler`；
- 放在 `preprocess` 之前；
- 新图中 detection 不再做时间门控；
- 旧图保留 detection 门控。

### 阶段 3：多输入框架与 overlay

- 端口化 `pushData`；
- `MultiInputQueuedNode`；
- `latest_overlay_merge`；
- `overlay_publish`；
- 图编辑器端口标签；
- 单测和回放。

### 阶段 4：双平面与角色调度

- `frame_tee`；
- draw 改为消费 merge 输出；
- 媒体面/AI 面队列隔离；
- 角色化 scheduler；
- 混合场景；
- 16 路准入/降级；
- 指标和大屏展示。

### 阶段 5：容量验证

- 16 路只分析；
- 8 推流 + 8 分析；
- 16 路只证据；
- 12 推流 + 4 分析；
- 故障注入和长时间稳定性。

## 8. 测试与验收

### 单元

- 端口化 `pushData` 兼容旧节点；
- `latest_overlay_merge` 的 TTL、无 overlay、乱序、STREAM_END；
- 编码包 ring 的关键帧对齐；
- 事件重叠/延长/新片段；
- 角色 scheduler 的保底和剩余分配；
- 准入的 NVENC 预算。

### 集成

| 场景 | 验收 |
|---|---|
| 16 路只分析 | 每路 ≥20 FPS，无媒体面 |
| 8 路推流 + 8 路分析 | 推流 ≥20 FPS；分析用剩余容量；AI 降频不影响推流 |
| 16 路只证据 | 每路 ≥20 FPS 编码；12 硬 + 4 软；证据可播放 |
| 12 路推流 + 4 路分析 | 推流稳定；分析有剩余则跑 |
| draw 注入延迟 | AI 继续；draw 成为瓶颈时推流/证据 FPS 会下降（v1 不做逐帧 bypass） |
| evidence 注入磁盘慢 | 直播不降；证据降级/丢弃 |
| NVENC 会话耗尽 | 自动软编/拒绝准入，不崩 |

### 证据正确性

- 片段开头是关键帧；
- pre-roll 覆盖配置时长（允许从最近 IDR 开始）；
- post-roll 完整；
- 分辨率/码率/OSD 与推流一致；
- MP4 可被 ffprobe/播放器正常读取。

## 9. 风险与待定

### 风险

- 多输入节点框架改动大，需保证旧节点零回归；
- STREAM_END 在多端口下的生命周期；
- 编码包 ring 的内存和关键帧对齐；
- 4 路软编在 16 路场景下的 CPU 峰值；
- 图编辑器端口/角色配置的 UX 复杂度；
- overlay 过期时画面无框，需要明确产品行为。

### 已确认决策

- **单路多模型**：v1 必须支持；overlay 按 `(stream_id, branch_id)` 存储，`ai_sampler` 按分支配置，scheduler 预算按 worker 计算（见 5.3 / 5.7）。
- **运行中抢占/迁移**：v1 采用静态准入，不做抢占、迁移或角色热切换；`EncoderBudget` 接口预留 v2 扩展点。
- **告警消费者**：保留现有 `alert` / `evidence` 快照 / `vlm_gate` / `report`；旧 `evidence` 关闭视频，只做快照。
- **draw 慢**：v1 不做逐帧 bypass；draw 成为瓶颈时媒体 FPS 下降，AI 不受影响。
- **第一阶段范围**：编码/推流拆分、`ENCODED_FRAME`、`evidence_recorder` 编码包 ring 提前到阶段 1。
- **证据模式**：事件片段，与推流分辨率/码率/OSD 完全一致；连续录像 `file_mux` 不在 v1 范围。
- **证据 ring**：默认 8 秒，关键帧对齐。
- **软编降级**：libx264 `ultrafast + zerolatency + threads=2`，720p25；具体档位由实现按 CPU 预算微调。

### 实现时可调（不改变架构）

- `video_ai_min_fps` 默认 4（可配 1~6）；
- 软编路的具体分辨率/帧率档位；
- overlay TTL（建议 1~2 秒）；
- 队列容量（媒体 4~8、AI 4、overlay 1）。

## 10. 附录：实测数据

### 纯推理（16 路）

- 节点：`file_source → ffmpeg_decode → resize_normalize → detection_infer`
- 每路：`22~27 FPS`
- 合计：`377~396 FPS`
- 平均 batch：`4.3~4.6`
- 推理耗时：`约 11ms/batch`
- GPU：`52~59%`
- 显存：`约 4.4GB`
- CPU：`166~183%`

### 完整链路（16 路，仅 YOLO，关闭 evidence 视频）

- sink：`22~28 FPS`
- YOLO：每路 `4~5 FPS`
- GPU：`43~51%`
- 显存：`6.1~6.4GB`
- CPU：`260~470%`
- NVENC：12 路硬编 + 4 路 libx264

### 结论

模型推理本身可以吃下 16 路 25 FPS；完整链路的瓶颈是编码/推流/绘制与推理的资源竞争，以及 NVENC 会话上限。A 架构通过媒体/AI 分面和编码包复用解决这两个问题。
