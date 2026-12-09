# evidence_recorder 快照 + FTP 上传 — 设计文档（短版）

日期：2026-12-04
分支：feat/media-ai-plane
状态：待批准

## 意图

双平面证据链路（evidence_recorder）目前只有视频片段。用户需要：
1. 告警触发的**图片快照**（方案 3：不引入旧 evidence 节点，快照能力收敛进 recorder）；
2. 证据文件（片段+快照）**FTP 上传**。
已确认：只有证据需要上传 → **不新增通用文件上传节点**，FtpUploader 嵌入 recorder。

## 目标 / 非目标

**目标**
- 告警 OCCUR 触发时，从编码包环解码事件时刻画面存 JPEG（自带 OSD，因编码包来自 draw 之后）。
- 快照路径挂回告警包 `extra_data.snapshot_path`（vlm_gate 兼容）+ 补进告警记录 `pre_gate.snapshot`。
- 片段关闭、快照落盘时 enqueue FTP 上传；配置形态沿用旧 evidence 的 `ftp`/`snapshot`。
- 文件名/目录约定与现有证据浏览器解析兼容；retention 覆盖快照目录。

**非目标**
- 不做通用目录监听上传节点；不做逐帧快照（osd_draw.interval 已有定时截屏）；
- 不改旧 evidence_node；不改片段窗口语义（上一批已修）。

## 方案（已选）与排除项

**选定：recorder 内嵌一次性解码 + FtpUploader 复用。**
- 解码：触发时在 ring 中找 ≤ 事件 ts 的最近关键帧，用 libavcodec 一次性解码推进到事件 ts 对应包，取最后帧转 BGR 存 JPEG。每告警一次，非逐帧。
- 上传：复用 `src/nodes/evidence/ftp_uploader.h`（异步队列/重试/TLS/传后删除），recorder 持有实例，`enqueue(片段路径)`/`enqueue(快照路径)`。
- 排除：旧 evidence 节点快照模式（逐帧 ensureCpuBgr 下载，媒体面 CPU 代价）；通用上传节点（无第二生产者，白增监听/去重复杂度）。

## 已定决策

- 快照触发与片段同触发点（OCCUR 去重后）；快照失败不影响片段录制。
- 快照目录 `snapshot.output_dir`（默认 `./evidence/snapshots`，按 pipeline 子目录隔离，同现有 evidenceSubdir 约定）。
- FTP 配置键与旧 evidence 完全一致（server/port/username/password/remote_dir/use_tls/delete_after_upload/max_retry），`ftp.enabled=false` 默认。
- 告警记录合并：快照路径经现有 append-upsert 补 `pre_gate.snapshot`，uid 公式不变。
- 解码失败（环空/无关键帧/解码错误）→ 跳过快照并 LOG_WARN，不中断证据链路。

## 留给实施者

- 一次性解码器封装位置（倾向 utils/ 小工具，TRT 无关，CPU 构建可用）。
- JPEG 质量参数（默认 90）。
- 快照与片段同名时间戳约定细节（对齐 formatEvidenceTimestamp）。

## 验收

1. 双平面 demo 触发告警 → 快照目录出现带 OSD 的 JPEG；告警记录含 `pre_gate.snapshot`；vlm_gate 可取图。
2. 配置 ftp 指向本地测试 FTP → 片段关闭与快照落盘后文件出现在远端；重试/传后删除行为与旧节点一致。
3. 快照关闭时零解码开销（无逐帧 D2H）；片段窗口语义回归测试仍绿。
4. ctest 全绿（新增：快照触发/解码失败跳过/ftp enqueue 单测）；前端证据浏览器可见快照分类。

## 追加决策（2026-12-04，用户选 A：保真）

- **快照保真语义**：快照 = 推流编码帧的忠实解码（事件时刻可恢复时取事件帧，
  否则取告警被处理时刻的最新帧）。告警面板随直播事件流存在/消失，
  **不做面板停留**——不展示过期告警。瞬时告警+冷启动积压的 demo 边界
  情形下快照可能无面板，属正确行为；持续告警的真实场景快照带面板+框。
- **retention 确认**：VideoRollover 每 check_interval_min 扫描
  video_dir + snapshot_dir 两目录，删除超 retention_hours 文件；
  快照目录不受 snapshot.enabled 开关影响（历史快照仍清理）。
- 布局统一：`<output_dir>/video/<pid>` + `<output_dir>/snapshots/<pid>`
  （默认父目录 ./evidence），meta 登记 event/snapshot 两目录。
