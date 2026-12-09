# evidence_recorder 快照 + FTP 上传 — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** evidence_recorder 增加告警触发快照（编码包环一次性解码、自带 OSD）与 FTP 上传（复用 FtpUploader），不新增节点。

**Architecture:** utils/ 新增一次性解码工具（libavcodec 解关键帧→事件帧，sws 转 BGR，cv::imwrite JPEG）；recorder 在 OCCUR 触发点调快照、挂 snapshot_path 回告警包/记录；片段关闭与快照落盘 enqueue FtpUploader；rollover 覆盖快照目录。

**Tech Stack:** C++17 / libavcodec+libswscale / OpenCV imgcodecs / GoogleTest；前端仅 nodeSchema 增字段。

**Spec:** `docs/superpowers/specs/2026-12-04-recorder-snapshot-ftp-design.md`

## Global Constraints

- 快照每告警一次解码，禁止逐帧 D2H/解码；快照失败不得影响片段录制与告警转发。
- uid 公式与告警记录字段不变；snapshot_path 经现有 append-upsert 补 `pre_gate.snapshot`。
- FTP 配置键与旧 evidence 完全一致；默认 `ftp.enabled=false`、`snapshot.enabled=false`。
- 文件名/目录沿用 evidenceSubdir + formatEvidenceTimestamp 约定（证据浏览器可解析）。
- ctest 基线 183 只增不减；前端 tsc/build/全部测试绿。
- 提交不纳入 readme.md 与 models LFS 噪声；逐文件 add。
- 构建：测试 build-check/cpu-final，CUDA 服务端 build/。

## Review Focus

1. 环里无关键帧/空环/解码失败 → 跳过快照且片段与告警链路不受影响（T1/T2 测试）。
2. 快照与片段同触发点但独立成败：快照写盘失败不产生半截告警记录（T2）。
3. FTP 服务器不可达 → 证据本地留存正常、节点不阻塞不崩（T3 测试）。
4. retention 清理覆盖快照目录（T2 断言 rollover 配置）。
5. 快照 JPEG 含 OSD（编码包来自 draw 后）——冒烟人工核对画面有框（T4）。

---

### Task 1: 一次性快照解码工具（utils/）

**Files:**
- Create: `utils/snapshot_decode.h`、`utils/snapshot_decode.cpp`
- Modify: `src/nodes/CMakeLists.txt`（NODES_SOURCES 加 `../../utils/snapshot_decode.cpp`）
- Test: `tests/unit/nodes/test_snapshot_decode.cpp`（+ tests/unit/CMakeLists.txt）

**Interfaces:**
- Produces: `namespace ai_stream::utils { bool snapshotFromEncodedRing(const std::deque<std::shared_ptr<core::EncodedFramePacket>>& ring, int64_t target_ts_ms, const std::string& out_path, int quality, std::string& err); }`
  语义：取 ring 中 ≤ target 的最近关键帧为起点，解码推进到 ≤ target 的最后一个包（若无则起点后第一个包），末帧 sws→BGR24，cv::imwrite JPEG；空环/无关键帧/解码失败返回 false+err。

- [ ] **Step 1: 失败测试**（用 encoded_test_utils.h 的 makeTestEncodedPackets 生成真 H264 包）

```cpp
TEST(SnapshotDecode, WritesJpegAtEventTime) {
    auto pkts = makeTestEncodedPackets((dir/"src.flv").string(), 60);
    std::deque<std::shared_ptr<core::EncodedFramePacket>> ring;
    for (auto& p : pkts) ring.push_back(std::make_shared<core::EncodedFramePacket>(p));
    std::string err;
    ASSERT_TRUE(utils::snapshotFromEncodedRing(ring, 2000, (dir/"snap.jpg").string(), 90, err));
    // JPEG 存在且 cv::imread 可读、尺寸 64x64
}
TEST(SnapshotDecode, EmptyRingFails) { /* 空 ring → false，err 非空 */ }
TEST(SnapshotDecode, NoKeyframeFails) { /* 全部 keyframe=false → false */ }
```

- [ ] **Step 2: RED**（符号不存在）。
- [ ] **Step 3: 实现**：avcodec_find_decoder(codec_id)→alloc context（extradata 附上）→逐包 avcodec_send_packet/receive_frame→末帧 sws_getContext 转 AV_PIX_FMT_BGR24→cv::Mat 包裹→imwrite(out_path, mat, {IMWRITE_JPEG_QUALITY, quality})。资源 RAII/手动释放齐全。
- [ ] **Step 4: GREEN + 全量 ctest**。
- [ ] **Step 5: Commit** `feat(utils): one-shot snapshot decode from encoded packet ring`

### Task 2: recorder 快照集成

**Files:**
- Modify: `src/nodes/evidence/evidence_recorder_node.{h,cpp}`、`web/pipeline-editor/src/schema/nodeSchema.ts`
- Test: `tests/unit/nodes/test_evidence_recorder.cpp`（扩展）

**Interfaces:**
- Consumes: T1 `utils::snapshotFromEncodedRing`。
- Produces: 配置 `snapshot:{enabled,output_dir,quality}`；告警包 OCCUR 事件 `extra_data.snapshot_path`；告警记录 `pre_gate.snapshot`；快照目录纳入 rollover。

- [ ] **Step 1: 失败测试**：
  a) 喂包→告警触发→快照目录出现 `<label>_<ts>.jpg`；下游 META 包 OCCUR 事件带 snapshot_path；AlertStore 记录 pre_gate.snapshot 非空。
  b) snapshot.enabled=false → 无快照、片段照常。
  c) 空环触发告警 → 无快照、不崩、告警记录照常（Review Focus 1/2）。
  d) snapshot.enabled=true 时 rollover 配置含快照目录（Review Focus 4）。
- [ ] **Step 2: RED**。
- [ ] **Step 3: 实现**：configureImpl 解析 snapshot 子对象；onStartup 解析 resolved_snapshot_dir_（evidenceSubdir）+ rollover.snapshot_dir；onAlert 触发分支（dedup 后、startClip 前后均可，须在 record append 之前）调 T1 工具，成功则：路径挂 packet 内 OCCUR 事件 extra_data、buildAlertRecord 的 pre_gate 加 snapshot；失败 LOG_WARN 跳过。文件名 label 用 trigger_name 同片段约定。
- [ ] **Step 4: GREEN + ctest**；schema 增 `snapshot: { type:'object', fields:{enabled:bool,output_dir:path,quality:int} }`。
- [ ] **Step 5: Commit** `feat(evidence): alert-triggered snapshots from encoded ring in recorder`

### Task 3: FTP 上传集成

**Files:**
- Modify: `src/nodes/evidence/evidence_recorder_node.{h,cpp}`、`web/pipeline-editor/src/schema/nodeSchema.ts`
- Test: `tests/unit/nodes/test_evidence_recorder.cpp`（扩展）

**Interfaces:**
- Consumes: `nodes::FtpUploader`（ftp_uploader.h：initialize(FtpConfig)/enqueue(path)/shutdown/setLogContext）。
- Produces: 配置 `ftp:{enabled,server,port,username,password,remote_dir,use_tls,delete_after_upload,max_retry}`（键同旧 evidence）；片段关闭/快照落盘 enqueue。

- [ ] **Step 1: 失败测试**：ftp.enabled=true 指向 127.0.0.1:1（不可达）→ 触发告警+片段关闭后节点正常、本地文件仍在（delete_after_upload=false）、无崩溃（Review Focus 3）；ftp.enabled=false → 无上传线程活动。
- [ ] **Step 2: RED**。
- [ ] **Step 3: 实现**：成员 FtpUploader + enabled；onStartup initialize（setLogContext）；finishClip 成功路径 enqueue(current_path_)（在 clear 前）；快照成功 enqueue；onShutdown shutdown。解析配置键与 evidence_node::setFtpConfig 对齐。
- [ ] **Step 4: GREEN + ctest**；schema 增 ftp object 字段。
- [ ] **Step 5: Commit** `feat(evidence): ftp upload of clips and snapshots via embedded FtpUploader`

### Task 4: 验收

- [ ] **Step 1:** ctest 全绿；CUDA 服务端构建；前端 tsc/build/测试绿；部署 dist。
- [ ] **Step 2:** 双平面 demo 冒烟：触发告警 → 快照 JPEG 存在、**人工核对画面带 OSD 框**（Review Focus 5）、告警记录 pre_gate.snapshot、证据浏览器快照分类可见。
- [ ] **Step 3:** FTP 端到端（可选）：`pip install --user pyftpdlib` 起本地 FTP → 配置指向它 → 片段/快照出现在远端；不可装则记录为人工验收项（失败隔离已单测覆盖）。
- [ ] **Step 4:** 清理冒烟产物；Commit（如有修补）。
