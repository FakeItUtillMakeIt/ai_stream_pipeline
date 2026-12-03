# Web UI 全站大屏化 + 双平面运行态 — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 6 个 Web 视图彻底重写为统一暗色大屏风格，并完整呈现双平面运行态（媒体/AI FPS、调度 role、硬件编码预算、事件片段证据）。

**Architecture:** 后端做三处只增不改的可观测化（encoder 预算快照、metrics 节点 type、evidence 目录分类 + 告警↔片段关联，全部复用既有机制）；前端删除明暗双主题，把 wall.css 调色板提升为全站唯一 token 集，样式按域拆文件，各视图按大屏面板语言重写组件级样式并接入新的运行态数据。

**Tech Stack:** C++17 / GoogleTest（tests/unit/{core,nodes}）；React 18 + react-flow + 手写 CSS（无组件库）；验证 = ctest（build-check/cpu-final）+ tsc/vite/vitest-free node 测试。

**Spec:** `docs/superpowers/specs/2026-12-03-web-unified-wall-ui-design.md`

## Global Constraints

- API 只增字段，不改既有字段语义/路径（spec §2、§4）。
- 不新增 npm 依赖、不引入 UI 框架（spec 非目标）。
- 整站固定暗色大屏风；明色主题与切换彻底删除（spec §2）。
- 后端改动不得破坏现有 166 项 ctest（只增不减）（spec §6）。
- 前端每任务后 `npx tsc --noEmit`、`npm run build`、`npm run test:unit` 必须全绿。
- 提交粒度=任务；`models/yolov8n/*` 与 `readme.md` 的用户改动不纳入任何提交。
- 硬件编码面板命名统一"硬件编码会话"，不出现 "NVENC" 字样（spec §4.1）。
- 本机构建目录：C++ 测试用 `build-check/cpu-final`（BUILD_TESTS=ON, WITH_CUDA=OFF），CUDA 服务端用 `build/`；前端 `web/pipeline-editor`。

## Review Focus

（每条在对应任务里有测试/验收步骤钉住）

1. 同类型告警密集连发时，片段必须贴到它自己触发的那条记录（按 uid upsert，不按时间猜）— Task 3。
2. `evidence_recorder` 自定义 `output_dir`（不含 evidence_event 字样）时目录分类仍是 `event` — Task 4。
3. 预算 `limit<=0`（不限模式）时面板显示"不限"、每路徽标仍三态正确 — Task 1/7。
4. 旧告警记录没有 `event_clip`、或片段已被 retention 清掉 → 前端显示占位不白屏 — Task 9。
5. 纯分析管线（无 rtmp_sink 节点）媒体 FPS 显示"—"而不是 0 — Task 6/8。

---

### Task 1: EncoderBudget 可观测化（后端）

**Files:**
- Modify: `include/ai_stream/core/encoder_budget.h`
- Modify: `src/core/encoder_budget.cpp`
- Modify: `src/nodes/sink/rtmp_sink.cpp:113-121`（acquire 失败分支）
- Modify: `src/http/api_server.cpp`（handleMetrics，`j["inference"]["batch_workers"]` 同处）
- Test: `tests/unit/core/test_encoder_budget.cpp`（扩展）

**Interfaces:**
- Produces: `EncoderBudget::recordFallback(const std::string&)`、`clearPipeline(const std::string&)`（release 内部调用即可，对外同名）、`nlohmann::json snapshotJson() const` → `{ "hw_used": int, "hw_limit": int, "unlimited": bool, "hw_pipelines": [string...], "fallback_pipelines": [string...] }`；`/api/v1/metrics` 顶层新增 `encoder` 对象（同 schema）。

- [ ] **Step 1: 写失败测试**（test_encoder_budget.cpp 追加）

```cpp
TEST(EncoderBudget, SnapshotTracksLeasesAndFallbacks) {
    auto& b = EncoderBudget::instance();
    b.resetForTest(2);
    ASSERT_TRUE(b.acquire("p1"));            // p1 拿到租约
    EXPECT_FALSE(b.acquire("p2"));           // 超限，p2 拿不到
    b.recordFallback("p2");                  // p2 降级 libx264
    json s = b.snapshotJson();
    EXPECT_EQ(s["hw_used"].get<int>(), 1);
    EXPECT_EQ(s["hw_limit"].get<int>(), 2);
    EXPECT_FALSE(s["unlimited"].get<bool>());
    EXPECT_EQ(s["hw_pipelines"], json::array({"p1"}));
    EXPECT_EQ(s["fallback_pipelines"], json::array({"p2"}));
    b.release("p1");                         // release 同时清该 pipeline 的 fallback 记录
    s = b.snapshotJson();
    EXPECT_EQ(s["hw_used"].get<int>(), 0);
    EXPECT_TRUE(s["fallback_pipelines"].empty());
}
TEST(EncoderBudget, SnapshotUnlimited) {
    EncoderBudget::instance().resetForTest(0);
    EXPECT_TRUE(EncoderBudget::instance().snapshotJson()["unlimited"].get<bool>());
    EXPECT_TRUE(EncoderBudget::instance().acquire("anything"));  // 不限模式恒成功
}
```

- [ ] **Step 2: 跑测试确认失败** — `cd build-check/cpu-final && cmake --build . --target test_core -j && ./tests/unit/test_core --gtest_filter='EncoderBudget*'`，Expected: 编译失败（无 snapshotJson）。
- [ ] **Step 3: 实现**。头文件加 `void recordFallback(const std::string&); nlohmann::json snapshotJson() const;` 与成员 `std::set<std::string> fallback_;`（fallback_ 用 mutex_ 保护；`release()` 中 `fallback_.erase(pipeline_id)`；acquire 成功时 `fallback_.erase`）。unlimited = `limit_ <= 0`。实现放 encoder_budget.cpp（nlohmann 已在 include 路径）。
- [ ] **Step 4: rtmp_sink 挂点**。`src/nodes/sink/rtmp_sink.cpp:117` 现有 LOG_WARN 后加 `core::EncoderBudget::instance().recordFallback(pipelineId());`。
- [ ] **Step 5: api_server 输出**。handleMetrics 的 try 块内 `j["encoder"] = core::EncoderBudget::instance().snapshotJson();`（include encoder_budget.h）。
- [ ] **Step 6: 测试通过 + 全量 ctest** — `cmake --build . -j && ctest -j4`，Expected: 166 全绿 + 新用例。
- [ ] **Step 7: CUDA 服务端编译 + 运行时冒烟** — `cd build && cmake --build . --target ai_stream_server -j`；重启后 `curl -s -H "Authorization: Bearer yanfa" :8080/api/v1/metrics | jq .encoder` 断言字段齐全。
- [ ] **Step 8: Commit** `feat(encoder): expose encoder budget snapshot in metrics`

### Task 2: metrics 节点补 type（后端）

**Files:**
- Modify: `include/ai_stream/core/node.h`（Node 加 `type_` 成员 + `setType/getType`）
- Modify: `src/core/pipeline_manager.cpp:92` 附近（`node->setName(id)` 处）
- Modify: `include/ai_stream/core/metrics.h` + `src/core/metrics.cpp`
- Modify: `src/http/api_server.cpp`（handleMetricsPipeline nodes_json）
- Test: `tests/unit/core/test_metrics.cpp`（扩展）

**Interfaces:**
- Consumes: pipeline_manager 建节点时已有的 `type` 字符串（pipeline_manager.cpp:53）。
- Produces: `MetricsCollector::setNodeType(const std::string& pipeline_id, const std::string& node_name, const std::string& type)`；`NodeMetrics.node_type`；全局 metrics `pipelines{}.*[].type` 与按管线 metrics `nodes[].type` 输出 `{"type": "<rtmp_sink|detection_infer|...>", ...}`；未知/未注册时 type 为 `""`（消费方按缺省处理，Review Focus 5/6）。

- [ ] **Step 1: 写失败测试**（test_metrics.cpp）

```cpp
TEST(Metrics, NodeTypeAttached) {
    auto& mc = MetricsCollector::instance();
    mc.reset();  // 若无 reset 则用唯一 pipeline_id 隔离
    mc.setNodeType("t2pipe", "sink1", "rtmp_sink");
    mc.record("t2pipe", "sink1", 3);
    auto m = mc.getNodeMetrics("t2pipe", "sink1");
    EXPECT_EQ(m.node_type, "rtmp_sink");
}
```

- [ ] **Step 2: 编译失败确认**。
- [ ] **Step 3: 实现**。NodeMetrics 加 `std::string node_type;`；setNodeType 找到 key 就填、找不到就插入仅含 type 的条目（不影响 total_packets=0 的既有输出路径，min/max 哨兵逻辑保持）；`metrics.cpp formatJson` 的 per-node 对象与 api_server `handleMetricsPipeline` 的 `nodes_json.push_back` 各加 `{"type", m.node_type}`。
- [ ] **Step 4: pipeline_manager 接线**。`node->setName(id)` 之后：`node->setType(type); core::MetricsCollector::instance().setNodeType(pipeline_id, id, type);`（pipeline_id 在该函数内已有；确认变量名）。
- [ ] **Step 5: 全量 ctest 绿**（166 + 新用例）。
- [ ] **Step 6: CUDA 服务端 + 冒烟**：重启起 `media_ai_demo`，`curl :8080/api/v1/metrics -d '{"id":"media_ai_demo"}'` 断言每节点带 `type`，且 `sink1 → "rtmp_sink"`。
- [ ] **Step 7: Commit** `feat(metrics): report node type for sink identification`

### Task 3: evidence_recorder 落告警记录 + 回填 event_clip（后端）

**Files:**
- Modify: `src/nodes/evidence/evidence_recorder_node.cpp` / `.h`
- Test: `tests/unit/nodes/test_evidence_recorder.cpp`（扩展）

**Interfaces:**
- Consumes: `core::AlertStore::makeUid(pipeline, alert_id, alert_type, detect_ms)`、`AlertStore::append(json)`（同 uid merge_patch 持久化，含 JSONL 追写）。
- Produces: 告警记录新增字段 `event_clip` = 片段相对路径（相对服务端 CWD，如 `evidence_event/media_ai_demo/person_intrusion_2026…_181.mp4`）；触发时若记录不存在则 recorder 自建最小记录 `{uid, pipeline, ts(墙钟), type(alert_type_name), level(level_name), description, pre_gate:{triggered:true, alert_name}}`（与 evidence_node 同 uid 公式，双写自动合并，不产生重复记录）。

- [ ] **Step 1: 写失败测试**（test_evidence_recorder.cpp；AlertStore 用临时 state_dir init）

```cpp
TEST(EvidenceRecorder, ClipsLinkToAlertRecordByUid) {
    // 1) 送入带 OCCUR alert_event 的 InferenceResultPacket（alert_id="a7",
    //    detect_ms=1000, type_name="person_intrusion"）→ 触发 startClip
    // 2) 灌若干 EncodedFramePacket 后送停止条件（post-roll 超时/stop）→ finishClip
    // 3) 断言 AlertStore::query 首条记录 uid ==
    //    makeUid(pid, "a7", type_int, 1000)，且 ["event_clip"] 以 .mp4 结尾，
    //    pre_gate.triggered == true
}
TEST(EvidenceRecorder, DedupAlertReplaysNoDuplicateRecord) {
    // 同一 (alert_id, detect_ms) 连续 replay 两次 → query total == 1
}
```

（Review Focus 1：第二条测试钉住"重复回放不产生第二条记录、片段不会贴错"。）

- [ ] **Step 2: 确认失败**（断言 event_clip 不存在）。
- [ ] **Step 3: 实现**。`onAlert` 触发路径（现有 dedup 之后、startClip 前后）为每个 OCCUR 事件 append 最小记录并把 `uid` 压入 `clip_uids_`（startClip 清空、finishClip 成功路径逐个 `append({{"uid", u}, {"event_clip", rel}})`，rel 由 `current_path_` 转相对 CWD：`fs::relative`）。记录字段与 makeUid 参数直接取自 `event`（对照 evidence_node.cpp:240-255 的构造，包括 `ts` 用墙钟 `utils::TimeUtil::currentTimeMs()`）。clip_failed_/未写完路径不回填。
- [ ] **Step 4: 全量 ctest 绿**。
- [ ] **Step 5: 端到端冒烟**：CUDA server 起 demo，等告警触发，`curl :8080/api/v1/alerts?pipeline=media_ai_demo | jq '.[0].event_clip'` 非空，且 `curl -o /dev/null -w '%{http_code}' ":8080/api/v1/alerts/file?path=<event_clip>&t=yanfa"` == 200。
- [ ] **Step 6: Commit** `feat(evidence): persist alert records with event_clip links from recorder`

### Task 4: evidence 目录分类 dir_kind（后端）

**Files:**
- Modify: `src/http/api_server.cpp`（meta_ evidence_dirs 收集处 ~495-530；pipeline/status 与 evidence/list 响应）
- Test: `tests/unit/nodes/test_evidence_recorder.cpp` 或新增 `tests/unit/test_evidence_dirs.*`（api_server 若不可单测，则冒烟脚本验收）

**Interfaces:**
- Produces: `/api/v1/pipeline/status`（list 同步）响应新增 `evidence_dir_kinds: string[]`，与既有 `evidence_dirs[]` 下标对齐，取值 `"snapshot" | "video" | "event"`；`/api/v1/evidence/list` 响应新增顶层 `"dir_kind"` 与每个 `files[].category`（同值）。既有 `evidence_dirs`/`kind` 字段语义不变。

- [ ] **Step 1: 收集处打标**。api_server.cpp 中 `addDir` lambda 改为 `addDir(const json& sub, const char* kind)`：`evidence.video → "video"`、`evidence.snapshot → "snapshot"`、`evidence_recorder.output_dir → "event"`；meta 结构加 `std::vector<std::string> evidence_dir_kinds;`。
- [ ] **Step 2: 输出接线**。status/list JSON 加 `evidence_dir_kinds`；`handleEvidenceList` 加 `resp["dir_kind"]` 与 `f["category"] = dir_kind`。
- [ ] **Step 3: 冒烟（含 Review Focus 2）**：给一个 pipeline 的 evidence_recorder 配 `output_dir: "/tmp/opencode/custom_ev"` 起服务，curl status 断言该目录 kind == "event"（不因路径名丢失分类）。
- [ ] **Step 4: ctest 全绿（无回归）+ Commit** `feat(api): classify evidence dirs (snapshot/video/event)`

### Task 5: 全站 token 化 + 外壳/登录大屏化重写（前端）

**Files:**
- Create: `web/pipeline-editor/src/styles/theme.css`、`styles/shell.css`、`styles/login.css`
- Rewrite: `web/pipeline-editor/src/styles.css`（仅保留仍被引用的编辑器/视图类，逐步迁走；本任务后只剩编辑器/告警/预览/实施台旧类）
- Move+Trim: `web/pipeline-editor/src/components/wall.css`（删 `--wall-*` 定义，改引全局 token；布局类保留，Task 7 继续改）
- Modify: `src/main.tsx`（按序 import styles）、`src/App.tsx:90,109,515-613`（删 theme state/localStorage/toggle/`colorMode={theme}`→固定暗色、类名 `app theme-*`→`app`）、`components/GlobalNav.tsx`、`components/LoginView.tsx`

**Interfaces:**
- Produces: 全局 CSS 变量集（Task 6-10 直接引用，名称固定）：
  `--bg --bg-2 --panel --panel-2 --line --line-strong --text --text-dim --muted --cyan --blue --ok --warn --danger --topbar --log-bg --log-fg --glow`（值取 wall.css 现调色板：`--bg:#040d19; --panel:rgba(7,22,42,.9); --line:rgba(42,154,255,.28); --cyan:#27d6ff; --blue:#3b8cff; --text:#dceeff; --muted:#7d9fbe; --danger:#ff5364; --warn:#ffc857; --ok:#2ee58a;` 等），加通用组件类 `.panel/.panel-head/.stat/.bar/.chip/.badge` 与全站背景（网格 + 顶部径向辉光）。
- Produces: `theme-dark` 类不再存在；`.app` 即暗色。

- [ ] **Step 1: 建 theme.css**：上述变量 + body 背景 + 滚动条深色 + `.panel/.stat/.bar/.chip` 组件类（面板=渐变深底+1px 蓝线+内微光+标题条，样式基准从 wall-panel/wall-progress 提取通用化）。
- [ ] **Step 2: 迁移与删除**：`main.tsx` 顺序引入 styles；styles.css 删 `:root,.theme-light` 与 `.theme-dark` 两份调色块，把其中被广泛引用的类（topbar/btn/input/table/log…）在 shell.css 里按大屏语言重写（允许改类名，同文件内调用方同步改）；App.tsx 删主题四处（90 state、109 localStorage.setItem 与对应 load、599 toggle 按钮、613 `colorMode={theme}` 改为不传/常量），全局 `app theme-${theme}` → `app`。
- [ ] **Step 3: GlobalNav 重写**为 wall-top 语言（左标题+呼吸点、中导航按钮 `.chip` 化、右角色徽标）；LoginView 重写为居中 `.panel` + 辉光边框。
- [ ] **Step 4: 清理 wall.css 变量定义**（`--wall-*` 全删，引用点替换为全局同名变量；无对应者就近新增全局 token）。
- [ ] **Step 5: 验证** — `cd web/pipeline-editor && npx tsc --noEmit && npm run build && npm run test:unit` 全绿；起服务人工检查导航/登录/大屏外壳无浅灰残留：`grep -c "theme-light\|theme-dark" src/styles.css src/App.tsx` 应为 0。
- [ ] **Step 6: Commit** `feat(web): global wall-theme tokens, rewrite shell/nav/login, drop light theme`

### Task 6: 运行态数据层 useRuntimeStats（前端）

**Files:**
- Create: `web/pipeline-editor/src/hooks/useRuntimeStats.ts`
- Modify: `web/pipeline-editor/src/api/client.ts`（类型补充）

**Interfaces:**
- Consumes: `/api/v1/metrics` 全局（`system`、`pipelines{}`（Task 2 后节点带 `type`）、`inference.nodes[]`、`inference.batch_workers[]`、`encoder{}`（Task 1））。
- Produces:

```ts
export interface EncoderState { hw_used:number; hw_limit:number; unlimited:boolean;
  hw_pipelines:string[]; fallback_pipelines:string[]; }
export type EncoderBadge = 'hw'|'soft-fallback'|'soft'|'unknown';
export interface PipelineRuntime {
  mediaFps?: number;                 // type==='rtmp_sink' 节点 fps；无 sink 则 undefined
  ai: { node:string; role:string; targetFps:number; actualFps:number; skipFps:number }[];
  encoder: EncoderBadge;
}
export function useRuntimeStats(s: ApiSettings, intervalMs = 2000):
  { encoder?: EncoderState; pipelines: Record<string, PipelineRuntime>;
    inferNodes: any[]; batchWorkers: any[]; system?: any }
```

单实例轮询（模块级共享，多组件复用同一 Promise 快照）；`encoder.badge` 三态判定函数 `deriveEncoderBadge(id, enc): EncoderBadge` 单独导出（供 ImplConsole/WallView 用；running 且 ∈hw_pipelines→'hw'；∈fallback_pipelines→'soft-fallback'；运行但都不在→'soft'；未运行→'unknown'）。

- [ ] **Step 1: client.ts 补类型** + metrics 返回类型化。
- [ ] **Step 2: 实现 hook**（无测试框架，逻辑纯函数 `deriveEncoderBadge`/`pickSinkFps`（Review Focus 5：无 sink → undefined）写在文件内并导出）。
- [ ] **Step 3: 验证**：`tsc --noEmit`、`npm run build`、`node -e` 冒烟 fetch 映射到类型（起本地服务 curl 一次对照字段名）。
- [ ] **Step 4: Commit** `feat(web): shared runtime stats hook (encoder + per-pipeline fps)`

### Task 7: WallView 大屏增强（前端）

**Files:**
- Modify: `web/pipeline-editor/src/components/WallView.tsx`、`components/wall.css`
- Consumes: `useRuntimeStats`（Task 6）

- [ ] **Step 1: 接数据**：组件内 api.metrics 轮询替换为 `useRuntimeStats`；每路管线行加媒体/AI 双 bar（媒体=蓝 `--blue`、AI=青 `--cyan`；AI 行用 `ai[]` 的 target/actual 聚合）。
- [ ] **Step 2: 「硬件编码会话」区块**：x/limit 分段格（每格一路 hw lease）、`fallback_pipelines` chip 列表；`unlimited=true` 时改为文案"不限模式"（Review Focus 3）。位置：现有系统资源 section 之后、按密度放左列或顶部带（spec §7）。
- [ ] **Step 3: 全局 token 接入**：删除组件内任何遗留局部色值；wall.css 只留布局。
- [ ] **Step 4: 验证**：`tsc/build` 绿；起 1~3 路 demo + 调低 limit 触发降级，肉眼检查区块正确；`grep -i nvenc src/components/wall.css src/components/WallView.tsx` 无 UI 文案命中。
- [ ] **Step 5: Commit** `feat(web): wall hardware-encoder panel and media/ai fps bars`

### Task 8: ImplConsole 运行态行 + 能力图例保留（前端）

**Files:**
- Modify: `web/pipeline-editor/src/components/ImplConsole.tsx`、新增 `styles/impl.css`
- Consumes: `useRuntimeStats`

- [ ] **Step 1: 样式迁移**：实施台现有类拆入 `styles/impl.css`，管线卡片改用 `.panel` 语言（按钮/输入/规则列表深色化）。
- [ ] **Step 2: 运行态行**：每个管线卡新增一行 `role chip × n · AI target/actual · 媒体 fps · 编码徽标`（数据来自 `pipelines[id]`；未运行显示 unknown 灰徽标；媒体 fps undefined 显示"—"）。
- [ ] **Step 3: 能力图例**：`roleStatus` 保留（它来自 collectModelCapabilities，编辑规则时判不可用的依据），挪进编辑抽屉头部；确认 `impl-rule locked/unavailable` 提示逻辑不改。
- [ ] **Step 4: 验证**：`tsc/build` 绿 + 人工对照 curl metrics 数值一致 + 规则编辑抽屉里能力 ✓/✗ 行仍在。
- [ ] **Step 5: Commit** `feat(web): impl console runtime rows and encoder badges`

### Task 9: 告警内嵌片段 + 证据三分类（前端）

**Files:**
- Modify: `web/pipeline-editor/src/components/AlertsView.tsx`、`components/Media.tsx`、新增 `styles/alerts.css`（PreviewView 的告警 tab 复用同组件则同步）
- Consumes: 告警记录 `event_clip`（Task 3）、`evidence_dir_kinds` / `dir_kind` / `files[].category`（Task 4）、`api.alertFileUrl`

- [ ] **Step 1: 告警详情**：列表行展开/侧栏中，`event_clip` 存在则渲染 `<video controls>`（`api.alertFileUrl(s, event_clip) + '&t=' + token`，muted playsInline，宽度自适应面板）；点击可放大。缺字段或文件 404 → 显示"片段已清理/无"占位（Review Focus 4，不 console 报错弹窗）。
- [ ] **Step 2: 证据浏览器**：PreviewView/Media 目录选择从平铺 `evidence_dirs` 改为 `dirs.map((d,i)=>({path:d, kind:evidence_dir_kinds[i]}))` 三组 tab：事件片段（kind=event）/快照（snapshot）/视频（video）；分组只用 dir_kind（Review Focus 2 前端侧）。
- [ ] **Step 3: 样式**：告警类拆入 `styles/alerts.css`，按 `.panel/.chip/.badge` 重写（severity 色映射到 --danger/--warn/--ok）；lightbox 深色。
- [ ] **Step 4: 验证**：`tsc/build` 绿；人工：触发告警→详情播放片段可看；停发告警等 retention 用例可跳过（404 占位用假 path 手测）。
- [ ] **Step 5: Commit** `feat(web): alert event-clip playback and evidence grouping`

### Task 10: 编辑器画布与面板大屏化（前端）

**Files:**
- Modify: `web/pipeline-editor/src/components/EditorView 相关`（App.tsx 内画布部分）、`PipelineNode.tsx`、`Palette.tsx`、`PropertyPanel.tsx`、`RuleEditor.tsx`、`EditableCombo.tsx`、`FieldInput.tsx`、`LogViewer.tsx`、新增 `styles/editor.css`
- Create/Adjust: react-flow 主题覆盖（`.react-flow` 上覆写 `--xy-background-color` 等官方 CSS 变量 + `.react-flow__edge-path` 描边色）

- [ ] **Step 1: 画布容器**：`@xyflow/react` 官方 style.css 之后引入 editor.css 覆盖；背景网格用大屏同色系（32px 网格、`rgba(24,120,210,.05)`）；选中态节点 `box-shadow: 0 0 0 1px var(--cyan), var(--glow)`。
- [ ] **Step 2: 节点卡/调色板/属性面板/规则编辑器/日志视图**类迁入 editor.css 并重写为面板语言；端口点 `--cyan`；表单 focus 走 cyan 描边（组件类复用 Task 5 的 `.panel/.chip` 等）。
- [ ] **Step 3: 验证**：`tsc/build` 绿；人工走一遍建管线（拖节点、连 edge、改参数、存模板），确认对比度、选中态、拖拽手柄、RuleEditor 弹层可读。
- [ ] **Step 4: Commit** `feat(web): editor canvas and panels in wall style`

### Task 11: 收尾清扫 + 全量验收（前后端）

- [ ] **Step 1: 硬编码色清扫**：`grep -nE "#[0-9a-fA-F]{3,8}|rgba?\(" src/*.css src/**/*.css` 排除 theme.css 定义块后逐个替换为 token（目标：视图 css 中除透明度装饰外无浅色字面量）。
- [ ] **Step 2: 全量验证**：`ctest -j4`（build-check/cpu-final）全绿；`build/` CUDA server 编译通过；`tsc --noEmit && npm run build && npm run test:unit` 全绿。
- [ ] **Step 3: 端到端验收清单**（spec §8 1~6 逐条）：起 `media_ai_demo` + `media_ai_demo_2`（NVDEC 双平面配置），六视图人工巡检截图；核对 encoder/双 bar/event_clip 播放/dir_kind 分组。
- [ ] **Step 4: 文档**：`readme.md` 不动（用户文件）；如 UI 操作说明存在则更新截图路径占位。
- [ ] **Step 5: Commit** `chore(web): final sweep for wall-style unification`
