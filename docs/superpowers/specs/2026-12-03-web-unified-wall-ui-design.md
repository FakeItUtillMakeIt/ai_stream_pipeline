# Web UI 全站大屏化改造 + 双平面运行态可视化 — 设计文档

日期：2026-12-03
分支：feat/media-ai-plane
状态：待批准

## 1. 意图与背景

系统已扩展为 16 路智能监控，完成媒体/AI 双平面改造（frame_tee、
latest_overlay_merge、media_color、role-aware 调度、EncoderBudget、
编码包证据复用）。Web 端存在两个问题：

1. **观感割裂**：大屏 WallView 是深蓝科技风（wall.css），其余 5 个视图
   （编辑器、实施台、告警、预览/证据、登录）是通用明/暗灰主题
   （styles.css，313 处变量 + 244 处写死颜色）。
2. **运行态不可见**：双平面改造成果（每路媒体 FPS vs AI FPS、调度
   role 降频、NVENC 会话预算、事件片段证据）在 UI 上没有完整呈现，
   运维无法一眼确认"AI 降频没有拖累推流"。

目标用户：现场实施人员（主要）+ 研发调试。成功标准：全站一个风格；
打开大屏/实施台即可回答"现在每路推流多少帧、AI 跑多少帧、编码器还
够不够、告警证据在哪"。

## 2. 已定的方向决策（用户拍板）

- **范围**：全做 —— 样式统一 + 双平面运行态展示（含后端小改）。
- **主题**：整站固定暗色大屏风，**删除明色主题与切换逻辑**。
- **技术路线**：B 方案，组件级重写。允许调整 DOM 结构与类名体系，
  所有视图按大屏的面板/发光/网格视觉语言重做，不做"只换色"的
  表面统一。

## 3. 目标 / 非目标 / 反目标

**目标**
- 一套全局设计 token + 一套面板组件语言，6 个视图全部使用。
- 大屏新增：编码容量面板（NVENC x/limit、软件降级路）、每路
  媒体 FPS vs AI FPS 对比。
- 实施台：每路卡片显示真实 role、AI 目标/实际 FPS、编码器类型；
  替换现有写死的 `roleStatus` 假数据数组。
- 告警/证据：事件片段（evidence_event/*.mp4）成为一等公民：
  告警详情内嵌播放、证据浏览器按「事件片段 / 快照图片 / 视频」
  分类。
- 编辑器画布/节点/属性面板/调色板按大屏配色重写（react-flow 通过
  `--xyflow-*` CSS 变量 + 覆盖类实现）。

**非目标**
- 不加新页面、不改 API 路径语义（只增字段）。
- 不做 i18n、不做移动端适配（大屏按 1280+ 宽度设计）。
- 不改任何管线/推理行为逻辑。
- 不引入 UI 框架/组件库（保持手写 CSS + React）。

**反目标**
- 改完后仍能一眼看出"两套系统拼在一起" → 失败。
- 为统一风格牺牲编辑器可操作性（对比度、字段密度） → 失败。

## 4. 后端改动（最小面）

### 4.1 EncoderBudget 可观测化
`include/ai_stream/core/encoder_budget.h` / `src/core/encoder_budget.cpp`：
- 新增 `void recordFallback(const std::string& pipeline_id)`、
  `void clearPipeline(const std::string& pipeline_id)`（release 时调用）。
- 新增 `nlohmann::json snapshotJson() const`：

  ```json
  { "hw_used": int, "hw_limit": int, "unlimited": bool,
    "hw_pipelines": ["id", ...],
    "fallback_pipelines": ["id", ...] }
  ```

  `hw_pipelines` = 当前持有硬件编码租约的 pipeline；
  `fallback_pipelines` = 申请失败改走 libx264 且仍运行的 pipeline。
  前端每路编码器徽标据此判定三态：`hw_pipelines` → 硬编；
  `fallback_pipelines` → 软编(降级)；两者都不在 → 软编(配置如此)。
  这修掉了"运营者主动配 libx264 却被标成 NVENC"的误判。
- `hw_limit <= 0` 表示不限模式（`AI_STREAM_MAX_NVENC_SESSIONS`），
  `unlimited=true` 时前端容量面板显示"不限"状态而非 x/N 分格。
- 面板与字段统一叫**硬件编码会话**，不写死 "NVENC"（Jetson
  nvv4l2/MPP 等非 NVIDIA 硬编同样走此预算）。已知限制（v1 有意
  为之，写入文档注释）：预算只覆盖 rtmp_sink；`mp4_save` 等旁路
  硬件编码不计入。
- 已有 `hardwareInUse()/hardwareLimit()` 保留。

### 4.2 rtmp_sink 上报降级
`src/nodes/sink/rtmp_sink.cpp`：打开编码器时若 `acquire()` 失败并
降级 libx264 → `recordFallback(pipeline_id())`；成功持有租约不记录；
stop/release 时 `clearPipeline`。

### 4.3 metrics 输出
`src/http/api_server.cpp` handleMetrics：在现有
`j["inference"]["batch_workers"]` 同处追加
`j["encoder"] = core::EncoderBudget::instance().snapshotJson()`。
`inference.nodes` 已含 role/target_fps/actual_fps/skip_fps，不动。

### 4.4 告警 ↔ 事件片段关联（后端，"只增字段"约束内）
现状：告警记录只有 `snapshot` 路径；`evidence_recorder` 写完
`event_<label>_*.mp4` 后无人回填；告警 packet 不带 uid。前端靠
pipeline+名称+时间窗猜匹配不可靠（同类型告警密集、retention 竞态）。
方案（后端关联，前端零启发式）：
- `src/core/alert_store.cpp`：新增
  `linkEventClip(pipeline_id, alert_type, ts_lo, ts_hi, clip_relpath)`，
  复用既有 merge_patch 落盘路径，给匹配窗口内最新一条记录增补
  `event_clip` 字段。
- `src/nodes/evidence/evidence_recorder_node.cpp`：clip 关闭时调用
  （时间窗 = 片段事件时刻 ± 前后滚配置）。
- `/api/v1/alerts`、`/api/v1/alerts/recent` 记录透出 `event_clip`；
  播放走既有 `/api/v1/evidence/file`。
- 无匹配记录（如告警未落库）→ 跳过回填，不报错。
- **已知限制（v1）**：`output_dir` 位于服务器运行目录（CWD）之外时，
  回填的相对路径以 `../` 开头，`/api/v1/alerts/file` 的 CWD 安全栏
  会 403 拒绝——文件本身存在且可在证据浏览器播放。前端对此显示
  「片段目录不在服务运行目录内，请到证据浏览器查看」而非「已清理」。
  后续跟进：改经 `/api/v1/evidence/file`（dir_index+name）解析播放。

### 4.5 节点指标补 type 字段
现状：`NodeMetrics` 只有 `node_name`（管线内节点 id，如 `sink1`），
前端无法从 metrics 判定哪个是 sink（媒体面 FPS 的依据），逐路
get-config 拉图再缓存既重又易过期。方案（增量、便宜）：
- `include/ai_stream/core/metrics.h`：`NodeMetrics` 加
  `std::string node_type`（"rtmp_sink"/"detection_infer"/...），
  `Node::recordMetrics` 注册时带上节点类型串。
- `metrics.cpp` formatJson / `handleMetricsPipeline` 节点对象加
  `"type"`。前端 `useRuntimeStats()` 据此取 `type=="rtmp_sink"`
  节点 fps 作为媒体面 FPS，不再需要 get-config 轮询。
- 既有消费方（WallView 按 node_name 匹配）不受影响。

后端测试：新增/扩展 encoder_budget 单测（fallback 记录、
snapshot 三态、unlimited）、alert_store linkEventClip 单测
（窗口匹配/无匹配跳过）、metrics node_type 字段断言；
`ctest` 全绿（当前 166 项基础上只增不减）。

### 4.6 evidence/list 目录分类字段
现状：`evidenceKind()` 只按扩展名给 image/video/other，事件片段与
普通录像视频无法区分；前端按路径样式（含 `evidence_event`）猜
分组在自定义 output_dir 时会失效。方案：api_server 收集
`evidence_dirs` 时本就知道来源节点（evidence=快照目录、
mp4_save=视频目录、evidence_recorder=事件片段目录），给每个目录
加 `dir_kind: "snapshot"|"video"|"event"`；`/api/v1/evidence/list`
响应带 `dir_kind`（`files[].category` 同步给出）。前端分组只用
服务端字段，不做路径启发式。

## 5. 前端设计

### 5.1 Token 与文件组织（组件级重写的地基）
- 新建 `src/styles/theme.css`：大屏调色板提升为全局唯一 `:root`
  token 集（bg/panel/panel-2/line/cyan/blue/text/muted/danger/warn/
  ok/topbar/log 系列 + 辉光、网格背景、圆角、阴影、字号阶梯）。
  现有 wall.css 的 `--wall-*` 并入并改名，**不保留两套**。
- 按域拆分样式文件（替换现有单文件）：
  `styles/theme.css`、`styles/shell.css`（app 外壳/导航/按钮/表单）、
  `styles/editor.css`（画布/节点/属性面板/调色板）、
  `styles/impl.css`、`styles/alerts.css`、`styles/preview.css`、
  `styles/login.css`、`styles/wall.css`（移动位置，仅大屏专属布局，
  全部引用全局 token）。
- `main.tsx` 顺序引入；删除 `:root/.theme-light` 与
  `.theme-dark` 双份定义。App.tsx 主题相关四处一并清理（已定位）：
  90 行 `theme` state、109 行 `localStorage.setItem('editorTheme')`
  （连带读取侧 load 调用）、599 行顶栏 ☀/🌙 切换按钮、613 行
  传给画布的 `colorMode={theme}`（改为固定 `'dark'` 或移除该
  prop 并让 ReactFlow 容器类写死暗色）；各视图
  `app theme-${theme}` 类名统一为 `app`。

### 5.2 组件语言（所有视图共用）
以大屏现有视觉为基准抽象出可复用类（在 shell.css 定义）：
- `.panel`：渐变深底 + 1px 蓝线 + 内侧微光 + 标题条（对应
  wall-panel 的通用化，其余视图逐步替换自有卡片类）。
- `.stat`：大数字（tabular-nums、cyan 高亮）+ 小单位。
- `.bar`：进度条（发光渐变填充，告警色阈值）。
- `.chip / .badge`：role、编码器类型、严重级共用胶囊样式。
- 表格/列表/输入框/按钮/滚动条统一深色系，focus 走 cyan 描边。
- 背景：全站网格 + 顶部径向辉光（从 wall 背景复制），各视图
  不再自带浅底。

### 5.3 各视图改造要点
- **外壳/GlobalNav**：按 wall-top 重写（标题条 + 呼吸灯 + 角色徽标）；
  删除主题切换按钮。
- **登录**：居中面板 + 辉光边框 + 服务器地址/Token 表单深色化。
- **实施台 ImplConsole**：管线卡片改为 `.panel` 系；每卡片新增
  运行态行：`role 徽标 · AI target/actual fps（来自 inference.nodes
  按 pipeline 聚合）· 媒体 fps（metrics 节点 type==rtmp_sink 的
  fps，见 §4.5）· 编码器三态徽标（硬编 / 软编-降级 / 软编-配置，
  依据 §4.1 的 hw_pipelines/fallback_pipelines）`。注意：
  现有 `roleStatus` 数组不是假数据，而是**模型能力图例**（编辑
  规则时按 collectModelCapabilities 打 ✓/✗，用于 unavailable
  规则提示）——**保留该能力行**（收进编辑抽屉），运行态行是
  新增，两者并存，不混用。
- **告警 AlertsView**：详情侧栏内嵌事件片段播放器，直接读告警
  记录的 `event_clip` 字段（§4.4 后端回填），无该字段的旧告警
  只显示快照；播放复用 Media.tsx 的 StreamVideo/Range 路径
  （`/api/v1/evidence/file`）；快照 lightbox 深色化。
- **证据/预览 PreviewView+Media.tsx**：证据浏览器加来源分类 tabs
  （事件片段/快照/视频），分组**只依据服务端 `dir_kind` 字段**
  （§4.6），不做路径启发式；空态用大屏样式。
- **大屏 WallView**：保留现有结构，接入新 token 集（删本地
  `--wall-*` 定义改为引用全局）；新增「硬件编码容量」区块
  （x/limit 分段格 + 降级路 chip；`unlimited=true` 时显示"不限
  模式"状态；命名不用 "NVENC" 字样，见 §4.1）；每路管线行追加
  媒体/AI 双条对比（同一行两条 bar：媒体=蓝、AI=青）。
- **编辑器**：react-flow 容器覆写 `--xy-*` 变量 + `theme-dark` 类
  移除；节点卡片按 `.panel` 语言重画（输入/输出端口 cyan 点）；
  PropertyPanel/Palette/RuleEditor 全部深色化。media_color 等
  双平面节点在调色板已有，确认分组展示。

### 5.4 数据流约定
- 全局 `GET /api/v1/metrics` 已有 `pipelines{}`（每节点 fps）与
  `inference{}`；新增 `encoder{}`。前端新增一个共享 hook
  `useRuntimeStats()`（api/client.ts + 轮询 2s），Wall/Impl 共用，
  输出派生结构：每 pipeline 的 media_fps / ai_nodes / role。
- 事件片段 URL 复用 `/api/v1/evidence/file`（token query）。

## 6. 约束

- 只依赖现有 npm 依赖（react、react-flow、vite、vitest）。
- 后端改动不得影响现有 166 项测试语义（只增字段/方法）。
- 改完必须：`tsc --noEmit`、`vite build`、`test:unit` 全绿；
  `ctest` 全绿；对运行中的 8080 服务做 6 视图人工巡检。
- git 提交按用户指示执行；models/yolov8n LFS 误报与 readme 用户
  改动不纳入。

## 7. 留给实施者的自由度

- 具体类名、文件内小节顺序、间距/字号微调由实施时定，验收只看
  截图风格一致性与运行态数据正确性。
- Wall 编码容量区块的摆放位置（左列或顶部统计带）实施时按密度定。
- 双条 bar 的动效细节（过渡时长等）自由。

## 8. 验收清单

验收环境为本开发机（GeForce，`AI_STREAM_MAX_NVENC_SESSIONS`
默认 12）；另用 `resetForTest`/环境变量覆盖不限模式检查。

1. 全站无明色主题残留、无两套 token；6 视图截图风格一致；
   `grep` 确认 styles 中无 `theme-light`/写死浅色面板。
2. 大屏「硬件编码容量」：启动 N 路 rtmp_sink 后 x/N 与
   `/metrics` `encoder.hw_pipelines` 一致；把 limit 调小触发降级，
   对应路出现「软编-降级」chip；limit<=0 时显示"不限模式"。
3. 实施台每路显示真实 role/target/actual/媒体 fps（与 curl
   metrics 对照一致）；模型能力图例行保留；`mp4_save` 不占用
   容量面板计数（已知限制，验收时确认不误报）。
4. 触发告警后：告警记录 JSON 带 `event_clip`；告警详情内嵌可播；
   证据浏览器三分类基于 `dir_kind`，自定义输出目录仍正确分组；
   旧告警（无 event_clip）只显示快照不报错。
5. metrics 节点对象含 `type`；WallView 旧 node_name 逻辑不受影响。
6. 编辑器画布在暗色下可读（对比度、选中态、端口），构建与单测
   全绿；后端 `ctest` 全绿（166+ 新增用例）。

## 9. 风险

- **工作量大**（B 方案）：按视图分批提交，每批可独立验证回滚。
- react-flow 深改样式可能触发上游 CSS 优先级对抗：以变量覆写
  优先，选择器加权重为辅。
- metrics 轮询频率提高导致 CPU 抖动：共享 hook 单点轮询，2s 间隔
  （与现状一致）。
- `linkEventClip` 时间窗匹配在同类型告警密集时可能贴错记录：
  取窗口内最新一条、重复回填幂等覆盖；接受该近似（片段本身按
  同一事件窗口滚动，误差在前后滚秒级内）。
