# 流水线可视化编辑器（Pipeline Editor）

浏览器里以 **DAG 拖拽连线** 的方式生成流水线配置，并可一键 **Build / Start / Stop / Delete**
调用 `http_server` 的 API。技术栈：Vite + React + TypeScript + React Flow。

代码位置：`web/pipeline-editor/`

---

## 1. 快速开始

- **开发与热更新**。按 [README 手动启动](../readme.md#手动启动)启动 C++ 后端和 Vite，打开 [5173 开发页面](http://127.0.0.1:5173/)。Vite 将 `/api`、`/health`、`/agent` 代理到 8080，`/live` 代理到 8888。
- **静态部署**。按[静态页面](./startup.md#静态页面)构建 `dist`，通过 `AI_STREAM_WEB_ROOT` 指定目录，打开 [8080 静态页面](http://127.0.0.1:8080/)。
- **使用助手**。在后端启用 Agent 代理，另起 [Python Agent](./startup.md#4-python-agent)。两种页面共用同一组后端登录令牌。

---

## 2. 界面与操作

```
┌──────────┬───────────────────────────┬──────────────┐
│ 节点库    │        DAG 画布            │  属性面板     │
│(按类别分组)│ 拖拽/连线/缩放/小地图       │ 选中节点配参  │
├──────────┴───────────────────────────┴──────────────┤
│ 顶栏: id · API base · Token · 导入/导出/校验/保存 · Build/Start/Stop/Delete/List │
└──────────────────────────────────────────────────────┘
```

- **加节点**：左侧点击节点类型 → 落到画布（自动编号 id）。
- **连线**：从节点右侧圆点拖到目标节点左侧圆点，生成**带方向**的边（源→汇）。
- **选中/删除**：点节点→右侧编辑；选中节点/边按 Delete 删除。
- **配参**：右侧按该节点类型的 schema 渲染表单；复杂结构（`alert.rules`、
  `vlm_gate.prompts`、`evidence.video`、`fusion.class_offsets` 等）用"原始 JSON 编辑"兜底。
- **校验**：唯一 id、未知类型、必填项、边引用有效、**DAG 环检测**、孤立/无源/无汇提示。
- **导出/导入**：导出为后端可直接吃的 JSON；导入还原成图（含布局坐标）。
- **保存到服务器** 将草稿写到 `<AI_STREAM_STATE_DIR>/drafts/<编码后的 ID>.json`。实施台重建设备时保留这份研发草稿。
- **版本冲突** 表示其他人已修改配置或草稿。页面保留本地输入，先导出备份并核对服务器版本。若需并存，请换一个管道 ID。编辑器从本地加载且没有对应版本时，会在覆盖同名配置前要求确认。

---

## 3. 与后端 API 的对应

| 编辑器按钮 | 接口 | 说明 |
|---|---|---|
| Build | `POST /api/v1/pipeline/build` | 提交整个 `{id, graph}`；异步模式返回 202 |
| Start | `POST /api/v1/pipeline/start` `{id}` | |
| Stop | `POST /api/v1/pipeline/stop` `{id}` | |
| Delete | `DELETE /api/v1/pipeline/delete` `{id}` | |
| List | `GET /api/v1/pipeline/list` | |
| 状态轮询 | `POST /api/v1/pipeline/status` `{id}` | Build/Start 后自动轮询 loading/running |
| 保存到服务器 | `POST /api/v1/pipeline/save-config` | |

- **异步模式**：Build/Start 后编辑器会轮询 `status` 直到 `running/stopped/load_failed`，
  结果打在右下角日志区。
- **鉴权**：若服务端设了 `AI_STREAM_API_TOKEN`，在顶栏 Token 填入（会存 localStorage），
  请求自动带 `Authorization: Bearer`。
- **API base**：同源部署留空即可；跨源调试可填完整地址（需服务端开 CORS）。

---

## 4. 数据模型（导出/提交的就是这个）

```jsonc
{
  "id": "my_pipeline",
  "graph": {
    "nodes": [
      { "id": "rtsp_source_1", "type": "rtsp_source",
        "params": { "url": "rtsp://...", "skip_frames": 1 },
        "position": { "x": 120, "y": 80 } }
    ],
    "edges": [ { "from": "rtsp_source_1", "to": "ffmpeg_decode_1" } ]
  }
}
```
- `position` 仅供编辑器还原布局，后端 `buildFromJson` 会忽略。
- `params` 的层级与结构须与目标节点 `configure()` 读取的键一致。

---

## 5. 节点类型与参数

支持的类型（见 `src/schema/nodeSchema.ts`，与后端注册节点一一对应）：
`rtsp_source` `file_source` `ffmpeg_decode` `resize_normalize` `detection_infer`
`pose_infer` `action_recognition_videomae` `relation_recognition` `fusion` `tracker`
`alert` `evidence` `osd_draw` `rtmp_sink` `mp4_save` `vlm_gate` `report`。

> **新增/改动节点参数时，要同步更新 `src/schema/nodeSchema.ts`**，否则右侧表单/校验
> 与后端不一致。schema 里字段用点路径表示嵌套（如 `detector_config.model_path`），
> 复杂对象用 `json` 类型。

---

## 6. 构建产物与提交

- `web/pipeline-editor/node_modules/` 与 `dist/` 已在 `web/pipeline-editor/.gitignore` 忽略，
  不入库；仓库只跟踪源码。
- 部署时按需 `npm run build` 生成 `dist/`，用 `AI_STREAM_WEB_ROOT` 指过去即可。

---

## 7. 页面导航与运行排查

研发用户可以在 **流程编辑器** 中编排、发布模板和启动管道。启动成功会打开当前设备的运行概览，关闭详情返回编辑器。实施用户登录后进入 **实施台**。两种角色都能使用 **监控大屏** 和 **告警中心**。

### 实施台与管道详情

- 在卡片或列表中按设备名、地址、模板、运行状态和推流配置筛选。历史配置如果缺少 `template_name`，仍可按设备名查找。推流筛选反映配置，实时收发情况见运行概览。
- 若保存时提示部署配置已变更，请先记下当前修改，关闭配置后重新打开并核对最新值。拉流地址默认隐藏身份信息和查询参数值。配置时点 **显示并编辑** 查看原值。**更多操作 → 复制设备** 会生成新名称，保存前请核对拉流地址和推流设置。
- 批量操作只作用于当前筛选结果中勾选的设备。批量停止前请检查确认框中的目标。指标不可用时设备显示 **状态待确认**，等待重连的设备显示 **等待恢复**。
- 点 **详情** 打开抽屉。可直接切换管道，也可按 Esc 关闭并返回原列表。启用助手后，**AI 诊断** 会携带当前管道和选中告警的上下文。

| 详情标签 | 排查内容 | 示例链接 |
|---|---|---|
| 运行概览 | 实时视频、流状态、推理帧率、最近告警和自检 | `#/impl?id=cam01&tab=overview` |
| 性能指标 | 当前管道的调度预算、放行与完成 FPS、入流至检测 P95、失败数和节点趋势 | `#/impl?id=cam01&tab=metrics` |
| 运行日志 | 按级别筛选、自动刷新、下载当前日志。实施角色仅可查本管道 | `#/impl?id=cam01&tab=logs` |
| 关联告警 | 当前管道的告警记录，可跳到告警中心 | `#/impl?id=cam01&tab=alerts` |

浏览器播放 HLS 需要媒体服务。将 `rtmp_sink` 输出推到 MediaMTX，在节点的 `play_url` 填入对应的 HLS 播放地址，再 Build 和 Start。未配置播放地址时仍可查看状态、指标和告警。

### 监控大屏

在 `#/wall` 选择 1、4、8、9 或 16 路布局。有多页时可按 5、10、30 或 60 秒轮巡。单击选择画面，双击放大或还原，拖动交换位置。排序只在当前大屏会话内生效。可切换纯视频或全屏。点击告警定位到对应设备，点 **告警详情** 查看记录。

画面暂停、结束或等待缓冲时会撤下 LIVE 标记。浏览器标签页隐藏时，前端释放 HLS 播放器并暂停周期查询，服务端管道继续运行。切回标签页后重新拉取状态和直播。使用 hls.js 时，清单网络错误会先以 2.5 秒间隔重试 8 次，此后逐步延长至最多 60 秒。可在运行概览中点 **重连** 立即重试。

监控大屏的“跨路合批”显示近期实际平均批量、每批耗时、平均等待、等待 P95 和凑批上限。单路 AI 进度根据输入与预算中较低的一项计算。配置 25 ms 凑批上限时，如果帧提前到齐，实际等待可能只有几毫秒。指标定义见[接口文档](./api_reference.md)。

### 告警中心

| 分区 | 用途 | 示例链接 |
|---|---|---|
| 告警记录 | 按管道、时间和处理状态筛选，展开记录查看详情、确认告警或查看片段 | `#/alerts?pipeline=cam01` |
| 证据库 | 按管道查看图片和视频，按来源、文件名或中文告警名称筛选、批量下载 | `#/alerts?pipeline=cam01&tab=evidence` |
| 统计分析 | 查看保留记录的处理情况、类型分布和近七天走势。选择全部管道时还显示近 24 小时设备排名 | `#/alerts?tab=stats` |

证据库每次查看一条管道，未指定时默认选列表第一条。证据目录来自 `evidence` 节点的 `video/snapshot` 输出配置，按服务进程的工作目录解析。实施台的今日告警自当天零点起算，设备卡片统计最近 24 小时。

### 旧链接兼容

旧的 `#/preview?id=cam01&tab=preview` 和 `tab=status` 会打开运行概览，`tab=metrics` 打开性能指标，`tab=evidence` 打开对应管道的证据库。地址栏会自动更新，可直接收藏新链接。

---

## 8. 已知限制 / 后续

- 复杂参数目前靠"原始 JSON 编辑"兜底；专用子编辑器（规则逐条表单、prompts 结构化、
  `rule_zones` 多边形在画布上绘制）属后续增强。
- 模板由研发用户发布。实施用户通过实施台新增设备时，只能修改模板开放的参数。
