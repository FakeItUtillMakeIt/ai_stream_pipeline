# 编辑器字段结构化 + 模型目录规整/下拉/上传校验 — 设计文档

日期：2026-12-04
分支：feat/media-ai-plane
状态：待批准

## 1. 意图与背景

实施/研发在编辑器里配置节点时遇到三类问题：
1. 未打开"原始 JSON 编辑"时，大量字段仍渲染成 JSON textarea
   （如检测节点输入尺寸 `{"width":640,"height":640}`），易错且难用。
2. 四类推理节点的模型路径靠手填，models/ 目录命名混乱
   （sevncevision/yoloe/yolov8n/action_recognition/relateanything），
   无法按类别选择。
3. 模型文件只能手工 scp 到服务器，没有上传入口；上传的 TensorRT
   engine 若与本机平台不兼容，要到管线启动才暴露。

目标：非原始模式下**所有** json 字段结构化；模型按类别目录下拉选择；
目录重命名归位且仓库内配置零残留旧路径；上传 engine 必须通过本机
TensorRT 反序列化校验才落盘。

## 2. 已定决策（用户拍板）

- 重命名策略 **A**：彻底改名 + 同步更新仓库内所有配置，不留符号链接。
- `yoloe` 并入检测类；`videomae` 是动作模型的 pt/训练格式，**原地不动**、
  不进下拉。
- 去 JSON 化范围：**未打开原始 JSON 编辑按钮时，全部 json 字段都要结构化**
  （不止 input_size/mean/std）。
- 上传的 **.engine 必须校验**（本机 TensorRT 反序列化），失败拒绝。

## 3. 目标 / 非目标 / 反目标

**目标**
- 17 个 json 字段（12 类节点）在普通模式全部结构化渲染；原始 JSON
  模式保留为逃生门。
- `GET /api/v1/models?category=` 列表接口 + 前端 `model` 字段类型
  （下拉为主、可手填，兼容 .om 等异构路径）。
- models 目录归位：`yolo_detect`（sevncevision+yoloe）、`yolo_pose`
  （yolov8n）、`action`（action_recognition）、`relation`
  （relateanything）；videomae 不动。
- `POST /api/v1/models/upload`：dev 鉴权、白名单、2GB 上限、重名拒绝、
  engine 真校验。

**非目标**
- 不做模型格式转换（onnx→engine）、不做跨平台 engine 兼容。
- 不改推理/管线运行时行为；不动 videomae。
- 不引入新 npm 依赖。

**反目标**
- 重命名后任何仓库内配置仍引用旧路径 → 失败。
- 把 yolov8n 三个 LFS 误报文件的内容/存储形式顺手改掉 → 失败。
- 结构化渲染丢失原始 JSON 里已有的未知键 → 失败（须保留透传）。

## 4. 约束

- **LFS**：`models/yolov8n/{yolov8n_pose.onnx, yolov8n_pose.trans.engine,
  yolov8n_pose.trans.onnx}` 在 HEAD 是普通 blob、工作区被 *.onnx/*.engine
  LFS 属性误报为修改。重命名提交必须是**纯 rename**：`.gitattributes`
  为这三个新路径加精确排除（`-filter -diff -merge -text`），不转 LFS、
  不改内容。其余模型的 LFS 属性维持现状。
- 配置改写覆盖：`config/pipelines/*.json`、`config/templates/*`（若存在）、
  `build/api_state/pipelines/*.json`、`build/api_state/templates/*`（若存在）。
  改写后重启服务、启动 demo 验证不断流。
- API 只增不改；上传接口仅 dev token（impl/anon 拒绝）。
- 后端测试基线 ctest 178 项只增不减；前端 tsc/build/全部 node 测试绿。

## 5. 方案（已选）与排除项

**选定：后端模型注册接口 + 前端子 schema 驱动的结构化渲染。**
- 后端：models 列表/上传两个端点；engine 校验复用
  `src/hal/infer/nvidia/trt_core.cpp:73` 的 deserializeCudaEngine 模式
  （读文件→runtime 反序列化→非空即通过→释放）。
- 前端：FieldDef 扩展 `fields`（对象子 schema）/`itemType`（数组）/
  `mapValue`（动态映射）；FieldInput 递归渲染；动态映射用 KV 行编辑器。
- 排除：前端写死模型清单（过期、无法上传）；通用文件浏览 API
  （路径穿越风险、过度设计）。

## 6. 字段结构化映射（全量 17 项）

| 节点.字段 | 现形态 | 结构化渲染 |
|---|---|---|
| resize_normalize.mean / std | [3] | 三个数字框（vec3） |
| *.queue（ai_sampler/media_color/frame_tee/evidence_recorder/rtmp_sink） | {capacity,drop_policy} | int + enum(drop_newest/drop_oldest/block) |
| detection_infer.detector_config.input_size | {width,height} | 宽/高两个 int（size） |
| detection_infer.detector_config.inference | {enabled,role,min_fps,max_fps,priority} | bool + enum(stream/record/analyze) + 3 数字 |
| fusion.class_offsets | {nodeId:int} 动态 | KV 行编辑（key=节点下拉，value=int） |
| evidence.video | {enabled,pre_frames,post_frames,fps,encoder,output_dir} | 子表单（bool+4 int/string+path） |
| evidence.snapshot | {enabled,output_dir} | bool + path |
| evidence.rollover | {enabled,retention_hours,check_interval_min} | bool + 2 int |
| evidence.ftp | {enabled,...} | 子表单（按现有默认键展开，未知键透传） |
| osd_draw.snapshot | {enabled,interval,dir} | bool + int + path |
| osd_draw.panel | {enabled} | bool |
| vlm_gate.prompts | {alert:{question}} 动态 | KV 行编辑（key=告警名，value=question 文本） |

**透传规则**：结构化渲染只改已知键的编辑方式；值对象里的未知键
原样保留（写回时 merge，不丢数据）。无子 schema 的 json 字段兜底
仍为 JSON textarea（目前清单已全覆盖，兜底仅防未来新增）。

**通用对象兜底渲染**（builder-check 自审补充）：对象字段的渲染键集 =
子 schema 键 ∪ 当前值已有键。值里有而 schema 没有的键（如 evidence.ftp
实际含 server/port/username 等，schema default 只写了 enabled）按值类型
自动出输入框（bool→勾选、number→数字、string→文本），保证可编辑而非
仅透传。原始 JSON 按钮为 PropertyPanel 既有的 per-node rawMode，
结构化渲染仅在 rawMode 关闭时生效（已核实存在）。

## 7. 模型目录与接口

### 7.1 目录归位（git mv，纯重命名）
```
models/sevncevision/*      → models/yolo_detect/
models/yoloe/*             → models/yolo_detect/
models/yolov8n/*           → models/yolo_pose/   （三文件加 LFS 排除）
models/action_recognition/*→ models/action/
models/relateanything/*    → models/relation/
models/videomae/           不动
```
同名冲突检查：sevncevision 与 yoloe 无同名文件（实施时再验）。
仓库内所有配置字符串替换 `models/sevncevision/→models/yolo_detect/` 等
五条映射；**运行态配置里是绝对路径**（如
`/home/sevnce/project/ai_stream_pipeline/models/sevncevision/...`），
子串替换对相对/绝对两种形态同时生效，无需路径解析器改动。
`models/yolov8.engine` 之类本就失效的引用不属本次范围（记录）。

### 7.2 列表接口
`GET /api/v1/models?category=detect|pose|action|relation`（token 鉴权同现有）
→ `{category, dir, files:[{name, path, size, mtime_ms}]}`，按 mtime 倒序。
category→目录映射写死在后端（detect→yolo_detect 等）。目录不存在→空列表。
列出全部文件（含 .om/.names.json/.json），前端按字段用途过滤展示。

### 7.3 上传接口
`POST /api/v1/models/upload?category=&name=`（multipart 或 raw body，
实施择一，倾向 raw body + query 参数，避免 multipart 解析依赖）：
- 仅 dev；category 合法；name 消毒（basename、`[A-Za-z0-9._-]`、禁 `..`）
- 扩展名白名单：.engine .onnx .pt .pth .json .npz .om
- 大小 ≤ 2GB；目标已存在 → 409
- **.engine 校验**：写临时文件 → TensorRT 反序列化（WITH_CUDA 构建）；
  失败 → 400 + 删除临时文件 + 错误信息；CPU-only 构建拒绝 engine 上传
  （明确报"无法校验"）。其余扩展名只做大小/扩展名检查。
- 成功 → 原子 rename 到 `models/<目录>/<name>`，返回列表条目。
- UI 提示：engine 与本机 TensorRT 版本/显卡架构绑定。

### 7.4 前端字段
- `model` 类型（FieldDef 带 `category`）：EditableCombo，选项来自
  列表接口（显示文件名，值为相对路径 `models/<dir>/<name>`），保留
  手填；旁边"上传"按钮（dev 可见）→ 选文件+类别 → 调上传 → 刷新列表
  并自动选中新文件。
- 四类节点 model_path 改 `model` 类型；relation.predicate_bank 用
  `model` 类型 + 前端过滤 .json。
- `size`/`vec3`/`queue`/子表单/`map` 渲染器按 §6。

## 8. 验收清单

1. 普通模式下 17 个 json 字段无一渲染为 textarea；原始 JSON 模式仍可用；
   含未知键的对象写回不丢键（单测）。
2. 四类推理节点模型下拉列出对应目录文件；手填 .om 路径仍可保存。
3. `grep -r "models/sevncevision\|models/yoloe/\|models/yolov8n/\|models/action_recognition/\|models/relateanything/" config/ build/api_state/` 零命中。
4. 重命名提交为纯 rename：`git show --stat` 无内容变更；三个 LFS 误报
   文件在重命名后 `git status` 干净。
5. 上传合法 engine 成功且可被管线加载；上传损坏/异构 engine 被 400 拒绝
   且目录无残留；impl token 上传 403；重名 409；超白名单 400。
6. ctest 全绿（178+新增）；前端 tsc/build/全部测试绿；重启后 demo 管线
   正常推流（模型新路径生效）。

## 9. 风险

- **配置改写遗漏**：用全仓 grep 验收兜底；运行态 api_state 与模板两处都改。
- **LFS 排除写法错误**导致纯 rename 变内容提交：提交前 `git diff --cached
  --stat` 人工核对只有 rename。
- **engine 校验占用 GPU**：反序列化即释放；校验失败路径同样释放；
  并发上传串行化（互斥锁）。
- 子 schema 与后端实际参数漂移：以现有 schema default 为准，未知键透传。

## 10. 留给实施者

- 上传 body 形式（raw vs multipart）与临时文件位置。
- KV 编辑器的具体交互（增删行、key 校验）。
- 列表接口缓存策略（每次打开下拉拉取即可，无需缓存）。
