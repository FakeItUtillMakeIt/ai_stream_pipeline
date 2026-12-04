# 编辑器字段结构化 + 模型目录规整/下拉/上传校验 — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 非原始 JSON 模式下全部 17 个 json 字段结构化渲染；models 目录按四类归位（纯重命名+配置零残留）；推理节点模型下拉选择；上传 engine 经本机 TensorRT 反序列化校验。

**Architecture:** 后端新增模型列表/上传两个端点（上传复用 TrtCore::loadEngine 做 engine 真校验）；前端 FieldDef 扩展子 schema 驱动的递归结构化渲染器 + model 字段类型（EditableCombo 下拉+上传）；目录 git mv 纯重命名，LFS 属性精确处理。

**Tech Stack:** C++17(httplib/TensorRT, GoogleTest)；React+Vite（无新依赖）；node esbuild 打包式纯函数测试。

**Spec:** `docs/superpowers/specs/2026-12-04-editor-model-management-design.md`

## Global Constraints

- 重命名必须是纯 rename：不转 LFS、不改内容；`models/yolov8n` 三文件（yolov8n_pose.onnx / yolov8n_pose.trans.engine / yolov8n_pose.trans.onnx）重命名后 git status 干净。
- `models/videomae/` 原地不动、不进下拉。
- 配置改写覆盖 config/ 与 build/api_state/（含模板子目录，若存在），相对/绝对路径子串替换同时生效；验收 grep 零命中。
- 上传仅 dev token；白名单 .engine .onnx .pt .pth .json .npz .om；≤2GB；重名 409；engine 校验失败 400 且无残留；CPU-only（无 WITH_TENSORRT）构建拒收 engine。
- 结构化渲染写回必须保留值对象中的未知键（merge，不丢数据）；rawMode 开启时仍走原始 JSON。
- API 只增不改；ctest 基线 178 只增不减；前端 tsc/build/全部 node 测试绿。
- 提交不纳入 models/yolov8n 三文件的内容变更与 readme.md；逐文件 add。
- 构建目录：测试 `build-check/cpu-final`（WITH_CUDA=OFF），CUDA/TRT 服务端 `build/`；前端 `web/pipeline-editor`。

## Review Focus

1. 结构化对象编辑往返丢未知键（如 evidence.ftp 的 server/port）→ T4 merge 单测钉住。
2. 上传文件名穿越（`../../x`、绝对路径、非法字符）→ T3 冒烟断言 400 且 models 外无写入。
3. 损坏/异构 engine 上传 → T3 冒烟断言 400 + 目录无残留临时文件。
4. 重命名悄悄改内容/LFS 存储 → T1 `git diff --cached --stat` 只允许 R100/R09x。
5. 绝对路径配置漏改 → T1 grep 验收同时覆盖 `models/<旧名>/` 子串（绝对路径含此子串）。
6. category 目录不存在/为空 → T2 断言空列表而非 500。

---

### Task 1: models 目录归位（纯重命名）+ 配置全量改写

**Files:**
- Modify: `.gitattributes`
- Rename: `models/{sevncevision,yoloe}/* → models/yolo_detect/`、`models/yolov8n/* → models/yolo_pose/`、`models/action_recognition/* → models/action/`、`models/relateanything/* → models/relation/`
- Modify: 37 个引用旧路径的配置（config/、build/api_state/，脚本枚举）

**Interfaces:**
- Produces: 目录映射 `detect→models/yolo_detect, pose→models/yolo_pose, action→models/action, relation→models/relation`（T2/T3/T5 共用）。

- [ ] **Step 1: .gitattributes 先行**（必须在 git mv 之前）：
  - 三条真 LFS 精确路径改到新位置：`models/yoloe/yoloe-v8s-seg.pt → models/yolo_detect/yoloe-v8s-seg.pt`；`models/relateanything/model.pth → models/relation/model.pth`；`models/relateanything/text_student.pt → models/relation/text_student.pt`
  - 追加三行排除（保纯 rename）：`models/yolo_pose/yolov8n_pose.onnx -filter -diff -merge -text`（另两个同）
- [ ] **Step 2: git mv**。yoloe 与 sevncevision 逐文件并入 yolo_detect（先 `ls` 确认无同名冲突）；其余整目录 `git mv models/<旧> models/<新>`。
- [ ] **Step 3: 验证暂存区纯 rename** — `git diff --cached --stat -M | head -50`，Expected: 全部 R100（或接近），无任何 Bin 内容变更行；`git status --short models/` 中三个 yolov8n 文件不再出现 M。若有内容变更：停下查 .gitattributes，不得提交。
- [ ] **Step 4: 配置改写脚本**（python，枚举 config/ 与 build/api_state/ 下 *.json）：五条子串替换 `models/sevncevision/→models/yolo_detect/`、`models/yoloe/→models/yolo_detect/`、`models/yolov8n/→models/yolo_pose/`、`models/action_recognition/→models/action/`、`models/relateanything/→models/relation/`。
- [ ] **Step 5: grep 验收** — `grep -rn "models/sevncevision\|models/yoloe/\|models/yolov8n/\|models/action_recognition/\|models/relateanything/" config/ build/api_state/`，Expected: 零命中。
- [ ] **Step 6: 运行时验证** — `cd build && cmake --build . --target ai_stream_server -j`（模型路径变了但代码未变，可跳过重编）；重启 8080（kill pid + 既有 env setsid 启动配方），build+start media_ai_demo，Expected: 检测引擎从 models/yolo_detect/ 加载成功、HLS 200、日志无 model load failed。
- [ ] **Step 7: Commit**（只 add .gitattributes、models 重命名、被改写的 config/ 文件；build/api_state 不入库）`refactor(models): regroup model dirs by inference category (pure rename)`

### Task 2: 模型列表接口

**Files:**
- Modify: `src/http/api_server.cpp`（路由注册区 + 新 handler）、`src/http/api_server.h`（声明）

**Interfaces:**
- Produces: `GET /api/v1/models?category=detect|pose|action|relation` → `{"category":str,"dir":str,"files":[{"name":str,"path":str,"size":int,"mtime_ms":int}]}`（mtime 倒序；path 为 `models/<dir>/<name>` 相对形式；目录不存在→files:[]；非法 category→400）。鉴权沿用现有 /api/v1 中间件。

- [ ] **Step 1: 实现 handler**：category→目录静态映射（Global Constraints 四条）；`fs::directory_iterator` 只收 regular file；mtime 换算沿用 handleEvidenceList 的写法；排序后输出。注册 `server_.Get("/api/v1/models", ...)`。
- [ ] **Step 2: 冒烟（含 Review Focus 6）** — CUDA 服务端重启后：
  `curl -s -H 'Authorization: Bearer yanfa' ':8080/api/v1/models?category=detect'` → files 含 20260921_sevnce_9_cls_nms_trans_640.engine 与 yoloe_v8s_child_wall_gate.engine；
  `category=relation` → 含 relateanything.engine 与 predicate_bank.json；
  四个合法 category 均 200 且 files 为数组；非法 `category=xxx` → 400。
  目录不存在→空列表分支：代码走查确认 `fs::is_directory` 守卫（无单测通道，记录于报告）。
- [ ] **Step 3: ctest 无回归 + Commit** `feat(api): list models by inference category`

### Task 3: engine 校验 + 上传接口

**Files:**
- Create: `include/ai_stream/hal/trt_engine_check.h`、`src/hal/infer/nvidia/trt_engine_check.cpp`、`src/hal/infer/trt_engine_check_stub.cpp`
- Modify: `src/hal/CMakeLists.txt`（WITH_TENSORRT 分支加 trt_engine_check.cpp，else 加 stub）、`src/http/api_server.cpp`（upload handler + `set_payload_max_length` 16MB→2GB）、`src/http/api_server.h`
- Test: `tests/unit/core/test_trt_engine_check.cpp`（+ tests/unit/CMakeLists.txt test_core 源列表）

**Interfaces:**
- Consumes: `TrtCore::loadEngine(const std::string&, const char*)`（src/hal/infer/nvidia/trt_core.h:53）。
- Produces: `namespace ai_stream::hal { bool checkTrtEngineFile(const std::string& path, std::string& err); }` — TRT 构建：TrtCore 实例 loadEngine，成功 true（RAII 析构释放 GPU），失败 false+err；非 TRT 构建恒 false，err="TensorRT not enabled"。
- Produces: `POST /api/v1/models/upload?category=<c>&name=<n>`（raw body=文件字节）→ 成功返回 T2 的 file 条目；失败 `{"error":...}` + 400/403/409/413。

- [ ] **Step 1: 写失败测试**（test_trt_engine_check.cpp）

```cpp
TEST(TrtEngineCheck, RejectsGarbageFile) {
    // 写临时文件 64 字节随机内容
    std::string err;
    EXPECT_FALSE(ai_stream::hal::checkTrtEngineFile(tmp_path, err));
    EXPECT_FALSE(err.empty());
}
#ifndef WITH_TENSORRT
TEST(TrtEngineCheck, StubReportsUnavailable) {
    std::string err;
    EXPECT_FALSE(ai_stream::hal::checkTrtEngineFile("/nonexistent.engine", err));
    EXPECT_NE(err.find("TensorRT"), std::string::npos);
}
#endif
```

- [ ] **Step 2: RED** — `cd build-check/cpu-final && cmake --build . --target test_core -j && ./tests/unit/test_core --gtest_filter='TrtEngineCheck*'`，Expected: 链接失败（符号不存在）。
- [ ] **Step 3: 实现**：头文件声明上述签名；TRT 版 `TrtCore core; bool ok = core.loadEngine(path, "EngineCheck"); if(!ok) err="deserializeCudaEngine failed (平台/TensorRT 版本不匹配或文件损坏)"; return ok;`；stub 版恒 false。CMake 按 WITH_TENSORRT 分支二选一。
- [ ] **Step 4: GREEN + 全量 ctest**（178+2）。
- [ ] **Step 5: upload handler**：dev 校验（沿用 `roleOf(req)!="dev"→403` 模式）；category 映射校验；name 消毒：仅 `[A-Za-z0-9._-]`、禁 `..`、必须白名单扩展名结尾（否则 400）；`req.body.size()>2GB→413`；目标存在→409；写 `models/<dir>/.<name>.uploading` 临时文件；`.engine` 调 checkTrtEngineFile，失败→删临时+400；成功 `fs::rename` 原子落盘；返回 file 条目。上传全程互斥锁（串行化 GPU 校验）。`set_payload_max_length(2ull*1024*1024*1024)`。
- [ ] **Step 6: 冒烟（Review Focus 2/3）** — CUDA 服务端重启：
  a) 合法：`cp models/yolo_detect/yoloe_v8s_child_wall_gate.engine /tmp/opencode/up.engine` 后 `curl -X POST --data-binary @/tmp/opencode/up.engine -H 'Authorization: Bearer yanfa' ':8080/api/v1/models/upload?category=detect&name=smoke_test.engine'` → 200 且列表可见；随后删除该测试文件。
  b) 损坏 engine：64 字节垃圾 → 400，`ls models/yolo_detect/.*uploading` 无残留。
  c) 穿越：`name=../../evil.engine` → 400；`name=/abs.engine` → 400。
  d) impl token（shishi）→ 403；重名再传 a → 409；`name=x.exe` → 400。
- [ ] **Step 7: Commit** `feat(api): model upload with TensorRT engine validation`

### Task 4: 前端结构化字段渲染（全量 17 项）

**Files:**
- Create: `web/pipeline-editor/src/graph/structuredFields.ts`、`web/pipeline-editor/tests/structuredFields.test.mjs`
- Modify: `src/schema/nodeSchema.ts`（FieldType/FieldDef 扩展 + 17 字段改型）、`src/components/FieldInput.tsx`（新渲染器）、`package.json`（test:unit 追加）

**Interfaces:**
- Produces: `FieldType` 增加 `'size'|'vec3'|'object'|'map'|'model'`；`FieldDef` 增加 `fields?: Record<string, FieldDef>`（object 子 schema）、`category?: 'detect'|'pose'|'action'|'relation'`（model）、`mapValue?: 'int'|'question'`（map）。
- Produces: `mergeStructuredValue(original: unknown, edited: Record<string, unknown>): Record<string, unknown>` — edited 覆盖同名键，original 独有键保留；`unionObjectKeys(fields: Record<string, FieldDef> | undefined, value: unknown): string[]` — schema 键 ∪ 值已有键（去重，schema 序优先）。
- Consumes（T5）: FieldInput 对 `type:'model'` 先渲染为文本框占位，T5 替换为下拉。

- [ ] **Step 1: 写失败测试**（structuredFields.test.mjs，esbuild 打包 structuredFields.ts，模式同 runtimeStats.test.mjs）

```js
// 未知键保留（Review Focus 1）
const orig = { enabled: false, server: 'ftp.x', port: 21, username: 'u' };
const edited = { enabled: true, port: 22 };
assert.deepStrictEqual(mergeStructuredValue(orig, edited),
  { enabled: true, server: 'ftp.x', port: 22, username: 'u' });
// 非对象 original 容错
assert.deepStrictEqual(mergeStructuredValue(null, { a: 1 }), { a: 1 });
// 键并集：schema 序优先 + 值独有键追加
assert.deepStrictEqual(
  unionObjectKeys({ enabled: { type: 'bool' } }, { enabled: false, server: 'x' }),
  ['enabled', 'server']);
```

- [ ] **Step 2: RED** — `node tests/structuredFields.test.mjs`，Expected: 模块不存在。
- [ ] **Step 3: 实现 structuredFields.ts**（两个纯函数，签名见上）。
- [ ] **Step 4: GREEN**。
- [ ] **Step 5: FieldInput 渲染器**：
  - `size`：宽/高两个 number 输入，值 `{width,height}`（缺省 640）
  - `vec3`：三个 number 输入，值 `[n,n,n]`
  - `object`：`unionObjectKeys(f.fields, value)` 逐键递归 FieldInput（子 FieldDef 来自 f.fields，无则按值类型推断 bool/number/string）；onChange 用 mergeStructuredValue 写回
  - `map`：KV 行列表（增/删行），mapValue='int'→key 文本+value 数字；'question'→key 文本+value 对象 `{question}` 的 textarea；写回为对象
  - 渲染仅在 PropertyPanel rawMode 关闭路径（FieldInput 本就只在普通模式被调用，无需改 PropertyPanel）
- [ ] **Step 6: schema 17 字段改型**（spec §6 表逐项）：queue×5→object{capacity:int,drop_policy:enum[drop_newest,drop_oldest,block]}；input_size→size；inference→object{enabled:bool,role:enum[stream,record,analyze],min_fps:number,max_fps:number,priority:int}；mean/std→vec3；class_offsets→map(int)；prompts→map(question)；evidence.video→object{enabled:bool,pre_frames:int,post_frames:int,fps:int,encoder:string,output_dir:path}；evidence.snapshot→object{enabled:bool,output_dir:path}；rollover→object{enabled:bool,retention_hours:int,check_interval_min:int}；ftp→object{enabled:bool}（其余键靠并集兜底）；osd_draw.snapshot→object{enabled:bool,interval:int,dir:path}；panel→object{enabled:bool}。
- [ ] **Step 7: 验证** — `npx tsc --noEmit && npm run build && npm run test:unit` 全绿；部署 dist 到 build/web/...；人工：检测节点输入尺寸为两个数字框、queue 为 int+下拉、ftp 展开 server/port 可编辑、原始 JSON 按钮仍可用。
- [ ] **Step 8: Commit** `feat(web): structured renderers for all json fields`

### Task 5: 模型下拉 + 上传 UI

**Files:**
- Modify: `src/api/client.ts`、`src/components/FieldInput.tsx`（model 渲染器）、`src/schema/nodeSchema.ts`（4 个 model_path + predicate_bank 改型）、`src/components/PropertyPanel.tsx` 与 `src/App.tsx`（role 传递，若 FieldInput 需要）

**Interfaces:**
- Consumes: T2 列表接口、T3 上传接口、T4 的 FieldDef.category。
- Produces: `api.modelsList(s, category)` → `{ok,json}`；`api.modelsUpload(s, category, name, body: ArrayBuffer)` → fetch POST raw body + Authorization 头。

- [ ] **Step 1: client.ts 两个方法**（modelsUpload 用 fetch，`Content-Type: application/octet-stream`）。
- [ ] **Step 2: FieldInput model 渲染器**：挂载/聚焦时拉 modelsList(category)；EditableCombo options=files.map(f=>f.path)（predicate_bank 字段过滤 `.json` 结尾）；值仍为路径字符串，手填保留；dev 角色显示「上传」按钮 → `<input type=file>` → modelsUpload → 成功后刷新列表并 onChange(新 path)；失败 alert 错误信息。role 经 PropertyPanel→FieldInput 可选 prop 传递（默认 'dev' 之外的角色隐藏按钮）。
- [ ] **Step 3: schema 改型**：detection_infer.detector_config.model_path→model(category detect)；pose_infer.model_path→model(pose)；action_recognition_videomae.model_path→model(action)；relation_recognition.model_path→model(relation)；predicate_bank→model(relation)。
- [ ] **Step 4: 验证** — tsc/build/test:unit 绿；部署；人工：四类节点下拉列出对应目录（detect 含 sevncevision+yoloe 合并后的文件）、手填 .om 路径可保存、dev 上传一个小 .json 到 relation 成功并自动选中、impl 登录看不到上传按钮。
- [ ] **Step 5: Commit** `feat(web): model dropdown selection and upload UI`

### Task 6: 全量验收

- [ ] **Step 1:** ctest（build-check/cpu-final）全绿；CUDA 服务端构建；前端 tsc/build/全部测试绿。
- [ ] **Step 2:** spec §8 六条逐项核对（grep 零命中、纯 rename 提交核对、上传冒烟复跑、demo 推流 HLS 200）。
- [ ] **Step 3:** 清理冒烟产物（smoke_test.engine、/tmp 临时文件）；Commit（如有遗漏修补）`chore: model management acceptance cleanup`
