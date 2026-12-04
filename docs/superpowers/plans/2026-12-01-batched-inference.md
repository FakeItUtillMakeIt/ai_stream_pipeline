# 跨流水线共享批量推理 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让同一模型的多条流水线把帧合并成 batch，由单个 TensorRT execution context 一次 forward，提升 4/8 路吞吐并避免每路重复加载模型。

**Architecture:** 新增 `SharedBatchWorker`（请求队列 + 合批线程）和 `SharedBatchWorkerPool`（按模型配置复用 worker）。`DetectionInferNode` 增加 batched client 模式：节点不本地加载引擎，`flushBatch()` 把帧提交给 worker，worker 调用该模型专属的 `DetectionInferNode::processBatchForShared()`，再把结果拆回各节点。现有 skip 缓存、满帧输出和指标逻辑保持不变。

**Tech Stack:** C++17, TensorRT, CUDA, GTest, nlohmann/json, React/Vite

**Spec:** `docs/superpowers/specs/2026-12-01-batched-inference-design.md`

## Global Constraints

- 同一 worker 的 key 必须包含：模型路径、input size、precision、device_id、backend、input_nv12、类别名、置信度阈值。
- 默认 `max_batch=8`，`batch_wait_ms=25`；环境变量 `AI_STREAM_BATCH_MAX`、`AI_STREAM_BATCH_WAIT_MS` 可覆盖，`AI_STREAM_BATCH_MAX` 限制在 `1..32`，`AI_STREAM_BATCH_WAIT_MS` 限制在 `0..200` 且必须小于 submit 超时。
- 开启方式：环境变量 `AI_STREAM_BATCH_INFERENCE=1` 或节点 `detector_config.batch_inference=true`；节点显式配置优先于环境变量。
- batched worker 内只允许一个推理线程；不同模型可以有不同 worker 并行。
- 节点必须保持逐帧输出；推理合批不能降低 draw/sink 输出帧率。
- worker 创建或模型加载失败时，节点回退到本地单节点引擎，不能阻止 pipeline 启动。
- 不提交 `models/yolov8n/*` 的三个 LFS 误报项。
- 每个任务结束必须执行对应测试；最终执行 CPU `ctest`、CUDA `ai_stream_server` 构建、前端 `tsc --noEmit` 和 `vite build`。

## Review Focus

- 客户端停止/worker 销毁时仍有请求在队列或推理中：必须唤醒所有 future，不能永久阻塞节点线程。
- 请求帧数大于 `max_batch`、队列中请求大小不一时：不能无限等待或饿死，必须拆批或拒绝并报错。
- 一个 batch 内推理抛异常或返回结果数量不足：所有相关请求都要失败/补齐，不能只处理前几个。
- 同模型但 precision/backend/类别名不同：必须落到不同 worker，不能错误共享。
- batched 节点设置显式 `max_fps`，以及非 batched 节点与 batched 节点共存：调度语义不能互相污染。

---

### Task 1: SharedBatchWorker 合批内核

**Files:**
- Create: `src/nodes/infer/shared_batch_worker.h`
- Create: `src/nodes/infer/shared_batch_worker.cpp`
- Test: `tests/unit/nodes/test_shared_batch_worker.cpp`
- Modify: `tests/unit/CMakeLists.txt`

**Interfaces:**
- Produces:
```cpp
using BatchProcessFn = std::function<
    std::vector<std::shared_ptr<core::InferenceResultPacket>>(
        const std::vector<std::shared_ptr<core::VideoFramePacket>>&)>;

class SharedBatchWorker {
public:
    SharedBatchWorker(std::string label, int max_batch, int wait_ms,
                      BatchProcessFn process);
    ~SharedBatchWorker();

    std::vector<std::shared_ptr<core::InferenceResultPacket>> submit(
        std::vector<std::shared_ptr<core::VideoFramePacket>> frames);

    nlohmann::json snapshot() const;
    std::string formatPrometheus() const;

private:
    void run();
};
```
- `submit` 接收 1..max_batch 帧；超过 max_batch 抛 `std::invalid_argument`。
- `submit` 最多等待 5 秒；超时抛 `std::runtime_error`。
- `snapshot()` 返回 `label/max_batch/wait_ms/queue_depth/batches/frames/avg_batch/avg_wait_ms/avg_infer_ms`。
- `formatPrometheus()` 只输出样本行 `ai_stream_batch_worker_frames_total`、`batches_total`、`avg_batch`、`avg_wait_ms`、`avg_infer_ms`（不带 `# HELP/# TYPE`），label 使用 `model`；元数据由 Task 2 的 pool 统一输出一次。

- [ ] **Step 1: 写失败测试**

```cpp
TEST(SharedBatchWorkerTest, BatchesConcurrentRequests) {
    std::mutex mu;
    int max_seen = 0;
    SharedBatchWorker worker("test", 8, 50,
        [&](const std::vector<std::shared_ptr<VideoFramePacket>>& frames) {
            std::lock_guard<std::mutex> lock(mu);
            max_seen = std::max(max_seen, static_cast<int>(frames.size()));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            std::vector<std::shared_ptr<InferenceResultPacket>> out;
            for (auto& f : frames) {
                auto r = std::make_shared<InferenceResultPacket>();
                r->frame_id = f->frame_id;
                r->source_frame = f;
                out.push_back(r);
            }
            return out;
        });

    std::vector<std::thread> threads;
    std::vector<std::shared_ptr<InferenceResultPacket>> results(8);
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&, i] {
            results[i] = worker.submit({makeTestFrame(i)})[0];
        });
    }
    for (auto& t : threads) t.join();

    EXPECT_GE(max_seen, 2);
    for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(results[i]);
        EXPECT_EQ(results[i]->frame_id, i);
    }
}
```

同时增加：

- `RespectsMaxBatch`：8 个并发请求，max_batch=4，观察到的 batch 不超过 4，且至少 2 批。
- `TimeoutReturnsSingle`：单个请求等待 `wait_ms=30` 后仍返回结果。
- `ProcessExceptionFailsSubmit`：process 抛异常，`submit` 抛 `std::runtime_error`。
- `DestroyWakesPendingRequests`：process 阻塞时销毁 worker，所有 pending future 收到异常。
- `SnapshotReportsAverages`：检查 `avg_batch >= 1`、`frames` 计数正确。

- [ ] **Step 2: 运行测试确认失败**

Run:
```bash
cmake --build build-check/cpu-final --target test_nodes -j8
./build-check/cpu-final/tests/unit/test_nodes --gtest_filter='SharedBatchWorkerTest.*'
```
Expected: 编译失败，提示 `shared_batch_worker.h` 不存在。

- [ ] **Step 3: 实现 worker**

实现要求：

- 构造函数启动一个常驻线程。
- `submit` 将请求放入 `std::deque<std::shared_ptr<Request>>`，每个请求持有 `std::promise`，然后 `future.get()`。
- worker 线程取第一批后，在 `wait_ms` 内继续收集请求，直到 `max_batch` 或超时。
- 请求按整包处理；放不进当前 batch 的请求留在队列。
- 将 batch 展平后调用 `process_fn_`，再按每个请求的帧数切片。
- 结果数量不足时给缺失请求返回空结果；process 抛异常时对所有相关请求 `set_exception`。
- 析构时设置 `running_=false`，唤醒线程，给未处理请求设置异常并 join。
- 统计值用独立 mutex 或原子变量保护。

- [ ] **Step 4: 运行测试确认通过**

Run:
```bash
cmake --build build-check/cpu-final --target test_nodes -j8
./build-check/cpu-final/tests/unit/test_nodes --gtest_filter='SharedBatchWorkerTest.*'
```
Expected: 全部 PASS。

- [ ] **Step 5: 提交**

```bash
git add src/nodes/infer/shared_batch_worker.h src/nodes/infer/shared_batch_worker.cpp tests/unit/nodes/test_shared_batch_worker.cpp tests/unit/CMakeLists.txt
git commit -m "feat(infer): add shared batch inference worker"
```

---

### Task 2: SharedBatchWorkerPool + DetectionInfer 公共接口

**Files:**
- Create: `src/nodes/infer/shared_batch_worker_pool.h`
- Create: `src/nodes/infer/shared_batch_worker_pool.cpp`
- Modify: `include/ai_stream/hal/i_detection_inference_engine.h`
- Modify: `src/hal/infer/nvidia/tensorrt_detection_engine.h`
- Modify: `src/hal/infer/nvidia/tensorrt_detection_engine.cpp`
- Modify: `src/nodes/infer/detection_infer.h`
- Modify: `src/nodes/infer/detection_infer.cpp`
- Modify: `src/nodes/CMakeLists.txt`
- Test: `tests/unit/nodes/test_shared_batch_worker.cpp`

**Interfaces:**
- Consumes Task 1 的 `SharedBatchWorker`。
- 给 `DetectionInferNode` 增加 public 接口（本任务只加接口和最小实现，不接 onStartup/flush）：
```cpp
void setBatchInferenceEnabled(bool enabled);
int getMaxSupportedBatchSize() const;
std::vector<std::shared_ptr<core::InferenceResultPacket>> processBatchForShared(
    const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames);
```
- `setBatchInferenceEnabled` 只设置标志；`getMaxSupportedBatchSize` 调 `engine_->getMaxSupportedBatchSize()`；`processBatchForShared` 调私有 `processBatch`。
- Produces:
```cpp
struct SharedBatchWorkerSpec {
    std::string model_path;
    std::string precision;
    int input_width = 640;
    int input_height = 640;
    int device_id = 0;
    int max_batch = 8;
    int backend = 0;              // static_cast<int>(hal::DetectionBackend)
    bool input_nv12 = false;
    std::vector<std::string> class_names;
    float confidence = 0.25f;

    std::string key() const;
};

class SharedBatchWorkerPool {
public:
    static SharedBatchWorkerPool& instance();
    std::shared_ptr<SharedBatchWorker> acquire(const SharedBatchWorkerSpec& spec);
    nlohmann::json snapshot() const;
    std::string formatPrometheus() const;
    void reset();
};
```
- key 由 `model_path|input|precision|device|backend|nv12|class_names|confidence` 组成。
- `acquire` 同 key 返回同一 worker；不同 key 创建不同 worker。
- Prometheus/worker label 使用 `model_path#<key 短哈希>`，保证同模型不同配置也是唯一 series。
- worker 创建失败返回 `nullptr`，不缓存失败项。

- [ ] **Step 1: 写 key/复用测试**

```cpp
TEST(SharedBatchWorkerPoolTest, SameSpecSharesKeyAndDifferentSpecDoesNot) {
    SharedBatchWorkerSpec a;
    a.model_path = "/models/a.engine";
    a.input_width = 640;
    a.input_height = 640;
    a.max_batch = 8;
    a.class_names = {"person", "helmet"};

    SharedBatchWorkerSpec b = a;
    EXPECT_EQ(a.key(), b.key());

    b.precision = "fp32";
    EXPECT_NE(a.key(), b.key());

    b = a;
    b.class_names = {"person"};
    EXPECT_NE(a.key(), b.key());

    b = a;
    b.input_nv12 = true;
    EXPECT_NE(a.key(), b.key());

    b = a;
    b.confidence = 0.4f;
    EXPECT_NE(a.key(), b.key());
}
```
- 如果无法在不加载真实模型的情况下测试 `acquire`，此任务只测 key；真实 acquire 在 Task 5 运行时验证。
- `reset()` 仅用于测试/服务退出清理。

- [ ] **Step 2: 运行测试确认失败**

Run:
```bash
cmake --build build-check/cpu-final --target test_nodes -j8
./build-check/cpu-final/tests/unit/test_nodes --gtest_filter='SharedBatchWorkerPoolTest.*'
```
Expected: 编译失败，提示 pool header 不存在。

- [ ] **Step 3: 实现 pool 与 worker 执行器**

实现要求：

- pool 只保存 `std::weak_ptr<SharedBatchWorker>`；节点对象持有 `shared_ptr` lease，最后一个 lease 释放后 worker 自动析构。
- `AI_STREAM_BATCH_MAX` 覆盖 spec 并 clamp `1..32`；`AI_STREAM_BATCH_WAIT_MS` 覆盖等待并 clamp `0..200`。
- `acquire` 在 pool mutex 内查表；命中且未过期直接返回。
- 未命中时创建 `DetectionInferNode` 作为执行器：
  - `setName("batch_worker")`。
  - `setBatchInferenceEnabled(false)`，强制本地引擎模式。
  - `setExtraParam("share_model", false)`。
  - `setInputSize(spec.input_width, spec.input_height)`。
  - `setBatchSize(spec.max_batch)`。
  - `setDeviceId(spec.device_id)`。
  - `setPrecision(spec.precision)`。
  - `setInferenceBackend(static_cast<hal::DetectionBackend>(spec.backend))`。
  - `setClassNames(spec.class_names)`。
  - `setConfidenceThreshold(spec.confidence)`。
  - `setExtraParam("input_nv12", spec.input_nv12)`。
  - `loadModel(spec.model_path)`；失败返回 nullptr。
- 加载成功后向执行器查询实际最大 batch（TensorRT 从 optimization profile 读取）；实际值取 `min(spec.max_batch, profile_max)`。小于 2 时返回 nullptr，客户端回退本地引擎。
- 用 lambda 捕获执行器并调用 `processBatchForShared(frames)` 创建 `SharedBatchWorker`，worker 的 `max_batch` 使用实际可用值。
- 在 `DetectionInferNode` 实现上面的三个 public 方法；本任务不改变 `loadModel`/`onStartup`/`flushBatch` 的既有行为。
- 为支持上面的探测，给 `IDetectionInferenceEngine` 增加：
```cpp
virtual int getMaxSupportedBatchSize() const { return 1; }
```
`TensorrtDetectionEngine` 覆盖该方法，读取 input tensor 的 optimization profile `kMAX` batch；无 profile 时读取静态 tensor shape。
- `snapshot()` 返回数组，每个元素附带 `model_path`。
- `formatPrometheus()` 汇总所有 worker 的指标：worker 只输出样本行（不带 `# HELP/# TYPE`），pool 对每个指标统一输出一次 HELP/TYPE。

- [ ] **Step 4: 运行测试确认通过**

Run:
```bash
cmake --build build-check/cpu-final --target test_nodes -j8
./build-check/cpu-final/tests/unit/test_nodes --gtest_filter='SharedBatchWorkerPoolTest.*'
```
Expected: 全部 PASS。

- [ ] **Step 5: 提交**

```bash
git add src/nodes/infer/shared_batch_worker_pool.h src/nodes/infer/shared_batch_worker_pool.cpp src/nodes/infer/detection_infer.h src/nodes/infer/detection_infer.cpp include/ai_stream/hal/i_detection_inference_engine.h src/hal/infer/nvidia/tensorrt_detection_engine.h src/hal/infer/nvidia/tensorrt_detection_engine.cpp src/nodes/CMakeLists.txt tests/unit/nodes/test_shared_batch_worker.cpp
git commit -m "feat(infer): add shared batch worker pool"
```

---

### Task 3: DetectionInfer batched client + 调度标志

**Files:**
- Modify: `src/nodes/infer/detection_infer.h`
- Modify: `src/nodes/infer/detection_infer.cpp`
- Modify: `src/core/async_pipeline_manager.cpp`
- Modify: `include/ai_stream/core/inference_scheduler.h`
- Modify: `src/core/inference_scheduler.cpp`
- Modify: `tests/unit/core/test_inference_scheduler.cpp`
- Modify: `tests/unit/nodes/test_detection_scheduler.cpp`

**Interfaces:**
- Consumes Task 2 已有的 `setBatchInferenceEnabled`、`getMaxSupportedBatchSize`、`processBatchForShared`。
- `DetectionInferNode` 再新增 test hook：
```cpp
void setBatchWorkerForTest(std::shared_ptr<SharedBatchWorker> worker);
```
- `InferenceScheduler::registerNode` 增加最后参数：
```cpp
void registerNode(..., int priority, bool batched = false);
```
- `NodeState` 增加 `bool batched = false`。
- batched 节点在 `tick()` 中：无显式 `max_fps` 时 `target_fps=0`；有显式上限时直接取 `max_fps`；不走 pipeline 公平分配和 GPU 压力降频。

- [ ] **Step 1: 写调度失败测试**

```cpp
TEST_F(InferenceSchedulerTest, BatchedNodesIgnoreFairShareButHonorExplicitMax) {
    scheduler().registerNode("p1", "a", 2, 0, 1, true);
    scheduler().registerNode("p2", "b", 2, 0, 1, true);
    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    auto snap = scheduler().snapshot();
    EXPECT_DOUBLE_EQ(findNode(snap, "p1", "a").value("target_fps", -1.0), 0.0);
    EXPECT_DOUBLE_EQ(findNode(snap, "p2", "b").value("target_fps", -1.0), 0.0);

    scheduler().registerNode("p3", "c", 2, 10, 1, true);
    scheduler().tick(2000, 100, 8000, 10, 100, 16);
    snap = scheduler().snapshot();
    EXPECT_DOUBLE_EQ(findNode(snap, "p3", "c").value("target_fps", -1.0), 10.0);

    // 混合部署：batched 节点不能把非 batched 的公平分配分母抬高。
    scheduler().registerNode("p4", "d", 2, 15, 1, false);
    scheduler().registerNode("p5", "e", 2, 15, 1, false);
    scheduler().tick(3000, 100, 8000, 10, 100, 16);
    snap = scheduler().snapshot();
    EXPECT_DOUBLE_EQ(findNode(snap, "p4", "d").value("target_fps", -1.0), 10.606601717798211);
}
```

- [ ] **Step 2: 写节点失败缓存测试**

在 `tests/unit/nodes/test_detection_scheduler.cpp` 增加：

```cpp
TEST_F(DetectionSchedulerTest, BatchFailureReusesCachedDetections) {
    int calls = 0;
    auto fake = std::make_shared<SharedBatchWorker>("fake", 8, 1,
        [&](const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
            if (++calls == 2) throw std::runtime_error("fake batch failure");
            auto r = std::make_shared<core::InferenceResultPacket>();
            r->frame_id = frames[0]->frame_id;
            r->source_frame = frames[0];
            for (int i = 0; i < 3; ++i) {
                core::InferenceResultPacket::BBox box;
                box.confidence = 0.9f;
                r->detections.push_back(box);
            }
            return std::vector<std::shared_ptr<core::InferenceResultPacket>>{r};
        });

    auto infer = std::make_shared<DetectionInferNode>();
    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 8},
            {"batch_inference", true}
        }}
    };
    infer->setName("infer_batch_fail");
    ASSERT_TRUE(infer->configure("infer_batch_fail", params));
    infer->setBatchWorkerForTest(fake);
    ASSERT_TRUE(infer->start());

    infer->pushData(makeFrame(1, 1000));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    infer->pushData(makeFrame(2, 2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // 失败帧必须复用上一轮缓存并标记 skipped，不能把缓存清空。
    // 通过第二个输出包断言 detections.size()==3 && inference_skipped==true。
    infer->stop();
}
```

实现时用现有 `CollectNode` 捕获第二个结果并断言。

再加一个强制 batch=1 的回归测试：

- 配置 `batch_size=8` + `batch_inference=true`；
- 连续快速 push 8 帧，不要逐帧等待输出；
- fake worker 记录每次 `submit` 的帧数；
- 断言 worker 至少被调用 8 次，且每次 `frames.size()==1`（如果节点本地 batch 没被强制为 1，会收到一个 8 帧请求）。

- [ ] **Step 3: 运行调度/节点测试确认失败**

Run:
```bash
cmake --build build-check/cpu-final --target test_core test_nodes -j8
./build-check/cpu-final/tests/unit/test_core --gtest_filter='InferenceSchedulerTest.BatchedNodes*'
./build-check/cpu-final/tests/unit/test_nodes --gtest_filter='DetectionSchedulerTest.BatchFailure*'
```
Expected: 编译失败，`registerNode` 没有第 6 个参数 / `setBatchWorkerForTest` 不存在。

- [ ] **Step 4: 实现调度标志 + DetectionInfer 接入**

`DetectionInferNode`：

- 构造函数读取 `AI_STREAM_BATCH_INFERENCE` 设置 `batch_inference_enabled_`。
- `IInferNode::configure` **先解析 `batch_inference`，再解析 `batch_size`**；batched 模式下 `setBatchSize` 强制 `1`，忽略 `auto_batch` 写入的更大值。
- `setExtraParam` 支持 `batch_inference`。
- `loadModel`：batched 时只保存 `model_path_` 并返回 true，不本地加载。
- `onStartup`：
  - 若 `batch_worker_` 已存在（stop/start 场景）直接复用。
  - 否则 batched 时构造 `SharedBatchWorkerSpec` 并 `pool.acquire`。
  - 成功则 `batch_worker_` 保存；失败则记录错误、关闭 batched，并调用 `loadModel(model_path_)` 重新走完整文件检查/本地引擎路径；模型缺失必须返回 false，不能静默 mock。
  - 调用 `scheduler.registerNode(..., batch_worker_ != nullptr)`。
- `flushBatch`：
  - 有 `batch_worker_` 时用 `batch_worker_->submit(run_frames)` 替代 `processBatch(run_frames)`。
  - `submit` 异常/超时：记录日志，标记 `run_failed=true`，不更新 `last_detections_`；所有 run 帧用上一轮缓存构造 `inference_skipped=true` 的结果。
  - `batch_infer_ms` 仍记录，`reportInference` 保持调用。
- `processBatchForShared` 直接调用私有 `processBatch`，但必须让内部推理异常/显式失败向外抛出（`processBatch` 的 catch 在共享路径 rethrow，或设置失败标志后由 wrapper 抛 `runtime_error`），这样 `SharedBatchWorker` 才会 fail 整批并让客户端复用缓存。本地非共享路径保持原有“记录并返回空结果”行为。
- `onShutdown` **不重置** `batch_worker_`，让 worker 在 pipeline stop/start 间保留；节点析构时 shared_ptr 自动释放 lease。
- `IInferNode::configure` 解析 `detector_config.conf_threshold` 并调用 `setConfidenceThreshold`（否则 worker key 无法反映配置）。
- `AsyncPipelineManager::auto_batch` 遇到 `detector_config.batch_inference=true` 或环境变量 `AI_STREAM_BATCH_INFERENCE=1` 时跳过该节点，不写 `batch_size`。

`InferenceScheduler`：

- `registerNode` 增加 `batched` 参数并写入 NodeState。
- `tick` 对 `st.batched` 分支直接设置 target 后 `continue`，但仍更新 measured fps。
- `tick` 的 `nodes_per_pipeline`、`pipeline_count`、`siblings` 只统计非 batched 节点，避免 batched 节点污染非 batched 的公平分配。
- `snapshot` 增加 `"batched"`。

- [ ] **Step 5: 运行调度测试与节点测试**

Run:
```bash
cmake --build build-check/cpu-final --target test_core test_nodes -j8
./build-check/cpu-final/tests/unit/test_core --gtest_filter='InferenceSchedulerTest.*'
./build-check/cpu-final/tests/unit/test_nodes --gtest_filter='DetectionSchedulerTest.*'
```
Expected: 全部 PASS。

- [ ] **Step 6: 提交**

```bash
git add src/nodes/infer/detection_infer.h src/nodes/infer/detection_infer.cpp include/ai_stream/core/inference_scheduler.h src/core/inference_scheduler.cpp tests/unit/core/test_inference_scheduler.cpp tests/unit/nodes/test_detection_scheduler.cpp
git commit -m "feat(infer): route detection nodes through shared batch worker"
```

---

### Task 4: 指标、配置与大屏展示

**Files:**
- Modify: `src/http/api_server.cpp`
- Modify: `web/pipeline-editor/src/schema/nodeSchema.ts`
- Modify: `web/pipeline-editor/src/components/WallView.tsx`
- Modify: `web/pipeline-editor/src/components/wall.css`
- Modify: `docs/api_reference.md`

**Interfaces:**
- Consumes `SharedBatchWorkerPool::snapshot()` / `formatPrometheus()`。
- `/api/v1/metrics` 新增 `inference.batch_workers` 数组。
- Prometheus 追加 Task 2 的 batch worker 指标。

- [ ] **Step 1: 写前端/API 断言**

如果没有前端测试框架，此任务用构建和运行时 curl 验证：

```bash
curl -sS -H 'Authorization: Bearer yanfa' http://127.0.0.1:8080/api/v1/metrics \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["inference"]["batch_workers"])'
```

有运行中的 worker 时，输出必须包含 `avg_batch`、`avg_wait_ms`、`avg_infer_ms`、`batches`、`frames`。

- [ ] **Step 2: 接入 API**

- `api_server.cpp` 包含 pool header。
- `handleMetricsJson` 解析 `MetricsCollector::formatJson()`，把 `pool.snapshot()` 放入 `j["inference"]["batch_workers"]`。
- `handleMetricsPrometheus` 在原有文本后追加 `pool.formatPrometheus()`。

- [ ] **Step 3: 接入配置与大屏**

- `nodeSchema.ts` 增加：
```ts
'detector_config.batch_inference': {
  type: 'bool',
  label: '跨路合批推理',
  default: false,
  hint: '同模型多路共享一个引擎并按 batch 推理；默认 max_batch=8、等待 25ms',
},
```
- `WallView.tsx` 从 `inference.batch_workers` 读取 worker 列表，在“推理调度”面板显示：
  - 模型名（路径 basename）
  - `avg_batch`
  - `avg_infer_ms`
  - `queue_depth`
- `wall.css` 增加对应紧凑行样式；没有 worker 时显示“未启用”。

- [ ] **Step 4: 更新文档**

`docs/api_reference.md` 增加：

- `AI_STREAM_BATCH_INFERENCE`
- `AI_STREAM_BATCH_MAX`
- `AI_STREAM_BATCH_WAIT_MS`
- `inference.batch_workers`

- [ ] **Step 5: 构建验证**

Run:
```bash
cmake --build build --target ai_stream_server -j8
cd web/pipeline-editor && npx tsc --noEmit && npm run build
```
Expected: 构建通过。

- [ ] **Step 6: 提交**

```bash
git add src/http/api_server.cpp web/pipeline-editor/src/schema/nodeSchema.ts web/pipeline-editor/src/components/WallView.tsx web/pipeline-editor/src/components/wall.css docs/api_reference.md
git commit -m "feat(metrics): expose shared batch worker stats"
```

---

### Task 5: 4/8 路运行时验收与调参

**Files:**
- Verify only；如果默认参数需要调整，修改 `shared_batch_worker_pool.cpp` 或环境变量默认值后提交。

- [ ] **Step 1: 生成 4/8 路同模型测试配置**

用现有 `template1` 配置复制出 N 路，每路：

- 唯一 `id`
- 唯一 `sink1.params.output_url`（例如 `rtmp://localhost/live/batch_test_1`）
- 相同检测模型、`batch_size=1`

放入 `/tmp/opencode/batch_bench/`，不要提交。

- [ ] **Step 2: 启动测试服务**

```bash
AI_STREAM_STATE_DIR=/tmp/opencode/batch_bench/state \
AI_STREAM_API_TOKEN=yanfa \
AI_STREAM_BATCH_INFERENCE=1 \
AI_STREAM_BATCH_MAX=8 \
AI_STREAM_BATCH_WAIT_MS=25 \
./build/examples/http_server/ai_stream_server 127.0.0.1 18890
```

构建并启动 4 路，再启动 8 路。

- [ ] **Step 3: 断言 batch 与满帧输出**

查询 `/api/v1/metrics`，要求：

- 4 路：`batch_workers[0].avg_batch >= 2`
- 8 路：`batch_workers[0].avg_batch >= 3`
- 每路 `sink1` 的 `fps` 保持在输入帧率附近（约 24~25 FPS）
- `batches > 0`，`frames` 与推理帧数一致
- GPU 显存不随路数线性增长（与独立引擎对比）

- [ ] **Step 4: 对比旧模式**

对同样的 4/8 路配置，用 `AI_STREAM_BATCH_INFERENCE=0` 启动，记录：

- 总推理吞吐
- sink FPS
- GPU 显存
- worker `avg_wait_ms` / `avg_infer_ms`

如果 8 路 `avg_batch < 3`，优先调整 `AI_STREAM_BATCH_WAIT_MS` 到 30~40 再测；不要改每路公平降频逻辑。

- [ ] **Step 5: 提交调参（如有）**

```bash
git add src/nodes/infer/shared_batch_worker_pool.cpp
git commit -m "tune(infer): adjust shared batch defaults"
```

如果没有改动，不产生提交。

---

## Self-Review

- Spec 覆盖：worker 合批、pool、节点接入、scheduler、指标、UI、4/8 路验收均有对应任务。
- 类型一致性：`SharedBatchWorker::submit`、`SharedBatchWorkerPool::acquire`、`DetectionInferNode::processBatchForShared` 在任务间保持一致。
- Review Focus 的“停止时 future 泄漏”落在 Task 1；“结果不足/异常”落在 Task 1；“不同配置误共享”落在 Task 2 key；“显式 max_fps”落在 Task 3 测试；“worker 生命周期”落在 Task 2 weak pool + Task 3 节点 lease；“失败复用缓存”落在 Task 3 节点测试。
- 运行时验收不把临时配置提交进仓库。
