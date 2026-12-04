# 跨流水线共享批量推理设计

日期：2026-12-01  
状态：待确认  
方案：共享模型 + 单 execution context + 跨 pipeline 动态合批（方案 3）

## 1. 目标

让同一模型的多条流水线不再各自推理，而是把同一时刻的帧合并成一个大 batch，一次送入 TensorRT：

```text
Pipeline A frame ─┐
Pipeline B frame ─┤
Pipeline C frame ─┼─> SharedBatchWorker ─> batch=N forward ─> 拆分结果
Pipeline D frame ─┘
```

重点解决 4 路、8 路场景：

- 4/8 路共享一份模型权重和一份 execution context。
- 同一个 batch 内一次 forward 处理多路帧，而不是串行 `batch=1`。
- 各路仍然逐帧输出，draw/sink 帧率不下降。
- 降低显存占用，同时提高 GPU 利用率和总吞吐。

## 2. 已验证的前提

当前 RTX 5060 / TensorRT 10.16 环境实测：

| batch | Batch 延迟 | 单帧吞吐 |
|---|---:|---:|
| 1 | ~1.53 ms | ~650 FPS |
| 2 | ~2.16 ms | ~925 FPS |
| 4 | ~4.03 ms | ~988 FPS |
| 8 | ~7.37 ms | ~1084 FPS |
| 16 | ~15.9 ms | ~1004 FPS |

结论：

- 现有 `.engine` 支持动态 batch，batch 8 是合理的默认上限。
- 合批能提高单帧吞吐，但不是线性翻倍；batch 4~8 后收益趋缓。
- 4/8 路默认使用 `max_batch=8`，16 路也可继续按 8 合批。

## 3. 总体架构

### 3.1 组件

新增：

- `SharedBatchWorker`
  - 一个模型配置对应一个 worker。
  - 内部一个 worker 线程、一个请求队列、一个 `DetectionInferNode` 作为推理执行器。
  - 负责收集请求、合批、调用推理、拆分结果。
- `SharedBatchWorkerPool`
  - 进程级单例，按模型配置 key 复用 worker。
  - 同模型、同输入尺寸、同精度、同设备、同 backend、同类别表的节点共享一个 worker。

修改：

- `DetectionInferNode`
  - 新增 `batch_inference` 模式。
  - 该模式下节点不再本地加载引擎，而是启动时向 worker pool 租用一个 worker。
  - `flushBatch()` 把待推理帧提交给 worker，等待结果后继续走原来的缓存/广播逻辑。

### 3.2 数据流

```text
DetectionInferNode (pipeline A)
  flushBatch()
    -> worker.submit(frames)
       -> SharedBatchWorker queue
          -> batch collect (max 8 / wait 25ms)
          -> DetectionInferNode::processBatchShared(frames)
          -> split results
    <- results
  -> 原有 skipped 缓存 / cost map / broadcast
```

推理执行器仍然复用现有 `DetectionInferNode::processBatch`，避免重写 TensorRT、CUDA、NV12、host backend 路径。

## 4. 合批策略

默认参数：

- `AI_STREAM_BATCH_INFERENCE=1`：全局开启。
- `AI_STREAM_BATCH_MAX=8`：单个 worker 的最大 batch，限制 `1..32`。
- `AI_STREAM_BATCH_WAIT_MS=25`：从第一个请求到达开始的最长等待时间，限制 `0..200`，必须小于 submit 超时。

规则：

1. 队列为空时 worker 阻塞等待。
2. 收到第一个请求后，最多等待 `BATCH_WAIT_MS` 或累计帧数达到 `BATCH_MAX`。
3. 请求按整包处理，不拆包；放不进当前 batch 的请求留到下一批。
4. 批内帧顺序与请求顺序保持一致。
5. 结果按请求拆回，通过 `std::promise` 唤醒各自节点线程。
6. 单个请求最多 `BATCH_MAX` 帧；**batched 客户端强制 `batch_size=1`**，忽略节点 `batch_size`/`auto_batch` 的更大值，避免单个请求占满整个 worker batch。
7. `auto_batch` 对 batched 节点不生效；worker 自己的 batch 上限由 `AI_STREAM_BATCH_MAX` 控制。

默认 25ms 的理由：

- 4 路 25 FPS 时，平均 10ms 到一帧，25ms 可收集 2~3 帧。
- 8 路 25 FPS 时，平均 5ms 到一帧，25ms 可收集 4~5 帧。
- 继续增大到 40ms 才能稳定凑满 8 帧，但会增加 40ms 端到端延迟；25ms 是吞吐和延迟的折中。
- 参数可运行期通过环境变量调整，不需要改代码。

## 5. 调度与背压

- batched 模式下，默认**不参与按节点数的公平降频**。原因是原来的 `15/sqrt(N)` 会把 4/8 路压到很低，合批反而凑不出 batch。
- worker 自身通过队列和 batch 上限限流；节点队列满时继续使用现有 `QueuedNode` 丢帧/背压策略。
- 如果节点显式配置了 `max_fps`，仍按显式值做门控；batched 节点的显式上限**不会被 GPU load factor 或延迟反馈继续压低**。
- 非 batched 节点继续使用现有 `InferenceScheduler`，两种模式可以共存。
- 实现上 batched 节点仍注册到 scheduler，但 `tick()` 对 batched 节点只取 `max_fps`（未配置则为 0），不参与公平分配。
- 后续如需 16 路以上，可在 worker 层增加“队列深度/延迟反馈”，而不是恢复每路公平降频。

## 6. 配置与兼容

新增节点配置：

```json
"detector_config": {
  "batch_inference": true
}
```

兼容规则：

- `batch_inference=true` 时忽略 `share_model` 的旧串行共享模式，batched 模式优先。
- 环境变量 `AI_STREAM_BATCH_INFERENCE=1` 对未显式配置的 detection 节点生效。
- 不同模型、不同输入尺寸、不同 backend、不同类别表、不同置信度、不同 `input_nv12` 的节点自动落到不同 worker。
- worker key 必须覆盖会影响输出语义的所有字段：
  `model_path|input|precision|device|backend|input_nv12|class_names|confidence`。
- 多个不同模型的 worker 各自持有一个 execution context，可以并行运行；同一 worker 内是 batch 并行。
- 只支持同一服务进程内共享；跨进程不共享。
- batched 模式首期要求后端能够报告的动态 batch 上限 `>= 2`。TensorRT 从 optimization profile 读取最大 batch；其他后端默认不支持，回退本地引擎。

## 7. 失败与降级

- worker 创建失败或模型不支持动态 batch：记录错误，节点关闭 batched 后重新走完整 `loadModel` 本地路径；模型文件缺失必须失败，不能静默进入 mock。
- worker 初始化时读取 TensorRT optimization profile 的最大 batch：
  - 实际可用 batch 取 `min(AI_STREAM_BATCH_MAX, profile_max)`；
  - 小于 2 时视为不支持合批，回退本地引擎；
  - 客户端本地回退 batch 固定为 1。
- 单次 batch 推理异常：该批所有请求返回失败，节点**复用上一轮检测缓存**并标记 `inference_skipped`，不能清空 `last_detections_`，也不能让节点线程永久阻塞。
- `submit` 最多等待 5 秒；超时抛出异常，节点复用缓存继续输出。
- 节点停止：不再提交新请求；已提交请求最多等待 5 秒，然后由节点停止流程丢弃。
- worker 生命周期：pool 只持有 `weak_ptr`；节点对象持有 `shared_ptr` lease，因此 pipeline stop/start 不重复加载模型，pipeline 删除/节点销毁后最后一个 lease 释放，worker 自动析构并释放 CUDA 资源。

## 8. 可观测性

`/api/v1/metrics` 增加：

```json
"inference": {
  "batch_workers": [
    {
      "model": "...",
      "max_batch": 8,
      "queue_depth": 0,
      "batches": 100,
      "frames": 620,
      "avg_batch": 6.2,
      "avg_wait_ms": 12.4,
      "avg_infer_ms": 6.8,
      "clients": 8
    }
  ]
}
```

Prometheus 增加：

- `ai_stream_batch_worker_frames_total`
- `ai_stream_batch_worker_batches_total`
- `ai_stream_batch_worker_avg_batch`
- `ai_stream_batch_worker_avg_wait_ms`
- `ai_stream_batch_worker_avg_infer_ms`

大屏推理调度面板显示每个 worker 的 `avg_batch` 和 `infer_ms`。

## 9. 测试

单元测试：

1. 8 个并发请求能合并成一个大 batch，结果按请求正确拆分。
2. `BATCH_MAX` 限制生效，不会超批。
3. 等待超时后单帧也能返回，不永久阻塞。
4. 某个请求异常不会拖死其他请求。
5. 同 key 复用 worker，不同 key 不共享。
6. worker 销毁时仍在队列中的请求全部收到异常，不永久阻塞。
7. batched 客户端推理失败时复用上一轮缓存，且不覆盖缓存。
8. 节点停止后不再提交请求。

运行时验证：

- 4 路同模型：`avg_batch >= 2`，sink 保持约 25 FPS。
- 8 路同模型：`avg_batch >= 3`，sink 保持约 25 FPS，GPU 显存不随路数线性增长。
- 对比旧串行共享：总推理吞吐提升，单帧延迟增加不超过约 30ms。
- 对比独立引擎：显存明显降低。

## 10. 非目标

- 不做跨进程模型共享。
- 不做多 GPU 调度。
- 不把 relation/action/pose 模型纳入本次合批。
- 不做动态模型热加载。
- 不承诺 16 路以上仍线性扩展；按实测容量决定。

## 11. 代码落点

预计新增：

- `src/nodes/infer/shared_batch_worker.h/.cpp`
- `src/nodes/infer/shared_batch_worker_pool.h/.cpp`
- `tests/unit/nodes/test_shared_batch_worker.cpp`

预计修改：

- `src/nodes/infer/detection_infer.h/.cpp`
- `src/core/async_pipeline_manager.cpp`（auto_batch 跳过 batched 节点）
- `include/ai_stream/hal/i_detection_inference_engine.h`
- `src/hal/infer/nvidia/tensorrt_detection_engine.h/.cpp`
- `src/nodes/CMakeLists.txt`
- `src/http/api_server.cpp`
- `src/core/metrics.cpp`
- `web/pipeline-editor/src/schema/nodeSchema.ts`
- `web/pipeline-editor/src/components/WallView.tsx`
- `docs/api_reference.md`
