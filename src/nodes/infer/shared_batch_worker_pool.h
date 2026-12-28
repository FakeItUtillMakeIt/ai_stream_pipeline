// src/nodes/infer/shared_batch_worker_pool.h
// 跨流水线共享批量推理 worker 池：按模型配置复用 worker，
// pool 只持 weak_ptr，实际生命周期由各调用节点的 shared_ptr lease 决定。
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "shared_batch_worker.h"

namespace ai_stream {
namespace nodes {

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
    std::map<std::string, float> class_thresholds;

    // 由 model_path|input|precision|device|backend|nv12|class_names|confidence|class_thresholds
    // 组成；max_batch 不参与 key，实际批次在 acquire 时按后端能力收敛。
    std::string key() const;
};

// 读取 AI_STREAM_BATCH_WAIT_MS（毫秒）；缺失、非法或负数时返回默认 25ms，
// 合法值限制在 0..200，避免超过 submit 超时导致每批都失败。
int sharedBatchWaitMsFromEnv();

// 读取 AI_STREAM_BATCH_MAX（存在时覆盖 spec 值），并限制在 1..32。
int resolveSharedBatchMax(int spec_max_batch);

namespace detail {

// Prometheus/worker label：<model_path>#<spec.key() 的 FNV-1a 短哈希>。
// 同一模型路径的不同配置必须产生不同 series。
std::string workerLabel(const SharedBatchWorkerSpec& spec);

} // namespace detail

class SharedBatchWorkerPool {
public:
    static SharedBatchWorkerPool& instance();

    // 同 key 返回同一 worker；不同 key 创建不同 worker。
    // 后端不支持合批或加载失败时返回 nullptr，且不缓存失败项。
    std::shared_ptr<SharedBatchWorker> acquire(const SharedBatchWorkerSpec& spec);

    // 数组，每个元素为 worker snapshot 并附带 model_path。
    nlohmann::json snapshot() const;

    // 对每个指标只输出一次 HELP/TYPE，再拼接所有 worker 的样本行。
    std::string formatPrometheus() const;

    // 仅用于测试/服务退出清理；不持有 lease，存活 worker 不受影响。
    void reset();

private:
    SharedBatchWorkerPool() = default;

    struct Entry {
        std::weak_ptr<SharedBatchWorker> worker;
        std::string model_path;
    };

    mutable std::mutex mutex_;
    // 过期 weak_ptr 在 const 的 snapshot/formatPrometheus 中惰性清理。
    mutable std::unordered_map<std::string, Entry> workers_;
};

} // namespace nodes
} // namespace ai_stream
