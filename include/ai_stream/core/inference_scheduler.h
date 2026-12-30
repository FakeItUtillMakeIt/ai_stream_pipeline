// include/ai_stream/core/inference_scheduler.h
// 全局推理预算调度器：按运行路数、节点优先级、GPU/CPU 压力和推理延迟，
// 给各推理节点下发 target FPS；节点通过 shouldRun() 做墙钟时间门控。
#pragma once

#include "recent_samples.h"
#include <cstdint>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>

namespace ai_stream {
namespace core {

class InferenceScheduler {
public:
    static InferenceScheduler& instance();

    // priority: 0=低, 1=普通, 2=高；max_fps=0 表示由调度器按负载自动决定上限。
    // target FPS 最终限制在 [min_fps, max_fps]（max_fps>0 时）。
    // batched: 节点走跨路共享合批，不参与公平分配与 GPU 压力降频；
    // 多路按共享 worker 的估算处理能力分配，并遵守显式 max_fps。
    void registerNode(const std::string& pipeline_id, const std::string& node_id,
                      int min_fps, int max_fps, int priority, bool batched = false,
                      const std::string& worker_key = {},
                      const std::string& role = "stream");
    void unregisterNode(const std::string& pipeline_id, const std::string& node_id);

    // 共享批处理 worker 上报：可用推理吞吐和当前活跃客户端数。
    // scheduler 按 capacity / clients 给 batched 节点分配 target FPS。
    void setBatchedCapacity(const std::string& worker_key, double capacity_fps,
                            int active_clients);

    // 高频调用：是否允许本帧推理；不允许时调用方应复用上次结果并继续向下游发帧。
    // now_ms 使用帧到达本节点的墙钟时间，保证目标 FPS 与 GPU 负载同一时间口径。
    bool shouldRun(const std::string& pipeline_id, const std::string& node_id, int64_t now_ms);

    // 真实推理完成后回报单帧耗时（批总耗时 / 批内帧数）
    void reportInference(const std::string& pipeline_id, const std::string& node_id,
                         double latency_ms, double ingress_ms = -1, bool success = true);

    // 资源监控线程每 500ms 调用；gpu_util_percent < 0 表示不可读。
    void tick(int64_t now_ms, int gpu_used_mb, int gpu_total_mb,
              int gpu_util_percent, int process_cpu_percent, int cpu_cores);

    // 启动新 pipeline 前的容量准入检查。running_pipelines 为当前运行路数，
    // gpu_free_mb < 0 表示不可读（不做显存拒绝）。
    struct Admission {
        bool ok = true;
        std::string reason;
    };
    Admission canAdmit(int running_pipelines, int gpu_free_mb) const;

    nlohmann::json snapshot() const;

    // 仅用于测试/进程退出清理
    void reset();

private:
    InferenceScheduler() = default;

    struct NodeKey {
        std::string pipeline;
        std::string node;
        bool operator==(const NodeKey& o) const { return pipeline == o.pipeline && node == o.node; }
    };
    struct NodeKeyHash {
        size_t operator()(const NodeKey& k) const {
            return std::hash<std::string>{}(k.pipeline) ^
                   (std::hash<std::string>{}(k.node) << 1);
        }
    };
    struct NodeState {
        int min_fps = 2;
        int max_fps = 0;              // 0 = 自动上限
        int priority = 1;
        bool batched = false;
        std::string worker_key;
        std::string role = "stream";   // stream/record/analyze
        int64_t registered_ms = 0;
        double target_fps = 0.0;      // 0 = 不限制（跟随输入帧率）
        double ewma_latency_ms = 0.0;
        double measured_fps = 0.0;    // 最近调度周期的真实推理 FPS
        double measured_skip_fps = 0.0;
        double admitted_fps = 0.0;
        uint64_t completed_count = 0;
        uint64_t tick_completed = 0;
        uint64_t failed_count = 0;
        RecentSamples ingress_latency;
        int64_t last_run_ms = 0;
        double late_ms = 0.0;         // 上次采样落在帧间隙时的有限补偿
        int64_t last_seen_ms = 0;     // 包含被限频跳过的帧
        int64_t last_tick_ms = 0;
        uint64_t infer_count = 0;
        uint64_t skip_count = 0;
        uint64_t stale_count = 0;
        uint64_t backward_count = 0;
        uint64_t jump_count = 0;
        uint64_t tick_infer_count = 0;
        uint64_t tick_skip_count = 0;
        bool has_reported_latency = false;
    };

    struct BatchCapacity {
        double capacity_fps = 0.0;
        int active_clients = 0;
        int64_t updated_ms = 0;
    };

    mutable std::mutex mutex_;
    std::unordered_map<NodeKey, NodeState, NodeKeyHash> nodes_;
    std::unordered_map<std::string, BatchCapacity> batch_capacity_;
    int gpu_used_mb_ = 0;
    int gpu_total_mb_ = 0;
    int gpu_util_percent_ = -1;
    int process_cpu_percent_ = 0;
    int cpu_cores_ = 0;
    double load_ = 0.0;
    bool constrained_ = false;   // 高负载滞回：0.70 进入，0.55 才退出
    int64_t last_tick_ms_ = 0;
};

} // namespace core
} // namespace ai_stream
