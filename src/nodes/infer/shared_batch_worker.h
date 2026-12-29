// src/nodes/infer/shared_batch_worker.h
// 跨流水线共享批量推理内核：多个客户端把帧请求投递到同一条队列，
// 由单线程合批后调用一次 process，再按请求把结果拆回去。
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "ai_stream/core/packet.h"
#include "ai_stream/core/recent_samples.h"

namespace ai_stream {
namespace nodes {

using BatchProcessFn = std::function<
    std::vector<std::shared_ptr<core::InferenceResultPacket>>(
        const std::vector<std::shared_ptr<core::VideoFramePacket>>&)>;

class SharedBatchWorker {
public:
    // label 用于日志与 Prometheus 的 model 标签；max_batch 为单次推理帧数上限，
    // wait_ms 从首个请求入队开始计时，包含前一批推理期间的排队时间。
    SharedBatchWorker(std::string label, int max_batch, int wait_ms,
                      BatchProcessFn process);
    ~SharedBatchWorker();

    SharedBatchWorker(const SharedBatchWorker&) = delete;
    SharedBatchWorker& operator=(const SharedBatchWorker&) = delete;

    // 同步提交 1..max_batch 帧，等待本请求所属 batch 完成。
    // 超过 max_batch 或空请求抛 std::invalid_argument；
    // 等待超过 5 秒、worker 已停止或 process 抛异常时抛 std::runtime_error。
    std::vector<std::shared_ptr<core::InferenceResultPacket>> submit(
        std::vector<std::shared_ptr<core::VideoFramePacket>> frames);

    nlohmann::json snapshot() const;
    // 只返回样本行，不包含 # HELP/# TYPE；元数据由 SharedBatchWorkerPool 统一输出。
    std::string formatPrometheus() const;

    // 节点 start/stop 时登记；worker 依据活跃客户端数动态调整等待和 batch 上限。
    void addClient();
    void removeClient();
    const std::string& label() const { return label_; }
    int activeClients() const { return active_clients_.load(); }
    int effectiveWaitMs() const;
    int effectiveMaxBatch() const;
    // 最近活跃期内的实际吞吐（frames/s）；无活跃客户端返回 0。
    double capacityFps() const;
    // 活跃期内成功批次的平滑处理速率，排除限频和凑批等待。
    double schedulingCapacityFps() const;
    // 不含 wait 的累计推理吞吐上限（frames/s）。
    double maxThroughputFps() const;

private:
    struct Request {
        std::vector<std::shared_ptr<core::VideoFramePacket>> frames;
        std::promise<std::vector<std::shared_ptr<core::InferenceResultPacket>>> promise;
        std::chrono::steady_clock::time_point enqueued_at;
    };

    void run();
    void dispatchBatch(const std::vector<std::shared_ptr<Request>>& batch);
    void failBatch(const std::vector<std::shared_ptr<Request>>& batch,
                   const std::string& reason);

    std::string label_;
    int max_batch_;
    int wait_ms_;
    BatchProcessFn process_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Request>> queue_;
    bool running_ = true;
    std::thread thread_;

    // 统计使用独立 mutex，避免合批线程与 snapshot 相互阻塞请求队列。
    mutable std::mutex stats_mutex_;
    core::RecentSamples batch_sizes_, wait_times_, infer_times_;
    uint64_t failed_batches_ = 0;
    uint64_t batches_ = 0;
    uint64_t frames_ = 0;
    uint64_t requests_ = 0;
    double total_wait_ms_ = 0.0;
    double total_infer_ms_ = 0.0;
    double recent_frames_ = 0.0;
    double recent_infer_ms_ = 0.0;
    double recent_batches_ = 0.0;

    std::atomic<int> active_clients_{0};
    std::chrono::steady_clock::time_point active_since_{};
    uint64_t active_start_frames_ = 0;
};

} // namespace nodes
} // namespace ai_stream
