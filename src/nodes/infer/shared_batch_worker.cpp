// src/nodes/infer/shared_batch_worker.cpp
#include "shared_batch_worker.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ai_stream {
namespace nodes {
namespace {

constexpr auto kSubmitTimeout = std::chrono::seconds(5);

double elapsedMs(std::chrono::steady_clock::time_point start,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::string escapePromLabel(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (char ch : value) {
        switch (ch) {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\n':
                escaped += "\\n";
                break;
            default:
                escaped += ch;
                break;
        }
    }
    return escaped;
}

} // namespace

SharedBatchWorker::SharedBatchWorker(std::string label, int max_batch,
                                     int wait_ms, BatchProcessFn process)
    : label_(std::move(label)),
      max_batch_(max_batch),
      wait_ms_(wait_ms),
      process_(std::move(process)) {
    if (max_batch_ < 1) {
        throw std::invalid_argument("SharedBatchWorker: max_batch must be >= 1");
    }
    if (wait_ms_ < 0) {
        throw std::invalid_argument("SharedBatchWorker: wait_ms must be >= 0");
    }
    if (!process_) {
        throw std::invalid_argument("SharedBatchWorker: process function is required");
    }
    thread_ = std::thread(&SharedBatchWorker::run, this);
}

void SharedBatchWorker::addClient() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (active_clients_.fetch_add(1) == 0) {
        recent_frames_ = recent_infer_ms_ = recent_batches_ = 0.0;
        active_since_ = std::chrono::steady_clock::now();
        batch_sizes_.clear();
        wait_times_.clear();
        infer_times_.clear();
        active_start_frames_ = frames_;
    }
}

void SharedBatchWorker::removeClient() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (active_clients_.load() == 0) return;
    if (active_clients_.fetch_sub(1) == 1) {
        recent_frames_ = recent_infer_ms_ = recent_batches_ = 0.0;
        active_since_ = {};
        active_start_frames_ = 0;
    }
}

int SharedBatchWorker::effectiveWaitMs() const {
    const int clients = active_clients_.load();
    // 每个检测节点同步提交，单路时不会有第二个请求可以合并。
    if (clients == 1 || max_batch_ == 1 || wait_ms_ == 0) return 0;
    int dynamic_wait = 30;
    if (clients <= 2) dynamic_wait = 5;
    else if (clients <= 4) dynamic_wait = 20;
    else if (clients <= 8) dynamic_wait = 25;
    // 连续未满批时，凑批最多花约两批的推理时间。保留 5ms 的到达抖动余量，
    // 满载时仍可用完整窗口。衰减权重达到 3 至少需要 4 个成功批次。
    if (clients > 2) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        const int target = std::min(max_batch_, clients);
        if (recent_batches_ >= 3 && recent_frames_ < 0.9 * target * recent_batches_) {
            const int budget = static_cast<int>(std::ceil(2 * recent_infer_ms_ / recent_batches_));
            dynamic_wait = std::clamp(budget, 5, dynamic_wait);
        }
    }
    return std::min(wait_ms_, dynamic_wait);
}

int SharedBatchWorker::effectiveMaxBatch() const {
    const int clients = active_clients_.load();
    return std::max(1, std::min(max_batch_, std::max(2, clients)));
}

double SharedBatchWorker::capacityFps() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (active_since_.time_since_epoch().count() == 0) return 0.0;
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - active_since_).count();
    if (seconds < 0.2) return 0.0;
    const uint64_t processed = frames_ >= active_start_frames_
        ? frames_ - active_start_frames_ : 0;
    return static_cast<double>(processed) / seconds;
}

double SharedBatchWorker::schedulingCapacityFps() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return recent_infer_ms_ > 0.0 ? recent_frames_ * 1000.0 / recent_infer_ms_ : 0.0;
}

double SharedBatchWorker::maxThroughputFps() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (batches_ == 0 || total_infer_ms_ <= 0.0) return 0.0;
    const double avg_batch = static_cast<double>(frames_) / batches_;
    const double avg_infer_ms = total_infer_ms_ / batches_;
    return avg_infer_ms > 0.0 ? avg_batch * 1000.0 / avg_infer_ms : 0.0;
}

SharedBatchWorker::~SharedBatchWorker() {
    std::vector<std::shared_ptr<Request>> pending;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
        pending.assign(queue_.begin(), queue_.end());
        queue_.clear();
    }
    cv_.notify_all();

    // 队列中尚未被取走的请求必须在析构路径上立刻失败，不能等 submit 的 5 秒超时。
    if (!pending.empty()) {
        failBatch(pending, "worker destroyed");
    }

    if (thread_.joinable()) {
        thread_.join();
    }
}

std::vector<std::shared_ptr<core::InferenceResultPacket>>
SharedBatchWorker::submit(std::vector<std::shared_ptr<core::VideoFramePacket>> frames) {
    if (frames.empty()) {
        throw std::invalid_argument(
            "SharedBatchWorker(" + label_ + "): at least one frame is required");
    }
    if (frames.size() > static_cast<size_t>(max_batch_)) {
        throw std::invalid_argument(
            "SharedBatchWorker(" + label_ + "): " + std::to_string(frames.size()) +
            " frames exceed max_batch " + std::to_string(max_batch_));
    }

    auto request = std::make_shared<Request>();
    request->frames = std::move(frames);
    request->enqueued_at = std::chrono::steady_clock::now();
    auto future = request->promise.get_future();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_) {
            throw std::runtime_error("SharedBatchWorker(" + label_ + ") is stopped");
        }
        queue_.push_back(request);
    }
    cv_.notify_one();

    if (future.wait_until(request->enqueued_at + kSubmitTimeout) != std::future_status::ready) {
        // 排队中的帧立即释放；已取出但仍在凑批的请求由派发前的检查过滤。
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = std::find(queue_.begin(), queue_.end(), request);
        if (it != queue_.end()) queue_.erase(it);
        throw std::runtime_error(
            "SharedBatchWorker(" + label_ + "): submit timed out after 5s");
    }
    return future.get();
}

nlohmann::json SharedBatchWorker::snapshot() const {
    const int active_clients = active_clients_.load();
    const int effective_wait_ms = effectiveWaitMs();
    const int effective_max_batch = effectiveMaxBatch();
    const double capacity_fps = capacityFps();
    const double max_throughput_fps = maxThroughputFps();
    nlohmann::json out;
    uint64_t queue_depth = 0;
    uint64_t batches = 0;
    uint64_t frames = 0;
    uint64_t requests = 0;
    double total_wait_ms = 0.0;
    double total_infer_ms = 0.0;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_depth = queue_.size();
    }
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        batches = batches_;
        frames = frames_;
        requests = requests_;
        total_wait_ms = total_wait_ms_;
        total_infer_ms = total_infer_ms_;
        out["failed_batches"] = failed_batches_;
        out["recent_batches"] = batch_sizes_.size();
        out["recent_avg_batch"] = batch_sizes_.mean();
        out["recent_avg_wait_ms"] = wait_times_.mean();
        out["recent_p95_wait_ms"] = wait_times_.p95();
        out["recent_avg_infer_ms"] = infer_times_.mean();
        out["recent_p95_infer_ms"] = infer_times_.p95();
    }

    out["label"] = label_;
    out["max_batch"] = max_batch_;
    out["wait_ms"] = wait_ms_;
    out["active_clients"] = active_clients;
    out["effective_wait_ms"] = effective_wait_ms;
    out["effective_max_batch"] = effective_max_batch;
    out["capacity_fps"] = capacity_fps;
    out["scheduling_capacity_fps"] = schedulingCapacityFps();
    out["max_throughput_fps"] = max_throughput_fps;
    out["queue_depth"] = queue_depth;
    out["batches"] = batches;
    out["frames"] = frames;
    out["avg_batch"] = batches > 0 ? static_cast<double>(frames) / batches : 0.0;
    // 平均等待按“每个请求从入队到派出”统计，而不是按 batch。
    out["avg_wait_ms"] = requests > 0 ? total_wait_ms / requests : 0.0;
    out["avg_infer_ms"] = batches > 0 ? total_infer_ms / batches : 0.0;
    return out;
}

std::string SharedBatchWorker::formatPrometheus() const {
    const auto snap = snapshot();
    const std::string labels = "{model=\"" + escapePromLabel(snap.value("label", std::string())) + "\"}";

    // 只输出样本行。同名指标的 HELP/TYPE 由 SharedBatchWorkerPool 统一输出一次，
    // 多个 worker 各自输出会造成重复元数据，Prometheus 解析失败。
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);

    oss << "ai_stream_batch_worker_frames_total" << labels << " "
        << snap.value("frames", 0ULL) << "\n";

    oss << "ai_stream_batch_worker_batches_total" << labels << " "
        << snap.value("batches", 0ULL) << "\n";

    oss << "ai_stream_batch_worker_avg_batch" << labels << " "
        << snap.value("avg_batch", 0.0) << "\n";

    oss << "ai_stream_batch_worker_avg_wait_ms" << labels << " "
        << snap.value("avg_wait_ms", 0.0) << "\n";

    oss << "ai_stream_batch_worker_avg_infer_ms" << labels << " "
        << snap.value("avg_infer_ms", 0.0) << "\n";

    oss << "ai_stream_batch_worker_recent_p95_wait_ms" << labels << " "
        << snap.value("recent_p95_wait_ms", 0.0) << "\n";
    oss << "ai_stream_batch_worker_recent_p95_infer_ms" << labels << " "
        << snap.value("recent_p95_infer_ms", 0.0) << "\n";
    oss << "ai_stream_batch_worker_failed_batches_total" << labels << " "
        << snap.value("failed_batches", 0ULL) << "\n";
    return oss.str();
}

void SharedBatchWorker::run() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        cv_.wait(lock, [this] { return !running_ || !queue_.empty(); });
        if (!running_) {
            break;
        }
        if (queue_.empty()) {
            continue;
        }

        std::vector<std::shared_ptr<Request>> batch;
        const int wait_ms = effectiveWaitMs();
        const size_t max_batch = static_cast<size_t>(effectiveMaxBatch());

        batch.push_back(std::move(queue_.front()));
        queue_.pop_front();
        size_t batch_frames = batch.front()->frames.size();

        const auto deadline = batch.front()->enqueued_at + std::chrono::milliseconds(wait_ms);
        while (batch_frames < max_batch) {
            const bool ready = cv_.wait_until(lock, deadline, [this] {
                return !running_ || !queue_.empty();
            });
            if (!ready || !running_) {
                break;
            }
            if (queue_.empty()) {
                break;
            }

            auto next = queue_.front();
            // 请求按整包处理：放不进当前 batch 就留给下一批，
            // 不拆包，也不为等更小的请求而让队头饿死。
            if (batch_frames + next->frames.size() > max_batch) {
                break;
            }
            queue_.pop_front();
            batch.push_back(next);
            batch_frames += next->frames.size();
        }

        if (!running_) {
            lock.unlock();
            failBatch(batch, "worker is stopping");
            break;
        }

        const auto dispatched_at = std::chrono::steady_clock::now();
        // 在同一把队列锁内确定本批成员，避免超时请求进入后端或吞吐统计。
        batch.erase(std::remove_if(batch.begin(), batch.end(), [&](const auto& request) {
            if (dispatched_at < request->enqueued_at + kSubmitTimeout) return false;
            batch_frames -= request->frames.size();
            failBatch({request}, "submit timed out after 5s");
            return true;
        }), batch.end());
        if (batch.empty()) continue;
        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            batches_ += 1;
            frames_ += batch_frames;
            requests_ += batch.size();
            for (const auto& request : batch) {
                const auto wait = elapsedMs(request->enqueued_at, dispatched_at);
                total_wait_ms_ += wait;
                wait_times_.add(wait);
            }
        }

        lock.unlock();
        dispatchBatch(batch);
        lock.lock();
    }
}

void SharedBatchWorker::dispatchBatch(
    const std::vector<std::shared_ptr<Request>>& batch) {
    size_t frame_count = 0;
    for (const auto& request : batch) {
        frame_count += request->frames.size();
    }

    std::vector<std::shared_ptr<core::VideoFramePacket>> frames;
    frames.reserve(frame_count);
    for (const auto& request : batch) {
        frames.insert(frames.end(), request->frames.begin(), request->frames.end());
    }

    std::vector<std::shared_ptr<core::InferenceResultPacket>> outputs;
    bool failed = false;
    std::string error;
    const auto infer_start = std::chrono::steady_clock::now();
    try {
        outputs = process_(frames);
    } catch (const std::exception& e) {
        failed = true;
        error = e.what();
    } catch (...) {
        failed = true;
        error = "unknown exception";
    }
    const double infer_ms =
        elapsedMs(infer_start, std::chrono::steady_clock::now());
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        total_infer_ms_ += infer_ms;
        batch_sizes_.add(static_cast<double>(frame_count));
        infer_times_.add(infer_ms);
        const bool complete = !failed && outputs.size() == frame_count &&
            std::all_of(outputs.begin(), outputs.end(), [](const auto& result) {
                return result && !result->inference_failed && !result->inference_skipped;
            });
        if (!complete) ++failed_batches_;
        // 分别平滑帧数和用时，防止短小批次的瞬时 FPS 主导预算。
        if (complete && infer_ms > 0.0 && active_clients_ > 0) {
            constexpr double decay = 0.9;
            recent_frames_ = recent_frames_ * decay + frame_count;
            recent_infer_ms_ = recent_infer_ms_ * decay + infer_ms;
            recent_batches_ = recent_batches_ * decay + 1.0;
        }
    }

    if (failed) {
        failBatch(batch, error.empty() ? "process failed" : error);
        return;
    }

    // 结果按展平后的帧顺序切回各请求；数量不足时缺失请求得到空结果，
    // 保证每个 submit 都能从 future 返回，不会永久悬挂。
    size_t offset = 0;
    for (const auto& request : batch) {
        const size_t requested = request->frames.size();
        const size_t available =
            offset < outputs.size() ? std::min(requested, outputs.size() - offset) : 0;

        std::vector<std::shared_ptr<core::InferenceResultPacket>> sliced;
        if (available > 0) {
            sliced.assign(outputs.begin() + offset,
                          outputs.begin() + offset + available);
        }
        offset += requested;
        request->promise.set_value(std::move(sliced));
    }
}

void SharedBatchWorker::failBatch(
    const std::vector<std::shared_ptr<Request>>& batch, const std::string& reason) {
    auto exception = std::make_exception_ptr(
        std::runtime_error("SharedBatchWorker(" + label_ + "): " + reason));
    for (const auto& request : batch) {
        request->promise.set_exception(exception);
    }
}

} // namespace nodes
} // namespace ai_stream
