// src/nodes/infer/shared_batch_worker.cpp
#include "shared_batch_worker.h"

#include <algorithm>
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

    if (future.wait_for(kSubmitTimeout) != std::future_status::ready) {
        throw std::runtime_error(
            "SharedBatchWorker(" + label_ + "): submit timed out after 5s");
    }
    return future.get();
}

nlohmann::json SharedBatchWorker::snapshot() const {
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
    }

    nlohmann::json out;
    out["label"] = label_;
    out["max_batch"] = max_batch_;
    out["wait_ms"] = wait_ms_;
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

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);

    oss << "# HELP ai_stream_batch_worker_frames_total Total frames processed by batch worker\n";
    oss << "# TYPE ai_stream_batch_worker_frames_total counter\n";
    oss << "ai_stream_batch_worker_frames_total" << labels << " "
        << snap.value("frames", 0ULL) << "\n";

    oss << "# HELP ai_stream_batch_worker_batches_total Total batches processed by batch worker\n";
    oss << "# TYPE ai_stream_batch_worker_batches_total counter\n";
    oss << "ai_stream_batch_worker_batches_total" << labels << " "
        << snap.value("batches", 0ULL) << "\n";

    oss << "# HELP ai_stream_batch_worker_avg_batch Average frames per batch\n";
    oss << "# TYPE ai_stream_batch_worker_avg_batch gauge\n";
    oss << "ai_stream_batch_worker_avg_batch" << labels << " "
        << snap.value("avg_batch", 0.0) << "\n";

    oss << "# HELP ai_stream_batch_worker_avg_wait_ms Average request wait before batching (ms)\n";
    oss << "# TYPE ai_stream_batch_worker_avg_wait_ms gauge\n";
    oss << "ai_stream_batch_worker_avg_wait_ms" << labels << " "
        << snap.value("avg_wait_ms", 0.0) << "\n";

    oss << "# HELP ai_stream_batch_worker_avg_infer_ms Average batch inference time (ms)\n";
    oss << "# TYPE ai_stream_batch_worker_avg_infer_ms gauge\n";
    oss << "ai_stream_batch_worker_avg_infer_ms" << labels << " "
        << snap.value("avg_infer_ms", 0.0) << "\n";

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
        size_t batch_frames = 0;

        auto first = queue_.front();
        queue_.pop_front();
        batch.push_back(first);
        batch_frames += first->frames.size();

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms_);
        while (batch_frames < static_cast<size_t>(max_batch_)) {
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
            if (batch_frames + next->frames.size() > static_cast<size_t>(max_batch_)) {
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
        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            batches_ += 1;
            frames_ += batch_frames;
            requests_ += batch.size();
            for (const auto& request : batch) {
                total_wait_ms_ += elapsedMs(request->enqueued_at, dispatched_at);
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
