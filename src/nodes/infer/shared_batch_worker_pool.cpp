// src/nodes/infer/shared_batch_worker_pool.cpp
#include "shared_batch_worker_pool.h"

#include "detection_infer.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace ai_stream {
namespace nodes {
namespace {

// 与计划默认值保持一致：拿到首个请求后最多再等 25ms 凑批。
constexpr int kDefaultBatchWaitMs = 25;
constexpr int kMaxBatchWaitMs = 200;
constexpr int kMaxSharedBatchCap = 32;
constexpr int kMinSharedBatch = 2;

bool readEnvInt(const char* name, int& out) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' ||
        value < INT_MIN || value > INT_MAX) {
        return false;
    }
    out = static_cast<int>(value);
    return true;
}

const char* kPrometheusMetadata =
    "# HELP ai_stream_batch_worker_frames_total Total frames processed by "
    "shared batch workers.\n"
    "# TYPE ai_stream_batch_worker_frames_total counter\n"
    "# HELP ai_stream_batch_worker_batches_total Total inference batches "
    "executed by shared batch workers.\n"
    "# TYPE ai_stream_batch_worker_batches_total counter\n"
    "# HELP ai_stream_batch_worker_avg_batch Average frames per inference "
    "batch.\n"
    "# TYPE ai_stream_batch_worker_avg_batch gauge\n"
    "# HELP ai_stream_batch_worker_avg_wait_ms Average request wait time in "
    "milliseconds before dispatch.\n"
    "# TYPE ai_stream_batch_worker_avg_wait_ms gauge\n"
    "# HELP ai_stream_batch_worker_avg_infer_ms Average inference time per "
    "batch in milliseconds.\n"
    "# TYPE ai_stream_batch_worker_avg_infer_ms gauge\n"
    "# HELP ai_stream_batch_worker_recent_p95_wait_ms Recent request queue latency P95 in milliseconds.\n"
    "# TYPE ai_stream_batch_worker_recent_p95_wait_ms gauge\n"
    "# HELP ai_stream_batch_worker_recent_p95_infer_ms Recent batch processing latency P95 in milliseconds.\n"
    "# TYPE ai_stream_batch_worker_recent_p95_infer_ms gauge\n"
    "# HELP ai_stream_batch_worker_failed_batches_total Failed or incomplete batches.\n"
    "# TYPE ai_stream_batch_worker_failed_batches_total counter\n";

} // namespace

int sharedBatchWaitMsFromEnv() {
    int value = 0;
    if (!readEnvInt("AI_STREAM_BATCH_WAIT_MS", value) || value < 0) {
        return kDefaultBatchWaitMs;
    }
    // 必须明显小于 submit 的 5s 超时；稀疏单路最多等 200ms 凑批。
    return std::min(value, kMaxBatchWaitMs);
}

int resolveSharedBatchMax(int spec_max_batch) {
    int value = spec_max_batch;
    int env_value = 0;
    if (readEnvInt("AI_STREAM_BATCH_MAX", env_value)) {
        value = env_value;
    }
    return std::max(1, std::min(value, kMaxSharedBatchCap));
}

std::string SharedBatchWorkerSpec::key() const {
    std::ostringstream oss;
    oss << model_path << '|'
        << input_width << 'x' << input_height << '|'
        << precision << '|'
        << device_id << '|'
        << backend << '|'
        << (input_nv12 ? "nv12" : "bgr") << '|';

    // 长度前缀避免类名中的分隔符造成 key 碰撞。
    for (const auto& name : class_names) {
        oss << name.size() << ':' << name << ';';
    }

    oss << '|' << std::setprecision(std::numeric_limits<float>::max_digits10)
        << confidence;
    // 后处理在 worker 内完成。按类别名排序，避免配置顺序影响复用。
    for (const auto& [name, threshold] : class_thresholds) {
        oss << '|' << name.size() << ':' << name << '=' << threshold;
    }
    return oss.str();
}

std::string detail::workerLabel(const SharedBatchWorkerSpec& spec) {
    // FNV-1a 64：稳定、无外部依赖，足以区分同一模型路径下的配置组合。
    uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char ch : spec.key()) {
        hash ^= ch;
        hash *= 1099511628211ULL;
    }

    std::ostringstream oss;
    oss << spec.model_path << '#' << std::hex << std::setfill('0')
        << std::setw(16) << hash;
    return oss.str();
}

SharedBatchWorkerPool& SharedBatchWorkerPool::instance() {
    static SharedBatchWorkerPool pool;
    return pool;
}

std::shared_ptr<SharedBatchWorker> SharedBatchWorkerPool::acquire(
    const SharedBatchWorkerSpec& spec) {
    const std::string key = spec.key();

    // 查表与创建都在 pool mutex 内，保证同 key 只创建一个引擎/worker。
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = workers_.find(key);
    if (it != workers_.end()) {
        if (auto existing = it->second.worker.lock()) {
            return existing;
        }
        workers_.erase(it);
    }

    auto executor = std::make_shared<DetectionInferNode>();
    executor->setName("batch_worker");
    executor->setBatchInferenceEnabled(false);
    executor->setExtraParam("share_model", false);
    executor->setInputSize(spec.input_width, spec.input_height);

    // AI_STREAM_BATCH_MAX 可覆盖客户端 spec，并统一限制在 1..32；
    // AI_STREAM_BATCH_WAIT_MS 可覆盖 worker 合批等待时间。
    const int requested_batch = resolveSharedBatchMax(spec.max_batch);
    const int wait_ms = sharedBatchWaitMsFromEnv();
    executor->setBatchSize(requested_batch);
    executor->setDeviceId(spec.device_id);
    executor->setPrecision(spec.precision);
    executor->setInferenceBackend(
        static_cast<hal::DetectionBackend>(spec.backend));
    executor->setClassNames(spec.class_names);
    executor->setConfidenceThreshold(spec.confidence);
    if (!spec.class_thresholds.empty()) {
        executor->setExtraParam("class_thresholds", spec.class_thresholds);
    }
    executor->setExtraParam("input_nv12", spec.input_nv12);

    if (!executor->loadModel(spec.model_path)) {
        return nullptr;
    }

    const int actual_batch =
        std::min(requested_batch, executor->getMaxSupportedBatchSize());
    if (actual_batch < kMinSharedBatch) {
        // 后端只能跑 batch=1 时由客户端回退本地引擎，不缓存失败项。
        return nullptr;
    }

    std::shared_ptr<SharedBatchWorker> worker;
    try {
        worker = std::make_shared<SharedBatchWorker>(
            detail::workerLabel(spec), actual_batch, wait_ms,
            [executor](const std::vector<std::shared_ptr<core::VideoFramePacket>>&
                           frames) {
                return executor->processBatchForShared(frames);
            });
    } catch (const std::exception&) {
        return nullptr;
    }
    if (!worker) {
        return nullptr;
    }

    workers_[key] = Entry{worker, spec.model_path};
    return worker;
}

nlohmann::json SharedBatchWorkerPool::snapshot() const {
    std::vector<std::pair<std::string, std::shared_ptr<SharedBatchWorker>>> live;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = workers_.begin(); it != workers_.end();) {
            auto worker = it->second.worker.lock();
            if (!worker) {
                it = workers_.erase(it);
                continue;
            }
            live.emplace_back(it->second.model_path, std::move(worker));
            ++it;
        }
    }

    std::stable_sort(live.begin(), live.end(),
                     [](const auto& lhs, const auto& rhs) {
                         return lhs.first < rhs.first;
                     });

    nlohmann::json out = nlohmann::json::array();
    for (const auto& [model_path, worker] : live) {
        auto entry = worker->snapshot();
        entry["model_path"] = model_path;
        out.push_back(std::move(entry));
    }
    return out;
}

std::string SharedBatchWorkerPool::formatPrometheus() const {
    std::vector<std::pair<std::string, std::shared_ptr<SharedBatchWorker>>>
        live;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = workers_.begin(); it != workers_.end();) {
            auto worker = it->second.worker.lock();
            if (!worker) {
                it = workers_.erase(it);
                continue;
            }
            live.emplace_back(worker->label(),
                              std::move(worker));
            ++it;
        }
    }

    std::stable_sort(live.begin(), live.end(),
                     [](const auto& lhs, const auto& rhs) {
                         return lhs.first < rhs.first;
                     });

    std::ostringstream oss;
    oss << kPrometheusMetadata;
    for (const auto& entry : live) {
        oss << entry.second->formatPrometheus();
    }
    return oss.str();
}

void SharedBatchWorkerPool::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    workers_.clear();
}

} // namespace nodes
} // namespace ai_stream
