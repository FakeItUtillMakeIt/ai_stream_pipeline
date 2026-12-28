// src/core/async_pipeline_manager.cpp
// 【加速优化】异步流水线管理器 - 支持动态批处理和资源调度
#include "async_pipeline_manager.h"
#include "ai_stream/core/metrics.h"
#include "ai_stream/core/inference_scheduler.h"
#include "utils/time_util.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <fstream>
#include <sstream>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <stdexcept>
#include <algorithm>

#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace ai_stream {
namespace core {

std::string AsyncPipelineManager::stateToString(PipelineState state) {
    switch (state) {
        case PipelineState::LOADING: return "loading";
        case PipelineState::LOAD_FAILED: return "load_failed";
        case PipelineState::STOPPED: return "stopped";
        case PipelineState::RUNNING: return "running";
        case PipelineState::UNKNOWN:
        default: return "unknown";
    }
}

AsyncPipelineManager::AsyncPipelineManager() {
    worker_thread_ = std::thread(&AsyncPipelineManager::taskWorker, this);
    monitor_thread_ = std::thread(&AsyncPipelineManager::monitorResourceUsage, this);
    LOG_INFO_FMT("[AsyncPipelineManager] Initialized");
}

AsyncPipelineManager::~AsyncPipelineManager() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
    }
    task_cv_.notify_all();

    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    if (monitor_thread_.joinable()) {
        monitor_thread_.join();
    }

    // 停止所有流水线
    for (auto& [id, pipeline] : pipelines_) {
        if (pipeline && pipeline->isRunning()) {
            pipeline->stop();
        }
    }

    LOG_INFO_FMT("[AsyncPipelineManager] Destroyed");
}

std::string AsyncPipelineManager::loadPipelineAsync(const std::string& config_path) {
    try {
        std::ifstream file(config_path);
        auto config = nlohmann::json::parse(file);
        auto task = std::make_unique<PipelineTask>();
        task->type = PipelineTask::Type::LOAD;
        task->pipeline_id = config.value("id", "pipeline_" +
            std::to_string(std::hash<std::string>{}(config_path)));
        task->config = std::move(config);
        task->promise = std::make_shared<std::promise<std::string>>();
        auto future = task->promise->get_future();
        if (!enqueueLoad(std::move(task), false)) return {};
        return future.get();
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[AsyncPipelineManager] Failed to load pipeline: {}", e.what());
        return {};
    }
}

std::string AsyncPipelineManager::loadPipelineFromJsonAsync(
        const nlohmann::json& config, bool replace, Commit commit) {
    if (!config.contains("id") || !config["id"].is_string()) return {};
    const auto id = config["id"].get<std::string>();
    auto task = std::make_unique<PipelineTask>();
    task->type = PipelineTask::Type::LOAD;
    task->pipeline_id = id;
    task->config = config;
    task->commit = std::move(commit);
    return enqueueLoad(std::move(task), replace) ? id : std::string();
}

bool AsyncPipelineManager::enqueueLoad(std::unique_ptr<PipelineTask> task, bool replace) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& id = task->pipeline_id;
    if (!running_ || id.empty() || removing_.count(id) || loading_.count(id)) return false;
    if (pipelines_.count(id) && !replace) return false;
    // 重建是一项任务，旧实例保留到新图构建成功。失败的首次加载允许同名重试。
    task->load = std::make_shared<LoadResult>();
    loading_[id] = task->load;
    states_.try_emplace(id, PipelineState::LOADING);
    last_errors_.erase(id);
    task_queue_.push(std::move(task));
    task_cv_.notify_one();
    return true;
}

bool AsyncPipelineManager::enqueueControl(PipelineTask::Type type, const std::string& id,
                                          Commit commit) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_ || !states_.count(id) || removing_.count(id)) return false;
    if (type == PipelineTask::Type::REMOVE) removing_.insert(id);
    else if (!pipelines_.count(id) && !loading_.count(id)) return false;
    auto task = std::make_unique<PipelineTask>();
    task->type = type;
    task->pipeline_id = id;
    task->commit = std::move(commit);
    auto pending = loading_.find(id);
    if (pending != loading_.end()) task->load = pending->second;
    else last_errors_.erase(id);
    task_queue_.push(std::move(task));
    task_cv_.notify_one();
    return true;
}

bool AsyncPipelineManager::startPipelineAsync(const std::string& id, Commit commit) {
    return enqueueControl(PipelineTask::Type::START, id, std::move(commit));
}

bool AsyncPipelineManager::stopPipelineAsync(const std::string& id, Commit commit) {
    return enqueueControl(PipelineTask::Type::STOP, id, std::move(commit));
}

bool AsyncPipelineManager::removePipeline(const std::string& id, Commit commit) {
    return enqueueControl(PipelineTask::Type::REMOVE, id, std::move(commit));
}

AsyncPipelineManager::Status AsyncPipelineManager::status(const std::string& id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto state = states_.find(id);
    if (state == states_.end()) return {};
    Status result;
    const auto pipeline = pipelines_.find(id);
    result.running = pipeline != pipelines_.end() && pipeline->second->isRunning();
    result.state = loading_.count(id) ? PipelineState::LOADING : state->second;
    if (result.state == PipelineState::RUNNING && !result.running)
        result.state = PipelineState::STOPPED; // STREAM_END 自停
    const auto error = last_errors_.find(id);
    if (error != last_errors_.end() && result.state != PipelineState::LOADING)
        result.last_error = error->second;
    return result;
}

bool AsyncPipelineManager::getPipelineState(const std::string& id) const {
    return status(id).running;
}

AsyncPipelineManager::PipelineState AsyncPipelineManager::getPipelineLifecycleState(
    const std::string& id) const {
    return status(id).state;
}

bool AsyncPipelineManager::hasPipeline(const std::string& pipeline_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return states_.count(pipeline_id) > 0;
}

std::string AsyncPipelineManager::getLastError(const std::string& pipeline_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = last_errors_.find(pipeline_id);
    return it == last_errors_.end() ? std::string() : it->second;
}

std::vector<std::string> AsyncPipelineManager::getAllPipelineIds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> ids;
    ids.reserve(states_.size());
    for (const auto& [id, _] : states_) {
        ids.push_back(id);
    }
    return ids;
}

AsyncPipelineManager::ResourceStats AsyncPipelineManager::getResourceStats() const {
    ResourceStats stats;
    stats.gpu_memory_mb = gpu_memory_mb_.load();
    stats.cpu_usage_percent = cpu_usage_percent_.load();

    std::lock_guard<std::mutex> lock(mutex_);
    stats.total_pipelines = static_cast<int>(states_.size());
    for (const auto& [_, pipeline] : pipelines_) {
        if (pipeline && pipeline->isRunning()) {
            stats.active_pipelines++;
        }
    }
    return stats;
}

void AsyncPipelineManager::taskWorker() {
    for (;;) {
        std::unique_ptr<PipelineTask> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            task_cv_.wait(lock, [this] { return !task_queue_.empty() || !running_; });
            if (task_queue_.empty()) break;
            task = std::move(task_queue_.front());
            task_queue_.pop();
        }
        processTask(*task);
    }
}

void AsyncPipelineManager::failLoad(PipelineTask& task, const std::string& reason) {
    const auto& id = task.pipeline_id;
    LOG_ERROR_FMT("[AsyncPipelineManager] Load failed '{}': {}", id, reason);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        loading_.erase(id);
        if (!pipelines_.count(id)) states_[id] = PipelineState::LOAD_FAILED;
        last_errors_[id] = reason;
    }
    if (task.promise) task.promise->set_value("");
}

void AsyncPipelineManager::processTask(PipelineTask& task) {
    using Type = PipelineTask::Type;
    const auto& id = task.pipeline_id;
    ScopedLogContext log_ctx(id, "async");
    try {
        if (task.type == Type::LOAD) {
            processLoadTask(task);
            return;
        }
        std::shared_ptr<Pipeline> pipeline;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            // 新图失败时，随它提交的启停命令不能作用于保留下来的旧图。
            if (task.type != Type::REMOVE && task.load && !task.load->succeeded) return;
            auto it = pipelines_.find(id);
            if (it != pipelines_.end()) pipeline = it->second;
        }
        if (task.type == Type::REMOVE) {
            if (task.commit && !task.commit()) throw std::runtime_error("删除记录未能保存");
            if (pipeline) pipeline->stop();
            MetricsCollector::instance().reset(id);
            std::lock_guard<std::mutex> lock(mutex_);
            pipelines_.erase(id);
            states_.erase(id);
            removing_.erase(id);
            last_errors_.erase(id);
            return;
        }
        if (!pipeline) return;

        const bool start = task.type == Type::START;
        const bool starting = start && !pipeline->isRunning();
        if (starting) {
            auto admission = admissionFor(id);
            if (!admission.ok) throw std::runtime_error(admission.reason);
            if (!pipeline->start()) throw std::runtime_error("启动失败，请查看服务日志");
        } else if (!start) {
            pipeline->stop();
        }
        const bool saved = !task.commit || task.commit();
        if (!saved && starting) pipeline->stop();
        std::lock_guard<std::mutex> lock(mutex_);
        states_[id] = start && (saved || !starting) ? PipelineState::RUNNING : PipelineState::STOPPED;
        if (saved) last_errors_.erase(id);
        else last_errors_[id] = "运行状态未能保存";
    } catch (const std::exception& e) {
        if (task.type == Type::LOAD) {
            failLoad(task, e.what());
            return;
        }
        LOG_ERROR_FMT("[AsyncPipelineManager] Task failed '{}': {}", id, e.what());
        std::lock_guard<std::mutex> lock(mutex_);
        if (task.type == Type::REMOVE) removing_.erase(id);
        last_errors_[id] = e.what();
    }
}

InferenceScheduler::Admission AsyncPipelineManager::admissionFor(const std::string& id) const {
    int others = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // 只有 worker 创建的实例占用容量。排队任务和同名旧实例不重复计数。
        others = static_cast<int>(pipelines_.size() - pipelines_.count(id));
    }
    int free_mb = gpu_free_mb_.load();
#ifdef WITH_CUDA
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess)
        free_mb = static_cast<int>(free_mem / (1024 * 1024));
#endif
    return InferenceScheduler::instance().canAdmit(others, free_mb);
}

void AsyncPipelineManager::processLoadTask(PipelineTask& task) {
    const auto& pipeline_id = task.pipeline_id;
    const auto& config = task.config;
    nlohmann::json graph = config.contains("graph") ? config["graph"] : config;

    auto admission = admissionFor(pipeline_id);
    if (!admission.ok) return failLoad(task, admission.reason);

    // 动态批处理配置：根据 GPU 显存自动调整推理节点 batch_size
    if (config.contains("optimization")) {
        const auto& opt_cfg = config["optimization"];
        if (!opt_cfg.is_object() ||
            (opt_cfg.contains("auto_batch") && !opt_cfg["auto_batch"].is_boolean())) {
            return failLoad(task, "optimization 必须是对象，auto_batch 必须是布尔值");
        }
        if (opt_cfg.value("auto_batch", false)) {
            int recommended_batch = 1;
            size_t free_mem_mb = 0;

#ifdef WITH_CUDA
            int device;
            cudaGetDevice(&device);
            size_t free_mem, total_mem;
            cudaMemGetInfo(&free_mem, &total_mem);
            free_mem_mb = free_mem / (1024 * 1024);
#endif

            if (free_mem_mb > 2000) {
                recommended_batch = 8;
            } else if (free_mem_mb > 1000) {
                recommended_batch = 4;
            } else if (free_mem_mb > 500) {
                recommended_batch = 2;
            }

            LOG_INFO_FMT("[AsyncPipelineManager] Auto-batch: recommended={}, free_mem={}MB",
                         recommended_batch, free_mem_mb);

            // 合批节点的本地 batch 必须保持 1，且 worker 上限由
            // AI_STREAM_BATCH_MAX 控制；auto_batch 不能再写更大的 batch_size。
            const char* env_batch_raw = std::getenv("AI_STREAM_BATCH_INFERENCE");
            const bool env_batch = env_batch_raw && *env_batch_raw &&
                                   std::string(env_batch_raw) != "0";

            if (graph.contains("nodes") && graph["nodes"].is_array()) {
                for (auto& node_cfg : graph["nodes"]) {
                    if (!node_cfg.contains("type") ||
                        node_cfg["type"].get<std::string>().find("infer") == std::string::npos) {
                        continue;
                    }

                    bool node_batched = env_batch;
                    if (node_cfg.contains("params") &&
                        node_cfg["params"].is_object() &&
                        node_cfg["params"].contains("detector_config") &&
                        node_cfg["params"]["detector_config"].is_object()) {
                        // 节点显式配置优先于环境变量默认值（与节点 configure 一致）。
                        node_batched = node_cfg["params"]["detector_config"]
                                           .value("batch_inference", node_batched);
                    }
                    if (node_batched) {
                        LOG_INFO_FMT("[AsyncPipelineManager] Auto-batch skipped for batched node: {}",
                                     node_cfg.value("id", "unknown"));
                        continue;
                    }

                    if (!node_cfg.contains("params")) {
                        node_cfg["params"] = nlohmann::json::object();
                    }
                    if (!node_cfg["params"].contains("detector_config")) {
                        node_cfg["params"]["detector_config"] = nlohmann::json::object();
                    }

                    node_cfg["params"]["detector_config"]["batch_size"] = recommended_batch;
                    LOG_INFO_FMT("[AsyncPipelineManager] Set batch_size={} for node: {}",
                                 recommended_batch, node_cfg.value("id", "unknown"));
                }
            }
        }
    }

    // 先构建候选图，再切换实例
    auto pipeline = std::make_shared<Pipeline>(pipeline_id);
    if (!pipeline->buildFromJson(graph, false)) return failLoad(task, pipeline->buildError());
    if (task.commit && !task.commit()) return failLoad(task, "配置保存失败");

    std::shared_ptr<Pipeline> old;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = pipelines_.find(pipeline_id);
        if (it != pipelines_.end()) old = it->second;
    }
    if (old) old->stop();
    MetricsCollector::instance().reset(pipeline_id);
    pipeline->publishMetrics();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pipelines_[pipeline_id] = pipeline;
        states_[pipeline_id] = PipelineState::STOPPED;
        last_errors_.erase(pipeline_id);
        task.load->succeeded = true;
        loading_.erase(pipeline_id);
    }

    LOG_INFO_FMT("[AsyncPipelineManager] Pipeline loaded: {}", pipeline_id);
    if (task.promise) task.promise->set_value(pipeline_id);
}

void AsyncPipelineManager::monitorResourceUsage() {
    const int trim_interval_s = mallocTrimIntervalS();
    auto last_trim = std::chrono::steady_clock::now();
    while (running_) {
        // GPU 专用内存：优先本进程 NvMap（Jetson）；x86 无 NvMap 时退回 CUDA 全局显存
        int gpu_mb = processGpuMemoryMb();
        int gpu_total_mb = 0;
        int gpu_free_mb = -1;
#ifdef WITH_CUDA
        {
            size_t free_mem = 0, total_mem = 0;
            if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && total_mem > 0) {
                gpu_total_mb = static_cast<int>(total_mem / (1024 * 1024));
                gpu_free_mb = static_cast<int>(free_mem / (1024 * 1024));
                if (gpu_mb < 0) {
                    gpu_mb = static_cast<int>((total_mem - free_mem) / (1024 * 1024));
                }
            }
        }
#endif
        gpu_memory_mb_.store(gpu_mb);
        gpu_free_mb_.store(gpu_free_mb);
        const int gpu_util = gpuUtilizationPercent();

        // 简单的 CPU 使用率估算
        static auto last_time = std::chrono::steady_clock::now();
        static auto last_idle = 0ULL;
        static auto last_total = 0ULL;

        auto now = std::chrono::steady_clock::now();
        // 周期性归还 glibc arena 空闲页，避免碎片造成 RSS 缓慢爬升
        if (trim_interval_s > 0 &&
            now - last_trim >= std::chrono::seconds(trim_interval_s)) {
            const int before = processRssMb();
            trimAllocator();
            const int after = processRssMb();
            if (before != after) {
                LOG_INFO_FMT("[AsyncPipelineManager] malloc_trim: RSS {} MB -> {} MB", before, after);
            }
            last_trim = now;
        }
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_time).count();

        if (elapsed > 1000) { // 每秒更新一次
#ifdef __linux__
            std::ifstream stat_file("/proc/stat");
            if (stat_file.is_open()) {
                std::string line;
                if (std::getline(stat_file, line)) {
                    std::istringstream iss(line);
                    std::string cpu_label;
                    unsigned long long user, nice, system, idle, iowait, irq, softirq, steal;
                    iss >> cpu_label >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal;

                    unsigned long long current_idle = idle + iowait;
                    unsigned long long current_total = user + nice + system + idle + iowait + irq + softirq + steal;

                    if (last_total != 0) {
                        unsigned long long total_diff = current_total - last_total;
                        unsigned long long idle_diff = current_idle - last_idle;
                        unsigned long long cpu_usage = 100 * (total_diff - idle_diff) / total_diff;
                        cpu_usage_percent_.store(static_cast<int>(cpu_usage));
                    }

                    last_idle = current_idle;
                    last_total = current_total;
                }
            }
#endif
            last_time = now;
        }

        // Feed resource stats into MetricsCollector
        auto& mc = MetricsCollector::instance();
        const int process_cpu = processCpuPercentSample();
        mc.setGpuMemoryMb(gpu_memory_mb_.load());
        mc.setGpuMemoryTotalMb(gpu_total_mb);
        mc.setGpuUtilPercent(gpu_util);
        mc.setCpuUsagePercent(cpu_usage_percent_.load());
        mc.setProcessCpuPercent(process_cpu);
        mc.setMemoryMb(processRssMb());
        const int cores = static_cast<int>(std::thread::hardware_concurrency());
        InferenceScheduler::instance().tick(
            static_cast<int64_t>(utils::TimeUtil::currentTimeMs()),
            gpu_memory_mb_.load(), gpu_total_mb, gpu_util, process_cpu,
            cores > 0 ? cores : 1);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            int active = 0;
            for (const auto& [_, p] : pipelines_) {
                if (p && p->isRunning()) active++;
            }
            mc.setActivePipelines(active);
            mc.setTotalPipelines(static_cast<int>(states_.size()));
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

} // namespace core
} // namespace ai_stream
