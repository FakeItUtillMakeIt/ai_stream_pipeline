// src/core/metrics.cpp
#include "ai_stream/core/metrics.h"
#include "metrics_json.h"
#include "ai_stream/core/inference_scheduler.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <cctype>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <vector>
#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <sys/utsname.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace ai_stream {
namespace core {

namespace {
// Prometheus 文本格式的 label 转义（防止 pipeline/node 名注入伪造指标）
std::string escapePromLabel(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            default:   out += c; break;
        }
    }
    return out;
}

void readSystemMemory(int& total_mb, int& used_mb) {
    total_mb = 0;
    used_mb = 0;
#ifdef __linux__
    std::ifstream f("/proc/meminfo");
    long total_kb = 0, avail_kb = 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::istringstream iss(line.substr(9));
            iss >> total_kb;
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            iss >> avail_kb;
        }
        if (total_kb > 0 && avail_kb > 0) break;
    }
    if (total_kb > 0) {
        total_mb = static_cast<int>(total_kb / 1024);
        used_mb = static_cast<int>((total_kb - avail_kb) / 1024);
    }
#endif
}

void readDiskUsage(double& total_gb, double& used_gb) {
    total_gb = 0.0;
    used_gb = 0.0;
#ifdef __linux__
    struct statvfs st {};
    if (statvfs("/", &st) != 0 || st.f_frsize == 0) return;
    const double total = static_cast<double>(st.f_blocks) * st.f_frsize;
    const double freeb = static_cast<double>(st.f_bfree) * st.f_frsize;
    total_gb = total / (1024.0 * 1024.0 * 1024.0);
    used_gb = (total - freeb) / (1024.0 * 1024.0 * 1024.0);
#endif
}

std::string readDeviceModel() {
#ifdef __linux__
    std::ifstream f("/proc/device-tree/model");
    if (f.is_open()) {
        std::string model;
        std::getline(f, model);
        while (!model.empty() && (model.back() == '\0' || model.back() == '\n' || model.back() == ' ')) model.pop_back();
        if (!model.empty()) return model;
    }
    struct utsname u {};
    if (uname(&u) == 0) {
        return std::string(u.machine ? u.machine : "linux");
    }
#endif
    return "unknown";
}

int readUptimeSeconds() {
#ifdef __linux__
    std::ifstream f("/proc/uptime");
    double seconds = 0.0;
    if (f >> seconds) return static_cast<int>(seconds);
#endif
    return 0;
}

int readCpuCores() {
#ifdef __linux__
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return static_cast<int>(n);
#endif
    return 0;
}

#if defined(__linux__)
// Jetson 的 GPU 负载节点返回 0~1000（千分比）。Orin 在 gpu.0/load，
// 部分老平台在 platform/gpu.0/load。环境变量可覆盖自定义路径。
int readSysfsGpuUtilPercent() {
    const char* env = std::getenv("AI_STREAM_GPU_LOAD_PATH");
    const char* paths[] = {
        "/sys/devices/gpu.0/load",
        "/sys/devices/platform/gpu.0/load",
        "/sys/devices/platform/17000000.gpu/load",
    };
    auto readOne = [](const char* path) -> int {
        std::ifstream f(path);
        int raw = -1;
        if (!(f >> raw) || raw < 0) return -1;
        // Jetson 的 gpu.0/load 固定为 0~1000 千分比；80 表示 8%，不是 80%。
        return std::clamp(raw / 10, 0, 100);
    };
    if (env && *env) return readOne(env);
    for (const char* p : paths) {
        const int v = readOne(p);
        if (v >= 0) return v;
    }
    return -1;
}

struct NvmlApi {
    void* library = nullptr;
    void* device = nullptr;
    bool ready = false;
    int (*get_utilization)(void*, void*) = nullptr;
};

NvmlApi& nvmlApi() {
    static NvmlApi api;
    static std::mutex init_mutex;
    std::lock_guard<std::mutex> lock(init_mutex);
    if (api.library || api.ready) return api;

    api.library = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!api.library) api.library = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
    if (!api.library) return api;

    using InitFn = int (*)();
    using GetHandleFn = int (*)(unsigned int, void**);
    using GetUtilFn = int (*)(void*, void*);

    auto init = reinterpret_cast<InitFn>(dlsym(api.library, "nvmlInit_v2"));
    if (!init) init = reinterpret_cast<InitFn>(dlsym(api.library, "nvmlInit"));
    auto get_handle = reinterpret_cast<GetHandleFn>(
        dlsym(api.library, "nvmlDeviceGetHandleByIndex_v2"));
    if (!get_handle) get_handle = reinterpret_cast<GetHandleFn>(
        dlsym(api.library, "nvmlDeviceGetHandleByIndex"));
    api.get_utilization = reinterpret_cast<GetUtilFn>(
        dlsym(api.library, "nvmlDeviceGetUtilizationRates"));

    if (!init || !get_handle || !api.get_utilization) return api;
    if (init() != 0) return api;
    if (get_handle(0, &api.device) != 0 || !api.device) return api;
    api.ready = true;
    return api;
}
#endif
} // namespace

int processRssMb() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) != 0) continue;
        std::istringstream iss(line.substr(6));
        long kb = 0;
        if (iss >> kb) return static_cast<int>(kb / 1024);
        break;
    }
#endif
    return 0;
}

int processGpuMemoryMb() {
#ifdef __linux__
    // NvMap（GPU 专用/共享内存）按进程统计；由 run-jp72.sh 把
    // /sys/kernel/debug/nvmap 只读挂到 /run/nvmap。
    const char* env = std::getenv("AI_STREAM_NVMAP_CLIENTS");
    const std::string path = (env && *env) ? env : "/run/nvmap/iovmm/clients";
    std::ifstream f(path);
    if (!f.is_open()) return -1;

    // debugfs 里的 PID 是宿主 PID；容器内 getpid() 是命名空间 PID（通常是 1）。
    // /proc/self/status 的 NSpid 从外到内列出：取第一个（宿主 PID）。
    int self = static_cast<int>(::getpid());
    {
        std::ifstream st("/proc/self/status");
        std::string line;
        while (std::getline(st, line)) {
            if (line.rfind("NSpid:", 0) != 0) continue;
            std::istringstream iss(line.substr(6));
            int pid = 0;
            if (iss >> pid) self = pid;
            break;
        }
    }

    std::string line;
    std::getline(f, line);  // 表头
    long long bytes = 0;
    bool found = false;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        std::vector<std::string> tok;
        std::string t;
        while (iss >> t) tok.push_back(t);
        if (tok.size() < 4) continue;
        // 列：CLIENT PROCESS PID SIZE；进程名可能被截断但不含空格，
        // 从右取仍然安全。
        const std::string& pid_s = tok[tok.size() - 2];
        const std::string& size_s = tok.back();
        const bool digits = !pid_s.empty() &&
            std::all_of(pid_s.begin(), pid_s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
        if (!digits || std::atoi(pid_s.c_str()) != self) continue;

        char unit = size_s.empty() ? 'B' : size_s.back();
        double val = std::atof(size_s.c_str());
        if (unit == 'K' || unit == 'k') val *= 1024.0;
        else if (unit == 'M' || unit == 'm') val *= 1024.0 * 1024.0;
        else if (unit == 'G' || unit == 'g') val *= 1024.0 * 1024.0 * 1024.0;
        bytes += static_cast<long long>(val);
        found = true;
    }
    if (!found) return 0;  // 进程当前没有 NvMap 分配
    return static_cast<int>(bytes / (1024 * 1024));
#else
    return -1;
#endif
}

int processCpuPercentSample() {
#if defined(__linux__)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
    const double cpu = static_cast<double>(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) +
                       static_cast<double>(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) / 1e6;
    static double last_cpu = -1.0;
    static auto last_tp = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (last_cpu < 0.0) {
        last_cpu = cpu;
        last_tp = now;
        return 0;
    }
    const double dt = std::chrono::duration<double>(now - last_tp).count();
    const double delta = cpu - last_cpu;
    last_cpu = cpu;
    last_tp = now;
    if (dt <= 0.0) return 0;
    return static_cast<int>(std::lround(100.0 * (delta < 0.0 ? 0.0 : delta) / dt));
#else
    return 0;
#endif
}

int inferenceStrideForActivePipelines(int active_pipelines) {
    if (active_pipelines <= 4) return 1;
    if (active_pipelines <= 8) return 2;
    if (active_pipelines <= 16) return 4;
    return 6;
}

int gpuUtilizationPercent() {
#if defined(__linux__)
    const int sysfs = readSysfsGpuUtilPercent();
    if (sysfs >= 0) return sysfs;

    auto& api = nvmlApi();
    if (!api.ready) return -1;
    struct Utilization {
        unsigned int gpu;
        unsigned int memory;
    } util{0, 0};
    if (api.get_utilization(api.device, &util) != 0) return -1;
    return static_cast<int>(std::min(util.gpu, 100u));
#else
    return -1;
#endif
}

void trimAllocator() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

int mallocTrimIntervalS() {
    const char* env = std::getenv("AI_STREAM_MALLOC_TRIM_INTERVAL_S");
    if (!env || !*env) return 300;
    const int v = std::atoi(env);
    return v > 0 ? v : 0;
}

MetricsCollector& MetricsCollector::instance() {
    static MetricsCollector collector;
    return collector;
}

namespace {
constexpr auto kIdleThreshold = std::chrono::seconds(3);

void recordPacket(NodeMetrics& m) {
    const auto now = std::chrono::steady_clock::now();
    if (m.total_packets && now - m.last_packet >= kIdleThreshold) {
        m.window_packets = 0;
        m.fps = 0;
        m.last_fps_check = now;
    }
    m.last_packet = now;
    ++m.total_packets;
    ++m.window_packets;
    const auto elapsed = now - m.last_fps_check;
    if (elapsed >= std::chrono::seconds(1)) {
        m.fps = m.window_packets / std::chrono::duration<double>(elapsed).count();
        m.window_packets = 0;
        m.last_fps_check = now;
    }
}

// 查询也要更新展示值。没有新包时写入路径不会再推进 FPS 窗口。
NodeMetrics snapshot(NodeMetrics m) {
    if (m.last_packet != std::chrono::steady_clock::time_point{}) {
        const auto idle = std::chrono::steady_clock::now() - m.last_packet;
        m.last_packet_age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(idle).count();
        if (idle >= kIdleThreshold) {
            m.fps = 0;
            if (m.stream_state == "connected") m.stream_state = "stalled";
        }
    }
    if (!m.stream_state.empty() && m.stream_state != "connected") m.fps = 0;
    return m;
}
} // namespace

void MetricsCollector::setStreamState(const std::string& pipeline_id, const std::string& node_name,
                                      const std::string& state) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto& m = metrics_[makeKey(pipeline_id, node_name)];
    m.pipeline_id = pipeline_id;
    m.node_name = node_name;
    // 从连接成功开始计算新窗口，避免把离线等待时间计入首秒吞吐量。
    if (state == "connecting" || (state == "connected" && m.stream_state != state)) {
        m.last_packet = {};
        m.last_fps_check = std::chrono::steady_clock::now();
        m.fps = 0;
        m.window_packets = 0;
    }
    if (state == "connecting") {
        m.reconnect_attempts = 0;
    }
    if (state == "reconnecting" || (state == "recovering" && m.stream_state != "reconnecting")) {
        ++m.consecutive_failures;
    } else if (state == "connecting" || state == "connected") {
        m.consecutive_failures = 0;
    }
    m.stream_state = state;
}

void MetricsCollector::recordReconnect(const std::string& pipeline_id, const std::string& node_name) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto it = metrics_.find(makeKey(pipeline_id, node_name));
    if (it != metrics_.end()) ++it->second.reconnect_attempts;
}

void MetricsCollector::record(const std::string& pipeline_id, const std::string& node_name, uint64_t latency_ms) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto& m = metrics_[makeKey(pipeline_id, node_name)];
    m.pipeline_id = pipeline_id;
    m.node_name = node_name;

    recordPacket(m);
    m.last_latency_ms = latency_ms;
    m.total_latency_ms += latency_ms;
    if (latency_ms < m.min_latency_ms) m.min_latency_ms = latency_ms;
    if (latency_ms > m.max_latency_ms) m.max_latency_ms = latency_ms;
}

void MetricsCollector::recordLatency(const std::string& pipeline_id, const std::string& node_name, uint64_t latency_ms) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto& m = metrics_[makeKey(pipeline_id, node_name)];
    m.pipeline_id = pipeline_id;
    m.node_name = node_name;

    m.last_latency_ms = latency_ms;
    m.total_latency_ms += latency_ms;

    if (latency_ms < m.min_latency_ms) {
        m.min_latency_ms = latency_ms;
    }
    if (latency_ms > m.max_latency_ms) {
        m.max_latency_ms = latency_ms;
    }
}

void MetricsCollector::recordProcessed(const std::string& pipeline_id, const std::string& node_name) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto& m = metrics_[makeKey(pipeline_id, node_name)];
    m.pipeline_id = pipeline_id;
    m.node_name = node_name;

    recordPacket(m);
}

void MetricsCollector::recordDropped(const std::string& pipeline_id, const std::string& node_name) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto& m = metrics_[makeKey(pipeline_id, node_name)];
    m.pipeline_id = pipeline_id;
    m.node_name = node_name;
    m.dropped_packets++;
}

void MetricsCollector::setNodeType(const std::string& pipeline_id, const std::string& node_name, const std::string& type) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto& m = metrics_[makeKey(pipeline_id, node_name)];
    m.pipeline_id = pipeline_id;
    m.node_name = node_name;
    m.node_type = type;
}

void MetricsCollector::setGpuMemoryMb(int mb) {
    gpu_memory_mb_.store(mb);
}

void MetricsCollector::setGpuMemoryTotalMb(int mb) {
    gpu_memory_total_mb_.store(mb);
}

void MetricsCollector::setGpuUtilPercent(int pct) {
    gpu_util_percent_.store(pct);
}

void MetricsCollector::setCpuUsagePercent(int pct) {
    cpu_usage_percent_.store(pct);
}

void MetricsCollector::setProcessCpuPercent(int pct) {
    process_cpu_percent_.store(pct);
}

void MetricsCollector::setMemoryMb(int mb) {
    memory_mb_.store(mb);
}

void MetricsCollector::setActivePipelines(int count) {
    active_pipelines_.store(count);
}

void MetricsCollector::setTotalPipelines(int count) {
    total_pipelines_.store(count);
}

NodeMetrics MetricsCollector::getNodeMetrics(const std::string& pipeline_id, const std::string& node_name) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = metrics_.find(makeKey(pipeline_id, node_name));
    if (it != metrics_.end()) {
        return snapshot(it->second);
    }
    NodeMetrics empty;
    empty.pipeline_id = pipeline_id;
    empty.node_name = node_name;
    empty.min_latency_ms = 0;   // 归一化哨兵，保持对外语义一致
    return empty;
}

std::vector<NodeMetrics> MetricsCollector::getPipelineMetrics(const std::string& pipeline_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<NodeMetrics> result;
    for (const auto& [key, m] : metrics_) {
        if (key.pipeline_id == pipeline_id) {
            result.push_back(snapshot(m));
        }
    }
    return result;
}

std::unordered_map<std::string, std::vector<NodeMetrics>> MetricsCollector::getAllMetrics() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::unordered_map<std::string, std::vector<NodeMetrics>> result;
    for (const auto& [key, m] : metrics_) {
        result[key.pipeline_id].push_back(snapshot(m));
    }
    return result;
}

MetricsCollector::SystemMetrics MetricsCollector::getSystemMetrics() const {
    // 并发读取 JSON、Prometheus 和历史数据时，共用一秒内的主机采样。
    // 与节点、推理和管道状态分开，启停和断流仍然立即可见。
    using Clock = std::chrono::steady_clock;
    static std::mutex hostMutex;
    static Clock::time_point nextSample;
    static SystemMetrics host;
    static const auto model = readDeviceModel();
    SystemMetrics s;
    {
        std::lock_guard<std::mutex> lock(hostMutex);
        const auto now = Clock::now();
        if (now >= nextSample) {
            readSystemMemory(host.memory_total_mb, host.memory_used_mb);
            readDiskUsage(host.disk_total_gb, host.disk_used_gb);
            host.cpu_cores = readCpuCores();
            host.uptime_s = readUptimeSeconds();
            nextSample = now + std::chrono::seconds(1);
        }
        s = host;
    }
    s.device_model = model;
    s.gpu_memory_mb = gpu_memory_mb_.load();
    s.gpu_memory_total_mb = gpu_memory_total_mb_.load();
    s.gpu_util_percent = gpu_util_percent_.load();
    s.cpu_usage_percent = cpu_usage_percent_.load();
    s.process_cpu_percent = process_cpu_percent_.load();
    s.memory_mb = memory_mb_.load();
    s.active_pipelines = active_pipelines_.load();
    s.total_pipelines = total_pipelines_.load();
    return s;
}

void MetricsCollector::reset(const std::string& pipeline_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    for (auto it = metrics_.begin(); it != metrics_.end(); ) {
        if (it->first.pipeline_id == pipeline_id) {
            it = metrics_.erase(it);
        } else {
            ++it;
        }
    }
}

void MetricsCollector::resetAll() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    metrics_.clear();
}

std::string MetricsCollector::formatJson() const {
    return metricsSnapshot(*this).dump(2);
}

nlohmann::json metricsSnapshot(const MetricsCollector& collector) {
    nlohmann::json j;
    auto all = collector.getAllMetrics();
    auto sys = collector.getSystemMetrics();

    nlohmann::json pipelines_json = nlohmann::json::object();
    for (const auto& [pid, nodes] : all) {
        nlohmann::json nodes_json = nlohmann::json::array();
        for (const auto& m : nodes) {
            const double avg = m.total_packets > 0
                ? static_cast<double>(m.total_latency_ms) / m.total_packets : 0.0;
            const uint64_t minv = (m.min_latency_ms != std::numeric_limits<uint64_t>::max()) ? m.min_latency_ms : 0;
            nodes_json.push_back({
                {"node_name", m.node_name},
                {"type", m.node_type},
                {"total_packets", m.total_packets},
                {"dropped_packets", m.dropped_packets},
                {"latency_ms", {
                    {"avg", avg},
                    {"min", minv},
                    {"max", m.max_latency_ms},
                    {"last", m.last_latency_ms}
                }},
                {"fps", m.fps},
                {"last_packet_age_ms", m.last_packet_age_ms},
                {"stream_state", m.stream_state},
                {"reconnect_attempts", m.reconnect_attempts},
                {"consecutive_failures", m.consecutive_failures}
            });
        }
        pipelines_json[pid] = std::move(nodes_json);
    }

    j["pipelines"] = std::move(pipelines_json);
    j["system"] = {
        {"gpu_memory_mb", sys.gpu_memory_mb},
        {"gpu_memory_total_mb", sys.gpu_memory_total_mb},
        {"gpu_util_percent", sys.gpu_util_percent},
        {"cpu_percent", sys.cpu_usage_percent},
        {"process_cpu_percent", sys.process_cpu_percent},
        {"memory_mb", sys.memory_mb},
        {"memory_total_mb", sys.memory_total_mb},
        {"memory_used_mb", sys.memory_used_mb},
        {"disk_total_gb", sys.disk_total_gb},
        {"disk_used_gb", sys.disk_used_gb},
        {"cpu_cores", sys.cpu_cores},
        {"uptime_s", sys.uptime_s},
        {"device_model", sys.device_model},
        {"active_pipelines", sys.active_pipelines},
        {"total_pipelines", sys.total_pipelines}
    };
    j["inference"] = InferenceScheduler::instance().snapshot();

    return j;
}

std::string MetricsCollector::formatPrometheus() const {
    std::ostringstream oss;
    auto all = getAllMetrics();
    auto sys = getSystemMetrics();

    oss << "# HELP ai_stream_node_packets_total Total packets processed by node\n";
    oss << "# TYPE ai_stream_node_packets_total counter\n";
    for (const auto& [pid, nodes] : all) {
        const std::string epid = escapePromLabel(pid);
        for (const auto& m : nodes) {
            oss << "ai_stream_node_packets_total{pipeline=\"" << epid
                << "\",node=\"" << escapePromLabel(m.node_name) << "\"} "
                << m.total_packets << "\n";
        }
    }

    oss << "\n# HELP ai_stream_node_packets_dropped Total packets dropped by node\n";
    oss << "# TYPE ai_stream_node_packets_dropped counter\n";
    for (const auto& [pid, nodes] : all) {
        const std::string epid = escapePromLabel(pid);
        for (const auto& m : nodes) {
            oss << "ai_stream_node_packets_dropped{pipeline=\"" << epid
                << "\",node=\"" << escapePromLabel(m.node_name) << "\"} "
                << m.dropped_packets << "\n";
        }
    }

    oss << "\n# HELP ai_stream_node_latency_ms Node processing latency in ms\n";
    oss << "# TYPE ai_stream_node_latency_ms gauge\n";
    for (const auto& [pid, nodes] : all) {
        const std::string epid = escapePromLabel(pid);
        for (const auto& m : nodes) {
            const double avg = m.total_packets > 0
                ? static_cast<double>(m.total_latency_ms) / m.total_packets : 0.0;
            const uint64_t minv = (m.min_latency_ms != std::numeric_limits<uint64_t>::max()) ? m.min_latency_ms : 0;
            const std::string enode = escapePromLabel(m.node_name);
            oss << "ai_stream_node_latency_ms{pipeline=\"" << epid
                << "\",node=\"" << enode << "\",type=\"avg\"} "
                << avg << "\n";
            oss << "ai_stream_node_latency_ms{pipeline=\"" << epid
                << "\",node=\"" << enode << "\",type=\"min\"} "
                << minv << "\n";
            oss << "ai_stream_node_latency_ms{pipeline=\"" << epid
                << "\",node=\"" << enode << "\",type=\"max\"} "
                << m.max_latency_ms << "\n";
            oss << "ai_stream_node_latency_ms{pipeline=\"" << epid
                << "\",node=\"" << enode << "\",type=\"last\"} "
                << m.last_latency_ms << "\n";
        }
    }

    oss << "\n# HELP ai_stream_node_fps Current node throughput in fps\n";
    oss << "# TYPE ai_stream_node_fps gauge\n";
    for (const auto& [pid, nodes] : all) {
        const std::string epos = escapePromLabel(pid);
        for (const auto& m : nodes) {
            oss << "ai_stream_node_fps{pipeline=\"" << epos
                << "\",node=\"" << escapePromLabel(m.node_name) << "\"} "
                << std::fixed << std::setprecision(2) << m.fps << "\n";
        }
    }

    {
        const auto sched = InferenceScheduler::instance().snapshot();
        oss << "\n# HELP ai_stream_inference_target_fps Per-node inference target FPS (0 = unlimited)\n";
        oss << "# TYPE ai_stream_inference_target_fps gauge\n";
        for (const auto& n : sched.at("nodes")) {
            const std::string epid = escapePromLabel(n.value("pipeline", ""));
            const std::string enode = escapePromLabel(n.value("node", ""));
            oss << "ai_stream_inference_target_fps{pipeline=\"" << epid
                << "\",node=\"" << enode << "\"} "
                << n.value("target_fps", 0.0) << "\n";
        }
        oss << "\n# HELP ai_stream_inference_actual_fps Per-node actual inference FPS\n";
        oss << "# TYPE ai_stream_inference_actual_fps gauge\n";
        for (const auto& n : sched.at("nodes")) {
            const std::string epid = escapePromLabel(n.value("pipeline", ""));
            const std::string enode = escapePromLabel(n.value("node", ""));
            oss << "ai_stream_inference_actual_fps{pipeline=\"" << epid
                << "\",node=\"" << enode << "\"} "
                << n.value("actual_fps", 0.0) << "\n";
        }
        oss << "\n# HELP ai_stream_inference_ingress_p95_ms Recent source to inference completion P95 (ms)\n"
            << "# TYPE ai_stream_inference_ingress_p95_ms gauge\n";
        for (const auto& n : sched.at("nodes")) {
            if (!n.value("ingress_samples", 0ULL)) continue;
            oss << "ai_stream_inference_ingress_p95_ms{pipeline=\"" << escapePromLabel(n.value("pipeline", ""))
                << "\",node=\"" << escapePromLabel(n.value("node", "")) << "\"} "
                << n.value("ingress_p95_ms", 0.0) << "\n";
        }
        oss << "\n# HELP ai_stream_inference_skipped_total Total frames skipped by inference scheduler\n";
        oss << "# TYPE ai_stream_inference_skipped_total counter\n";
        for (const auto& n : sched.at("nodes")) {
            const std::string epid = escapePromLabel(n.value("pipeline", ""));
            const std::string enode = escapePromLabel(n.value("node", ""));
            oss << "ai_stream_inference_skipped_total{pipeline=\"" << epid
                << "\",node=\"" << enode << "\"} "
                << n.value("skip_count", 0ULL) << "\n";
        }
    }

    oss << "\n# HELP ai_stream_system_gpu_memory_mb Process GPU dedicated memory (NvMap) in MB, -1 if unavailable\n";
    oss << "# TYPE ai_stream_system_gpu_memory_mb gauge\n";
    oss << "ai_stream_system_gpu_memory_mb " << sys.gpu_memory_mb << "\n";

    oss << "\n# HELP ai_stream_system_gpu_memory_total_mb GPU total memory in MB, 0 if unavailable\n";
    oss << "# TYPE ai_stream_system_gpu_memory_total_mb gauge\n";
    oss << "ai_stream_system_gpu_memory_total_mb " << sys.gpu_memory_total_mb << "\n";

    oss << "\n# HELP ai_stream_system_gpu_util_percent GPU utilization percent, -1 if unavailable\n";
    oss << "# TYPE ai_stream_system_gpu_util_percent gauge\n";
    oss << "ai_stream_system_gpu_util_percent " << sys.gpu_util_percent << "\n";

    oss << "\n# HELP ai_stream_system_memory_mb Process resident memory usage in MB\n";
    oss << "# TYPE ai_stream_system_memory_mb gauge\n";
    oss << "ai_stream_system_memory_mb " << sys.memory_mb << "\n";

    oss << "\n# HELP ai_stream_system_cpu_percent System CPU usage percent (all cores average)\n";
    oss << "# TYPE ai_stream_system_cpu_percent gauge\n";
    oss << "ai_stream_system_cpu_percent " << sys.cpu_usage_percent << "\n";

    oss << "\n# HELP ai_stream_system_process_cpu_percent Process CPU percent (100 = one core)\n";
    oss << "# TYPE ai_stream_system_process_cpu_percent gauge\n";
    oss << "ai_stream_system_process_cpu_percent " << sys.process_cpu_percent << "\n";

    oss << "\n# HELP ai_stream_system_active_pipelines Active pipeline count\n";
    oss << "# TYPE ai_stream_system_active_pipelines gauge\n";
    oss << "ai_stream_system_active_pipelines " << sys.active_pipelines << "\n";

    oss << "\n# HELP ai_stream_system_total_pipelines Total pipeline count\n";
    oss << "# TYPE ai_stream_system_total_pipelines gauge\n";
    oss << "ai_stream_system_total_pipelines " << sys.total_pipelines << "\n";

    return oss.str();
}

} // namespace core
} // namespace ai_stream
