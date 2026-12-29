// include/ai_stream/core/metrics.h
#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

namespace ai_stream {
namespace core {

struct NodeMetrics {
    std::string node_name;
    std::string pipeline_id;
    std::string node_type;  // 节点类型（如 "rtmp_sink"/"detection_infer"），未注册时为空串

    uint64_t total_packets = 0;
    uint64_t dropped_packets = 0;
    uint64_t total_latency_ms = 0;
    uint64_t min_latency_ms = std::numeric_limits<uint64_t>::max();
    uint64_t max_latency_ms = 0;
    uint64_t last_latency_ms = 0;
    double fps = 0.0;

    // 快照按单调时钟计算最近一次成功处理距今的毫秒数。-1 表示尚无成功包。
    int64_t last_packet_age_ms = -1;
    std::chrono::steady_clock::time_point last_packet;
    std::string stream_state;
    uint64_t reconnect_attempts = 0;
    uint64_t consecutive_failures = 0;
    uint64_t window_packets = 0;
    std::chrono::steady_clock::time_point window_start;
    std::chrono::steady_clock::time_point last_fps_check;

    NodeMetrics()
        : window_start(std::chrono::steady_clock::now())
        , last_fps_check(std::chrono::steady_clock::now()) {}
};

class MetricsCollector {
public:
    static MetricsCollector& instance();

    // 热路径合并接口：一次加锁完成 latency + processed 统计（减少锁争用）
    void record(const std::string& pipeline_id, const std::string& node_name, uint64_t latency_ms);

    void recordLatency(const std::string& pipeline_id, const std::string& node_name, uint64_t latency_ms);
    void recordProcessed(const std::string& pipeline_id, const std::string& node_name);
    void recordReconnect(const std::string& pipeline_id, const std::string& node_name);
    void setStreamState(const std::string& pipeline_id, const std::string& node_name,
                        const std::string& state);
    void recordDropped(const std::string& pipeline_id, const std::string& node_name);

    // 设置节点类型（由 pipeline 构建时调用），未注册的节点 type 为空串
    void setNodeType(const std::string& pipeline_id, const std::string& node_name, const std::string& type);

    void setGpuMemoryMb(int mb);
    void setGpuMemoryTotalMb(int mb);
    void setGpuUtilPercent(int pct);
    void setCpuUsagePercent(int pct);
    void setProcessCpuPercent(int pct);
    void setMemoryMb(int mb);
    void setActivePipelines(int count);
    void setTotalPipelines(int count);

    int activePipelineCount() const { return active_pipelines_.load(); }

    NodeMetrics getNodeMetrics(const std::string& pipeline_id, const std::string& node_name) const;
    std::vector<NodeMetrics> getPipelineMetrics(const std::string& pipeline_id) const;
    std::unordered_map<std::string, std::vector<NodeMetrics>> getAllMetrics() const;

    std::string formatPrometheus() const;
    std::string formatJson() const;

    void reset(const std::string& pipeline_id);
    void resetAll();

    struct SystemMetrics {
        int gpu_memory_mb = 0;          // 本进程 NvMap（GPU 专用/共享）占用；-1 表示不可读
        int gpu_memory_total_mb = 0;    // GPU 总显存；0 表示不可读
        int gpu_util_percent = -1;      // GPU 利用率；-1 表示不可读
        int cpu_usage_percent = 0;      // 整机所有核心平均（0~100）
        int process_cpu_percent = 0;    // 本进程 CPU%（100 = 1 个核）
        int memory_mb = 0;              // 当前进程 RSS
        int memory_total_mb = 0;        // 系统总内存
        int memory_used_mb = 0;         // 系统已用内存
        double disk_total_gb = 0.0;     // 根分区总容量
        double disk_used_gb = 0.0;      // 根分区已用容量
        int cpu_cores = 0;
        int uptime_s = 0;
        std::string device_model;       // 设备型号/架构
        int active_pipelines = 0;
        int total_pipelines = 0;
    };
    SystemMetrics getSystemMetrics() const;

private:
    MetricsCollector() = default;

    struct NodeKey {
        std::string pipeline_id;
        std::string node_name;
        bool operator==(const NodeKey& o) const {
            return pipeline_id == o.pipeline_id && node_name == o.node_name;
        }
    };
    struct NodeKeyHash {
        size_t operator()(const NodeKey& k) const {
            return std::hash<std::string>{}(k.pipeline_id) ^
                   (std::hash<std::string>{}(k.node_name) << 1);
        }
    };

    NodeKey makeKey(const std::string& pipeline_id, const std::string& node_name) const {
        return {pipeline_id, node_name};
    }

    mutable std::shared_mutex mutex_;
    std::unordered_map<NodeKey, NodeMetrics, NodeKeyHash> metrics_;

    std::atomic<int> gpu_memory_mb_{0};
    std::atomic<int> gpu_memory_total_mb_{0};
    std::atomic<int> gpu_util_percent_{-1};
    std::atomic<int> cpu_usage_percent_{0};
    std::atomic<int> process_cpu_percent_{0};
    std::atomic<int> memory_mb_{0};
    std::atomic<int> active_pipelines_{0};
    std::atomic<int> total_pipelines_{0};
};

/** 当前进程常驻内存（RSS，MB）；非 Linux 返回 0 */
int processRssMb();

/** 当前进程 GPU 专用内存（NvMap，MB）；不可读返回 -1。
 *  数据源：/run/nvmap/iovmm/clients（run-jp72.sh 会把
 *  /sys/kernel/debug/nvmap 只读挂载到 /run/nvmap）。 */
int processGpuMemoryMb();

/** 当前进程 CPU 使用率（100 = 1 个核心），需周期性调用（约 1s 一次） */
int processCpuPercentSample();

/** 非检测类重模型（relation/action/pose）按运行路数降采样的隔帧步长。 */
int inferenceStrideForActivePipelines(int active_pipelines);

/** 当前 GPU 利用率（0~100）；不可读返回 -1。
 *  Jetson 走 sysfs，x86 优先动态加载 NVML，不引入硬链接依赖。 */
int gpuUtilizationPercent();

/** 将 glibc arena 中已释放的空闲页归还 OS（非 glibc 平台为空操作） */
void trimAllocator();

/** malloc_trim 周期（秒），环境变量 AI_STREAM_MALLOC_TRIM_INTERVAL_S，默认 300；<=0 关闭 */
int mallocTrimIntervalS();

} // namespace core
} // namespace ai_stream
