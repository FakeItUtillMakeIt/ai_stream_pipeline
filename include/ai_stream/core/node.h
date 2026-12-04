// include/ai_stream/core/node.h
#pragma once

#include "utils/time_util.h"
#include "packet.h"
#include "ai_stream/core/metrics.h"
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include <functional>

namespace ai_stream {
namespace core {

// 前向声明
class Pipeline;

// 基础节点抽象类 (推模式)
class Node : public std::enable_shared_from_this<Node> {
public:
    explicit Node(const std::string& name = "UnnamedNode") : name_(name) {}
    virtual ~Node() = default;

    // 生命周期管理
    virtual bool start() = 0;
    virtual void stop() = 0;
    virtual bool isRunning() const {return running_.load();}
    
    // 核心数据处理入口
    virtual void pushData(std::shared_ptr<BasePacket> packet) = 0;

    // 端口化输入：多输入节点覆写；普通节点默认把任意端口当单输入处理。
    virtual void pushData(const std::string& port, std::shared_ptr<BasePacket> packet) {
        (void)port;
        pushData(std::move(packet));
    }

    // 下游能力：默认只接受 CPU packet。GPU 友好节点可覆写为 true。
    virtual bool acceptsGpuFrame() const { return false; }

    // 从 JSON 参数配置节点（由 Pipeline::buildFromJson 调用）
    // 返回 false 表示配置无效或初始化失败（如模型加载失败），管道构建将终止
    virtual bool configure(const std::string& node_id, const nlohmann::json& params) {
        (void)node_id;
        (void)params;
        return true;
    }

    // 节点名称
    const std::string& getName() const { return name_; }

    // 设置节点名称（Pipeline 构建时设为配置中的节点 id）
    void setName(const std::string& name) { name_ = name; }

    // 节点类型（来自配置中的 "type" 字段，如 "rtmp_sink"/"detection_infer"）
    const std::string& getType() const { return type_; }
    void setType(const std::string& type) { type_ = type; }
    
    // 添加下游节点 (一流多用的关键)
    // gpu_needed 默认取下游节点自身的能力；Pipeline 建链时会传入
    // "下游子图是否存在 GPU 消费者" 的传播结果，保证 GPU payload
    // 能穿过中间的 CPU 节点（如 tracker/alert）到达更远处的 GPU 节点。
    void addDownstream(std::shared_ptr<Node> downstream) {
        if (downstream) {
            downstreams_.push_back({downstream, downstream->acceptsGpuFrame(), "in"});
        }
    }

    // 显式指定该分支是否需要 GPU payload（由 Pipeline 建链时传播）
    void addDownstream(std::shared_ptr<Node> downstream, bool gpu_needed) {
        if (downstream) {
            downstreams_.push_back({downstream, gpu_needed, "in"});
        }
    }

    // 端口化下游：edge 的 to_port 决定数据进入下游哪个输入端口。
    void addDownstream(std::shared_ptr<Node> downstream, bool gpu_needed,
                       const std::string& port) {
        if (downstream) {
            downstreams_.push_back({downstream, gpu_needed,
                                    port.empty() ? "in" : port});
        }
    }

    // 设置管道上下文 (用于获取全局配置等)
    void setPipeline(std::weak_ptr<Pipeline> pipeline) { pipeline_ = pipeline; }

    // 所属管道 id（供日志上下文使用）；无归属返回空串
    std::string pipelineId() const;

    // 记录节点处理指标（节点在 pushData 中计算完 latency 后调用）
    void recordMetrics(uint64_t latency_ms) {
        recordMetricsImpl(latency_ms, false);
    }
    void recordDropped() {
        recordMetricsImpl(0, true);
    }

protected:
    // 广播数据给所有下游节点，并自动记录当前节点的处理指标
    void broadcast(std::shared_ptr<BasePacket> packet);

    // 只转发，不记入本节点 FPS。用于同一视频帧的辅助流（编码包 tap、
    // 告警事件旁路等），避免节点指标把多种包重复计入。
    void broadcastWithoutMetrics(std::shared_ptr<BasePacket> packet);

    // 按“入队 → 当前”耗时记录一次处理指标。
    // 适用于不向下游广播数据包（终端节点）或只偶尔广播的节点。
    void recordProcessedLatency() {
        const uint64_t now = utils::TimeUtil::currentTimeMs();
        recordMetrics(in_time_ms_ > 0 && now >= in_time_ms_ ? now - in_time_ms_ : 0);
    }

    // 下游弱引用 + 该分支是否需要 GPU payload
    struct DownstreamRef {
        std::weak_ptr<Node> node;
        bool gpu_needed = false;
        std::string port = "in";
    };

    std::string name_;
    std::string type_;
    std::vector<DownstreamRef> downstreams_;
    std::weak_ptr<Pipeline> pipeline_;
    std::atomic<bool> running_{false};
    uint64_t in_time_ms_ = 0;

private:
    void broadcastImpl(std::shared_ptr<BasePacket> packet, bool record_metrics);
    void recordMetricsImpl(uint64_t latency_ms, bool dropped);
};

// 为了方便类型转换，提供一个辅助宏
#define NODE_TYPE_CAST(T, node_ptr) std::dynamic_pointer_cast<T>(node_ptr)

} // namespace core
} // namespace ai_stream
