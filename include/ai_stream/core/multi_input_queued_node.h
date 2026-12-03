#pragma once

#include "node.h"
#include "bounded_queue.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ai_stream {
namespace core {

/**
 * @brief 多输入端口节点基类。
 *
 * 每个端口有独立的有界队列；worker 轮询端口并调用
 * processPacket(port, packet)。STREAM_END 在某个端口上只标记该端口，
 * 所有端口都结束后 worker 停止。
 *
 * 端口必须在 start() 之前通过 addInputPort() 声明。
 */
class MultiInputQueuedNode : public Node {
public:
    explicit MultiInputQueuedNode(const std::string& name = "MultiInputQueuedNode")
        : Node(name) {}

    ~MultiInputQueuedNode() override {
        stop();
    }

    bool configure(const std::string& node_id,
                   const nlohmann::json& params) override {
        return configureImpl(node_id, params);
    }

    void addInputPort(const std::string& name, size_t capacity = 8) {
        if (running_.load()) {
            LOG_WARN_FMT("[{}] addInputPort('{}') ignored after start", name_, name);
            return;
        }
        for (const auto& port : ports_) {
            if (port.name == name) return;
        }
        Port port;
        port.name = name;
        port.queue = std::make_unique<BoundedQueue<std::shared_ptr<BasePacket>>>(capacity);
        ports_.push_back(std::move(port));
    }

    // 单输入兼容：默认进入 "in" 端口。
    void pushData(std::shared_ptr<BasePacket> packet) override {
        pushData("in", std::move(packet));
    }

    void pushData(const std::string& port_name,
                  std::shared_ptr<BasePacket> packet) override {
        if (!packet || !running_.load()) return;

        Port* port = findPort(port_name);
        if (!port) {
            LOG_WARN_FMT("[{}] Unknown input port '{}', dropping packet", name_, port_name);
            return;
        }

        if (packet->type == PacketType::STREAM_END) {
            // 控制包不能被丢弃：必要时挤掉最旧数据。
            while (!port->queue->tryPush(packet)) {
                std::shared_ptr<BasePacket> discarded;
                if (!port->queue->tryPop(discarded)) break;
                recordDropped();
            }
        } else if (!port->queue->tryPush(packet)) {
            // 默认 drop_oldest：保持低延迟，旧帧不重要。
            std::shared_ptr<BasePacket> discarded;
            if (port->queue->tryPop(discarded)) {
                recordDropped();
                if (!port->queue->tryPush(packet)) {
                    recordDropped();
                }
            } else {
                recordDropped();
            }
        }
        cv_.notify_one();
    }

    bool start() override {
        if (running_.load()) return true;
        if (ports_.empty()) {
            LOG_ERROR_FMT("[{}] No input ports configured", name_);
            return false;
        }
        if (!onStartup()) return false;

        for (auto& port : ports_) {
            port.queue->reset();
        }
        {
            std::lock_guard<std::mutex> lock(cv_mutex_);
            port_ended_.assign(ports_.size(), false);
        }
        running_ = true;
        shutdown_done_ = false;
        worker_ = std::thread(&MultiInputQueuedNode::workerLoop, this);
        return true;
    }

    void stop() override {
        running_ = false;
        for (auto& port : ports_) {
            port.queue->stop();
        }
        cv_.notify_all();
        if (worker_.joinable() &&
            std::this_thread::get_id() != worker_.get_id()) {
            worker_.join();
        }
    }

protected:
    virtual bool configureImpl(const std::string& /*node_id*/,
                               const nlohmann::json& /*params*/) {
        return true;
    }
    virtual bool onStartup() { return true; }
    virtual void onShutdown() {}
    virtual void onIdle() {}
    virtual void processPacket(const std::string& port,
                               std::shared_ptr<BasePacket> packet) = 0;

private:
    struct Port {
        std::string name;
        std::unique_ptr<BoundedQueue<std::shared_ptr<BasePacket>>> queue;
    };

    Port* findPort(const std::string& name) {
        for (auto& port : ports_) {
            if (port.name == name) return &port;
        }
        return nullptr;
    }

    bool anyPortHasData() {
        for (auto& port : ports_) {
            if (!port.queue->empty()) return true;
        }
        return false;
    }

    void finalizeShutdown() {
        {
            std::lock_guard<std::mutex> lock(cv_mutex_);
            if (shutdown_done_) return;
            shutdown_done_ = true;
        }
        onShutdown();
    }

    void workerLoop() {
        ScopedLogContext log_ctx(this->pipelineId(), name_);
        while (running_.load()) {
            bool processed = false;
            for (size_t i = 0; i < ports_.size() && running_.load(); ++i) {
                auto& port = ports_[i];
                std::shared_ptr<BasePacket> packet;
                if (!port.queue->tryPop(packet)) continue;

                processed = true;
                this->in_time_ms_ = utils::TimeUtil::currentTimeMs();
                const bool stream_end = packet->type == PacketType::STREAM_END;
                processPacket(port.name, std::move(packet));
                if (stream_end) {
                    bool all_ended = true;
                    {
                        std::lock_guard<std::mutex> lock(cv_mutex_);
                        port_ended_[i] = true;
                        for (bool ended : port_ended_) all_ended = all_ended && ended;
                    }
                    if (all_ended) running_ = false;
                }
            }

            if (!running_.load()) break;
            if (!processed) {
                std::unique_lock<std::mutex> lock(cv_mutex_);
                cv_.wait_for(lock, std::chrono::milliseconds(5), [this] {
                    return !running_.load() || anyPortHasData();
                });
                if (!running_.load()) break;
                onIdle();
            }
        }

        for (auto& port : ports_) {
            port.queue->stop();
            port.queue->clear();
        }
        finalizeShutdown();
    }

    std::vector<Port> ports_;
    std::vector<bool> port_ended_;
    std::thread worker_;
    std::mutex cv_mutex_;
    std::condition_variable cv_;
    std::atomic<bool> running_{false};
    bool shutdown_done_ = false;
};

} // namespace core
} // namespace ai_stream
