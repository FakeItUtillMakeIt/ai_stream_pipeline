#pragma once

#include "node.h"
#include "bounded_queue.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <algorithm>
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
 * 所有端口都结束后才向 processPacket 交付一次 STREAM_END 并停止。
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
        port.queue = std::make_unique<PacketQueue>(std::max<size_t>(1, capacity));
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

        // 同步等待条件和端口关闭状态，避免迟到的数据挤掉已入队的结束包。
        std::unique_lock<std::mutex> lock(cv_mutex_);
        if (port->closed || !running_.load()) return;
        const auto result = port->queue->pushDroppingOldest(packet);
        if (result == PacketQueue::PushResult::Rejected) return;
        if (packet->type == PacketType::STREAM_END) port->closed = true;
        lock.unlock();
        cv_.notify_one();
        if (result == PacketQueue::PushResult::Replaced) recordDropped();
    }

    bool start() override {
        if (running_.load()) return true;
        if (ports_.empty()) {
            LOG_ERROR_FMT("[{}] No input ports configured", name_);
            return false;
        }
        // 自然结束的 worker 可能还在执行 onShutdown，须在重置派生类状态前回收。
        if (worker_.joinable()) worker_.join();
        if (!onStartup()) return false;

        {
            std::lock_guard<std::mutex> lock(cv_mutex_);
            for (auto& port : ports_) {
                port.queue->reset();
                port.closed = false;
            }
            running_ = true;
        }
        worker_ = std::thread(&MultiInputQueuedNode::workerLoop, this);
        return true;
    }

    void stop() override {
        {
            std::lock_guard<std::mutex> lock(cv_mutex_);
            running_ = false;
        }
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
    using PacketQueue = BoundedQueue<std::shared_ptr<BasePacket>>;
    struct Port {
        std::string name;
        std::unique_ptr<PacketQueue> queue;
        bool closed = false;  // 由 cv_mutex_ 保护，每轮只允许一个结束包入队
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

    void workerLoop() {
        ScopedLogContext log_ctx(this->pipelineId(), name_);
        size_t open_ports = ports_.size();
        while (running_.load()) {
            bool processed = false;
            for (size_t i = 0; i < ports_.size() && running_.load(); ++i) {
                auto& port = ports_[i];
                std::shared_ptr<BasePacket> packet;
                if (!port.queue->tryPop(packet)) continue;

                processed = true;
                this->in_time_ms_ = utils::TimeUtil::currentTimeMs();
                const bool stream_end = packet->type == PacketType::STREAM_END;
                if (stream_end && --open_ports != 0) continue;
                processPacket(port.name, std::move(packet));
                if (stream_end) running_ = false;
            }

            if (!running_.load()) break;
            if (!processed) {
                std::unique_lock<std::mutex> lock(cv_mutex_);
                cv_.wait_for(lock, std::chrono::milliseconds(5), [this] {
                    return !running_.load() || anyPortHasData();
                });
                if (!running_.load()) break;
                lock.unlock();
                onIdle();
            }
        }

        for (auto& port : ports_) {
            port.queue->stop();
            port.queue->clear();
        }
        onShutdown();
    }

    std::vector<Port> ports_;
    std::thread worker_;
    std::mutex cv_mutex_;
    std::condition_variable cv_;
};

} // namespace core
} // namespace ai_stream
