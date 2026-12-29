// src/nodes/sink/rtmp_sink.h
#pragma once

#include "ai_stream/core/queued_node.h"
#include "ai_stream/nodes/i_sink_node.h"
#include <memory>

namespace ai_stream {
namespace nodes {

class EncoderBase;

class RTMPSinkNode : public core::QueuedNode<ISinkNode> {
public:
    RTMPSinkNode();
    ~RTMPSinkNode() override;

    void setTarget(const std::string& target) override;
    void setEncodingParams(int bitrate, const std::string& encoder) override;
    void setOutputSize(int width, int height) override;
    bool isConnected() const override;

protected:
    bool configureImpl(const std::string& node_id, const nlohmann::json& params) override;
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;

private:
    bool initEncoder(int width, int height);
    void closeEncoder();
    void publishLoop();
    void stopPublisher();

    using Clock = std::chrono::steady_clock;
    struct PendingPacket {
        std::shared_ptr<const core::EncodedFramePacket> packet;
        Clock::time_point queued;
        uint64_t sequence;
    };
    // 只缓冲压缩包。慢连接不能阻塞编码和本地告警录像。
    core::BoundedQueue<PendingPacket> publish_queue_{25};
    std::thread publisher_;
    std::atomic<bool> publisher_done_{false};
    std::atomic<bool> request_keyframe_{false};
    uint64_t sequence_ = 0;
    bool network_output_ = false;
    int io_timeout_ms_ = 5000;
    Clock::time_point retry_encoder_at_{};

    std::string output_url_;
    int output_width_ = 0;
    int output_height_ = 0;
    int bitrate_ = 4000;
    std::string encoder_name_ = "libx264";

    std::unique_ptr<EncoderBase> encoder_;
    int64_t next_pts_ = 0;
    uint32_t current_stream_id_ = 0;
    std::atomic<bool> connected_{false};
};

} // namespace nodes
} // namespace ai_stream
