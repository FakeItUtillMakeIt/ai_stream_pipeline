#include "ai_sampler.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "ai_stream/core/inference_scheduler.h"
#include "registry/node_factory.h"

#include <algorithm>
#include <chrono>

namespace ai_stream {
namespace nodes {

AiSamplerNode::AiSamplerNode()
    : core::QueuedNode<core::Node>("AiSampler") {}

AiSamplerNode::~AiSamplerNode() {
    stop();
}

bool AiSamplerNode::configureImpl(const std::string& node_id,
                                  const nlohmann::json& params) {
    (void)node_id;
    try {
        enabled_ = params.value("enabled", enabled_);
        detector_node_ = params.value("detector_node", detector_node_);
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[AiSampler] bad params: {}", e.what());
        return false;
    }
    return true;
}

bool AiSamplerNode::onStartup() {
    last_arrival_ms_ = -1;
    sample_time_ms_ = 0;
    LOG_INFO_FMT("[AiSampler] Started (enabled={}, detector={})",
                 enabled_, detector_node_);
    return true;
}

void AiSamplerNode::onShutdown() {
    LOG_INFO("[AiSampler] Stopped");
}

void AiSamplerNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    if (packet->type == core::PacketType::STREAM_END) {
        broadcast(packet);
        return;
    }
    if (packet->type != core::PacketType::DECODED_FRAME) {
        broadcast(packet);
        return;
    }

    auto frame = std::dynamic_pointer_cast<core::VideoFramePacket>(packet);
    if (frame && enabled_ && !detector_node_.empty()) {
        // 正常时按媒体时间采样。时间戳停滞或回退时只累计到达间隔，
        // 避免连续零时间戳永久跳帧，也不改写下游使用的原始时间戳。
        const auto arrival_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const int64_t pts_ms = std::max<int64_t>(0, frame->timestamp_ms);
        if (last_arrival_ms_ >= 0) {
            sample_time_ms_ += last_pts_ms_ >= 0 && pts_ms > last_pts_ms_
                ? pts_ms - last_pts_ms_ : arrival_ms - last_arrival_ms_;
        }
        // 首帧可以从 0 开始。中途缺失时间戳时，恢复后的首帧重新建立基准。
        last_pts_ms_ = (pts_ms > 0 || last_arrival_ms_ < 0) ? pts_ms : -1;
        last_arrival_ms_ = arrival_ms;
        frame->ai_sample = core::InferenceScheduler::instance().shouldRun(
            pipelineId(), detector_node_, sample_time_ms_);
        frame->ai_sample_decided = true;
    }
    broadcast(packet);
}

REGISTER_NODE("ai_sampler", AiSamplerNode)

} // namespace nodes
} // namespace ai_stream
