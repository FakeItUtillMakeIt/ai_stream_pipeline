#include "ai_sampler.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "ai_stream/core/inference_scheduler.h"
#include "registry/node_factory.h"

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
        frame->ai_sample = core::InferenceScheduler::instance().shouldRun(
            pipelineId(), detector_node_, frame->timestamp_ms);
        frame->ai_sample_decided = true;
    }
    broadcast(packet);
}

REGISTER_NODE("ai_sampler", AiSamplerNode)

} // namespace nodes
} // namespace ai_stream
