#include "overlay_publish.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "registry/node_factory.h"

namespace ai_stream {
namespace nodes {

OverlayPublishNode::OverlayPublishNode()
    : core::QueuedNode<core::Node>("OverlayPublish") {}

OverlayPublishNode::~OverlayPublishNode() {
    stop();
}

bool OverlayPublishNode::configureImpl(const std::string& node_id,
                                       const nlohmann::json& params) {
    branch_id_ = params.value("branch_id", node_id);
    if (branch_id_.empty()) branch_id_ = node_id;
    return true;
}

bool OverlayPublishNode::onStartup() {
    LOG_INFO_FMT("[OverlayPublish] Started (branch={})", branch_id_);
    return true;
}

void OverlayPublishNode::onShutdown() {
    LOG_INFO("[OverlayPublish] Stopped");
}

void OverlayPublishNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;
    if (packet->type == core::PacketType::META_DATA) {
        auto result = std::dynamic_pointer_cast<core::InferenceResultPacket>(packet);
        if (result && result->branch_id.empty()) {
            result->branch_id = branch_id_;
        }
    }
    broadcast(packet);
}

REGISTER_NODE("overlay_publish", OverlayPublishNode)

} // namespace nodes
} // namespace ai_stream
