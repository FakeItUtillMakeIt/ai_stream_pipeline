#include "frame_tee.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "registry/node_factory.h"

namespace ai_stream {
namespace nodes {

FrameTeeNode::FrameTeeNode()
    : core::QueuedNode<core::Node>("FrameTee") {}

FrameTeeNode::~FrameTeeNode() {
    stop();
}

bool FrameTeeNode::onStartup() {
    LOG_INFO("[FrameTee] Started");
    return true;
}

void FrameTeeNode::onShutdown() {
    LOG_INFO("[FrameTee] Stopped");
}

void FrameTeeNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;
    // 所有帧都转发；分叉由 broadcast 按下游 clone 完成。
    broadcast(packet);
}

REGISTER_NODE("frame_tee", FrameTeeNode)

} // namespace nodes
} // namespace ai_stream
