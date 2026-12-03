#pragma once

#include "ai_stream/core/queued_node.h"
#include "ai_stream/core/packet.h"

namespace ai_stream {
namespace nodes {

/**
 * @brief 显式媒体/AI 分叉点。
 *
 * 把每一帧原样广播给两个下游（媒体面 merge/frame 和 AI 面 sampler），
 * 用于给两条分支独立的队列策略和指标。不丢帧。
 */
class FrameTeeNode : public core::QueuedNode<core::Node> {
public:
    FrameTeeNode();
    ~FrameTeeNode() override;

protected:
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;
};

} // namespace nodes
} // namespace ai_stream
