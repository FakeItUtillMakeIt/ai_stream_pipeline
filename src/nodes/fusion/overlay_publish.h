#pragma once

#include "ai_stream/core/queued_node.h"
#include "ai_stream/core/packet.h"

#include <nlohmann/json.hpp>
#include <string>

namespace ai_stream {
namespace nodes {

/**
 * @brief 给 AI 结果打上分支标识并发布到 overlay 端口。
 */
class OverlayPublishNode : public core::QueuedNode<core::Node> {
public:
    OverlayPublishNode();
    ~OverlayPublishNode() override;

    bool configureImpl(const std::string& node_id,
                       const nlohmann::json& params) override;

protected:
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;

private:
    std::string branch_id_;
};

} // namespace nodes
} // namespace ai_stream
