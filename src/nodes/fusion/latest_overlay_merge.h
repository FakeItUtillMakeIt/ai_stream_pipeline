#pragma once

#include "ai_stream/core/multi_input_queued_node.h"
#include "ai_stream/core/packet.h"

#include <chrono>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>

namespace ai_stream {
namespace nodes {

/**
 * @brief 双输入合并：媒体帧 + 最新 AI overlay。
 *
 * 端口 "frame"：每个媒体帧；端口 "overlay"：各模型分支的最新结果。
 * 按 (stream_id, branch_id) 保存最新值，媒体帧到达时把未过期的
 * detections/pose/action/relations/alert_result 合并成一个
 * InferenceResultPacket 输出给 draw。
 */
class LatestOverlayMergeNode : public core::MultiInputQueuedNode {
public:
    LatestOverlayMergeNode();
    ~LatestOverlayMergeNode() override { stop(); }

    bool configureImpl(const std::string& node_id,
                       const nlohmann::json& params) override;

protected:
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(const std::string& port,
                       std::shared_ptr<core::BasePacket> packet) override;

private:
    struct StoredOverlay {
        std::shared_ptr<core::InferenceResultPacket> packet;
        std::chrono::steady_clock::time_point received_at;
    };

    int64_t overlayTtlMs() const { return overlay_ttl_ms_; }

    int64_t overlay_ttl_ms_ = 1500;
    std::unordered_map<std::string, StoredOverlay> latest_;
};

} // namespace nodes
} // namespace ai_stream
