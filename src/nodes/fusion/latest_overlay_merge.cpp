#include "latest_overlay_merge.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "registry/node_factory.h"
#include "utils/time_util.h"

#include <algorithm>

namespace ai_stream {
namespace nodes {

namespace {
std::string overlayKey(uint32_t stream_id, const std::string& branch) {
    return std::to_string(stream_id) + "|" + branch;
}
} // namespace

LatestOverlayMergeNode::LatestOverlayMergeNode()
    : core::MultiInputQueuedNode("LatestOverlayMerge") {
    // overlay 先于 frame 轮询：同一轮到达时先更新最新值，再处理媒体帧。
    // 容量按多模型分支设计；容量 1 会在同一轮丢掉其他 branch 的结果。
    addInputPort("overlay", 16);
    addInputPort("frame", 8);
}

bool LatestOverlayMergeNode::configureImpl(const std::string& /*node_id*/,
                                           const nlohmann::json& params) {
    try {
        overlay_ttl_ms_ = std::max<int64_t>(
            0, params.value("overlay_ttl_ms", overlay_ttl_ms_));
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[OverlayMerge] bad params: {}", e.what());
        return false;
    }
    return true;
}

bool LatestOverlayMergeNode::onStartup() {
    latest_.clear();
    LOG_INFO_FMT("[OverlayMerge] Started (ttl={}ms)", overlay_ttl_ms_);
    return true;
}

void LatestOverlayMergeNode::onShutdown() {
    latest_.clear();
    LOG_INFO("[OverlayMerge] Stopped");
}

void LatestOverlayMergeNode::processPacket(
        const std::string& port, std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    if (packet->type == core::PacketType::STREAM_END) {
        broadcastWithoutMetrics(packet);
        return;
    }

    if (port == "overlay") {
        auto result = std::dynamic_pointer_cast<core::InferenceResultPacket>(packet);
        if (!result) return;
        const std::string branch = !result->branch_id.empty()
            ? result->branch_id
            : (!result->producer_id.empty() ? result->producer_id : "default");
        int64_t ts = result->timestamp_ms > 0
            ? result->timestamp_ms
            : static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
        // overlay 只是为后续媒体帧提供最新值，不另算一帧节点 FPS。
        latest_[overlayKey(result->stream_id, branch)] = {result, ts};
        return;
    }

    if (port != "frame") {
        broadcastWithoutMetrics(packet);
        return;
    }

    auto frame = std::dynamic_pointer_cast<core::VideoFramePacket>(packet);
    if (!frame) {
        broadcast(packet);
        return;
    }

    auto out = std::make_shared<core::InferenceResultPacket>();
    out->stream_id = frame->stream_id;
    out->source_id = frame->source_id;
    out->timestamp_ms = frame->timestamp_ms;
    out->frame_id = frame->frame_id;
    out->source_frame = frame;

    const int64_t now_ms = frame->timestamp_ms > 0
        ? frame->timestamp_ms
        : static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
    bool merged = false;

    for (auto it = latest_.begin(); it != latest_.end();) {
        const auto& stored = it->second;
        if (!stored.packet || stored.packet->stream_id != frame->stream_id) {
            ++it;
            continue;
        }
        const int64_t age = now_ms - stored.ts_ms;
        if (overlay_ttl_ms_ > 0 && age > overlay_ttl_ms_) {
            it = latest_.erase(it);
            continue;
        }

        const auto& src = *stored.packet;
        out->detections.insert(out->detections.end(),
                               src.detections.begin(), src.detections.end());
        out->pose_results.insert(out->pose_results.end(),
                                 src.pose_results.begin(), src.pose_results.end());
        out->action_results.insert(out->action_results.end(),
                                   src.action_results.begin(), src.action_results.end());
        out->relations.insert(out->relations.end(),
                              src.relations.begin(), src.relations.end());
        out->alert_result.insert(out->alert_result.end(),
                                 src.alert_result.begin(), src.alert_result.end());
        merged = true;
        ++it;
    }

    out->inference_skipped = !merged;
    broadcast(out);
}

REGISTER_NODE("latest_overlay_merge", LatestOverlayMergeNode)

} // namespace nodes
} // namespace ai_stream
