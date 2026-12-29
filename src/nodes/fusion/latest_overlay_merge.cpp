#include "latest_overlay_merge.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "registry/node_factory.h"

#include <algorithm>

namespace ai_stream {
namespace nodes {

namespace {
std::string overlayKey(uint32_t stream_id, const std::string& branch) {
    return std::to_string(stream_id) + "|" + branch;
}

bool earlier(const core::BasePacket& a, const core::BasePacket& b) {
    if (a.frame_id > 0 && b.frame_id > 0) return a.frame_id < b.frame_id;
    return a.timestamp_ms < b.timestamp_ms;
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
        auto& stored = latest_[overlayKey(result->stream_id, branch)];
        if (stored.packet && earlier(*result, *stored.packet)) return;
        // overlay 只是为后续媒体帧提供最新值，不另算一帧节点 FPS。
        stored = {result, std::chrono::steady_clock::now()};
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

    const auto now = std::chrono::steady_clock::now();
    bool merged = false;

    for (auto it = latest_.begin(); it != latest_.end();) {
        const auto& stored = it->second;
        if (!stored.packet || stored.packet->stream_id != frame->stream_id) {
            ++it;
            continue;
        }
        const auto& src = *stored.packet;
        if (earlier(*frame, src)) {
            ++it; // overlay 先到，留给对应帧及之后的帧。
            continue;
        }
        // 0 也可以是合法的媒体起点。时间戳不推进时用实际等待时间兜底。
        const int64_t age = src.timestamp_ms >= 0 && frame->timestamp_ms > src.timestamp_ms
            ? frame->timestamp_ms - src.timestamp_ms
            : std::chrono::duration_cast<std::chrono::milliseconds>(now - stored.received_at).count();
        if (overlay_ttl_ms_ > 0 && age > overlay_ttl_ms_) {
            it = latest_.erase(it);
            continue;
        }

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
