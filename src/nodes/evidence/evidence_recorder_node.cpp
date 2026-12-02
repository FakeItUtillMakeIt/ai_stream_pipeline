#include "evidence_recorder_node.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "registry/node_factory.h"
#include "utils/time_util.h"

#include <algorithm>
#include <filesystem>

namespace ai_stream {
namespace nodes {

EvidenceRecorderNode::EvidenceRecorderNode()
    : core::QueuedNode<core::Node>("EvidenceRecorder") {}

EvidenceRecorderNode::~EvidenceRecorderNode() {
    stop();
}

bool EvidenceRecorderNode::configureImpl(const std::string& node_id,
                                         const nlohmann::json& params) {
    (void)node_id;
    try {
        output_dir_ = params.value("output_dir", output_dir_);
        ring_seconds_ = std::max(1, params.value("ring_seconds", ring_seconds_));
        pre_seconds_ = std::max(0.0, params.value("pre_seconds", pre_seconds_));
        post_seconds_ = std::max(0.0, params.value("post_seconds", post_seconds_));
        filename_prefix_ = params.value("filename_prefix", filename_prefix_);
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[EvidenceRecorder] bad params: {}", e.what());
        return false;
    }
    return true;
}

bool EvidenceRecorderNode::onStartup() {
    std::error_code ec;
    std::filesystem::create_directories(output_dir_, ec);
    if (ec) {
        LOG_ERROR_FMT("[EvidenceRecorder] Failed to create {}: {}",
                      output_dir_, ec.message());
        return false;
    }
    recording_ = false;
    last_event_ms_ = 0;
    ring_.clear();
    muxer_.reset();
    LOG_INFO_FMT("[EvidenceRecorder] Started: dir={}, ring={}s, pre={:.1f}s, post={:.1f}s",
                 output_dir_, ring_seconds_, pre_seconds_, post_seconds_);
    return true;
}

void EvidenceRecorderNode::onShutdown() {
    finishClip();
    ring_.clear();
    LOG_INFO("[EvidenceRecorder] Stopped");
}

void EvidenceRecorderNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    if (packet->type == core::PacketType::STREAM_END) {
        finishClip();
        broadcast(packet);
        return;
    }

    if (packet->type == core::PacketType::ENCODED_FRAME) {
        auto encoded = std::dynamic_pointer_cast<core::EncodedFramePacket>(packet);
        if (encoded) {
            onEncoded(std::move(encoded));
            recordProcessedLatency();
        }
        return;
    }

    if (packet->type == core::PacketType::META_DATA) {
        auto alert = std::dynamic_pointer_cast<core::InferenceResultPacket>(packet);
        if (alert && !alert->alert_result.empty()) {
            onAlert(std::move(alert));
        }
        // 保持旧链路：告警包继续传给 vlm/report/其他消费者。
        broadcast(packet);
        return;
    }

    broadcast(packet);
}

void EvidenceRecorderNode::onEncoded(
        std::shared_ptr<core::EncodedFramePacket> packet) {
    if (!packet) return;

    const int64_t ts = packet->timestamp_ms;
    ring_.push_back(packet);
    trimRing(ts);

    if (!recording_ || !muxer_) return;

    if (!muxer_->write(*packet)) {
        LOG_ERROR_FMT("[EvidenceRecorder] Failed to write {}, closing clip",
                      current_path_);
        finishClip();
        return;
    }

    const int64_t post_ms = static_cast<int64_t>(post_seconds_ * 1000.0);
    if (ts - last_event_ms_ >= post_ms) {
        finishClip();
    }
}

void EvidenceRecorderNode::onAlert(
        std::shared_ptr<core::InferenceResultPacket> packet) {
    if (!packet) return;

    const int64_t event_ms = packet->timestamp_ms > 0
        ? packet->timestamp_ms
        : static_cast<int64_t>(utils::TimeUtil::currentTimeMs());

    if (recording_) {
        last_event_ms_ = std::max(last_event_ms_, event_ms);
        return;
    }

    if (!startClip(event_ms)) {
        LOG_WARN_FMT("[EvidenceRecorder] No keyframe available for event at {}ms",
                     event_ms);
    }
}

void EvidenceRecorderNode::trimRing(int64_t newest_ts_ms) {
    if (newest_ts_ms <= 0) return;
    const int64_t keep_ms = static_cast<int64_t>(ring_seconds_) * 1000;
    while (!ring_.empty() &&
           ring_.front()->timestamp_ms < newest_ts_ms - keep_ms) {
        ring_.pop_front();
    }
}

bool EvidenceRecorderNode::startClip(int64_t event_ms) {
    if (ring_.empty()) return false;

    const int64_t target = event_ms - static_cast<int64_t>(pre_seconds_ * 1000.0);

    int start = -1;
    // 优先选 target 之前最近的关键帧，保证 pre-roll 覆盖。
    for (int i = 0; i < static_cast<int>(ring_.size()); ++i) {
        if (ring_[i]->keyframe && ring_[i]->timestamp_ms <= target) {
            start = i;
        }
    }
    // 没有更早的关键帧时，从 target 之后第一个关键帧开始。
    if (start < 0) {
        for (int i = 0; i < static_cast<int>(ring_.size()); ++i) {
            if (ring_[i]->keyframe && ring_[i]->timestamp_ms > target) {
                start = i;
                break;
            }
        }
    }
    if (start < 0) return false;

    const auto& first = ring_[static_cast<size_t>(start)];
    std::filesystem::path path = std::filesystem::path(output_dir_) /
        (filename_prefix_ + "_" + std::to_string(first->stream_id) + "_" +
         std::to_string(event_ms) + ".mp4");

    auto muxer = std::make_unique<EncodedPacketMuxer>();
    if (!muxer->open(path.string(), "mp4", *first)) {
        LOG_ERROR_FMT("[EvidenceRecorder] Failed to open clip {}", path.string());
        return false;
    }

    for (size_t i = static_cast<size_t>(start); i < ring_.size(); ++i) {
        if (!muxer->write(*ring_[i])) {
            LOG_ERROR_FMT("[EvidenceRecorder] Failed to write pre-roll {}", path.string());
            muxer->close();
            return false;
        }
    }

    muxer_ = std::move(muxer);
    current_path_ = path.string();
    recording_ = true;
    last_event_ms_ = event_ms;
    LOG_INFO_FMT("[EvidenceRecorder] Started clip {} (pre-roll {} packets)",
                 current_path_, ring_.size() - static_cast<size_t>(start));
    return true;
}

void EvidenceRecorderNode::finishClip() {
    if (muxer_) {
        muxer_->close();
        muxer_.reset();
    }
    recording_ = false;
    current_path_.clear();
}

REGISTER_NODE("evidence_recorder", EvidenceRecorderNode)

} // namespace nodes
} // namespace ai_stream
