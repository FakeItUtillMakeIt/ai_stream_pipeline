#include "evidence_recorder_node.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "registry/node_factory.h"
#include "utils/evidence_path.h"
#include "utils/snapshot_decode.h"
#include "utils/time_util.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace ai_stream {
namespace nodes {

namespace {

// PreviewView.parseEvidenceName expects <label>_YYYYMMDD_HHMMSS[_mmm].
std::string formatEvidenceTimestamp(int64_t wall_ms) {
    const std::time_t tt = static_cast<std::time_t>(wall_ms / 1000);
    const std::tm tm = utils::TimeUtil::safeLocaltime(tt);
    std::ostringstream ss;
    ss << std::put_time(&tm, "%Y%m%d_%H%M%S")
       << "_" << std::setfill('0') << std::setw(3) << (wall_ms % 1000);
    return ss.str();
}

// Build alert record JSON matching evidence_node's format for uid dedup.
nlohmann::json buildAlertRecord(const std::string& pipeline,
                                 const rules::AlertEvent& event) {
    nlohmann::json evj = event.toJson();
    nlohmann::json rec;
    rec["uid"] = core::AlertStore::makeUid(pipeline, event.alert_id,
                                            static_cast<int>(event.alert_type),
                                            event.detect_ms);
    rec["pipeline"] = pipeline;
    rec["ts"] = utils::TimeUtil::currentTimeMs();
    rec["type"] = evj.value("alert_type_name", std::string());
    rec["level"] = evj.value("level_name", std::string());
    rec["description"] = event.description;
    nlohmann::json pre = {{"triggered", true}, {"alert_name", event.alert_name}};
    if (event.extra_data.is_object() && event.extra_data.contains("snapshot_path"))
        pre["snapshot"] = event.extra_data["snapshot_path"];
    rec["pre_gate"] = std::move(pre);
    return rec;
}

} // namespace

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
        max_ring_packets_ = static_cast<size_t>(
            std::max(16, params.value("max_ring_packets", 1024)));
        pre_seconds_ = std::max(0.0, params.value("pre_seconds", pre_seconds_));
        post_seconds_ = std::max(0.0, params.value("post_seconds", post_seconds_));
        filename_prefix_ = params.value("filename_prefix", filename_prefix_);
        retention_hours_ = std::max(0, params.value("retention_hours", retention_hours_));
        check_interval_min_ = std::max(1, params.value("check_interval_min", check_interval_min_));

        if (params.contains("ftp") && params["ftp"].is_object()) {
            const auto& f = params["ftp"];
            ftp_enabled_ = f.value("enabled", ftp_enabled_);
            ftp_config_.server = f.value("server", ftp_config_.server);
            ftp_config_.port = f.value("port", ftp_config_.port);
            ftp_config_.username = f.value("username", ftp_config_.username);
            ftp_config_.password = f.value("password", ftp_config_.password);
            ftp_config_.remote_dir = f.value("remote_dir", ftp_config_.remote_dir);
            ftp_config_.use_tls = f.value("use_tls", ftp_config_.use_tls);
            ftp_config_.delete_after_upload = f.value("delete_after_upload", ftp_config_.delete_after_upload);
            ftp_config_.max_retry = f.value("max_retry", ftp_config_.max_retry);
        }
        if (params.contains("snapshot") && params["snapshot"].is_object()) {
            const auto& sn = params["snapshot"];
            snapshot_enabled_ = sn.value("enabled", snapshot_enabled_);
            snapshot_dir_ = sn.value("output_dir", std::string());  // 缺省派生
            snapshot_quality_ = std::max(1, std::min(100, sn.value("quality", snapshot_quality_)));
            snapshot_delay_frames_ = std::max(0, sn.value("delay_frames", snapshot_delay_frames_));
        }

        // ring 必须覆盖 pre-roll，否则关键帧会在事件前被裁掉。
        const int required_ring = static_cast<int>(std::ceil(pre_seconds_));
        if (ring_seconds_ < required_ring) {
            LOG_WARN_FMT("[EvidenceRecorder] ring_seconds {} < pre_seconds {}, clamping",
                         ring_seconds_, pre_seconds_);
            ring_seconds_ = required_ring;
        }
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[EvidenceRecorder] bad params: {}", e.what());
        return false;
    }
    return true;
}

bool EvidenceRecorderNode::onStartup() {
    // 统一布局：<output_dir>/video/<pid> 片段 + <output_dir>/snapshots/<pid> 快照
    resolved_dir_ = utils::evidenceSubdir(
        (std::filesystem::path(output_dir_) / "video").generic_string(), pipelineId());
    std::error_code ec;
    std::filesystem::create_directories(resolved_dir_, ec);
    if (ec) {
        LOG_ERROR_FMT("[EvidenceRecorder] Failed to create {}: {}",
                      resolved_dir_, ec.message());
        return false;
    }

    recording_ = false;
    disabled_ = false;
    clip_failed_ = false;
    last_event_ms_ = 0;
    last_event_wall_ms_ = 0;
    last_packet_ts_ = 0;
    last_packet_wall_ms_ = 0;
    recent_alerts_.clear();
    ring_.clear();
    muxer_.reset();
    current_path_.clear();

    if (ftp_enabled_) {
        ftp_uploader_.setLogContext(pipelineId(), name_);
        if (!ftp_uploader_.initialize(ftp_config_)) {
            LOG_WARN("[EvidenceRecorder] FTP init failed; evidence stays local");
            ftp_enabled_ = false;
        }
    }

    const std::string snap_base = snapshot_dir_.empty()
        ? (std::filesystem::path(output_dir_) / "snapshots").generic_string()
        : snapshot_dir_;
    resolved_snapshot_dir_ = utils::evidenceSubdir(snap_base, pipelineId());
    if (snapshot_enabled_) {
        std::error_code sec;
        std::filesystem::create_directories(resolved_snapshot_dir_, sec);
    }

    if (retention_hours_ > 0) {
        VideoRolloverConfig rc;
        rc.video_dir = resolved_dir_;
        rc.snapshot_dir = resolved_snapshot_dir_;  // 历史快照也需清理，不受当前开关影响
        rc.retention_hours = static_cast<uint32_t>(retention_hours_);
        rc.check_interval_min = static_cast<uint32_t>(check_interval_min_);
        rc.enabled = true;
        rollover_.setLogContext(pipelineId(), name_);
        rollover_.configure(rc);
        rollover_.start();
    }

    LOG_INFO_FMT("[EvidenceRecorder] Started: dir={}, ring={}s, pre={:.1f}s, post={:.1f}s, retention={}h",
                 resolved_dir_, ring_seconds_, pre_seconds_, post_seconds_, retention_hours_);
    return true;
}

void EvidenceRecorderNode::flushPendingAlert() {
    if (!pending_alert_packet_) return;
    auto pkt = std::move(pending_alert_packet_);
    pending_alert_packet_.reset();
    broadcastWithoutMetrics(pkt);
}

void EvidenceRecorderNode::onShutdown() {
    flushPendingAlert();
    ftp_uploader_.shutdown();
    rollover_.stop();
    finishClip();
    ring_.clear();
    LOG_INFO("[EvidenceRecorder] Stopped");
}

void EvidenceRecorderNode::onIdle() {
    if (!recording_.load()) return;

    const int64_t now = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
    // Media plane stalled: no encoded packet for a while, and post-roll has
    // elapsed since the last alert. Close the file instead of leaving an
    // unterminated MP4 open forever.
    if (last_packet_wall_ms_ > 0 && now - last_packet_wall_ms_ > 500 &&
        last_event_wall_ms_ > 0 && now - last_event_wall_ms_ > postRollMs() + 500) {
        LOG_INFO("[EvidenceRecorder] Post-roll idle timeout, closing clip");
        finishClip();
    }
}

void EvidenceRecorderNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    if (packet->type == core::PacketType::STREAM_END) {
        finishClip();
        flushPendingAlert();
        broadcastWithoutMetrics(packet);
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
        if (alert) {
            onAlert(std::move(alert));
        }
        // 触发快照的告警包延迟到快照落盘后再广播：下游 VLM 收到包即读图，
        // 立即广播会 image_unreadable。
        if (alert_pending_) {
            pending_alert_packet_ = packet;
            alert_pending_ = false;
            return;
        }
        // 快照模式下只下发“触发快照”的告警包。AlertNode 会在 skipped/stale 帧
        // 回放上一帧结果（无 snapshot_path），若先到 VLM 会判 no_snapshot 并进入
        // cooldown，导致随后落盘的真实触发包被吞掉。回放包对下游无新信息，直接丢弃。
        if (snapshot_enabled_) {
            return;
        }
        // 未启用快照时保持旧链路：告警包继续传给 vlm/report/其他消费者。
        // 节点 FPS 只统计 ENCODED_FRAME，不把同一视频周期内的告警事件二次计入。
        broadcastWithoutMetrics(packet);
        return;
    }

    broadcastWithoutMetrics(packet);
}

void EvidenceRecorderNode::onEncoded(
        std::shared_ptr<core::EncodedFramePacket> packet) {
    if (!packet || disabled_) return;

    const int64_t now = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
    int64_t ts = packet->timestamp_ms;
    // 缺失/回退的时间戳不能破坏 ring 的单调性和 post-roll 判断。
    if (ts <= 0 || ts <= last_packet_ts_) {
        ts = last_packet_ts_ + 1;
    }

    std::shared_ptr<core::EncodedFramePacket> stored = packet;
    if (ts != packet->timestamp_ms) {
        stored = std::make_shared<core::EncodedFramePacket>(*packet);
        stored->timestamp_ms = ts;
    }

    ring_.push_back(std::move(stored));
    last_packet_ts_ = ts;
    last_packet_wall_ms_ = now;
    trimRing(ts);

    if (snapshot_pending_ > 0 && --snapshot_pending_ == 0 &&
        !pending_snapshot_path_.empty()) {
        std::string serr;
        if (utils::snapshotFromEncodedRing(ring_, ring_.back()->timestamp_ms,
                                           pending_snapshot_path_, snapshot_quality_, serr)) {
            last_snapshot_path_ = pending_snapshot_path_;
            if (ftp_enabled_) ftp_uploader_.enqueue(last_snapshot_path_);
        } else {
            LOG_WARN_FMT("[EvidenceRecorder] snapshot skipped: {}", serr);
        }
        pending_snapshot_path_.clear();
        flushPendingAlert();
    }

    if (!recording_.load() || !muxer_) return;

    if (!muxer_->write(*ring_.back())) {
        failAndDisable("write failed");
        return;
    }

    if (ts - last_event_ms_ >= postRollMs()) {
        finishClip();
    }
}

void EvidenceRecorderNode::onAlert(
        std::shared_ptr<core::InferenceResultPacket> packet) {
    if (!packet || disabled_) return;
    // AlertNode replays last_alert_results_ on skipped inference frames.
    if (packet->inference_skipped) return;

    const int64_t fallback_ts = packet->timestamp_ms > 0
        ? packet->timestamp_ms
        : last_packet_ts_;

    bool triggered = false;
    int64_t event_ts = fallback_ts;
    std::string trigger_name = filename_prefix_;
    std::vector<rules::AlertEvent*> triggered_events;

    for (auto& result : packet->alert_result) {
        if (result.rule_status == rules::RuleStatus::RULE_STATUS_FAIL) continue;
        if (result.alert_events.empty()) continue;

        for (auto& event : result.alert_events) {
            const int64_t ts = event.detect_ms > 0 ? event.detect_ms : fallback_ts;
            if (ts <= 0) continue;

            if (event.status == rules::AlertStatus::ALERT_STATUS_OCCUR) {
                // Cached OCCUR results can be replayed; deduplicate by id+detect
                // time. If the rule did not fill detect_ms, use the resolved ts.
                const int64_t dedup_ms = event.detect_ms > 0 ? event.detect_ms : ts;
                const auto identity = event.alert_id.empty()
                    ? event.alert_name + "/" + std::to_string(static_cast<int>(event.alert_type)) +
                      "/" + std::to_string(event.zone_no)
                    : event.alert_id;
                const auto key = std::make_pair(identity, dedup_ms);
                if (std::find(recent_alerts_.begin(), recent_alerts_.end(), key) != recent_alerts_.end())
                    continue;
                recent_alerts_.push_back(key);
                if (recent_alerts_.size() > 256) recent_alerts_.pop_front();
                triggered = true;
                event_ts = ts;
                trigger_name = !event.alert_name.empty()
                    ? event.alert_name
                    : (!result.rule_name.empty() ? result.rule_name : filename_prefix_);
                triggered_events.push_back(&event);
            }
            // LAST（持续告警）不再延长片段：与旧 evidence 节点一致，
            // 片段只覆盖触发时刻前后 pre/post 窗口，到点即收尾。
        }
    }

    if (triggered) {
        // 快照：从编码包环一次性解码事件帧（编码包来自 draw 之后，自带 OSD），
        // 挂到告警事件 extra_data → 随广播给 vlm_gate，并经 buildAlertRecord
        // 补进 pre_gate.snapshot。失败仅跳过，不影响片段与告警链路。
        if (snapshot_enabled_) {
            std::string serr;
            const int64_t wall = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
            const std::string label = utils::sanitizePathComponent(
                trigger_name.empty() ? filename_prefix_ : trigger_name);
            std::error_code sec;
            std::filesystem::create_directories(resolved_snapshot_dir_, sec);
            std::filesystem::path spath;
            int64_t unique = wall;
            for (;;) {
                spath = std::filesystem::path(resolved_snapshot_dir_) /
                        (label + "_" + formatEvidenceTimestamp(unique) + ".jpg");
                if (!std::filesystem::exists(spath, sec)) break;
                ++unique;
            }
            // 面板在告警处理后 1-2 帧才入流（alert→overlay→merge→draw→encode），
            // 立即截会截到面板前帧；挂起 delay_frames 个编码包后再截环尾帧。
            for (auto* ev : triggered_events) {
                if (!ev->extra_data.is_object()) ev->extra_data = nlohmann::json::object();
                ev->extra_data["snapshot_path"] = spath.string();
            }
            pending_snapshot_path_ = spath.string();
            snapshot_pending_ = snapshot_delay_frames_ + 1;
            alert_pending_ = true;
        }
        // Append alert records for each triggered event
        const std::string pid = pipelineId();
        const int64_t trigger_time_ts = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
        
        if (!recording_.load()) {
            clip_uids_.clear();  // Clear only when starting a NEW clip, not on extension
        }
        
        for (const auto* ev : triggered_events) {
            auto rec = buildAlertRecord(pid, *ev);
            std::string uid = rec.value("uid", "");
            core::AlertStore::instance().append(std::move(rec));
            if (!uid.empty()) {
                clip_uids_.push_back({uid, trigger_time_ts});
            }
        }
        
        if (!recording_.load()) {
            startClip(event_ts, trigger_name);
        } else {
            // 与旧 evidence 节点相同：录制中忽略新触发（不延长窗口）。
            // 告警记录与 uid 关联已在上面完成，片段收尾时统一回填。
            LOG_INFO("[EvidenceRecorder] Already recording, ignoring new trigger");
        }
    }
}

void EvidenceRecorderNode::trimRing(int64_t newest_ts_ms) {
    const int64_t keep_ms = static_cast<int64_t>(ring_seconds_) * 1000;
    while (!ring_.empty() &&
           (ring_.front()->timestamp_ms < newest_ts_ms - keep_ms ||
            ring_.size() > max_ring_packets_)) {
        ring_.pop_front();
    }
}

bool EvidenceRecorderNode::startClip(int64_t event_ms, const std::string& alert_name) {
    if (disabled_ || ring_.empty()) return false;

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
    const int64_t wall_ms = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
    const std::string label = utils::sanitizePathComponent(
        alert_name.empty() ? filename_prefix_ : alert_name);

    // Keep the old evidence filename convention (<label>_YYYYMMDD_HHMMSS_mmm)
    // so PreviewView can parse type/time. On collision, advance the wall clock
    // by 1ms instead of appending a suffix that would break the parser.
    std::filesystem::path path;
    int64_t unique_ms = wall_ms;
    for (;;) {
        path = std::filesystem::path(resolved_dir_) /
               (label + "_" + formatEvidenceTimestamp(unique_ms) + ".mp4");
        if (!std::filesystem::exists(path)) break;
        ++unique_ms;
    }

    current_path_ = path.string();
    clip_failed_ = false;
    auto muxer = std::make_unique<EncodedPacketMuxer>();
    if (!muxer->open(current_path_, "mp4", *first)) {
        failAndDisable("open failed");
        return false;
    }

    for (size_t i = static_cast<size_t>(start); i < ring_.size(); ++i) {
        if (!muxer->write(*ring_[i])) {
            muxer->close();
            failAndDisable("pre-roll write failed");
            return false;
        }
    }

    muxer_ = std::move(muxer);
    recording_ = true;
    last_event_ms_ = event_ms;
    last_event_wall_ms_ = wall_ms;
    last_packet_wall_ms_ = wall_ms;
    LOG_INFO_FMT("[EvidenceRecorder] Started clip {} (pre-roll {} packets)",
                 current_path_, ring_.size() - static_cast<size_t>(start));
    return true;
}

void EvidenceRecorderNode::finishClip() {
    if (muxer_) {
        muxer_->close();
        muxer_.reset();
    }
    if (clip_failed_ && !current_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(current_path_, ec);
    } else if (!clip_failed_ && !current_path_.empty() && !clip_uids_.empty()) {
        // Success path: backfill event_clip for each uid
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        std::string rel;
        if (!ec) {
            rel = std::filesystem::relative(current_path_, cwd, ec).generic_string();
        }
        if (ec || rel.empty()) {
            LOG_WARN_FMT("[EvidenceRecorder] event_clip backfill skipped: relative path failed ({})",
                         ec.message());
        } else {
            for (const auto& [uid, trigger_ts] : clip_uids_) {
                nlohmann::json patch = {{"event_clip", rel}, {"ts", trigger_ts}};
                core::AlertStore::instance().patchExisting(uid, patch);
            }
        }
    }
    if (!clip_failed_ && !current_path_.empty() && ftp_enabled_) {
        ftp_uploader_.enqueue(current_path_);
    }
    recording_ = false;
    clip_failed_ = false;
    current_path_.clear();
    clip_uids_.clear();
}

void EvidenceRecorderNode::failAndDisable(const std::string& reason) {
    if (!disabled_) {
        LOG_ERROR_FMT("[EvidenceRecorder] Disabling evidence for this stream: {} ({})",
                      reason, current_path_);
    }
    disabled_ = true;
    clip_failed_ = true;
    finishClip();
    ring_.clear();
}

int64_t EvidenceRecorderNode::postRollMs() const {
    return static_cast<int64_t>(std::max(0.0, post_seconds_) * 1000.0);
}

REGISTER_NODE("evidence_recorder", EvidenceRecorderNode)

} // namespace nodes
} // namespace ai_stream
