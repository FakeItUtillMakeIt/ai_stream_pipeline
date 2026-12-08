#pragma once

#include "ai_stream/core/queued_node.h"
#include "ai_stream/core/packet.h"
#include "ai_stream/core/alert_store.h"
#include "sink/encoded_packet_muxer.h"
#include "video_rollover.h"
#include "ftp_uploader.h"
#include "utils/snapshot_decode.h"

#include <atomic>
#include <deque>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace ai_stream {
namespace nodes {

/**
 * @brief 从已编码包录制事件片段。
 *
 * 输入：
 *   - ENCODED_FRAME：来自 video_encode / rtmp_sink tap
 *   - META_DATA：含 alert_result 的告警事件
 *
 * 维护最近 ring_seconds 的编码包 ring；告警触发时从最近关键帧开始写
 * pre-roll + post-roll MP4。不重新编码。
 */
class EvidenceRecorderNode : public core::QueuedNode<core::Node> {
public:
    EvidenceRecorderNode();
    ~EvidenceRecorderNode() override;

    bool configureImpl(const std::string& node_id,
                       const nlohmann::json& params) override;

    bool isRecording() const { return recording_.load(); }
    size_t ftpFailedCount() const { return ftp_uploader_.failedCount(); }
    size_t ftpUploadedCount() const { return ftp_uploader_.uploadedCount(); }

protected:
    bool onStartup() override;
    void onShutdown() override;
    void onIdle() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;

private:
    void onEncoded(std::shared_ptr<core::EncodedFramePacket> packet);
    void onAlert(std::shared_ptr<core::InferenceResultPacket> packet);
    void trimRing(int64_t newest_ts_ms);
    bool startClip(int64_t event_ms, const std::string& alert_name);
    void finishClip();
    void flushPendingAlert();
    void failAndDisable(const std::string& reason);
    int64_t postRollMs() const;

    std::string output_dir_ = "./evidence";
    std::string resolved_dir_;
    int ring_seconds_ = 8;
    size_t max_ring_packets_ = 1024;
    double pre_seconds_ = 1.0;
    double post_seconds_ = 2.0;
    std::string filename_prefix_ = "event";
    int retention_hours_ = 24;
    int check_interval_min_ = 10;
    VideoRollover rollover_;

    std::deque<std::shared_ptr<core::EncodedFramePacket>> ring_;
    std::unique_ptr<EncodedPacketMuxer> muxer_;
    std::atomic<bool> recording_{false};
    bool disabled_ = false;
    bool clip_failed_ = false;
    int64_t last_event_ms_ = 0;
    int64_t last_event_wall_ms_ = 0;
    int64_t last_packet_ts_ = 0;
    int64_t last_packet_wall_ms_ = 0;
    std::string last_alert_id_;
    int64_t last_alert_detect_ms_ = 0;
    std::string current_path_;
    std::vector<std::pair<std::string, int64_t>> clip_uids_;  // uid + trigger_time_ts

    // 快照（告警触发时从编码包环一次性解码，自带 OSD）
    bool snapshot_enabled_ = false;
    std::string snapshot_dir_;  // 空=派生 <output_dir>/snapshots
    std::string resolved_snapshot_dir_;
    int snapshot_quality_ = 90;
    int snapshot_delay_frames_ = 3;   // 告警→draw→encode 链路延迟，等面板入流再截
    int snapshot_pending_ = 0;
    std::string pending_snapshot_path_;
    bool alert_pending_ = false;                              // 本包触发了延迟快照
    std::shared_ptr<core::BasePacket> pending_alert_packet_;  // 等快照落盘后再广播
    std::string last_snapshot_path_;

    // FTP 上传（复用 FtpUploader：异步队列/重试/TLS/传后删除）
    bool ftp_enabled_ = false;
    FtpConfig ftp_config_;
    FtpUploader ftp_uploader_;
};

} // namespace nodes
} // namespace ai_stream
