#include <gtest/gtest.h>
#include "evidence/evidence_recorder_node.h"
#include "sink/rtmp_sink.h"
#include "evidence/video_rollover.h"
#include "encoded_test_utils.h"
#include "ai_stream/core/alert_store.h"
#include "utils/time_util.h"
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <regex>
#include <thread>
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
}

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

class CollectNode : public core::Node {
public:
    CollectNode() : core::Node("collect") {}
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (packet && packet->type == core::PacketType::ENCODED_FRAME) {
            encoded_count_++;
        }
        if (packet && packet->type == core::PacketType::META_DATA) {
            meta_count_++;
            bool has_snap = false;
            auto infer = std::dynamic_pointer_cast<core::InferenceResultPacket>(packet);
            if (infer) {
                for (const auto& r : infer->alert_result)
                    for (const auto& e : r.alert_events)
                        if (e.extra_data.is_object() &&
                            !e.extra_data.value("snapshot_path", std::string()).empty())
                            has_snap = true;
            }
            meta_has_snap_.push_back(has_snap);
        }
        if (packet && packet->type == core::PacketType::STREAM_END) {
            ended_ = true;
        }
        cv_.notify_all();
    }
    bool waitForEnd(int timeout_ms = 5000) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [this] { return ended_; });
    }
    bool waitForMeta(int count = 1, int timeout_ms = 5000) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [this, count] { return meta_count_ >= count; });
    }
    bool waitForEncoded(int count, int timeout_ms = 5000) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [this, count] { return encoded_count_ >= count; });
    }
    size_t metaCount() {
        std::lock_guard<std::mutex> lock(mutex_);
        return meta_has_snap_.size();
    }
    bool firstMetaHasSnapshot() {
        std::lock_guard<std::mutex> lock(mutex_);
        return !meta_has_snap_.empty() && meta_has_snap_.front();
    }
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool ended_ = false;
    int encoded_count_ = 0;
    int meta_count_ = 0;
    std::vector<bool> meta_has_snap_;
};

int countMp4(const std::filesystem::path& dir) {
    int count = 0;
    if (!std::filesystem::exists(dir)) return 0;
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) {
        if (e.path().extension() == ".mp4") count++;
    }
    return count;
}

std::filesystem::path firstMp4(const std::filesystem::path& dir) {
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) {
        if (e.path().extension() == ".mp4") return e.path();
    }
    return {};
}

void pushStreamEnd(const std::shared_ptr<EvidenceRecorderNode>& rec) {
    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    rec->pushData(end);
}

void pushUntil(const std::shared_ptr<EvidenceRecorderNode>& rec,
               const std::vector<core::EncodedFramePacket>& packets,
               size_t& index, int64_t max_ts_ms) {
    while (index < packets.size() && packets[index].timestamp_ms <= max_ts_ms) {
        rec->pushData(std::make_shared<core::EncodedFramePacket>(packets[index]));
        index++;
    }
}

bool probeMp4(const std::filesystem::path& path) {
    if (path.empty()) return false;
    AVFormatContext* in = nullptr;
    if (avformat_open_input(&in, path.c_str(), nullptr, nullptr) != 0) return false;
    const bool ok = avformat_find_stream_info(in, nullptr) >= 0 && in->nb_streams > 0;
    avformat_close_input(&in);
    return ok;
}

double mp4DurationSec(const std::filesystem::path& path) {
    AVFormatContext* in = nullptr;
    if (avformat_open_input(&in, path.c_str(), nullptr, nullptr) != 0) return -1;
    double sec = in->duration > 0 ? static_cast<double>(in->duration) / AV_TIME_BASE : -1;
    avformat_close_input(&in);
    return sec;
}

bool waitUntil(const std::function<bool()>& pred, int timeout_ms = 3000) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pred();
}

std::shared_ptr<EvidenceRecorderNode> makeRecorder(const std::filesystem::path& dir,
                                                   double post_seconds = 0.5,
                                                   int retention_hours = 0,
                                                   int check_interval_min = 1,
                                                   const nlohmann::json& extra = nlohmann::json::object()) {
    auto rec = std::make_shared<EvidenceRecorderNode>();
    nlohmann::json params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 1},
        {"post_seconds", post_seconds},
        {"filename_prefix", "clip"},
        {"retention_hours", retention_hours},
        {"check_interval_min", check_interval_min},
        {"queue", {{"capacity", 256}}}
    };
    for (auto it = extra.begin(); it != extra.end(); ++it) params[it.key()] = it.value();
    if (!rec->configure("rec", params)) return nullptr;
    return rec;
}

int countJpg(const std::filesystem::path& dir) {
    int n = 0;
    if (!std::filesystem::exists(dir)) return 0;
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir))
        if (e.path().extension() == ".jpg") n++;
    return n;
}

} // namespace

TEST(EvidenceRecorder, StartsAtKeyframeAndWritesPreRoll) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_test";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 100);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    for (const auto& p : packets) rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    rec->pushData(makeTestAlert(3000));
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    ASSERT_EQ(countMp4(dir), 1);
    const auto mp4 = firstMp4(dir);
    ASSERT_FALSE(mp4.empty());
    EXPECT_TRUE(probeMp4(mp4));

    AVFormatContext* in = nullptr;
    ASSERT_EQ(avformat_open_input(&in, mp4.c_str(), nullptr, nullptr), 0);
    AVPacket* pkt = av_packet_alloc();
    ASSERT_NE(pkt, nullptr);
    ASSERT_GE(av_read_frame(in, pkt), 0);
    EXPECT_TRUE((pkt->flags & AV_PKT_FLAG_KEY) != 0);
    av_packet_free(&pkt);
    avformat_close_input(&in);
}

// 与旧 evidence 节点相同语义：片段只覆盖触发时刻前后 pre/post 窗口。
// 录制中到达的新 OCCUR 被忽略（不延长）， LAST 持续告警也不延长。
TEST(EvidenceRecorder, OverlappingOccurDoesNotExtendClip) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_overlap";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 300);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 2.0);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(makeTestAlert(3000));          // 触发：post 窗口到 5000
    pushUntil(rec, packets, i, 4000);
    rec->pushData(makeTestAlert(4000));          // 录制中的新 OCCUR：忽略，不延长
    pushUntil(rec, packets, i, 5500);
    rec->pushData(makeTestAlert(5500));          // 首段应已在 5000 关闭 → 开第二段
    pushUntil(rec, packets, i, 7000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop();
    collect->stop();

    // 旧延长语义：4000 的 OCCUR 把窗口拖到 6000，5500 的触发被吞 → 只有 1 段。
    // 新语义（与旧 evidence 节点一致）：5000 收尾，5500 开新段 → 2 段。
    EXPECT_EQ(countMp4(dir), 2) << "重叠 OCCUR 延长了首段，吞掉了后续触发";
}

// 持续告警（LAST 流 + 持续供帧）不得把片段变成无限长录像：
// 触发后 post 窗口一到就关闭；之后新的独立 OCCUR 开新片段。
TEST(EvidenceRecorder, ContinuousAlertClosesAtPostWindow) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_continuous";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 300);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 2.0);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 2000);
    rec->pushData(makeTestAlert(2000));          // 触发：post 窗口到 4000
    // 持续 LAST 告警 + 持续供帧到 ~13s（模拟全天入侵）
    for (int64_t t = 2500; t <= 12000; t += 500) {
        pushUntil(rec, packets, i, t);
        rec->pushData(makeTestAlert(t, rules::AlertStatus::ALERT_STATUS_LAST));
    }
    ASSERT_TRUE(waitUntil([&] { auto f = firstMp4(dir); return !f.empty() && probeMp4(f); }))
        << "持续告警下片段未关闭";
    const double dur = mp4DurationSec(firstMp4(dir));
    EXPECT_GT(dur, 0);
    EXPECT_LE(dur, 3.0 + 0.6) << "首段应约 pre+post≈3s，持续告警把它拉长到 " << dur << "s";

    // 关闭后新的独立 OCCUR → 新片段
    pushUntil(rec, packets, i, 12500);
    rec->pushData(makeTestAlert(12500));
    pushUntil(rec, packets, i, 12960);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop();
    collect->stop();
    EXPECT_EQ(countMp4(dir), 2);
}

TEST(EvidenceRecorder, StreamEndClosesActiveRecording) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_end";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 2.0);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 1500);
    rec->pushData(makeTestAlert(1500));
    pushUntil(rec, packets, i, 3000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    ASSERT_EQ(countMp4(dir), 1);
    EXPECT_TRUE(probeMp4(firstMp4(dir)));
}

TEST(EvidenceRecorder, SkipsWhenNoKeyframeInRing) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_nokey";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 20);
    for (auto& p : packets) p.keyframe = false;

    auto rec = makeRecorder(dir);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    for (const auto& p : packets) rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    rec->pushData(makeTestAlert(2000));
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    EXPECT_EQ(countMp4(dir), 0);
}

TEST(EvidenceRecorder, IgnoresRuleResultWithoutEvents) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_noevent";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 40);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    for (const auto& p : packets) rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    // AlertNode emits one AlertResult per rule on every frame, even with no events.
    rec->pushData(makeTestAlert(2000, rules::AlertStatus::ALERT_STATUS_DEFAULT));
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    EXPECT_EQ(countMp4(dir), 0);
}

TEST(EvidenceRecorder, AutoClosesAfterPostRoll) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_idle";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 40);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 0.3);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 2000);
    rec->pushData(makeTestAlert(2000));
    pushUntil(rec, packets, i, 2040);
    // No more encoded frames: onIdle must close the clip after post-roll.
    EXPECT_TRUE(waitUntil([&] { return !rec->isRecording(); }, 3000));

    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop();
    collect->stop();

    ASSERT_EQ(countMp4(dir), 1);
    EXPECT_TRUE(probeMp4(firstMp4(dir)));
}

TEST(EvidenceRecorder, SecondClipAfterPostRoll) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_second";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 100);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 0.5);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 2000);
    rec->pushData(makeTestAlert(2000));
    pushUntil(rec, packets, i, 3000);  // first clip closes after 2500
    pushUntil(rec, packets, i, 4000);
    rec->pushData(makeTestAlert(4000));
    pushUntil(rec, packets, i, 5000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    EXPECT_EQ(countMp4(dir), 2);
}

TEST(EvidenceRecorder, FilenameUniqueAcrossRuns) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_unique";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 40);
    ASSERT_FALSE(packets.empty());

    auto runOnce = [&] {
        auto rec = makeRecorder(dir);
        EXPECT_NE(rec, nullptr);
        auto collect = std::make_shared<CollectNode>();
        rec->addDownstream(collect);
        EXPECT_TRUE(collect->start());
        EXPECT_TRUE(rec->start());
        for (const auto& p : packets) {
            rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
        }
        rec->pushData(makeTestAlert(3000));
        pushStreamEnd(rec);
        EXPECT_TRUE(collect->waitForEnd());
        rec->stop();
        collect->stop();
    };

    runOnce();
    runOnce();
    EXPECT_EQ(countMp4(dir), 2);
}

TEST(EvidenceRecorder, FilenameMatchesEvidenceUiPattern) {
    auto dir = uniqueTestDir("evid_rec_name");
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 40);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    for (const auto& p : packets) rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    rec->pushData(makeTestAlert(3000));
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop();
    collect->stop();

    const auto mp4 = firstMp4(dir);
    ASSERT_FALSE(mp4.empty());
    const std::string stem = mp4.stem().string();
    // PreviewView.parseEvidenceName expects <label>_YYYYMMDD_HHMMSS[_mmm].
    const std::regex ui_pattern(R"(^(.*)_([0-9]{8})_([0-9]{6})(?:_([0-9]{3}))?$)");
    EXPECT_TRUE(std::regex_match(stem, ui_pattern)) << stem;
}

TEST(VideoRollover, KeepsUnrelatedFilesLinksAndDisabledEvidence) {
    namespace fs = std::filesystem;
    const auto dir = uniqueTestDir("rollover_limits");
    fs::create_directories(dir);
    for (const auto& name : {"clip.mp4", "snap.jpg", "notes.txt", "writing.mp4.tmp"}) {
        std::ofstream(dir / name) << "data";
        fs::last_write_time(dir / name, fs::file_time_type::clock::now() - std::chrono::hours(2));
    }
    fs::create_symlink(dir / "notes.txt", dir / "link.mp4");
    std::ofstream(dir / "fresh.mp4") << "data";
    VideoRolloverConfig cfg;
    cfg.video_dir = cfg.snapshot_dir = dir.string();
    VideoRollover worker;
    for (const auto hours : {0u, 0xffffffffu, 1u}) {
        cfg.retention_hours = hours;
        cfg.enabled = hours != 1;
        worker.configure(cfg);
        worker.forceCheck();
        EXPECT_EQ(worker.getDeletedCount(), 0u);
    }
    cfg.enabled = true;
    worker.configure(cfg);
    worker.forceCheck();
    EXPECT_EQ(worker.getDeletedCount(), 2u);
    EXPECT_FALSE(fs::exists(dir / "clip.mp4"));
    EXPECT_FALSE(fs::exists(dir / "snap.jpg"));
    for (const auto& name : {"notes.txt", "writing.mp4.tmp", "fresh.mp4", "link.mp4"})
        EXPECT_TRUE(fs::exists(dir / name));
    fs::remove_all(dir);
}

TEST(EvidenceRecorder, RetentionDeletesExpiredClips) {
    auto dir = uniqueTestDir("evid_rec_retention");
    std::filesystem::create_directories(dir / "video");
    std::filesystem::create_directories(dir / "snapshots");
    const auto old_clip = dir / "video" / "old_clip.mp4";
    const auto old_snap = dir / "snapshots" / "old_snap.jpg";
    for (const auto& f : {old_clip, old_snap}) {
        std::ofstream out(f, std::ios::binary);
        out << "old";
        out.close();
        std::filesystem::last_write_time(
            f, std::filesystem::file_time_type::clock::now() - std::chrono::hours(2));
    }

    auto rec = makeRecorder(dir, 0.5, 1, 1);
    ASSERT_NE(rec, nullptr);
    ASSERT_TRUE(rec->start());
    EXPECT_TRUE(waitUntil([&] { return !std::filesystem::exists(old_clip); }, 3000));
    EXPECT_TRUE(waitUntil([&] { return !std::filesystem::exists(old_snap); }, 3000));
    rec->stop();
}

TEST(EvidenceRecorder, SinkAndRecorderShareOneEncode) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_sink";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto flv = (dir / "stream.flv").string();

    auto sink = std::make_shared<RTMPSinkNode>();
    auto rec = std::make_shared<EvidenceRecorderNode>();
    auto collect = std::make_shared<CollectNode>();

    nlohmann::json sink_params = {
        {"output_url", flv},
        {"output_width", 64},
        {"output_height", 64},
        {"bitrate", 500},
        {"encoder", "libx264"},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(sink->configure("sink", sink_params));

    nlohmann::json rec_params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 1},
        {"post_seconds", 1},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", rec_params));

    sink->addDownstream(rec);
    sink->addDownstream(collect);
    ASSERT_TRUE(rec->start());
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(sink->start());

    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
    for (int i = 0; i < 50; ++i) {
        auto frame = std::make_shared<core::VideoFramePacket>();
        frame->stream_id = 7;
        frame->timestamp_ms = 1000 + i * 40;
        frame->mat = std::make_shared<cv::Mat>(bgr.clone());
        frame->width = 64;
        frame->height = 64;
        sink->pushData(frame);
    }
    ASSERT_TRUE(collect->waitForEncoded(30));
    rec->pushData(makeTestAlert(2000));
    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    sink->pushData(end);
    ASSERT_TRUE(collect->waitForEnd());

    sink->stop();
    rec->stop();
    collect->stop();

    EXPECT_TRUE(std::filesystem::exists(flv));
    EXPECT_EQ(countMp4(dir), 1);
    EXPECT_TRUE(probeMp4(firstMp4(dir)));
}

TEST(EvidenceRecorder, ClipsLinkToAlertRecordByUid) {
    auto dir = uniqueTestDir("evid_rec_alert");
    auto state_dir = dir / "alert_state";
    std::filesystem::create_directories(state_dir);
    core::AlertStore::instance().init(state_dir.string());

    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 0.5);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    // Build an alert packet with a specific alert_id and detect_ms
    auto alert_pkt = std::make_shared<core::InferenceResultPacket>();
    alert_pkt->timestamp_ms = 3000;
    rules::AlertResult ar;
    ar.rule_name = "test_rule";
    ar.rule_status = rules::RuleStatus::RULE_STATUS_OK;
    ar.alert_type = rules::AlertType::PERSON_INTRUSION;
    rules::AlertEvent ev;
    ev.alert_id = "a7";
    ev.alert_name = "person_intrusion";
    ev.alert_type = rules::AlertType::PERSON_INTRUSION;
    ev.detect_ms = 1000;
    ev.status = rules::AlertStatus::ALERT_STATUS_OCCUR;
    ev.description = "test alert";
    ev.level = rules::AlertLevel::WARNING;
    ar.alert_events.push_back(ev);
    alert_pkt->alert_result.push_back(ar);

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(alert_pkt);
    pushUntil(rec, packets, i, 4000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    // Query AlertStore for the record
    int total = 0;
    auto q = core::AlertStore::instance().query("", "", "", "", 0, 0, "", 10, 0, total);
    ASSERT_GE(total, 1);
    auto items = q["items"];
    ASSERT_FALSE(items.empty());

    // Find the record with uid matching our alert
    const std::string expected_uid = core::AlertStore::makeUid("", "a7", static_cast<int>(rules::AlertType::PERSON_INTRUSION), 1000);
    bool found = false;
    for (const auto& item : items) {
        if (item.value("uid", "") == expected_uid) {
            found = true;
            EXPECT_TRUE(item.contains("event_clip"));
            EXPECT_TRUE(item["event_clip"].is_string());
            std::string clip = item["event_clip"].get<std::string>();
            EXPECT_TRUE(clip.size() >= 4 && clip.substr(clip.size() - 4) == ".mp4") << clip;
            EXPECT_TRUE(item.contains("pre_gate"));
            EXPECT_TRUE(item["pre_gate"].is_object());
            EXPECT_EQ(item["pre_gate"].value("triggered", false), true);
            EXPECT_EQ(item["pre_gate"].value("alert_name", ""), "person_intrusion");
            break;
        }
    }
    EXPECT_TRUE(found) << "Expected uid " << expected_uid << " not found";
}

TEST(EvidenceRecorder, MultipleAlertsInOneClipBothGetEventClip) {
    auto dir = uniqueTestDir("evid_rec_multi");
    auto state_dir = dir / "alert_state";
    std::filesystem::create_directories(state_dir);
    core::AlertStore::instance().init(state_dir.string());

    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 80);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 2.0);  // longer post-roll to keep clip open
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    // Alert A triggers clip
    auto make_alert_a = []() {
        auto pkt = std::make_shared<core::InferenceResultPacket>();
        pkt->timestamp_ms = 3000;
        rules::AlertResult ar;
        ar.rule_name = "rule_a";
        ar.rule_status = rules::RuleStatus::RULE_STATUS_OK;
        ar.alert_type = rules::AlertType::PERSON_INTRUSION;
        rules::AlertEvent ev;
        ev.alert_id = "alert_a";
        ev.alert_name = "person_intrusion";
        ev.alert_type = rules::AlertType::PERSON_INTRUSION;
        ev.detect_ms = 3000;
        ev.status = rules::AlertStatus::ALERT_STATUS_OCCUR;
        ev.description = "alert A";
        ev.level = rules::AlertLevel::WARNING;
        ar.alert_events.push_back(ev);
        pkt->alert_result.push_back(ar);
        return pkt;
    };

    // Alert B fires while clip is still recording (different alert_id)
    auto make_alert_b = []() {
        auto pkt = std::make_shared<core::InferenceResultPacket>();
        pkt->timestamp_ms = 3500;
        rules::AlertResult ar;
        ar.rule_name = "rule_b";
        ar.rule_status = rules::RuleStatus::RULE_STATUS_OK;
        ar.alert_type = rules::AlertType::FIGHTING;
        rules::AlertEvent ev;
        ev.alert_id = "alert_b";
        ev.alert_name = "fighting";
        ev.alert_type = rules::AlertType::FIGHTING;
        ev.detect_ms = 3500;
        ev.status = rules::AlertStatus::ALERT_STATUS_OCCUR;
        ev.description = "alert B";
        ev.level = rules::AlertLevel::INFO;
        ar.alert_events.push_back(ev);
        pkt->alert_result.push_back(ar);
        return pkt;
    };

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(make_alert_a());  // triggers clip
    pushUntil(rec, packets, i, 3500);
    rec->pushData(make_alert_b());  // extends clip, should NOT clear A's uid
    pushUntil(rec, packets, i, 5000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    // Query AlertStore - both A and B should have event_clip
    int total = 0;
    auto q = core::AlertStore::instance().query("", "", "", "", 0, 0, "", 100, 0, total);
    
    const std::string uid_a = core::AlertStore::makeUid("", "alert_a", static_cast<int>(rules::AlertType::PERSON_INTRUSION), 3000);
    const std::string uid_b = core::AlertStore::makeUid("", "alert_b", static_cast<int>(rules::AlertType::FIGHTING), 3500);
    
    bool found_a = false, found_b = false;
    for (const auto& item : q["items"]) {
        std::string uid = item.value("uid", "");
        if (uid == uid_a) {
            found_a = true;
            EXPECT_TRUE(item.contains("event_clip")) << "Alert A should have event_clip";
            EXPECT_TRUE(item["event_clip"].is_string());
            EXPECT_TRUE(item["event_clip"].get<std::string>().size() >= 4);
        } else if (uid == uid_b) {
            found_b = true;
            EXPECT_TRUE(item.contains("event_clip")) << "Alert B should have event_clip";
            EXPECT_TRUE(item["event_clip"].is_string());
            EXPECT_TRUE(item["event_clip"].get<std::string>().size() >= 4);
        }
    }
    EXPECT_TRUE(found_a) << "Alert A record not found";
    EXPECT_TRUE(found_b) << "Alert B record not found";
}

TEST(EvidenceRecorder, BackfillPreservesTriggerTimeTs) {
    auto dir = uniqueTestDir("evid_rec_ts");
    auto state_dir = dir / "alert_state";
    std::filesystem::create_directories(state_dir);
    core::AlertStore::instance().init(state_dir.string());

    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(packets.empty());

    auto rec = makeRecorder(dir, 0.5);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    // Capture time before trigger
    int64_t before_trigger = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
    
    auto alert_pkt = std::make_shared<core::InferenceResultPacket>();
    alert_pkt->timestamp_ms = 3000;
    rules::AlertResult ar;
    ar.rule_name = "test_rule";
    ar.rule_status = rules::RuleStatus::RULE_STATUS_OK;
    ar.alert_type = rules::AlertType::PERSON_INTRUSION;
    rules::AlertEvent ev;
    ev.alert_id = "ts_test";
    ev.alert_name = "person_intrusion";
    ev.alert_type = rules::AlertType::PERSON_INTRUSION;
    ev.detect_ms = 3000;
    ev.status = rules::AlertStatus::ALERT_STATUS_OCCUR;
    ev.description = "ts test";
    ev.level = rules::AlertLevel::WARNING;
    ar.alert_events.push_back(ev);
    alert_pkt->alert_result.push_back(ar);

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(alert_pkt);
    
    // Capture time after trigger (this is when ts should be recorded)
    int64_t after_trigger = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
    
    // Add some delay to ensure clip close time is different
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    
    pushUntil(rec, packets, i, 4000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    // Query AlertStore
    int total = 0;
    auto q = core::AlertStore::instance().query("", "", "", "", 0, 0, "", 10, 0, total);
    const std::string expected_uid = core::AlertStore::makeUid("", "ts_test", static_cast<int>(rules::AlertType::PERSON_INTRUSION), 3000);
    
    bool found = false;
    for (const auto& item : q["items"]) {
        if (item.value("uid", "") == expected_uid) {
            found = true;
            int64_t ts = item.value("ts", (int64_t)0);
            // ts should be close to trigger time, not close time
            EXPECT_GE(ts, before_trigger) << "ts should be >= time before trigger";
            EXPECT_LE(ts, after_trigger + 100) << "ts should be close to trigger time, not close time";
            break;
        }
    }
    EXPECT_TRUE(found) << "Expected uid " << expected_uid << " not found";
}

TEST(EvidenceRecorder, DedupAlertReplaysNoDuplicateRecord) {
    auto dir = uniqueTestDir("evid_rec_dedup");
    auto state_dir = dir / "alert_state";
    std::filesystem::create_directories(state_dir);
    core::AlertStore::instance().init(state_dir.string());

    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 80);
    ASSERT_FALSE(packets.empty());

    nlohmann::json extra = {{"snapshot", {{"enabled", true}, {"output_dir", (dir / "snaps").string()}}}};
    auto rec = makeRecorder(dir, 0.5, 0, 1, extra);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    // Build an alert packet
    auto make_alert = []() {
        auto alert_pkt = std::make_shared<core::InferenceResultPacket>();
        alert_pkt->timestamp_ms = 3000;
        rules::AlertResult ar;
        ar.rule_name = "test_rule";
        ar.rule_status = rules::RuleStatus::RULE_STATUS_OK;
        ar.alert_type = rules::AlertType::PERSON_INTRUSION;
        rules::AlertEvent ev;
        ev.alert_id = "dup_test";
        ev.alert_name = "person_intrusion";
        ev.alert_type = rules::AlertType::PERSON_INTRUSION;
        ev.detect_ms = 2000;
        ev.status = rules::AlertStatus::ALERT_STATUS_OCCUR;
        ev.description = "dup test";
        ev.level = rules::AlertLevel::INFO;
        ar.alert_events.push_back(ev);
        // Two distinct triggers on one frame, then the same pair replayed.
        ev.alert_id = "second_zone";
        ev.zone_no = 2;
        ar.alert_events.push_back(ev);
        alert_pkt->alert_result.push_back(ar);
        return alert_pkt;
    };

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(make_alert());
    // Replay same alert (same alert_id + detect_ms) - should be deduped
    rec->pushData(make_alert());
    pushUntil(rec, packets, i, 4000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    // Both records must reference the same evidence, even after replay.
    int total = 0;
    auto q = core::AlertStore::instance().query("", "", "", "", 0, 0, "dup test", 100, 0, total);
    EXPECT_EQ(total, 2);
    ASSERT_EQ(q["total"].get<int>(), 2);
    ASSERT_EQ(q["items"].size(), 2u);
    const int type = static_cast<int>(rules::AlertType::PERSON_INTRUSION);
    const auto first = core::AlertStore::makeUid("", "dup_test", type, 2000);
    const auto second = core::AlertStore::makeUid("", "second_zone", type, 2000);
    const auto& a = q["items"][0];
    const auto& b = q["items"][1];
    EXPECT_TRUE((a["uid"] == first && b["uid"] == second) ||
                (a["uid"] == second && b["uid"] == first));
    const auto snapshot = a.at("pre_gate").value("snapshot", std::string());
    EXPECT_FALSE(snapshot.empty());
    EXPECT_EQ(snapshot, b.at("pre_gate").value("snapshot", std::string()));
    EXPECT_EQ(countJpg(dir / "snaps"), 1);
    std::filesystem::remove_all(dir);
}


// 快照：告警触发 → JPEG 落盘 + 记录 pre_gate.snapshot（uid 公式不变）。
TEST(EvidenceRecorder, SnapshotOnAlertLinksRecordAndPacket) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_snap";
    std::filesystem::remove_all(dir);
    core::AlertStore::instance().init((dir / "state").string());
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 80);
    ASSERT_FALSE(packets.empty());

    nlohmann::json extra = {{"snapshot", {{"enabled", true}, {"output_dir", (dir / "snaps").string()}}}};
    auto rec = makeRecorder(dir, 0.5, 0, 1, extra);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(makeTestAlert(3000));
    pushUntil(rec, packets, i, 4500);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop();
    collect->stop();

    EXPECT_GE(countJpg(dir / "snaps"), 1);
    int total = 0;
    auto q = core::AlertStore::instance().query("", "", "", "", 0, 0, "", 10, 0, total);
    ASSERT_TRUE(q.contains("items"));
    ASSERT_FALSE(q["items"].empty());
    const auto& rec0 = q["items"][0];
    EXPECT_TRUE(rec0.contains("pre_gate"));
    EXPECT_FALSE(rec0["pre_gate"].value("snapshot", std::string()).empty());
    std::filesystem::remove_all(dir);
}

TEST(EvidenceRecorder, SnapshotDisabledNoJpeg) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_snap_off";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(packets.empty());
    auto rec = makeRecorder(dir);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());
    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(makeTestAlert(3000));
    pushUntil(rec, packets, i, 4000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop(); collect->stop();
    EXPECT_EQ(countJpg(dir), 0);
    EXPECT_GE(countMp4(dir), 1);
    std::filesystem::remove_all(dir);
}

TEST(EvidenceRecorder, SnapshotEmptyRingSkipsGracefully) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_snap_empty";
    std::filesystem::remove_all(dir);
    core::AlertStore::instance().init((dir / "state").string());
    nlohmann::json extra = {{"snapshot", {{"enabled", true}, {"output_dir", (dir / "snaps").string()}}}};
    auto rec = makeRecorder(dir, 0.5, 0, 1, extra);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());
    rec->pushData(makeTestAlert(1000));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop(); collect->stop();
    EXPECT_EQ(countJpg(dir / "snaps"), 0);
    std::filesystem::remove_all(dir);
}

// FTP 不可达：上传失败计数可见、本地证据保留、节点不阻塞不崩（失败隔离）。
TEST(EvidenceRecorder, FtpUnreachableIsolatedFromRecording) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_ftp";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(packets.empty());
    nlohmann::json extra = {{"ftp", {
        {"enabled", true}, {"server", "127.0.0.1"}, {"port", 1},
        {"username", "u"}, {"password", "p"}, {"remote_dir", "/evidence"},
        {"delete_after_upload", false}, {"max_retry", 0}}}};
    auto rec = makeRecorder(dir, 0.5, 0, 1, extra);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());
    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(makeTestAlert(3000));
    pushUntil(rec, packets, i, 4000);
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    EXPECT_GT(rec->ftpFailedCount(), 0u);   // 上传确实发生且失败（不可达）
    EXPECT_GE(countMp4(dir), 1);            // 本地证据保留
    rec->stop(); collect->stop();
    std::filesystem::remove_all(dir);
}

// 告警包广播必须等快照落盘（VLM 收到包时立刻读图，延迟广播避免
// image_unreadable → HOLD）。
TEST(EvidenceRecorder, AlertBroadcastWaitsForSnapshot) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_snap_order";
    std::filesystem::remove_all(dir);
    core::AlertStore::instance().init((dir / "state").string());
    auto packets = ::makeTestEncodedPackets((dir / "src.flv").string(), 80);
    ASSERT_FALSE(packets.empty());

    nlohmann::json extra = {{"snapshot", {{"enabled", true}, {"output_dir", (dir / "snaps").string()}}}};
    auto rec = makeRecorder(dir, 0.5, 0, 1, extra);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(makeTestAlert(3000));
    pushUntil(rec, packets, i, 4500);

    ASSERT_TRUE(collect->waitForMeta(1));
    // 收到告警包的当刻，快照文件必须已经存在
    EXPECT_GE(countJpg(dir / "snaps"), 1) << "告警包在快照落盘前就被广播了";

    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    rec->stop();
    collect->stop();
    std::filesystem::remove_all(dir);
}

// AlertNode 会在 inference_skipped / stale 帧回放上一帧的告警结果（无
// snapshot_path）。快照模式下这些回放包不能先于触发包下发，否则 VLM 先看到
// no_snapshot 并进入 cooldown，真正的触发包被吞掉。
TEST(EvidenceRecorder, ReplayDoesNotOvertakeSnapshotAlert) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_replay_order";
    std::filesystem::remove_all(dir);
    core::AlertStore::instance().init((dir / "state").string());
    auto packets = ::makeTestEncodedPackets((dir / "src.flv").string(), 80);
    ASSERT_FALSE(packets.empty());

    nlohmann::json extra = {{"snapshot", {{"enabled", true}, {"output_dir", (dir / "snaps").string()}}}};
    auto rec = makeRecorder(dir, 0.5, 0, 1, extra);
    ASSERT_NE(rec, nullptr);
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    size_t i = 0;
    pushUntil(rec, packets, i, 3000);
    rec->pushData(makeTestAlert(3000));   // 触发：挂起，等快照
    rec->pushData(makeTestAlert(3000));   // 同事件回放：无 snapshot_path
    pushUntil(rec, packets, i, 4500);     // 快照落盘 → 触发包才广播

    ASSERT_TRUE(collect->waitForMeta(1));
    EXPECT_TRUE(collect->firstMetaHasSnapshot()) << "无 snapshot_path 的回放包抢在触发包之前下发";
    EXPECT_GE(countJpg(dir / "snaps"), 1);

    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());
    EXPECT_EQ(collect->metaCount(), 1u) << "快照模式下仍转发了无快照的回放包";

    rec->stop();
    collect->stop();
    std::filesystem::remove_all(dir);
}
