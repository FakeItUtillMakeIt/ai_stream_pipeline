#include <gtest/gtest.h>
#include "evidence/evidence_recorder_node.h"
#include "encoded_test_utils.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <mutex>
#include <condition_variable>
#include <chrono>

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
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool ended_ = false;
};

int countMp4(const std::filesystem::path& dir) {
    int count = 0;
    if (!std::filesystem::exists(dir)) return 0;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".mp4") count++;
    }
    return count;
}

std::filesystem::path firstMp4(const std::filesystem::path& dir) {
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".mp4") return e.path();
    }
    return {};
}

void pushStreamEnd(const std::shared_ptr<EvidenceRecorderNode>& rec) {
    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    rec->pushData(end);
}

void pushEncoded(const std::shared_ptr<EvidenceRecorderNode>& rec,
                 const std::vector<core::EncodedFramePacket>& packets) {
    for (const auto& p : packets) {
        rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    }
}

bool probeMp4(const std::filesystem::path& path) {
    AVFormatContext* in = nullptr;
    if (avformat_open_input(&in, path.c_str(), nullptr, nullptr) != 0) return false;
    const bool ok = avformat_find_stream_info(in, nullptr) >= 0 && in->nb_streams > 0;
    avformat_close_input(&in);
    return ok;
}

} // namespace

TEST(EvidenceRecorder, StartsAtKeyframeAndWritesPreRoll) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_test";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 100);
    ASSERT_FALSE(packets.empty());

    auto rec = std::make_shared<EvidenceRecorderNode>();
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());

    nlohmann::json params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 1},
        {"post_seconds", 0.5},
        {"filename_prefix", "clip"},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", params));
    ASSERT_TRUE(rec->start());

    pushEncoded(rec, packets);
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

TEST(EvidenceRecorder, ExtendsOverlappingAlert) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_overlap";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 100);
    ASSERT_FALSE(packets.empty());

    auto rec = std::make_shared<EvidenceRecorderNode>();
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());

    nlohmann::json params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 1},
        {"post_seconds", 2.0},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", params));
    ASSERT_TRUE(rec->start());

    pushEncoded(rec, packets);
    rec->pushData(makeTestAlert(3000));
    rec->pushData(makeTestAlert(3200));
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    EXPECT_EQ(countMp4(dir), 1);
}

TEST(EvidenceRecorder, StreamEndClosesActiveRecording) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_end";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 30);
    ASSERT_FALSE(packets.empty());

    auto rec = std::make_shared<EvidenceRecorderNode>();
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());

    nlohmann::json params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 0.5},
        {"post_seconds", 2.0},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", params));
    ASSERT_TRUE(rec->start());

    pushEncoded(rec, packets);
    rec->pushData(makeTestAlert(1500));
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

    auto rec = std::make_shared<EvidenceRecorderNode>();
    auto collect = std::make_shared<CollectNode>();
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());

    nlohmann::json params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 1},
        {"post_seconds", 0.5},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", params));
    ASSERT_TRUE(rec->start());

    pushEncoded(rec, packets);
    rec->pushData(makeTestAlert(2000));
    pushStreamEnd(rec);
    ASSERT_TRUE(collect->waitForEnd());

    rec->stop();
    collect->stop();

    EXPECT_EQ(countMp4(dir), 0);
}
