#include <gtest/gtest.h>
#include "utils/snapshot_decode.h"
#include "encoded_test_utils.h"
#include "ai_stream/core/packet.h"
#include <opencv2/opencv.hpp>
#include <deque>
#include <fstream>
#include <filesystem>
#include <memory>

using namespace ai_stream;

namespace {
std::deque<std::shared_ptr<core::EncodedFramePacket>> makeRing(
        const std::vector<core::EncodedFramePacket>& pkts) {
    std::deque<std::shared_ptr<core::EncodedFramePacket>> ring;
    for (const auto& p : pkts) ring.push_back(std::make_shared<core::EncodedFramePacket>(p));
    return ring;
}
} // namespace

TEST(SnapshotDecode, WritesJpegAtEventTime) {
    auto dir = std::filesystem::temp_directory_path() / "snap_decode_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto pkts = ::makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(pkts.empty());
    auto ring = makeRing(pkts);

    std::string err;
    const auto out = (dir / "snap.jpg").string();
    ASSERT_TRUE(utils::snapshotFromEncodedRing(ring, 2000, out, 90, err)) << err;
    ASSERT_TRUE(std::filesystem::exists(out));
    cv::Mat img = cv::imread(out);
    ASSERT_FALSE(img.empty());
    EXPECT_EQ(img.cols, 64);
    EXPECT_EQ(img.rows, 64);
    std::filesystem::remove_all(dir);
}

TEST(SnapshotDecode, EmptyRingFails) {
    std::deque<std::shared_ptr<core::EncodedFramePacket>> ring;
    std::string err;
    EXPECT_FALSE(utils::snapshotFromEncodedRing(ring, 1000, (std::filesystem::temp_directory_path() / "should_not_exist.jpg").string(), 90, err));
    EXPECT_FALSE(err.empty());
}

TEST(SnapshotDecode, NoKeyframeFails) {
    auto dir = std::filesystem::temp_directory_path() / "snap_decode_nokf";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto pkts = ::makeTestEncodedPackets((dir / "src.flv").string(), 30);
    ASSERT_FALSE(pkts.empty());
    auto ring = makeRing(pkts);
    for (auto& p : ring) p->keyframe = false;
    std::string err;
    EXPECT_FALSE(utils::snapshotFromEncodedRing(ring, 1500, (dir / "x.jpg").string(), 90, err));
    EXPECT_FALSE(err.empty());
    std::filesystem::remove_all(dir);
}

// GOP 大于 ring 窗口时（关键帧在事件之后），回退用环内第一个关键帧，
// 与 startClip 的 pre-roll 回退语义一致。
TEST(SnapshotDecode, KeyframeAfterTargetFallsBack) {
    auto dir = std::filesystem::temp_directory_path() / "snap_decode_latekf";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto pkts = ::makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(pkts.empty());
    auto ring = makeRing(pkts);   // 真关键帧在环首 ts=1000
    std::string err;
    // target 早于环内所有包（GOP>ring 的等效场景）→ 回退环首关键帧
    EXPECT_TRUE(utils::snapshotFromEncodedRing(ring, 500, (dir / "late.jpg").string(), 90, err)) << err;
    std::filesystem::remove_all(dir);
}

// 回放告警的 detect_ms 早于 ring 窗口：夹取到环内当前帧，仍出快照。
TEST(SnapshotDecode, TargetOlderThanRingClamps) {
    auto dir = std::filesystem::temp_directory_path() / "snap_decode_clamp";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto pkts = ::makeTestEncodedPackets((dir / "src.flv").string(), 60);
    ASSERT_FALSE(pkts.empty());
    auto ring = makeRing(pkts);   // ts 1000..3360
    std::string err;
    EXPECT_TRUE(utils::snapshotFromEncodedRing(ring, 125, (dir / "c.jpg").string(), 90, err)) << err;
    // 旧事件取最新帧：与显式以环尾 ts 为 target 的快照逐字节一致
    EXPECT_TRUE(utils::snapshotFromEncodedRing(
        ring, ring.back()->timestamp_ms, (dir / "tail.jpg").string(), 90, err)) << err;
    std::ifstream a(dir / "c.jpg", std::ios::binary), b(dir / "tail.jpg", std::ios::binary);
    std::string ba((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
    std::string bb((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
    EXPECT_EQ(ba, bb);
    std::filesystem::remove_all(dir);
}
