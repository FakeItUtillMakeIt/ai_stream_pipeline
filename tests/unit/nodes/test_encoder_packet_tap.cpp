#include <gtest/gtest.h>
#include "sink/encoder_base.h"
#include "ai_stream/core/packet.h"
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <vector>

using namespace ai_stream;
using namespace ai_stream::nodes;

TEST(EncoderPacketTap, EmitsCopiedPacketsWithExtradataAndTimestamp) {
    const auto path = std::filesystem::temp_directory_path() / "encoder_tap_test.flv";
    std::filesystem::remove(path);

    RTMPEncoder enc;
    ASSERT_TRUE(enc.init(path.string(), "flv", 64, 64, 500, "libx264"));

    std::vector<core::EncodedFramePacket> taps;
    enc.setEncodedPacketCallback([&](const core::EncodedFramePacket& p) {
        taps.push_back(p);
    });

    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                                    static_cast<int>(bgr.step), i,
                                    1000 + i * 40));
    }

    ASSERT_FALSE(taps.empty());
    EXPECT_GT(taps.front().codec_id, 0);
    EXPECT_EQ(taps.front().width, 64);
    EXPECT_EQ(taps.front().height, 64);
    EXPECT_FALSE(taps.front().extradata.empty());
    EXPECT_FALSE(taps.front().data.empty());
    EXPECT_GE(taps.front().timestamp_ms, 1000);
    EXPECT_TRUE(taps.front().keyframe);

    // payload 生命周期：后一帧编码不能覆盖 ring 里保存的内容
    const auto first_payload = taps.front().data;
    for (int i = 5; i < 8; ++i) {
        ASSERT_TRUE(enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                                    static_cast<int>(bgr.step), i,
                                    1000 + i * 40));
    }
    EXPECT_EQ(taps.front().data, first_payload);
    enc.flush();
    enc.close();
}

TEST(EncoderPacketTap, NoCallbackNoTap) {
    const auto path = std::filesystem::temp_directory_path() / "encoder_tap_none.flv";
    std::filesystem::remove(path);
    RTMPEncoder enc;
    ASSERT_TRUE(enc.init(path.string(), "flv", 64, 64, 500, "libx264"));
    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 255, 0));
    EXPECT_TRUE(enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                                static_cast<int>(bgr.step), 0, 1000));
    enc.close();
}
