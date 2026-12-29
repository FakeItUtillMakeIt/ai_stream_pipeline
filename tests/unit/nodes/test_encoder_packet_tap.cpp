#include <gtest/gtest.h>
#include "sink/encoder_base.h"
#include "utils/snapshot_decode.h"
#include "evidence/video_recorder.h"
#include "ai_stream/core/packet.h"
#include <opencv2/opencv.hpp>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
}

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

TEST(EncoderPacketTap, PaddedBgrScalesIntoEncoderAndKeepsColors) {
    const auto dir = std::filesystem::temp_directory_path();
    FileEncoder enc;
    ASSERT_TRUE(enc.init((dir / "scaled.mp4").string(), "mp4", 96, 64, 800, "libx264"));
    std::deque<std::shared_ptr<core::EncodedFramePacket>> ring;
    enc.setEncodedPacketCallback([&](core::EncodedFramePacket&& p) {
        ring.push_back(std::make_shared<core::EncodedFramePacket>(std::move(p)));
    });
    cv::Mat padded(96, 177, CV_8UC3, cv::Scalar(0, 255, 0));
    auto roi = padded(cv::Rect(7, 0, 144, 96));
    roi.colRange(0, 72).setTo(cv::Scalar(0, 0, 255));
    roi.colRange(72, 144).setTo(cv::Scalar(255, 0, 0));
    ASSERT_FALSE(roi.isContinuous());
    EXPECT_FALSE(enc.encodeFrame(roi.data, roi.cols, roi.rows, roi.cols * 3 - 1, 0));
    for (int i = 0; i < 8; ++i) {
        const cv::Mat frame = i % 2 ? roi(cv::Rect(24, 16, 96, 64)) : roi;
        ASSERT_TRUE(enc.encodeFrame(frame.data, frame.cols, frame.rows, frame.step, i, 1000 + i * 40));
    }
    enc.close();
    ASSERT_EQ(ring.size(), 8u);
    std::string error;
    const auto jpg = (dir / "scaled.jpg").string();
    ASSERT_TRUE(utils::snapshotFromEncodedRing(ring, 1000, jpg, 95, error)) << error;
    const cv::Mat image = cv::imread(jpg);
    ASSERT_EQ(image.size(), cv::Size(96, 64));
    EXPECT_GT(image.at<cv::Vec3b>(32, 20)[2], 220);
    EXPECT_GT(image.at<cv::Vec3b>(32, 76)[0], 220);
}

namespace {
void checkClip(const std::string& path, int expected_count) {
    AVFormatContext* input = nullptr;
    ASSERT_GE(avformat_open_input(&input, path.c_str(), nullptr, nullptr), 0);
    AVPacket* pkt = av_packet_alloc();
    int count = 0;
    while (av_read_frame(input, pkt) >= 0) {
        if (count == 0) {
            EXPECT_NE(pkt->flags & AV_PKT_FLAG_KEY, 0);
            EXPECT_EQ(pkt->pts, 0);
        }
        ++count;
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    avformat_close_input(&input);
    EXPECT_EQ(count, expected_count);
}
} // namespace

TEST(EncoderPacketTap, ReusedEncoderDrainsEachClipAndPreservesInputTimestamps) {
    const auto dir = std::filesystem::temp_directory_path();
    // 默认在无 GPU 的 CI 上使用 libx264；可在 NVIDIA 机器显式覆盖。
    const char* codec = std::getenv("AI_STREAM_TEST_ENCODER");
    FileEncoder enc;
    std::vector<core::EncodedFramePacket> frames;
    enc.setEncodedPacketCallback([&](const auto& p) { frames.push_back(p); });
    cv::Mat image(240, 320, CV_8UC3, cv::Scalar(35, 45, 200));
    for (int clip = 0; clip < 3; ++clip) {
        const auto path = (dir / ("segment" + std::to_string(clip) + ".mp4")).string();
        if (clip == 0) {
            ASSERT_TRUE(enc.init(path, "mp4", image.cols, image.rows, 600, codec ? codec : "libx264"));
        } else {
            ASSERT_TRUE(enc.startFile(path, "mp4"));
        }
        frames.clear();
        for (int i = 0; i < 7; ++i) {
            const int pts = clip * 7 + i;
            ASSERT_TRUE(enc.encodeFrame(image.data, image.cols, image.rows, image.step,
                                        pts, 2000 + pts * 41));
        }
        enc.finishFile();
        checkClip(path, 7);
        ASSERT_EQ(frames.size(), 7u) << "clip " << clip;
        EXPECT_TRUE(frames.front().keyframe);
        for (int i = 0; i < 7; ++i) {
            EXPECT_EQ(frames[i].pts, clip * 7 + i);
            EXPECT_EQ(frames[i].timestamp_ms, 2000 + (clip * 7 + i) * 41);
        }
    }
}


TEST(VideoRecorder, StopDrainsFramesAndNextClipStartsFresh) {
    const auto dir = std::filesystem::temp_directory_path();
    VideoRecorder recorder;
    ASSERT_TRUE(recorder.initialize(dir.string(), 25, 500, "libx264"));
    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->mat = std::make_shared<cv::Mat>(64, 64, CV_8UC3, cv::Scalar(0, 160, 70));
    for (int i = 0; i < 3; ++i) {
        const auto name = "record" + std::to_string(i) + ".mp4";
        ASSERT_TRUE(recorder.startRecording(name, {frame, frame}));
        for (int j = 0; j < 8; ++j) recorder.enqueueFrame(frame);
        recorder.stop();
        EXPECT_FALSE(recorder.isRecording());
        recorder.enqueueFrame(frame);
        checkClip((dir / name).string(), 10);
    }
}
