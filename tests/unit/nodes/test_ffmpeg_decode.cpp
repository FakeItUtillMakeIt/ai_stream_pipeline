#include <gtest/gtest.h>
#include "decode/decoder_pool.h"
#include "registry/node_factory.h"
#include "source/file_source.h"
#include <opencv2/core.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <future>
#include <vector>
#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif

extern "C" {
#include <libavutil/pixfmt.h>
}

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

class FrameSink : public core::Node {
public:
    bool acceptsGpuFrame() const override { return true; }
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (packet->type == core::PacketType::STREAM_END) {
            done.set_value();
        } else if (auto frame = std::dynamic_pointer_cast<core::VideoFramePacket>(packet)) {
            if (!first) first = frame;
            ids.push_back(frame->frame_id);
            timestamps.push_back(frame->timestamp_ms);
        }
    }

    std::promise<void> done;
    std::shared_ptr<core::VideoFramePacket> first;
    std::vector<int64_t> ids;
    std::vector<int64_t> timestamps;
};

} // namespace

TEST(FFmpegDecodeTest, SoftwareFallbackPreservesBgrWhenNv12Requested) {
    auto source = std::make_shared<FileSourceNode>();
    ASSERT_TRUE(source->configure("source", {
        {"url", std::string("file://") + TEST_DATA_DIR + "/sample_5s.mp4"},
        {"loop", false}, {"realtime", false}
    }));
    auto reference = core::NodeFactory::instance().create("ffmpeg_decode", {});
    auto fallback = core::NodeFactory::instance().create("ffmpeg_decode", {});
    auto expected = std::make_shared<FrameSink>();
    auto actual = std::make_shared<FrameSink>();
    for (const auto& decoder : {reference, fallback}) {
        ASSERT_NE(decoder, nullptr);
        ASSERT_TRUE(decoder->configure("decode", {
            {"decoder_backend", "ffmpeg"}, {"output_bgr", decoder == reference},
            {"output_nv12", decoder == fallback}, {"gpu_nv12_only", true},
            {"queue", {{"capacity", 256}}}
        }));
        source->addDownstream(decoder);
        auto sink = decoder == reference ? expected : actual;
        decoder->addDownstream(sink);
        ASSERT_TRUE(sink->start());
        ASSERT_TRUE(decoder->start());
    }
    ASSERT_TRUE(source->start());
    for (const auto& sink : {expected, actual}) {
        ASSERT_EQ(sink->done.get_future().wait_for(std::chrono::seconds(10)),
                  std::future_status::ready);
        ASSERT_NE(sink->first, nullptr);
        ASSERT_NE(sink->first->mat, nullptr);
        ASSERT_FALSE(sink->first->mat->empty());
        EXPECT_EQ(sink->first->source_mat, sink->first->mat);
        EXPECT_FALSE(sink->first->is_nv12);
        // 样例包含 B 帧，5 秒 × 25 FPS。最后两帧只能在排空时取到。
        ASSERT_EQ(sink->ids.size(), 125u);
        for (size_t i = 0; i < sink->ids.size(); ++i) {
            EXPECT_EQ(sink->ids[i], static_cast<int64_t>(i + 1));
            EXPECT_EQ(sink->timestamps[i], static_cast<int64_t>(i * 40));
        }
    }
    source->stop();
    reference->stop();
    fallback->stop();
    EXPECT_GT(cv::norm(*expected->first->mat, cv::NORM_INF), 0);
    EXPECT_EQ(cv::norm(*expected->first->mat, *actual->first->mat, cv::NORM_INF), 0);
}

#ifdef WITH_CUDA
TEST(FFmpegDecodeTest, NvdecPlanesRemainValidAfterStopAndMatchHostNv12) {
    if (!std::getenv("AI_STREAM_TEST_NVDEC")) GTEST_SKIP() << "requires NVDEC";
    auto source = std::make_shared<FileSourceNode>();
    ASSERT_TRUE(source->configure("source", {
        {"url", std::string("file://") + TEST_DATA_DIR + "/sample_5s.mp4"},
        {"loop", false}, {"realtime", false}
    }));
    auto host = std::make_shared<FrameSink>();
    auto device = std::make_shared<FrameSink>();
    std::vector<std::shared_ptr<core::Node>> decoders;
    for (const auto& sink : {host, device}) {
        auto decoder = core::NodeFactory::instance().create("ffmpeg_decode", {});
        ASSERT_TRUE(decoder);
        ASSERT_TRUE(decoder->configure("decode", {
            {"decoder_backend", "nvdec"}, {"output_bgr", false}, {"output_nv12", true},
            {"gpu_nv12_only", sink == device}, {"queue", {{"capacity", 256}}}
        }));
        source->addDownstream(decoder);
        decoder->addDownstream(sink);
        ASSERT_TRUE(decoder->start());
        decoders.push_back(decoder);
    }
    ASSERT_TRUE(source->start());
    for (const auto& sink : {host, device}) {
        ASSERT_EQ(sink->done.get_future().wait_for(std::chrono::seconds(10)),
                  std::future_status::ready);
        ASSERT_GT(sink->ids.size(), 100u);
    }
    source->stop();
    for (auto& decoder : decoders) decoder->stop();
    decoders.clear();
    ASSERT_EQ(host->ids, device->ids);
    ASSERT_TRUE(host->first->nv12);
    const auto& frame = device->first;
    EXPECT_FALSE(frame->nv12);
    ASSERT_TRUE(frame->d_buf_owner && frame->d_uv_owner);
    const int w = frame->d_width, h = frame->d_height;
    ASSERT_EQ(w, 640);
    ASSERT_EQ(h, 480);
    std::vector<uint8_t> copy(w * h * 3 / 2);
    ASSERT_EQ(cudaMemcpy2D(copy.data(), w, frame->d_ptr, frame->d_pitch, w, h,
                           cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy2D(copy.data() + w * h, w, frame->d_data_uv, frame->d_pitch_uv,
                           w, h / 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(copy, *host->first->nv12);
}
#endif

TEST(FFmpegDecodeTest, RebuildsConverterWhenResolutionChanges) {
    DecoderContext ctx;
    cv::Mat previous;
    for (int width : {64, 128, 64}) {
        const int height = width / 2;
        const int pitch = width + 16;
        std::vector<uint8_t> pixels(pitch * height * 3 / 2, 128);
        hal::DecodedFrame frame;
        frame.format = AV_PIX_FMT_NV12;
        frame.width = width;
        frame.height = height;
        frame.pitch = frame.pitch_uv = pitch;
        frame.data = pixels.data();
        frame.data_uv = pixels.data() + pitch * height;
        const bool white = width == 128;
        std::fill(frame.data, frame.data_uv, white ? 235 : 16);
        auto bgr = ctx.toBgr(frame);
        ASSERT_EQ(bgr.size(), cv::Size(width, height));
        EXPECT_EQ(bgr.type(), CV_8UC3);
        EXPECT_NEAR(cv::mean(bgr)[0], white ? 255 : 0, 4);
        if (!previous.empty()) EXPECT_NEAR(cv::mean(previous)[0], white ? 0 : 255, 4);
        previous = bgr;

        frame.data_uv = nullptr;
        EXPECT_TRUE(ctx.toBgr(frame).empty());
        frame.data_uv = pixels.data() + pitch * height;
        frame.pitch_uv = width - 1;
        EXPECT_TRUE(ctx.toBgr(frame).empty());
    }
}

TEST(FFmpegDecodeTest, RtspSamplesDecodedFramesIncludingDelayedFrames) {
    auto source = core::NodeFactory::instance().create("rtsp_source", {});
    auto decoder = core::NodeFactory::instance().create("ffmpeg_decode", {});
    ASSERT_TRUE(source && decoder);
    ASSERT_TRUE(source->configure("cam", {
        {"url", std::string("file://") + TEST_DATA_DIR + "/sample_5s.mp4"},
        {"reconnect_attempts", 0}, {"skip_frames", 5}
    }));
    ASSERT_TRUE(decoder->configure("decode", {
        {"decoder_backend", "ffmpeg"}, {"queue", {{"capacity", 256}}}
    }));
    auto sink = std::make_shared<FrameSink>();
    source->addDownstream(decoder);
    decoder->addDownstream(sink);
    ASSERT_TRUE(sink->start());
    ASSERT_TRUE(decoder->start());
    ASSERT_TRUE(source->start());
    ASSERT_EQ(sink->done.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    source->stop();
    decoder->stop();
    ASSERT_EQ(sink->ids.size(), 25u);
    for (int i = 0; i < 25; ++i) {
        EXPECT_EQ(sink->ids[i], 5 * (i + 1));
        EXPECT_EQ(sink->timestamps[i], 160 + 200 * i);
    }
}

TEST(FFmpegDecodeTest, RtspWaitsForKeyAfterGapAndDiscardsPreviousDecoder) {
    // 样本只有第一包是关键帧。先送一包造成 B 帧延迟，模拟队列丢失第二包，
    // 然后模拟重连时又丢失首个关键帧，最后重新送入一个完整 GOP。
    class Relay final : public core::Node {
    public:
        bool start() override { return true; }
        void stop() override {}
        void pushData(std::shared_ptr<core::BasePacket> packet) override {
            if (auto raw = std::dynamic_pointer_cast<core::RawVideoPacket>(packet)) {
                packets.push_back(raw);
                return;
            }
            for (uint64_t connection : {1, 2, 3}) {
                for (const auto& input : packets) {
                    if ((connection == 1 && input->frame_id == 2) ||
                        (connection == 2 && input->frame_id == 1)) continue;
                    auto copy = std::make_shared<core::RawVideoPacket>(*input);
                    copy->connection_id = connection;
                    copy->frame_id += (connection - 1) * packets.size();
                    broadcast(copy);
                }
            }
            broadcast(packet);
        }
        std::vector<std::shared_ptr<core::RawVideoPacket>> packets;
    };

    auto source = std::make_shared<FileSourceNode>();
    ASSERT_TRUE(source->configure("source", {
        {"url", std::string("file://") + TEST_DATA_DIR + "/sample_5s.mp4"},
        {"loop", false}, {"realtime", false}
    }));
    auto relay = std::make_shared<Relay>();
    auto decoder = core::NodeFactory::instance().create("ffmpeg_decode", {});
    ASSERT_TRUE(decoder);
    ASSERT_TRUE(decoder->configure("decode", {
        {"decoder_backend", "ffmpeg"}, {"queue", {{"capacity", 512}}}
    }));
    auto sink = std::make_shared<FrameSink>();
    source->addDownstream(relay);
    relay->addDownstream(decoder);
    decoder->addDownstream(sink);
    ASSERT_TRUE(sink->start());
    ASSERT_TRUE(decoder->start());
    ASSERT_TRUE(source->start());
    ASSERT_EQ(sink->done.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    source->stop();
    decoder->stop();
    ASSERT_EQ(sink->ids.size(), 125u);
    EXPECT_EQ(sink->ids.front(), 251);
    EXPECT_EQ(sink->ids.back(), 375);
}
