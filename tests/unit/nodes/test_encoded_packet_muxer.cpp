#include <gtest/gtest.h>
#include "sink/encoded_packet_muxer.h"
#include "encoded_test_utils.h"
#include <filesystem>
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
}

using namespace ai_stream;
using namespace ai_stream::nodes;

TEST(EncodedPacketMuxer, WritesPlayableMp4) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto flv = (dir / "muxer_src.flv").string();
    const auto mp4 = (dir / "muxer_out.mp4").string();
    std::filesystem::remove(flv);
    std::filesystem::remove(mp4);

    auto packets = makeTestEncodedPackets(flv);
    ASSERT_FALSE(packets.empty());

    EncodedPacketMuxer muxer;
    ASSERT_TRUE(muxer.open(mp4, "mp4", packets.front()));
    for (const auto& p : packets) ASSERT_TRUE(muxer.write(p));
    muxer.close();

    AVFormatContext* in = nullptr;
    ASSERT_EQ(avformat_open_input(&in, mp4.c_str(), nullptr, nullptr), 0);
    ASSERT_EQ(avformat_find_stream_info(in, nullptr), 0);
    ASSERT_GE(in->nb_streams, 1u);
    EXPECT_EQ(in->streams[0]->codecpar->codec_id, AV_CODEC_ID_H264);
    EXPECT_EQ(in->streams[0]->codecpar->width, 64);
    EXPECT_EQ(in->streams[0]->codecpar->height, 64);
    avformat_close_input(&in);
}

TEST(EncodedPacketMuxer, RejectsMissingExtradata) {
    core::EncodedFramePacket p;
    p.codec_id = 27;
    p.width = 64;
    p.height = 64;
    p.keyframe = true;
    p.data = {0, 0, 0, 1, 0x65};
    EncodedPacketMuxer muxer;
    EXPECT_FALSE(muxer.open("/tmp/bad.mp4", "mp4", p));
    muxer.close();
}
