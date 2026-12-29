// src/nodes/decode/decoder_pool.h
#pragma once

#include "ai_stream/hal/i_video_decoder.h"
#include <opencv2/core/mat.hpp>
#include <chrono>
#include <array>

struct SwsContext;

namespace ai_stream {
namespace nodes {

// 单路解码器及其可复用的颜色转换上下文。
struct DecoderContext {
    hal::VideoDecoderPtr codec;
    uint64_t connection_id = 0;
    int64_t last_packet_id = 0;
    int decode_stride = 1;
    uint64_t decoded_frames = 0;
    // 延迟输出和 drain 用解码器返回的帧号查找，覆盖的槽位不再计时。
    struct Stamp {
        int64_t frame_id = -1;
        std::chrono::steady_clock::time_point time{};
    };
    std::array<Stamp, 128> arrivals{};

    ~DecoderContext();
    // 返回独立持有像素的 BGR 图像，转换失败返回空 Mat。
    cv::Mat toBgr(const hal::DecodedFrame& frame);

private:
    SwsContext* sws_ctx_ = nullptr;
};

} // namespace nodes
} // namespace ai_stream
