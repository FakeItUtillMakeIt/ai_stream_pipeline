// src/nodes/decode/decoder_pool.h
#pragma once

#include "ai_stream/hal/i_video_decoder.h"
#include <opencv2/core/mat.hpp>

struct SwsContext;

namespace ai_stream {
namespace nodes {

// 单路解码器及其可复用的颜色转换上下文。
struct DecoderContext {
    hal::VideoDecoderPtr codec;

    ~DecoderContext();
    // 返回独立持有像素的 BGR 图像，转换失败返回空 Mat。
    cv::Mat toBgr(const hal::DecodedFrame& frame);

private:
    SwsContext* sws_ctx_ = nullptr;
};

} // namespace nodes
} // namespace ai_stream
