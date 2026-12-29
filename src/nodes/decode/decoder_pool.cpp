// src/nodes/decode/decoder_pool.cpp
#include "decoder_pool.h"

extern "C" {
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

namespace ai_stream {
namespace nodes {

DecoderContext::~DecoderContext() {
    sws_freeContext(sws_ctx_);
}

cv::Mat DecoderContext::toBgr(const hal::DecodedFrame& frame) {
    const int w = frame.width;
    const int h = frame.height;
    const auto format = frame.format == AV_PIX_FMT_CUDA
        ? AV_PIX_FMT_NV12 : static_cast<AVPixelFormat>(frame.format);
    if (!frame.data || w <= 0 || h <= 0 || av_image_check_size(w, h, 0, nullptr) < 0)
        return {};

    // HAL 仅暴露主平面和可选的 UV 平面，不能把缺失的平面交给 swscale。
    const int planes = av_pix_fmt_count_planes(format);
    if (planes < 1 || planes > 2 || !sws_isSupportedInput(format)) return {};
    const int row_bytes = av_image_get_linesize(format, w, 0);
    if (row_bytes <= 0 || frame.pitch < row_bytes) return {};
    if (planes == 2) {
        const int uv_bytes = av_image_get_linesize(format, w, 1);
        if (!frame.data_uv || uv_bytes <= 0 || frame.pitch_uv < uv_bytes) return {};
    }

    // 软解缓冲会在下次 decode 时复用，必须保留独立副本。
    if (format == AV_PIX_FMT_BGR24)
        return cv::Mat(h, w, CV_8UC3, frame.data, frame.pitch).clone();

    // swscale 根据当前帧尺寸和格式复用或重建上下文，直接写入输出包的 Mat。
    sws_ctx_ = sws_getCachedContext(sws_ctx_, w, h, format, w, h, AV_PIX_FMT_BGR24,
                                    SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
    if (!sws_ctx_) return {};
    cv::Mat out(h, w, CV_8UC3);
    const uint8_t* src[4] = {frame.data, frame.data_uv};
    const int src_stride[4] = {frame.pitch, frame.pitch_uv};
    uint8_t* dst[4] = {out.data};
    const int dst_stride[4] = {static_cast<int>(out.step[0])};
    if (sws_scale(sws_ctx_, src, src_stride, 0, h, dst, dst_stride) != h) return {};
    return out;
}

} // namespace nodes
} // namespace ai_stream
