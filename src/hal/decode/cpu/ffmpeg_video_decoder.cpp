// src/hal/ffmpeg/ffmpeg_video_decoder.cpp
// FFmpeg 软件视频编解码——通用 fallback 后端
#include "ffmpeg_video_decoder.h"
#include "ai_stream/hal/video_decoder_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}

namespace ai_stream {
namespace hal {

FFmpegVideoDecoder::FFmpegVideoDecoder() {
    LOG_DEBUG("[FFmpegVideoDecoder] Constructor");
}

FFmpegVideoDecoder::~FFmpegVideoDecoder() {
    cleanup();
    LOG_DEBUG("[FFmpegVideoDecoder] Destroyed");
}

bool FFmpegVideoDecoder::init(const std::string& codec_name,
                             const uint8_t* extradata,
                             int extradata_size) {
    codec_name_ = codec_name;
    extradata_ = extradata;
    extradata_size_ = extradata_size;

    LOG_INFO_FMT("[FFmpegVideoDecoder] Initializing codec: {}", codec_name);
    initialized_ = initDecoder();
    return initialized_;
}

bool FFmpegVideoDecoder::decode(const uint8_t* packet_data, int packet_size,
                               DecodedFrame& frame) {
    if (!initialized_ || !codec_ctx_) {
        LOG_ERROR("[FFmpegVideoDecoder] Not initialized");
        return false;
    }

    av_packet_unref(packet_);
    if (av_new_packet(packet_, packet_size) < 0) {
        LOG_ERROR("[FFmpegVideoDecoder] Failed to allocate packet buffer");
        return false;
    }
    std::memcpy(packet_->data, packet_data, packet_size);
    packet_->pts = frame.timestamp_ms;
    int ret = avcodec_send_packet(codec_ctx_, packet_);
    av_packet_unref(packet_);
    if (ret < 0) {
        LOG_ERROR_FMT("[FFmpegVideoDecoder] avcodec_send_packet failed: {}", ret);
        return false;
    }

    // PTS 由 FFmpeg 随 B 帧重排，序号按输出次序分配，避免跟踪器看到倒退的帧号。
    // 限制坏流持续输入却没有输出时的缓存长度。
    constexpr size_t max_pending_ids = 64;
    if (pending_ids_.size() >= max_pending_ids) pending_ids_.pop_front();
    pending_ids_.push_back(frame.frame_id);
    return receiveFrame(frame);
}

bool FFmpegVideoDecoder::drain(DecodedFrame& frame) {
    if (!initialized_ || !codec_ctx_) return false;
    if (!draining_) {
        const int ret = avcodec_send_packet(codec_ctx_, nullptr);
        if (ret < 0 && ret != AVERROR(EAGAIN) && ret != AVERROR_EOF) {
            LOG_ERROR_FMT("[FFmpegVideoDecoder] Failed to flush decoder: {}", ret);
            return false;
        }
        draining_ = ret != AVERROR(EAGAIN);
    }
    return receiveFrame(frame);
}

bool FFmpegVideoDecoder::receiveFrame(DecodedFrame& frame) {
    const int ret = avcodec_receive_frame(codec_ctx_, frame_);
    if (ret < 0) {
        if (ret != AVERROR(EAGAIN) && ret != AVERROR_EOF)
            LOG_ERROR_FMT("[FFmpegVideoDecoder] avcodec_receive_frame failed: {}", ret);
        return false;
    }
    if (!pending_ids_.empty()) {
        frame.frame_id = pending_ids_.front();
        pending_ids_.pop_front();
    }
    if (frame_->pts != AV_NOPTS_VALUE) frame.timestamp_ms = frame_->pts;

    // 软件解码器输出多为平面格式（YUV420P 等），而下游 decode 节点期望
    // 单平面 BGR（或 NV12 的 Y+UV）。这里统一转换为 BGR24，只需一次
    // swscale，解码节点直接封装为 cv::Mat，避免二次转换拖慢软件解码。
    AVFrame* out = frame_;
    if (frame_->format != AV_PIX_FMT_BGR24) {
        if (!ensureBgrConverter(frame_->width, frame_->height, frame_->format)) {
            return false;
        }
        if (sws_scale(sws_ctx_, frame_->data, frame_->linesize, 0, frame_->height,
                      bgr_frame_->data, bgr_frame_->linesize) != frame_->height) {
            return false;
        }
        out = bgr_frame_;
    }

    // 填充输出帧
    frame.data = out->data[0];
    frame.width = out->width;
    frame.height = out->height;
    frame.pitch = out->linesize[0];
    frame.data_uv = nullptr;
    frame.pitch_uv = 0;
    frame.format = AV_PIX_FMT_BGR24;
    frame.owns_data = false;

    return true;
}

void FFmpegVideoDecoder::release() {
    cleanup();
    LOG_DEBUG("[FFmpegVideoDecoder] Released");
}

bool FFmpegVideoDecoder::ensureBgrConverter(int width, int height, int src_format) {
    if (src_format == AV_PIX_FMT_BGR24) {
        return true;
    }

    // 输入像素格式也可能在分辨率不变时切换。
    sws_ctx_ = sws_getCachedContext(sws_ctx_, width, height, static_cast<AVPixelFormat>(src_format),
                                    width, height, AV_PIX_FMT_BGR24,
                                    SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
    if (!sws_ctx_) {
        LOG_ERROR("[FFmpegVideoDecoder] Failed to create sws context");
        return false;
    }
    if (bgr_frame_ && bgr_frame_->width == width && bgr_frame_->height == height) {
        return true;
    }

    av_frame_free(&bgr_frame_);
    bgr_frame_ = av_frame_alloc();
    if (!bgr_frame_) {
        LOG_ERROR("[FFmpegVideoDecoder] Failed to allocate BGR frame");
        return false;
    }
    bgr_frame_->format = AV_PIX_FMT_BGR24;
    bgr_frame_->width = width;
    bgr_frame_->height = height;
    if (av_frame_get_buffer(bgr_frame_, 32) < 0) {
        av_frame_free(&bgr_frame_);
        LOG_ERROR("[FFmpegVideoDecoder] Failed to allocate BGR frame buffer");
        return false;
    }

    return true;
}

bool FFmpegVideoDecoder::isAvailable() const {
    // FFmpeg 始终可用
    return true;
}

bool FFmpegVideoDecoder::initDecoder() {
    AVCodecID codec_id = AV_CODEC_ID_NONE;

    if (codec_name_ == "h264" || codec_name_ == "H264") {
        codec_id = AV_CODEC_ID_H264;
    } else if (codec_name_ == "h265" || codec_name_ == "hevc" || codec_name_ == "H265") {
        codec_id = AV_CODEC_ID_HEVC;
    } else if (codec_name_ == "vp9" || codec_name_ == "VP9") {
        codec_id = AV_CODEC_ID_VP9;
    } else if (codec_name_ == "av1" || codec_name_ == "AV1") {
        codec_id = AV_CODEC_ID_AV1;
    }

    const AVCodec* codec = nullptr;
    if (codec_id != AV_CODEC_ID_NONE) {
        codec = avcodec_find_decoder(codec_id);
    } else {
        codec = avcodec_find_decoder_by_name(codec_name_.c_str());
    }

    if (!codec) {
        // 默认 H.264
        codec = avcodec_find_decoder(AV_CODEC_ID_H264);
    }
    if (!codec) {
        LOG_ERROR_FMT("[FFmpegVideoDecoder] Codec not found: {}", codec_name_);
        return false;
    }

    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
        LOG_ERROR("[FFmpegVideoDecoder] Failed to allocate codec context");
        return false;
    }

    if (extradata_ && extradata_size_ > 0) {
        codec_ctx_->extradata = static_cast<uint8_t*>(av_malloc(extradata_size_ + AV_INPUT_BUFFER_PADDING_SIZE));
        std::memcpy(codec_ctx_->extradata, extradata_, extradata_size_);
        codec_ctx_->extradata_size = extradata_size_;
    }

    int ret = avcodec_open2(codec_ctx_, codec, nullptr);
    if (ret < 0) {
        LOG_ERROR_FMT("[FFmpegVideoDecoder] Failed to open codec: {}", ret);
        return false;
    }

    frame_ = av_frame_alloc();
    packet_ = av_packet_alloc();

    return true;
}

void FFmpegVideoDecoder::cleanup() {
    if (sws_ctx_) {
        sws_freeContext(sws_ctx_);
        sws_ctx_ = nullptr;
    }
    if (bgr_frame_) {
        av_frame_free(&bgr_frame_);
    }
    if (packet_) {
        av_packet_free(&packet_);
    }
    if (frame_) {
        av_frame_free(&frame_);
    }
    if (codec_ctx_) {
        avcodec_free_context(&codec_ctx_);
    }
    pending_ids_.clear();
    draining_ = false;
    initialized_ = false;
}

// 注册 FFmpeg 后端到工厂（始终可用）
REGISTER_VIDEO_DECODER(VideoDecoderBackend::FFMPEG, FFmpegVideoDecoder)

} // namespace hal
} // namespace ai_stream
