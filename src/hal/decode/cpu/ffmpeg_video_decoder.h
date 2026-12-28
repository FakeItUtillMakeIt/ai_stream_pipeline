// src/hal/ffmpeg/ffmpeg_video_decoder.h
// FFmpeg 软件视频编解码——通用 fallback 后端
#pragma once

#include "ai_stream/hal/i_video_decoder.h"
#include <deque>
#include <string>

// 前向声明 FFmpeg 类型
struct AVCodecContext;
struct AVFrame;
struct AVPacket;
struct SwsContext;

namespace ai_stream {
namespace hal {

/**
 * @brief FFmpeg 软件视频编解码
 *
 * 使用 FFmpeg libavcodec 进行软件视频编解码。
 * 作为所有平台的 fallback 后端，支持广泛的编解码格式。
 */
class FFmpegVideoDecoder : public IVideoDecoder {
public:
    FFmpegVideoDecoder();
    ~FFmpegVideoDecoder() override;

    bool init(const std::string& codec_name,
              const uint8_t* extradata = nullptr,
              int extradata_size = 0) override;

    bool decode(const uint8_t* packet_data, int packet_size,
                DecodedFrame& frame) override;

    bool drain(DecodedFrame& frame) override;
    void release() override;

    std::string getName() const override { return "FFmpeg (Software)"; }
    bool isAvailable() const override;

private:
    bool initDecoder();
    bool receiveFrame(DecodedFrame& frame);
    void cleanup();
    // 将解码帧统一转换为 BGR24（单次 swscale），避免 decode 节点再做
    // 一次 NV12->BGR 转换，减少 CPU 开销（软件解码本就吃紧）。
    bool ensureBgrConverter(int width, int height, int src_format);

    std::string codec_name_;
    const uint8_t* extradata_ = nullptr;
    int extradata_size_ = 0;

    AVCodecContext* codec_ctx_ = nullptr;
    AVFrame* frame_ = nullptr;
    AVFrame* bgr_frame_ = nullptr;
    AVPacket* packet_ = nullptr;
    SwsContext* sws_ctx_ = nullptr;
    bool initialized_ = false;
    bool draining_ = false;
    std::deque<int64_t> pending_ids_;
};

} // namespace hal
} // namespace ai_stream
