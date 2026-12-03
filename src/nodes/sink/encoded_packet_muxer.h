#pragma once

#include "ai_stream/core/packet.h"

#include <string>

struct AVFormatContext;
struct AVStream;
struct AVPacket;

namespace ai_stream {
namespace nodes {

/**
 * @brief 把已编码的 EncodedFramePacket 封装成 MP4/FLV。
 *
 * 不做编码、不做色彩转换；每个实例写一个输出文件。
 */
class EncodedPacketMuxer {
public:
    EncodedPacketMuxer() = default;
    ~EncodedPacketMuxer();

    EncodedPacketMuxer(const EncodedPacketMuxer&) = delete;
    EncodedPacketMuxer& operator=(const EncodedPacketMuxer&) = delete;

    bool open(const std::string& url, const std::string& format,
              const core::EncodedFramePacket& first);
    bool write(const core::EncodedFramePacket& packet);
    void close();

    bool isOpen() const { return header_written_; }

private:
    AVFormatContext* fmt_ctx_ = nullptr;
    AVStream* stream_ = nullptr;
    bool header_written_ = false;
    int64_t pts_base_ = 0;
    bool has_pts_base_ = false;
    AVPacket* packet_ = nullptr;
};

} // namespace nodes
} // namespace ai_stream
