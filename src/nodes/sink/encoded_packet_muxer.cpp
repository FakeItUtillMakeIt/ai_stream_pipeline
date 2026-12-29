#include "encoded_packet_muxer.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <cstring>
#include <filesystem>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/pixfmt.h>
#include <libavutil/time.h>
}

namespace ai_stream {
namespace nodes {

EncodedPacketMuxer::~EncodedPacketMuxer() {
    close();
}

bool EncodedPacketMuxer::open(const std::string& url, const std::string& format,
                               const core::EncodedFramePacket& first) {
    close();

    if (first.extradata.empty()) {
        LOG_ERROR("[EncodedPacketMuxer] Missing extradata (SPS/PPS)");
        return false;
    }
    if (first.width <= 0 || first.height <= 0 || first.codec_id <= 0) {
        LOG_ERROR("[EncodedPacketMuxer] Invalid stream parameters");
        return false;
    }

    int ret = avformat_alloc_output_context2(&fmt_ctx_, nullptr, format.c_str(),
                                             url.c_str());
    if (ret < 0 || !fmt_ctx_) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[EncodedPacketMuxer] Failed to allocate output context: {}",
                      errbuf);
        close();
        return false;
    }

    stream_ = avformat_new_stream(fmt_ctx_, nullptr);
    if (!stream_) {
        LOG_ERROR("[EncodedPacketMuxer] Failed to create stream");
        close();
        return false;
    }

    AVCodecParameters* par = stream_->codecpar;
    par->codec_type = AVMEDIA_TYPE_VIDEO;
    par->codec_id = static_cast<AVCodecID>(first.codec_id);
    par->width = first.width;
    par->height = first.height;
    par->format = AV_PIX_FMT_YUV420P;
    par->extradata = static_cast<uint8_t*>(
        av_mallocz(first.extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!par->extradata) {
        LOG_ERROR("[EncodedPacketMuxer] Failed to allocate extradata");
        close();
        return false;
    }
    std::memcpy(par->extradata, first.extradata.data(), first.extradata.size());
    par->extradata_size = static_cast<int>(first.extradata.size());

    stream_->time_base = AVRational{
        first.time_base_num > 0 ? first.time_base_num : 1,
        first.time_base_den > 0 ? first.time_base_den : 25};

    if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
        AVDictionary* io_opts = nullptr;
        if (running_) {
            // RTMP 编码器按每帧一个时间基单位递增，保留 FLV 元数据中的帧率。
            stream_->avg_frame_rate = av_inv_q(stream_->time_base);
            deadline_us_ = av_gettime_relative() + timeout_us_;
            fmt_ctx_->interrupt_callback = {
                [](void* opaque) -> int {
                    auto* self = static_cast<EncodedPacketMuxer*>(opaque);
                    return !self->running_->load() || av_gettime_relative() >= self->deadline_us_;
                }, this
            };
            av_dict_set_int(&io_opts, "rw_timeout", timeout_us_, 0);
            fmt_ctx_->flags |= AVFMT_FLAG_FLUSH_PACKETS;
        }
        ret = avio_open2(&fmt_ctx_->pb, url.c_str(), AVIO_FLAG_WRITE,
                         &fmt_ctx_->interrupt_callback, &io_opts);
        av_dict_free(&io_opts);
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            LOG_ERROR_FMT("[EncodedPacketMuxer] Failed to open output: {}", errbuf);
            close();
            return false;
        }
    }

    packet_ = av_packet_alloc();
    if (!packet_) {
        LOG_ERROR("[EncodedPacketMuxer] Failed to allocate packet");
        close();
        return false;
    }

    AVDictionary* opts = nullptr;
    if (format == "mp4") av_dict_set(&opts, "movflags", "faststart", 0);
    if (running_ && format == "flv") av_dict_set(&opts, "flvflags", "no_duration_filesize", 0);
    ret = avformat_write_header(fmt_ctx_, &opts);
    av_dict_free(&opts);
    if (ret < 0) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[EncodedPacketMuxer] Failed to write header: {}", errbuf);
        close();
        std::error_code ec;
        if (!running_) std::filesystem::remove(url, ec);
        return false;
    }

    header_written_ = true;
    LOG_INFO_FMT("[EncodedPacketMuxer] Opened {} ({}x{}, base {}/{})",
                 format, first.width, first.height,
                 first.time_base_num, first.time_base_den);
    return true;
}

bool EncodedPacketMuxer::write(const core::EncodedFramePacket& packet) {
    if (!header_written_ || !fmt_ctx_ || !stream_) return false;

    if (!packet_) return false;
    av_packet_unref(packet_);
    if (av_new_packet(packet_, static_cast<int>(packet.data.size())) < 0) {
        return false;
    }
    AVPacket* pkt = packet_;
    if (!packet.data.empty()) {
        std::memcpy(pkt->data, packet.data.data(), packet.data.size());
    }
    if (!has_pts_base_) {
        // Evidence clips must start near zero, not inherit encoder uptime.
        pts_base_ = packet.dts != AV_NOPTS_VALUE ? packet.dts : packet.pts;
        if (pts_base_ == AV_NOPTS_VALUE) pts_base_ = 0;
        has_pts_base_ = true;
    }
    pkt->pts = packet.pts != AV_NOPTS_VALUE ? packet.pts - pts_base_ : AV_NOPTS_VALUE;
    pkt->dts = packet.dts != AV_NOPTS_VALUE ? packet.dts - pts_base_ : AV_NOPTS_VALUE;
    if (packet.keyframe) pkt->flags |= AV_PKT_FLAG_KEY;
    pkt->stream_index = stream_->index;

    AVRational src_tb{
        packet.time_base_num > 0 ? packet.time_base_num : 1,
        packet.time_base_den > 0 ? packet.time_base_den : 25};
    av_packet_rescale_ts(pkt, src_tb, stream_->time_base);

    if (running_) deadline_us_ = av_gettime_relative() + timeout_us_;
    int ret = av_interleaved_write_frame(fmt_ctx_, pkt);
    if (ret >= 0 && fmt_ctx_->pb && fmt_ctx_->pb->error < 0) ret = fmt_ctx_->pb->error;
    av_packet_unref(packet_);
    if (ret < 0) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[EncodedPacketMuxer] Failed to write packet: {}", errbuf);
        return false;
    }
    return true;
}

void EncodedPacketMuxer::close() {
    if (fmt_ctx_) {
        if (header_written_) {
            int ret = av_write_trailer(fmt_ctx_);
            if (ret < 0) {
                LOG_WARN_FMT("[EncodedPacketMuxer] Failed to write trailer: {}", ret);
            }
        }
        if (fmt_ctx_->pb) {
            avio_closep(&fmt_ctx_->pb);
        }
        avformat_free_context(fmt_ctx_);
        fmt_ctx_ = nullptr;
    }
    if (packet_) {
        av_packet_free(&packet_);
    }
    stream_ = nullptr;
    header_written_ = false;
    pts_base_ = 0;
    has_pts_base_ = false;
}

} // namespace nodes
} // namespace ai_stream
