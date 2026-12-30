// src/nodes/source/file_source.cpp
#include "file_source.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <algorithm>
#include <chrono>

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/time.h>
}

namespace ai_stream {
namespace nodes {

FileSourceNode::FileSourceNode() : ISourceNode("FileSource") {
    LOG_DEBUG_FMT("[FileSource] Constructor");
}

FileSourceNode::~FileSourceNode() {
    stop();
    LOG_DEBUG_FMT("[FileSource] Destructor");
}

void FileSourceNode::setUrl(const std::string& url) {
    url_ = url;
}

void FileSourceNode::setSourceId(const std::string& id) {
    source_id_ = id;
}

void FileSourceNode::setSkipFrames(int skip_frames) {
    skip_frames_ = std::max(1, skip_frames);
}

std::string FileSourceNode::getUrl() const {
    return url_;
}

bool FileSourceNode::configure(const std::string& node_id, const nlohmann::json& params) {
    if (!ISourceNode::configure(node_id, params)) {
        return false;
    }
    if (params.contains("loop")) {
        loop_enabled_ = params["loop"].get<bool>();
    }
    if (params.contains("realtime")) {
        realtime_ = params["realtime"].get<bool>();
    }
    return true;
}

bool FileSourceNode::start() {
    if (running_) {
        LOG_WARN_FMT("[FileSource] Already running");
        return true;
    }

    if (url_.empty()) {
        LOG_ERROR_FMT("[FileSource] URL (file path) not set");
        return false;
    }

    // 清理上一轮残留线程（如 EOF 自停后未 join 的 worker），
    // 否则对 joinable 的 std::thread 赋值会触发 std::terminate
    if (worker_.joinable()) {
        worker_.join();
    }

    // EOF 自停不会关闭输入，重启前必须清理残留上下文，
    // 否则 avformat_open_input 复用已打开的上下文会崩溃
    closeInput();

    if (!openInput()) {
        LOG_ERROR_FMT("[FileSource] Failed to open input file: {}", url_);
        return false;
    }

    running_ = true;

    static std::atomic<uint32_t> global_stream_id{1000};
    my_stream_id_ = ++global_stream_id;

    worker_exited_ = false;
    worker_ = std::thread(&FileSourceNode::workerFunc, this);
    LOG_INFO_FMT("[FileSource] Started for file: {} (stream_id={}, loop={}, realtime={})",
                 url_, my_stream_id_, loop_enabled_.load(), realtime_.load());
    return true;
}

void FileSourceNode::stop() {
    bool was_running;
    {
        std::lock_guard<std::mutex> lock(pace_mutex_);
        was_running = running_.exchange(false);
    }
    pace_cv_.notify_all();

    // worker 可能已自行退出（EOF 非循环模式），此时 join 立即返回；
    // 无论哪种情况都必须 join，避免析构 joinable 线程触发 std::terminate
    if (worker_.joinable()) {
        worker_.join();
    }

    closeInput();
    if (was_running) {
        LOG_INFO_FMT("[FileSource] Stopped (stream_id={}, total frames: {})",
                     my_stream_id_, total_frames_.load());
    }
}

void FileSourceNode::pushData(std::shared_ptr<core::BasePacket> /*packet*/) {
    // 源节点不接受输入
}

bool FileSourceNode::openInput() {
    LOG_INFO_FMT("[FileSource] Opening file: {}", url_);

    int ret = avformat_open_input(&fmt_ctx_, url_.c_str(), nullptr, nullptr);
    if (ret < 0) {
        char errbuf[256];
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[FileSource] Failed to open input: {} ({})", errbuf, ret);
        return false;
    }

    ret = avformat_find_stream_info(fmt_ctx_, nullptr);
    if (ret < 0) {
        char errbuf[256];
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[FileSource] Failed to find stream info: {} ({})", errbuf, ret);
        closeInput();
        return false;
    }

    video_stream_index_ = -1;
    for (unsigned int i = 0; i < fmt_ctx_->nb_streams; i++) {
        AVCodecParameters* codecpar = fmt_ctx_->streams[i]->codecpar;
        if (codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            video_stream_index_ = i;
            codec_id_ = codecpar->codec_id;
            video_width_ = codecpar->width;
            video_height_ = codecpar->height;

            if (codecpar->extradata && codecpar->extradata_size > 0) {
                extradata_.assign(codecpar->extradata, codecpar->extradata + codecpar->extradata_size);
            }

            LOG_INFO_FMT("[FileSource] Video stream found: index={}, codec={}, {}x{}",
                         i, avcodec_get_name(codecpar->codec_id), codecpar->width, codecpar->height);
            break;
        }
    }

    if (video_stream_index_ == -1) {
        LOG_ERROR_FMT("[FileSource] No video stream found in file");
        closeInput();
        return false;
    }

    return true;
}

void FileSourceNode::closeInput() {
    if (fmt_ctx_) {
        avformat_close_input(&fmt_ctx_);
        fmt_ctx_ = nullptr;
    }
    video_stream_index_ = -1;
}

void FileSourceNode::workerFunc() {
    ScopedLogContext log_ctx(this->pipelineId(), this->name_);
    LOG_INFO_FMT("[FileSource] Worker thread started (stream_id={})", my_stream_id_);

    AVPacket* pkt = av_packet_alloc();
    if (!pkt) {
        LOG_ERROR_FMT("[FileSource] Failed to allocate packet");
        worker_exited_ = true;
        return;
    }

    AVRational& time_base = fmt_ctx_->streams[video_stream_index_]->time_base;

    int64_t frame_count = 0;
    // DTS 可从负值开始；PTS 只用于下游显示、证据和跨路对齐。
    int64_t base_decode_ms = AV_NOPTS_VALUE;
    int64_t loop_offset_ms = 0;
    int64_t first_pts_ms = AV_NOPTS_VALUE;
    int64_t end_pts_ms = AV_NOPTS_VALUE;
    auto base_wall = std::chrono::steady_clock::now();

    while (running_) {
        int ret = av_read_frame(fmt_ctx_, pkt);

        if (!running_) break;

        if (ret < 0) {
            // 文件读完或读取错误
            if (!loop_enabled_) {
                LOG_INFO_FMT("[FileSource] End of file reached (stream_id={})", my_stream_id_);
                auto eos_packet = std::make_shared<core::BasePacket>();
                eos_packet->type = core::PacketType::STREAM_END;
                eos_packet->stream_id = my_stream_id_;
                eos_packet->source_id = source_id_;
                eos_packet->timestamp_ms = utils::TimeUtil::currentTimeMs();
                broadcast(eos_packet);
                running_ = false;
                closeInput();
                break;
            }

            // 最后解码的包不一定是最后显示的帧。保留完整播放时长和跨循环节拍。
            if (av_seek_frame(fmt_ctx_, video_stream_index_, 0, AVSEEK_FLAG_BACKWARD) < 0) {
                LOG_ERROR("[FileSource] Failed to seek to beginning");
                running_ = false;
                break;
            }
            LOG_INFO_FMT("[FileSource] Looping file (stream_id={})", my_stream_id_);
            if (first_pts_ms != AV_NOPTS_VALUE) {
                loop_offset_ms += end_pts_ms - first_pts_ms;
                first_pts_ms = end_pts_ms = AV_NOPTS_VALUE;
            }
            continue;
        }

        if (pkt->stream_index != video_stream_index_) {
            av_packet_unref(pkt);
            continue;
        }

        const int64_t pts = pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts;
        const bool has_pts = pts != AV_NOPTS_VALUE;
        int64_t pkt_ms = 0;
        if (has_pts) {
            pkt_ms = av_rescale_q(pts, time_base, AVRational{1, 1000});
            const int64_t duration = av_rescale_q(pkt->duration, time_base, AVRational{1, 1000});
            if (first_pts_ms == AV_NOPTS_VALUE || pkt_ms < first_pts_ms) first_pts_ms = pkt_ms;
            end_pts_ms = std::max(end_pts_ms, pkt_ms + std::max<int64_t>(1, duration));
        }

        frame_count++;
        if (frame_count % skip_frames_ != 0) {
            av_packet_unref(pkt);
            continue;
        }

        if (realtime_ && has_pts) {
            const int64_t decode_ms = loop_offset_ms + (pkt->dts == AV_NOPTS_VALUE
                ? pkt_ms : av_rescale_q(pkt->dts, time_base, AVRational{1, 1000}));
            if (base_decode_ms == AV_NOPTS_VALUE) {
                base_decode_ms = decode_ms;
                base_wall = std::chrono::steady_clock::now();
            } else {
                const auto target = base_wall + std::chrono::milliseconds(decode_ms - base_decode_ms);
                std::unique_lock<std::mutex> lock(pace_mutex_);
                pace_cv_.wait_until(lock, target, [this] { return !running_.load(); });
            }
        }

        if (!running_) {
            av_packet_unref(pkt);
            break;
        }

        auto raw_pkt = std::make_shared<core::RawVideoPacket>();
        raw_pkt->ingress_time = std::chrono::steady_clock::now();
        raw_pkt->stream_id = my_stream_id_;
        raw_pkt->source_id = source_id_;
        raw_pkt->frame_id = frame_count;
        // 优先使用原始 pts（+ loop 偏移）保留帧间隔；无 pts 时回退墙钟
        if (has_pts) {
            raw_pkt->timestamp_ms = pkt_ms + loop_offset_ms;
        } else {
            raw_pkt->timestamp_ms = utils::TimeUtil::currentTimeMs();
        }
        raw_pkt->is_key_frame = (pkt->flags & AV_PKT_FLAG_KEY);
        raw_pkt->codec_id = codec_id_;
        raw_pkt->width = video_width_;
        raw_pkt->height = video_height_;
        raw_pkt->data.assign(pkt->data, pkt->data + pkt->size);
        raw_pkt->extradata = extradata_;

        total_frames_ = frame_count;
        broadcast(raw_pkt);

        av_packet_unref(pkt);
    }

    av_packet_free(&pkt);
    worker_exited_ = true;
    LOG_INFO_FMT("[FileSource] Worker thread ended, total frames: {} (stream_id={})",
                 frame_count, my_stream_id_);
}

REGISTER_NODE("file_source", FileSourceNode)

} // namespace nodes
} // namespace ai_stream
