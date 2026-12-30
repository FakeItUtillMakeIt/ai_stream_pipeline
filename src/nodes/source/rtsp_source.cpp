// src/nodes/source/rtsp_source.cpp
#include "rtsp_source.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <chrono>
#include <algorithm>

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/time.h>
}

namespace ai_stream {
namespace nodes {

// 静态初始化 FFmpeg 网络组件
static struct FFmpegInitializer {
    FFmpegInitializer() {
        avformat_network_init();
        LOG_INFO("[FFmpeg] Network initialized");
    }
    ~FFmpegInitializer() {
        avformat_network_deinit();
        LOG_INFO("[FFmpeg] Network deinitialized");
    }
} g_ffmpeg_init;

RTSPSourceNode::RTSPSourceNode() : ISourceNode("RTSPSource") {
    LOG_DEBUG_FMT("[RTSPSource] Constructor");
}

RTSPSourceNode::~RTSPSourceNode() {
    stop();
    LOG_DEBUG_FMT("[RTSPSource] Destructor");
}

void RTSPSourceNode::setUrl(const std::string& url) {
    url_ = url;
}

void RTSPSourceNode::setSourceId(const std::string& id) {
    source_id_ = id;
}

void RTSPSourceNode::setSkipFrames(int skip_frames) {
    skip_frames_ = std::max(1, skip_frames);
}

std::string RTSPSourceNode::getUrl() const {
    return url_;
}

bool RTSPSourceNode::configure(const std::string& node_id, const nlohmann::json& params) {
    const auto timeout = params.value("io_timeout_ms", int64_t{10000});
    const auto attempts = params.value("reconnect_attempts", int64_t{10});
    if (params.contains("recovery_interval_s") && !params["recovery_interval_s"].is_number_integer()) {
        LOG_ERROR("[RTSPSource] recovery_interval_s must be an integer");
        return false;
    }
    const auto recovery = params.value("recovery_interval_s", int64_t{0});
    if (recovery < 0 || recovery > 3600) {
        LOG_ERROR("[RTSPSource] Invalid recovery_interval_s");
        return false;
    }
    if (timeout < 500 || timeout > 300000 || attempts < -1 || attempts > 1000000) {
        LOG_ERROR("[RTSPSource] Invalid io_timeout_ms or reconnect_attempts");
        return false;
    }
    recovery_interval_s_ = static_cast<int>(recovery);
    io_timeout_us_ = timeout * 1000;
    reconnect_attempts_ = static_cast<int>(attempts);
    return ISourceNode::configure(node_id, params);
}

bool RTSPSourceNode::start() {
    if (running_) {
        LOG_WARN_FMT("[RTSPSource] Already running");
        return true;
    }

    if (url_.empty()) {
        LOG_ERROR_FMT("[RTSPSource] URL not set");
        return false;
    }

    // 清理上一轮残留线程（如重连失败自停后未 join 的 worker），
    // 否则对 joinable 的 std::thread 赋值会触发 std::terminate
    if (worker_.joinable()) {
        worker_.join();
    }

    // 自停路径不会关闭输入，重启前清理残留上下文防止泄漏
    closeInput();

    stop_requested_ = false;
    core::MetricsCollector::instance().setStreamState(pipelineId(), name_, "connecting");
    if (!openInput()) {
        if (!recovery_interval_s_) {
            core::MetricsCollector::instance().setStreamState(pipelineId(), name_, "failed");
            LOG_ERROR_FMT("[RTSPSource] Failed to open input");
            return false;
        }
        LOG_WARN_FMT("[RTSPSource] Input offline, recovery every {} seconds", recovery_interval_s_);
    }
    
    running_ = true;
    
    // 分配唯一的 stream_id
    static std::atomic<uint32_t> global_stream_id{0};
    my_stream_id_ = ++global_stream_id;
    
    worker_ = std::thread(&RTSPSourceNode::workerFunc, this);
    LOG_INFO_FMT("[RTSPSource] Started (stream_id={})", my_stream_id_);
    return true;
}


void RTSPSourceNode::stop() {
    bool was_running;
    {
        std::lock_guard<std::mutex> lock(retry_mutex_);
        stop_requested_ = true;
        was_running = running_.exchange(false);
    }
    retry_cv_.notify_all();
    // 由 FFmpeg 中断回调退出阻塞的读/重连，等 worker 退出再释放上下文。
    if (worker_.joinable()) worker_.join();

    closeInput();
    if (was_running) {
        LOG_INFO_FMT("[RTSPSource] Stopped (stream_id={})", my_stream_id_);
    }
}

void RTSPSourceNode::pushData(std::shared_ptr<core::BasePacket> /*packet*/) {
    // 源节点不接受输入
}

bool RTSPSourceNode::openInput() {
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "rtsp_transport", "tcp", 0);
    av_dict_set(&opts, "allowed_media_types", "video", 0);

    // FFmpeg 5 起 RTSP 的 socket 超时选项从 stimeout 改为 timeout。
#if LIBAVFORMAT_VERSION_MAJOR >= 59
    av_dict_set_int(&opts, "timeout", io_timeout_us_, 0);
#else
    av_dict_set_int(&opts, "stimeout", io_timeout_us_, 0);
#endif

    // 分配格式上下文
    fmt_ctx_ = avformat_alloc_context();
    if (!fmt_ctx_) {
        av_dict_free(&opts);
        LOG_ERROR_FMT("[RTSPSource] Failed to allocate format context");
        return false;
    }
    
    // 必须在 open 之前安装，底层协议在建立连接时会复制此回调。
    fmt_ctx_->interrupt_callback = {
        [](void* opaque) -> int {
            auto* self = static_cast<RTSPSourceNode*>(opaque);
            return self->stop_requested_.load() || av_gettime_relative() >= self->deadline_us_.load();
        },
        this
    };
    deadline_us_ = av_gettime_relative() + io_timeout_us_;
    // 设置格式上下文的标志
    fmt_ctx_->flags |= AVFMT_FLAG_NONBLOCK;  // 非阻塞模式
    
    LOG_INFO_FMT("[RTSPSource] Connecting to RTSP stream as client...");
    
    // 打开输入
    int ret = avformat_open_input(&fmt_ctx_, url_.c_str(), nullptr, &opts);
    av_dict_free(&opts);
    
    if (ret < 0) {
        char errbuf[256];
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[RTSPSource] Failed to open input: {} ({})", errbuf, ret);
        
        avformat_free_context(fmt_ctx_);
        fmt_ctx_ = nullptr;
        return false;
    }
    
    // 只探测解码所需参数，避免为估算帧率积压额外的 GOP。
    if (fmt_ctx_->iformat && std::string(fmt_ctx_->iformat->name) == "rtsp") {
        fmt_ctx_->fps_probe_size = 0;
    }
    deadline_us_ = av_gettime_relative() + io_timeout_us_;
    ret = avformat_find_stream_info(fmt_ctx_, nullptr);
    // FFmpeg 被中断时也可能返回已发现的轨道数，不能将超时误判为探测成功。
    if (stop_requested_ || av_gettime_relative() >= deadline_us_.load()) {
        if (!stop_requested_) LOG_WARN("[RTSPSource] Video probe timed out");
        closeInput();
        return false;
    }
    if (ret < 0) {
        char errbuf[256];
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[RTSPSource] Failed to find stream info: {} ({})", errbuf, ret);
        closeInput();
        return false;
    }
    
    // 打印详细的流信息
    LOG_INFO_FMT("[RTSPSource] Stream information:");
    LOG_INFO_FMT("[RTSPSource]   Format: {}", fmt_ctx_->iformat->name);
    LOG_INFO_FMT("[RTSPSource]   Duration: {} seconds", 
                 fmt_ctx_->duration / AV_TIME_BASE);
    LOG_INFO_FMT("[RTSPSource]   Number of streams: {}", fmt_ctx_->nb_streams);
    
    // 查找视频流
    video_stream_index_ = -1;
    for (unsigned int i = 0; i < fmt_ctx_->nb_streams; i++) {
        AVCodecParameters* codecpar = fmt_ctx_->streams[i]->codecpar;
        
        if (codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            video_stream_index_ = i;
            codec_id_ = codecpar->codec_id;
            width_ = codecpar->width;
            height_ = codecpar->height;

            extradata_.clear();
            if (codecpar->extradata && codecpar->extradata_size > 0) {
                extradata_.assign(codecpar->extradata, codecpar->extradata + codecpar->extradata_size);
                LOG_INFO_FMT("[RTSPSource]   Extradata: {} bytes", codecpar->extradata_size);
            }

            LOG_INFO_FMT("[RTSPSource] Video stream found:");
            LOG_INFO_FMT("[RTSPSource]   Index: {}", i);
            LOG_INFO_FMT("[RTSPSource]   Codec: {}", avcodec_get_name(codecpar->codec_id));
            LOG_INFO_FMT("[RTSPSource]   Resolution: {}x{}", codecpar->width, codecpar->height);
            
            AVRational& frame_rate = fmt_ctx_->streams[i]->avg_frame_rate;
            if (frame_rate.num > 0 && frame_rate.den > 0) {
                LOG_INFO_FMT("[RTSPSource]   Frame rate: {}/{} ≈ {:.2f} fps", 
                             frame_rate.num, frame_rate.den,
                             (double)frame_rate.num / frame_rate.den);
            }
            break;
        }
    }
    
    if (video_stream_index_ == -1) {
        LOG_ERROR_FMT("[RTSPSource] No video stream found");
        closeInput();
        return false;
    }
    
    LOG_INFO_FMT("[RTSPSource] Input opened successfully");
    return true;
}



void RTSPSourceNode::closeInput() {
    if (fmt_ctx_) {
        avformat_close_input(&fmt_ctx_);
        fmt_ctx_ = nullptr;
    }
    video_stream_index_ = -1;
}


void RTSPSourceNode::workerFunc() {
    const auto pid = pipelineId();
    auto& metrics = core::MetricsCollector::instance();
    ScopedLogContext log_ctx(pid, name_);
    LOG_INFO_FMT("[RTSPSource] Worker thread started (stream_id={})", my_stream_id_);
    
    AVPacket* pkt = av_packet_alloc();
    if (!pkt) {
        metrics.setStreamState(pid, name_, "failed");
        LOG_ERROR_FMT("[RTSPSource] Failed to allocate packet");
        running_ = false;
        return;
    }
    
    int64_t frame_count = 0;
    uint64_t connection_id = 1;
    uint64_t retries = 0;
    // 初次打开失败时直接进入低频恢复，首个关键帧到达后才重置重试预算。
    bool recovering = !fmt_ctx_;
    if (recovering) metrics.setStreamState(pid, name_, "recovering");
    bool waiting_key = true;
    int64_t max_pts_ms = 0;
    int64_t last_video_us = 0;
    int64_t pts_offset_ms = 0;
    bool have_offset = false;

    deadline_us_ = av_gettime_relative() + io_timeout_us_;
    while (running_) {
        if (!fmt_ctx_) {
            const bool exhausted = reconnect_attempts_ >= 0 &&
                                   retries >= static_cast<uint64_t>(reconnect_attempts_);
            if (exhausted && !recovery_interval_s_) {
                LOG_ERROR_FMT("[RTSPSource] Reconnect attempts exhausted ({})", retries);
                auto eos = std::make_shared<core::BasePacket>();
                eos->type = core::PacketType::STREAM_END;
                eos->stream_id = my_stream_id_;
                eos->source_id = source_id_;
                eos->timestamp_ms = utils::TimeUtil::currentTimeMs();
                broadcast(eos);
                running_ = false;
                break;
            }

            // 服务器可以接受连接却不返回有效视频。只有拿到关键帧才重置退避。
            if (exhausted && !recovering) {
                recovering = true;
                metrics.setStreamState(pid, name_, "recovering");
                LOG_WARN_FMT("[RTSPSource] Retry budget exhausted, recovery every {} seconds",
                             recovery_interval_s_);
            }
            const auto delay = detail::reconnectDelay(my_stream_id_, retries,
                                                       recovering ? recovery_interval_s_ : 0);
            {
                std::unique_lock<std::mutex> lock(retry_mutex_);
                if (retry_cv_.wait_for(lock, delay, [this] { return !running_; })) break;
            }
            ++retries;
            metrics.recordReconnect(pid, name_);
            LOG_INFO_FMT("[RTSPSource] Reconnecting (attempt {}, delay {} ms)", retries, delay.count());
            if (!openInput()) {
                metrics.setStreamState(pid, name_, recovering ? "recovering" : "reconnecting");
                continue;
            }
            ++connection_id;
            waiting_key = true;
            have_offset = false;
            deadline_us_ = av_gettime_relative() + io_timeout_us_;
        }

        const int ret = av_read_frame(fmt_ctx_, pkt);
        if (!running_) break;
        const auto now = av_gettime_relative();
        const bool timed_out = now >= deadline_us_.load();
        if (ret < 0 || timed_out) {
            if (ret == AVERROR(EAGAIN) && !timed_out) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            char errbuf[256];
            av_strerror(timed_out ? AVERROR(ETIMEDOUT) : ret, errbuf, sizeof(errbuf));
            metrics.setStreamState(pid, name_, recovering ? "recovering" : "reconnecting");
            LOG_WARN_FMT("[RTSPSource] Video interrupted: {}", errbuf);
            av_packet_unref(pkt);
            closeInput();
            continue;
        }

        const bool key = (pkt->flags & AV_PKT_FLAG_KEY) != 0;
        if (pkt->stream_index == video_stream_index_ && (pkt->flags & AV_PKT_FLAG_CORRUPT)) {
            waiting_key = true;
            av_packet_unref(pkt);
            continue;
        }
        if (pkt->stream_index != video_stream_index_ || pkt->size <= 0 || (waiting_key && !key)) {
            av_packet_unref(pkt);
            continue;
        }
        deadline_us_ = now + io_timeout_us_;
        if (waiting_key && retries) {
            LOG_INFO_FMT("[RTSPSource] Video resumed after {} attempts", retries);
        }
        if (waiting_key) metrics.setStreamState(pid, name_, "connected");
        waiting_key = false;
        recovering = false;
        retries = 0;

        auto raw = std::make_shared<core::RawVideoPacket>();
        raw->ingress_time = std::chrono::steady_clock::now();
        raw->stream_id = my_stream_id_;
        raw->source_id = source_id_;
        raw->connection_id = connection_id;
        raw->frame_id = ++frame_count;
        raw->decode_stride = skip_frames_;

        // 只在连接切换时平移 PTS，保留连接内 B 帧的显示顺序和断流间隔。
        const auto pts = pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts;
        const int64_t next_ms = last_video_us
            ? max_pts_ms + std::max<int64_t>(1, (now - last_video_us) / 1000) : 0;
        if (pts != AV_NOPTS_VALUE) {
            const auto time_base = fmt_ctx_->streams[video_stream_index_]->time_base;
            const auto pts_ms = av_rescale_q(pts, time_base, AV_TIME_BASE_Q) / 1000;
            if (!have_offset) {
                pts_offset_ms = last_video_us ? next_ms - pts_ms : 0;
                have_offset = true;
            }
            raw->timestamp_ms = pts_ms + pts_offset_ms;
        } else {
            raw->timestamp_ms = next_ms;
        }
        max_pts_ms = std::max(max_pts_ms, raw->timestamp_ms);
        last_video_us = now;

        raw->is_key_frame = key;
        raw->codec_id = codec_id_;
        raw->width = width_;
        raw->height = height_;
        raw->data.assign(pkt->data, pkt->data + pkt->size);
        raw->extradata = extradata_;
        av_packet_unref(pkt);
        broadcast(raw);
    }

    metrics.setStreamState(pid, name_, stop_requested_ ? "stopped" : "failed");
    av_packet_free(&pkt);
    LOG_INFO_FMT("[RTSPSource] Worker thread ended, total frames: {} (stream_id={})", 
                 frame_count, my_stream_id_);
}

// 工厂注册
REGISTER_NODE("rtsp_source", RTSPSourceNode)

} // namespace nodes
} // namespace ai_stream
