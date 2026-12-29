// src/nodes/sink/encoder_base.cpp
// 编码与封装编排实现：HAL 编码后端 + legacy avcodec 软编兜底
#include "encoder_base.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
#include <libavutil/frame.h>
#include <libswscale/swscale.h>
}

namespace ai_stream {
namespace nodes {

namespace {
bool cudaDriverAvailable() {
    void* handle = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!handle) handle = dlopen("libcuda.so", RTLD_LAZY);
    if (!handle) return false;
    dlclose(handle);
    return true;
}

// auto 在 x86 + NVIDIA 上应优先 NVENC；Jetson 仍走 nvv4l2。
// 找不到 nvenc 或打开失败时，调用方会继续回退 libx264。
const AVCodec* defaultH264Encoder() {
#if !defined(__aarch64__)
    if (cudaDriverAvailable()) {
        if (const AVCodec* nvenc = avcodec_find_encoder_by_name("h264_nvenc")) {
            return nvenc;
        }
    }
#endif
    return avcodec_find_encoder(AV_CODEC_ID_H264);
}
} // namespace

// ============================================================
// EncoderBase 实现
// ============================================================

EncoderBase::~EncoderBase() {
    close();
}

bool EncoderBase::init(const std::string& output_url,
                       const std::string& format_name,
                       int width, int height,
                       int bitrate,
                       const std::string& encoder_name) {
    packets_only_ = false;
    LOG_INFO_FMT("[EncoderBase] Initializing: format={}, {}x{}, {}kbps, encoder={}",
                 format_name, width, height, bitrate, encoder_name);

    if (!openCodec(width, height, bitrate, encoder_name)) {
        close();
        return false;
    }

    if (!startFile(output_url, format_name)) {
        LOG_ERROR("[EncoderBase] Failed to open output");
        close();
        return false;
    }

    LOG_INFO_FMT("[EncoderBase] Initialized successfully (encoder={})",
                 hal_encoder_ ? hal_encoder_->getName() : std::string("legacy avcodec"));
    return true;
}

bool EncoderBase::initPackets(int width, int height, int bitrate, const std::string& encoder_name) {
    if (!encoded_packet_callback_ || initialized_) return false;
    packets_only_ = true;
    if (!openCodec(width, height, bitrate, encoder_name)) {
        close();
        return false;
    }
    requestKeyframe();
    return true;
}

bool EncoderBase::openCodec(int width, int height, int bitrate,
                            const std::string& encoder_name) {
    width_ = width;
    height_ = height;
    configEncoderName_ = encoder_name;
    closed_ = false;
    flushed_ = false;
    legacy_codec_opened_ = false;
    file_pts_base_ = -1;

    if (!createCodecContext(width, height, bitrate, encoder_name)) {
        LOG_ERROR("[EncoderBase] Failed to create codec context");
        return false;
    }

    if (!openVideoCodec()) {
        LOG_ERROR("[EncoderBase] Failed to open video codec");
        return false;
    }

    // BGR 后端自行完成缩放和转换，无需再分配节点侧 YUV 帧及转换器。
    if (hal_encoder_ && hal_encoder_->acceptsBgrInput()) {
        initialized_ = true;
        return true;
    }

    // 分配帧（YUV420P，编码输入统一格式）
    av_frame_ = av_frame_alloc();
    if (!av_frame_) {
        LOG_ERROR("[EncoderBase] Failed to allocate frame");
        return false;
    }
    av_frame_->format = codec_ctx_->pix_fmt;
    av_frame_->width = width;
    av_frame_->height = height;
    int ret = av_frame_get_buffer(av_frame_, 0);
    if (ret < 0) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[EncoderBase] Failed to allocate frame buffer: {}", errbuf);
        return false;
    }

    // BGR24 -> YUV420P 色彩转换（节点侧统一由 BGR Mat 输入）
    sws_ctx_ = sws_getContext(
        width, height, AV_PIX_FMT_BGR24,
        width, height, codec_ctx_->pix_fmt,
        SWS_FAST_BILINEAR, nullptr, nullptr, nullptr
    );
    if (!sws_ctx_) {
        LOG_ERROR("[EncoderBase] Failed to create swscale context");
        return false;
    }

    initialized_ = true;
    return true;
}

bool EncoderBase::startFile(const std::string& output_url,
                            const std::string& format_name) {
    if (!initialized_ || !codec_ctx_ || packets_only_) {
        LOG_ERROR("[EncoderBase] Codec not initialized");
        return false;
    }

    // 若上一个文件仍未结束，先正常收尾，避免丢帧/文件损坏
    finishFile();

    if (!openOutput(output_url, format_name)) {
        LOG_ERROR("[EncoderBase] Failed to open output");
        return false;
    }

    if (!addStream()) {
        LOG_ERROR("[EncoderBase] Failed to add video stream");
        closeMuxer();
        return false;
    }

    if (!writeHeader()) {
        LOG_ERROR("[EncoderBase] Failed to write header");
        closeMuxer();
        return false;
    }

    file_open_ = true;
    flushed_ = false;
    file_pts_base_ = -1;
    // 复用编码器时，每个文件首帧强制关键帧，保证片段可独立解码
    requestKeyframe();
    return true;
}

void EncoderBase::requestKeyframe() {
    keyframe_requested_ = true;
    if (hal_encoder_) hal_encoder_->requestKeyframe();
}

void EncoderBase::finishFile() {
    if (!file_open_ && !fmt_ctx_) return;

    if (initialized_ && fmt_ctx_) {
        flush();
        // legacy 编码器在 drain 后需要复位，才能继续用于下一个文件
        if (legacy_codec_opened_ && codec_ctx_) {
            avcodec_flush_buffers(codec_ctx_);
        }
    }

    closeMuxer();
    file_open_ = false;
}

void EncoderBase::closeMuxer() {
    if (!fmt_ctx_) return;

    if (fmt_ctx_->pb && !(fmt_ctx_->flags & AVFMT_NOFILE)) {
        avio_flush(fmt_ctx_->pb);
        avio_closep(&fmt_ctx_->pb);
    }
    avformat_free_context(fmt_ctx_);
    fmt_ctx_ = nullptr;
    video_stream_ = nullptr;
}

bool EncoderBase::createCodecContext(int width, int height, int bitrate,
                                     const std::string& encoder_name) {
    // 编码上下文在此仅作封装载体（codecpar/time_base）；实际编码在 HAL。
    // legacy 路径复用该上下文执行 avcodec_open2。
    // 以下都是 HAL 后端名（而非 FFmpeg 编码器名），直接按 H264 处理，
    // 避免 avcodec_find_encoder_by_name 报 "not found" 误导日志：
    //   auto / horizon_h264 / mpp_h264 / nvv4l2_h264 / vaapi_h264 / h264_vpu ...
    const bool is_backend_name =
        encoder_name == "auto" ||
        encoder_name.find("mpp") != std::string::npos ||
        encoder_name.find("nvv4l2") != std::string::npos ||
        encoder_name.find("vaapi") != std::string::npos ||
        encoder_name.find("qsv") != std::string::npos ||
        encoder_name.find("dvpp") != std::string::npos ||
        encoder_name.find("ascend") != std::string::npos ||
        encoder_name.find("vpu") != std::string::npos ||
        encoder_name.find("hobot") != std::string::npos ||
        encoder_name.find("horizon") != std::string::npos ||
        encoder_name.find("sp264") != std::string::npos;
    if (!is_backend_name) {
        const AVCodec* codec = avcodec_find_encoder_by_name(encoder_name.c_str());
        if (!codec) {
            LOG_WARN_FMT("[EncoderBase] Encoder '{}' not found, trying default H264",
                         encoder_name);
            codec = avcodec_find_encoder(AV_CODEC_ID_H264);
        }
        if (!codec) {
            LOG_ERROR("[EncoderBase] No encoder found");
            return false;
        }
        video_codec_ = codec;
        codec_ctx_ = avcodec_alloc_context3(codec);
        codec_ctx_->codec_id = codec->id;
        LOG_INFO_FMT("[EncoderBase] Using encoder: {}", codec->name);
    } else {
        // HAL 后端（auto 或具体硬件名）：context 仅作封装载体，选默认 H264。
        // 同时记录 video_codec_，供 HAL 不可用时的 legacy 软编回退使用。
        const AVCodec* codec = defaultH264Encoder();
        if (!codec) {
            LOG_ERROR("[EncoderBase] No default H264 encoder available for HAL fallback");
            return false;
        }
        video_codec_ = codec;
        codec_ctx_ = avcodec_alloc_context3(codec);
        codec_ctx_->codec_id = AV_CODEC_ID_H264;
        LOG_INFO_FMT("[EncoderBase] HAL backend '{}' (muxer codec ctx = {})",
                     encoder_name, codec->name);
    }
    if (!codec_ctx_) {
        LOG_ERROR("[EncoderBase] Failed to allocate codec context");
        return false;
    }

    codec_ctx_->codec_type = AVMEDIA_TYPE_VIDEO;
    codec_ctx_->bit_rate = bitrate * 1000;
    codec_ctx_->width = width;
    codec_ctx_->height = height;
    codec_ctx_->time_base = (AVRational){1, 25};
    codec_ctx_->framerate = (AVRational){25, 1};
    codec_ctx_->gop_size = 12;
    codec_ctx_->max_b_frames = 2;
    codec_ctx_->pix_fmt = AV_PIX_FMT_YUV420P;
    // MP4/FLV 均要求序列头进入容器（extradata）；编码器可跨文件复用
    codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

    LOG_INFO_FMT("[EncoderBase] Codec context created: {}x{} @ {}kbps", width, height, bitrate);
    return true;
}

bool EncoderBase::addStream() {
    if (!fmt_ctx_ || !codec_ctx_) return false;

    video_stream_ = avformat_new_stream(fmt_ctx_, nullptr);
    if (!video_stream_) {
        LOG_ERROR("[EncoderBase] Failed to create stream");
        return false;
    }
    video_stream_->id = fmt_ctx_->nb_streams - 1;
    video_stream_->time_base = codec_ctx_->time_base;

    if (avcodec_parameters_from_context(video_stream_->codecpar, codec_ctx_) < 0) {
        LOG_ERROR("[EncoderBase] avcodec_parameters_from_context failed");
        return false;
    }

    LOG_INFO_FMT("[EncoderBase] Video stream added: {}x{} @ {}kbps", width_, height_,
                 static_cast<int>(codec_ctx_->bit_rate / 1000));
    return true;
}

bool EncoderBase::openVideoCodec() {
    // 1. 创建 HAL 编码后端
    // 2. 名称映射：mpp_h264 → mpp；nvenc/nvv4l2 → 优先 Jetson GStreamer nvv4l2
    //    硬编（本机可用），桌面平台该后端未注册会回退 legacy avcodec；其余 → ffmpeg 后端
    std::string backend = "auto";
    if (configEncoderName_.find("nvv4l2") != std::string::npos) {
        backend = "nvv4l2_h264";
    } else if (configEncoderName_.find("nvenc") != std::string::npos) {
#if defined(__aarch64__)
        // Jetson 优先 GStreamer nvv4l2
        backend = "nvv4l2_h264";
#else
        // x86：有 libcuda 时直接走 FFmpeg nvenc；没有则走平台 AUTO
        // （Ascend DVPP / Intel VAAPI），避免先探测 nvv4l2/nvenc 造成噪音。
        backend = cudaDriverAvailable() ? "ffmpeg_h264" : "auto";
#endif
    } else if (configEncoderName_.find("mpp") != std::string::npos) {
        backend = "mpp_h264";
    } else if (configEncoderName_.find("vaapi") != std::string::npos ||
               configEncoderName_.find("qsv") != std::string::npos ||
               configEncoderName_.find("intel") != std::string::npos) {
        backend = "vaapi_h264";
    } else if (configEncoderName_.find("dvpp") != std::string::npos ||
               configEncoderName_.find("ascend") != std::string::npos) {
        backend = "dvpp_h264";
    } else if (configEncoderName_.find("vpu") != std::string::npos ||
               configEncoderName_.find("hobot") != std::string::npos ||
               configEncoderName_.find("horizon") != std::string::npos ||
               configEncoderName_.find("sp264") != std::string::npos) {
        backend = "horizon_h264";
    } else if (configEncoderName_ != "auto") {
        backend = "ffmpeg_h264";
    }

    hal::VideoEncoderConfig cfg;
    cfg.width = width_;
    cfg.height = height_;
    cfg.bitrate_kbps = static_cast<int>(codec_ctx_->bit_rate / 1000);
    cfg.fps = codec_ctx_->time_base.den;
    cfg.gop = codec_ctx_->gop_size;
    cfg.codec_name = video_codec_ ? video_codec_->name : "libx264";
    // Jetson GStreamer 编码后端可直接吃 BGR，由 nvvidconv/VIC 做 BGR→NV12，
    // 省掉节点层每帧 CPU sws_scale + 三平面拼包。
    cfg.prefer_bgr_input = (backend == "nvv4l2_h264");

    auto try_hal = [&](const std::string& name) -> bool {
        auto enc = hal::VideoEncoderFactory::instance().create(name);
        if (!enc || !enc->isAvailable() || !enc->open(cfg)) {
            return false;
        }
        // 序列头交给封装载体（FLV/MP4 需要 AVCC extradata）
        size_t ed_size = 0;
        const uint8_t* ed = enc->getExtradata(ed_size);
        if (ed && ed_size > 0) {
            av_freep(&codec_ctx_->extradata);
            codec_ctx_->extradata = static_cast<uint8_t*>(
                av_mallocz(ed_size + AV_INPUT_BUFFER_PADDING_SIZE));
            memcpy(codec_ctx_->extradata, ed, ed_size);
            codec_ctx_->extradata_size = static_cast<int>(ed_size);
        }
        hal_encoder_ = std::move(enc);
        LOG_INFO_FMT("[EncoderBase] HAL encoder active: {}", hal_encoder_->getName());
        return true;
    };

    if (try_hal(backend)) {
        return true;
    }
    LOG_WARN_FMT("[EncoderBase] HAL encoder '{}' unavailable, falling back to legacy avcodec",
                 backend);
    hal_encoder_.reset();

    // 2. legacy：avcodec 软编直驱
    //    指定编码器打开失败时（如 Jetson 环境缺少 libnvidia-encode.so.1，
    //    导致 h264_nvenc 不可用），自动回退到 libx264 软编，避免管线启动失败。
    auto open_legacy = [this](const char* codec_name, int bitrate_bps) -> bool {
        const AVCodec* codec = avcodec_find_encoder_by_name(codec_name);
        if (!codec) {
            LOG_WARN_FMT("[EncoderBase] Encoder '{}' not found", codec_name);
            return false;
        }
        video_codec_ = codec;

        AVCodecContext* new_ctx = avcodec_alloc_context3(codec);
        if (!new_ctx) {
            LOG_ERROR_FMT("[EncoderBase] Failed to allocate codec context for '{}'", codec_name);
            return false;
        }
        avcodec_free_context(&codec_ctx_);
        codec_ctx_ = new_ctx;

        codec_ctx_->codec_type = AVMEDIA_TYPE_VIDEO;
        codec_ctx_->bit_rate = bitrate_bps;
        codec_ctx_->width = width_;
        codec_ctx_->height = height_;
        codec_ctx_->time_base = (AVRational){1, 25};
        codec_ctx_->framerate = (AVRational){25, 1};
        codec_ctx_->gop_size = 12;
        codec_ctx_->max_b_frames = 2;
        codec_ctx_->pix_fmt = AV_PIX_FMT_YUV420P;
        codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

        // NVENC 会话耗尽时会回退到 libx264。多路同时软编时默认 preset
        // （medium）会吃满 CPU，反过来拖垮其余硬编通道；直播兜底用
        // ultrafast + zerolatency，并限制每路线程数。
        if (strcmp(codec_name, "libx264") == 0) {
            av_opt_set(codec_ctx_->priv_data, "preset", "ultrafast", 0);
            av_opt_set(codec_ctx_->priv_data, "tune", "zerolatency", 0);
            codec_ctx_->max_b_frames = 0;
            codec_ctx_->gop_size = 25;
            codec_ctx_->thread_count = 2;
        }

        int ret = avcodec_open2(codec_ctx_, codec, nullptr);
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            LOG_ERROR_FMT("[EncoderBase] Failed to open codec '{}': {}", codec_name, errbuf);
            return false;
        }
        legacy_codec_opened_ = true;
        LOG_INFO_FMT("[EncoderBase] Legacy avcodec encoder active: {}", codec_name);
        return true;
    };

    if (!video_codec_) {
        LOG_ERROR("[EncoderBase] Codec not resolved");
        return false;
    }
    const int bitrate_bps = codec_ctx_->bit_rate;
    const bool wants_nvenc = configEncoderName_.find("nvenc") != std::string::npos;
    // 没有 libcuda 时直接跳过 legacy nvenc，避免无意义的 "Cannot load libcuda.so.1"
    if ((!wants_nvenc || cudaDriverAvailable()) &&
        open_legacy(video_codec_->name, bitrate_bps)) {
        return true;
    }
    if (strcmp(video_codec_->name, "libx264") == 0) {
        return false;
    }

    // 显式配置的是厂商硬编码（如 h264_nvenc），但本机没有对应硬件：
    // 先尝试平台 AUTO 硬件后端（Ascend DVPP / Intel VAAPI 等），再降级 libx264。
    // NVIDIA 机器上 legacy nvenc 通常已成功，不会走到这里。
    if (backend != "auto" && backend != "ffmpeg_h264") {
        LOG_INFO("[EncoderBase] Explicit hardware encoder unavailable, trying platform AUTO backend");
        if (try_hal("auto")) {
            LOG_INFO("[EncoderBase] Falling back to platform AUTO hardware encoder");
            return true;
        }
    }

    LOG_WARN_FMT("[EncoderBase] Encoder '{}' unavailable, falling back to libx264",
                 video_codec_->name);
    if (!open_legacy("libx264", bitrate_bps)) {
        return false;
    }
    return true;
}

bool EncoderBase::writeHeader() {
    if (!fmt_ctx_) {
        LOG_ERROR("[EncoderBase] Format context is null");
        return false;
    }
    av_dump_format(fmt_ctx_, 0, fmt_ctx_->url, 1);
    // mp4 输出加 faststart：把 moov 前置，浏览器 <video> 无需读文件尾即可播放
    // （配合 /evidence/file 的 HTTP Range，避免经代理时尾部定位失败导致黑屏）
    AVDictionary* hopts = nullptr;
    if (fmt_ctx_->oformat && fmt_ctx_->oformat->name && strcmp(fmt_ctx_->oformat->name, "mp4") == 0)
        av_dict_set(&hopts, "movflags", "faststart", 0);
    int ret = avformat_write_header(fmt_ctx_, &hopts);
    av_dict_free(&hopts);
    if (ret < 0) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[EncoderBase] Failed to write header: {} (ret={})", errbuf, ret);
        return false;
    }
    LOG_INFO("[EncoderBase] Header written successfully");
    return true;
}

bool EncoderBase::encodeFrame(const uint8_t* data, int width, int height,
                              int step, int64_t pts, int64_t timestamp_ms) {
    if (!data) {
        LOG_ERROR("[EncoderBase] Invalid input data");
        return false;
    }
    if (width <= 0 || height <= 0 || step / 3 < width) {
        LOG_ERROR("[EncoderBase] Invalid input size");
        return false;
    }
    if (!initialized_ || (!file_open_ && !packets_only_)) {
        LOG_ERROR("[EncoderBase] Not initialized");
        return false;
    }
    if (encoded_packet_callback_) {
        // 后端丢帧或重写时间戳时也要限制历史长度。
        constexpr size_t kMaxPendingTimestamps = 128;
        if (tap_timestamps_.size() >= kMaxPendingTimestamps) tap_timestamps_.pop_front();
        tap_timestamps_.emplace_back(pts, timestamp_ms);
    }
    return hal_encoder_ ? encodeViaHal(data, width, height, step, pts)
                        : encodeLegacy(data, width, height, step, pts);
}

void EncoderBase::emitEncodedTap(const uint8_t* data, size_t size,
                                 int64_t pts, int64_t dts, bool keyframe,
                                 int tb_num, int tb_den) {
    if (!encoded_packet_callback_ || !data || size == 0) return;

    core::EncodedFramePacket tapped;
    tapped.data.assign(data, data + size);
    tapped.pts = pts;
    tapped.dts = dts;
    tapped.keyframe = keyframe;
    tapped.codec_id = codec_ctx_ ? static_cast<int>(codec_ctx_->codec_id) : 0;
    tapped.width = width_;
    tapped.height = height_;
    tapped.time_base_num = tb_num > 0 ? tb_num : 1;
    tapped.time_base_den = tb_den > 0 ? tb_den : 25;
    if (!tap_timestamps_.empty()) {
        const auto match = std::find_if(tap_timestamps_.begin(), tap_timestamps_.end(),
            [pts](const auto& entry) { return entry.first == pts; });
        if (match != tap_timestamps_.end()) {
            tapped.timestamp_ms = match->second;
            tap_timestamps_.erase(match);
        } else {
            tapped.timestamp_ms = tap_timestamps_.back().second;
        }
    }

    size_t ed_size = 0;
    const uint8_t* ed = hal_encoder_ ? hal_encoder_->getExtradata(ed_size) : nullptr;
    if (ed && ed_size > 0) {
        tapped.extradata.assign(ed, ed + ed_size);
    } else if (codec_ctx_ && codec_ctx_->extradata && codec_ctx_->extradata_size > 0) {
        tapped.extradata.assign(codec_ctx_->extradata,
                                codec_ctx_->extradata + codec_ctx_->extradata_size);
    }

    encoded_packet_callback_(std::move(tapped));
}

SwsContext* EncoderBase::swsForInput(int width, int height) {
    if (width == width_ && height == height_) {
        return sws_ctx_;
    }
    if (scale_sws_ctx_ && width == scale_src_width_ && height == scale_src_height_) {
        return scale_sws_ctx_;
    }
    if (scale_sws_ctx_) {
        sws_freeContext(scale_sws_ctx_);
        scale_sws_ctx_ = nullptr;
    }
    scale_sws_ctx_ = sws_getContext(
        width, height, AV_PIX_FMT_BGR24,
        width_, height_, codec_ctx_->pix_fmt,
        SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
    if (!scale_sws_ctx_) {
        LOG_ERROR_FMT("[EncoderBase] Failed to create scaler {}x{} -> {}x{}",
                      width, height, width_, height_);
        scale_src_width_ = scale_src_height_ = 0;
        return nullptr;
    }
    scale_src_width_ = width;
    scale_src_height_ = height;
    LOG_INFO_FMT("[EncoderBase] Input size {}x{} differs from output {}x{}, scaling enabled",
                 width, height, width_, height_);
    return scale_sws_ctx_;
}

bool EncoderBase::encodeViaHal(const uint8_t* data, int width, int height,
                               int step, int64_t pts) {
    std::vector<hal::EncodedPacket> packets;
    if (hal_encoder_->acceptsBgrInput()) {
        return hal_encoder_->encodeBgr(data, width, height, step, pts, packets)
            && muxPackets(packets, pts);
    }

    if (av_frame_make_writable(av_frame_) < 0) {
        LOG_ERROR("[EncoderBase] av_frame_make_writable failed");
        return false;
    }
    SwsContext* sws = swsForInput(width, height);
    if (!sws) return false;
    const uint8_t* src_data[4] = {data};
    const int src_linesize[4] = {step};
    if (sws_scale(sws, src_data, src_linesize, 0, height,
                  av_frame_->data, av_frame_->linesize) != height_) return false;

    // 三平面 → 连续 YUV420P
    const int w = av_frame_->width;
    const int h = av_frame_->height;
    packed_yuv_.resize(static_cast<size_t>(w) * h * 3 / 2);
    uint8_t* dst_y = packed_yuv_.data();
    uint8_t* dst_u = dst_y + static_cast<size_t>(w) * h;
    uint8_t* dst_v = dst_u + static_cast<size_t>(w) * h / 4;
    for (int y = 0; y < h; ++y) {
        memcpy(dst_y + static_cast<size_t>(y) * w,
               av_frame_->data[0] + static_cast<size_t>(y) * av_frame_->linesize[0], w);
    }
    for (int y = 0; y < h / 2; ++y) {
        memcpy(dst_u + static_cast<size_t>(y) * (w / 2),
               av_frame_->data[1] + static_cast<size_t>(y) * av_frame_->linesize[1], w / 2);
        memcpy(dst_v + static_cast<size_t>(y) * (w / 2),
               av_frame_->data[2] + static_cast<size_t>(y) * av_frame_->linesize[2], w / 2);
    }

    if (!hal_encoder_->encode(packed_yuv_.data(), packed_yuv_.size(), pts, packets)) {
        LOG_ERROR("[EncoderBase] HAL encode failed");
        return false;
    }
    return muxPackets(packets, pts);
}

bool EncoderBase::encodeLegacy(const uint8_t* data, int width, int height,
                               int step, int64_t pts) {
    if (av_frame_make_writable(av_frame_) < 0) {
        LOG_ERROR("[EncoderBase] av_frame_make_writable failed");
        return false;
    }
    SwsContext* sws = swsForInput(width, height);
    if (!sws) return false;
    const uint8_t* src_data[4] = {data};
    const int src_linesize[4] = {step};
    if (sws_scale(sws, src_data, src_linesize, 0, height,
                  av_frame_->data, av_frame_->linesize) != height_) return false;
    av_frame_->pts = pts;
    // 复用编码器时，每个证据文件的第一帧强制 I 帧
    av_frame_->pict_type = keyframe_requested_.exchange(false)
        ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;

    int ret = avcodec_send_frame(codec_ctx_, av_frame_);
    if (ret < 0 && ret != AVERROR(EAGAIN)) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[EncoderBase] Failed to send frame: {}", errbuf);
        return false;
    }

    AVPacket* pkt = av_packet_alloc();
    if (!pkt) {
        LOG_ERROR("[EncoderBase] Failed to allocate packet");
        return false;
    }
    while (ret >= 0) {
        ret = avcodec_receive_packet(codec_ctx_, pkt);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            LOG_ERROR_FMT("[EncoderBase] Failed to receive packet: {}", errbuf);
            av_packet_free(&pkt);
            return false;
        }
        emitEncodedTap(pkt->data, static_cast<size_t>(pkt->size),
                       pkt->pts, pkt->dts,
                       (pkt->flags & AV_PKT_FLAG_KEY) != 0,
                       codec_ctx_->time_base.num, codec_ctx_->time_base.den);
        if (packets_only_) {
            av_packet_unref(pkt);
            continue;
        }
        // 复用编码器时输入 PTS 持续递增；封装层按文件归零，避免片段 start_time 很大
        if (file_pts_base_ < 0) {
            file_pts_base_ = (pkt->dts != AV_NOPTS_VALUE) ? pkt->dts : pkt->pts;
        }
        if (pkt->pts != AV_NOPTS_VALUE) pkt->pts -= file_pts_base_;
        if (pkt->dts != AV_NOPTS_VALUE) pkt->dts -= file_pts_base_;
        av_packet_rescale_ts(pkt, codec_ctx_->time_base, video_stream_->time_base);
        pkt->stream_index = video_stream_->index;
        ret = av_interleaved_write_frame(fmt_ctx_, pkt);
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            LOG_ERROR_FMT("[EncoderBase] Failed to write frame: {}", errbuf);
            av_packet_unref(pkt);
            av_packet_free(&pkt);
            return false;
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    return true;
}

bool EncoderBase::muxPackets(const std::vector<hal::EncodedPacket>& packets, int64_t /*pts*/) {
    for (const auto& p : packets) {
        emitEncodedTap(p.data, p.size, p.pts, p.dts, p.keyframe,
                       codec_ctx_->time_base.num, codec_ctx_->time_base.den);
        if (packets_only_) continue;
        AVPacket* pkt = av_packet_alloc();
        if (!pkt) return false;
        if (av_new_packet(pkt, static_cast<int>(p.size)) < 0) {
            av_packet_free(&pkt);
            return false;
        }
        memcpy(pkt->data, p.data, p.size);
        pkt->pts = p.pts;
        pkt->dts = p.dts;
        if (p.keyframe) pkt->flags |= AV_PKT_FLAG_KEY;
        // 文件内时间戳归零（编码器本身仍使用全局递增 PTS）
        if (file_pts_base_ < 0) {
            file_pts_base_ = (p.dts != AV_NOPTS_VALUE) ? p.dts : p.pts;
        }
        if (pkt->pts != AV_NOPTS_VALUE) pkt->pts -= file_pts_base_;
        if (pkt->dts != AV_NOPTS_VALUE) pkt->dts -= file_pts_base_;
        av_packet_rescale_ts(pkt, codec_ctx_->time_base, video_stream_->time_base);
        pkt->stream_index = video_stream_->index;

        int ret = av_interleaved_write_frame(fmt_ctx_, pkt);
        av_packet_free(&pkt);
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            LOG_ERROR_FMT("[EncoderBase] Failed to write frame: {}", errbuf);
            return false;
        }
    }
    return true;
}

void EncoderBase::flush() {
    if (!initialized_ || (!fmt_ctx_ && !packets_only_) || flushed_.exchange(true)) return;

    LOG_INFO("[EncoderBase] Flushing encoder...");

    // legacy avcodec 路径需要 drain
    if (legacy_codec_opened_ && codec_ctx_) {
        int ret = avcodec_send_frame(codec_ctx_, nullptr);
        if (ret < 0 && ret != AVERROR_EOF) {
            LOG_WARN_FMT("[EncoderBase] Failed to send frame: {}", ret);
        }
        AVPacket* pkt = av_packet_alloc();
        if (pkt) {
            while (true) {
                ret = avcodec_receive_packet(codec_ctx_, pkt);
                if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF || ret < 0) break;
                emitEncodedTap(pkt->data, static_cast<size_t>(pkt->size),
                               pkt->pts, pkt->dts,
                               (pkt->flags & AV_PKT_FLAG_KEY) != 0,
                               codec_ctx_->time_base.num, codec_ctx_->time_base.den);
                if (packets_only_) {
                    av_packet_unref(pkt);
                    continue;
                }
                if (file_pts_base_ < 0) {
                    file_pts_base_ = (pkt->dts != AV_NOPTS_VALUE) ? pkt->dts : pkt->pts;
                }
                if (pkt->pts != AV_NOPTS_VALUE) pkt->pts -= file_pts_base_;
                if (pkt->dts != AV_NOPTS_VALUE) pkt->dts -= file_pts_base_;
                av_packet_rescale_ts(pkt, codec_ctx_->time_base, video_stream_->time_base);
                pkt->stream_index = video_stream_->index;
                av_interleaved_write_frame(fmt_ctx_, pkt);
                av_packet_unref(pkt);
            }
            av_packet_free(&pkt);
        }
    }

    // HAL 后端刷出内部缓冲（不关闭编码器，允许复用）
    if (hal_encoder_) {
        std::vector<hal::EncodedPacket> packets;
        if (!hal_encoder_->flush(packets)) {
            LOG_ERROR("[EncoderBase] Failed to drain HAL encoder");
        }
        if (!packets.empty() && !muxPackets(packets, next_pts_)) {
            LOG_ERROR("[EncoderBase] Failed to mux final packets");
        }
    }
    tap_timestamps_.clear();

    if (fmt_ctx_ && fmt_ctx_->pb) {
        int ret = av_write_trailer(fmt_ctx_);
        if (ret < 0) {
            LOG_WARN_FMT("[EncoderBase] Failed to write trailer: {}", ret);
        }
    }
    LOG_INFO("[EncoderBase] Flush complete");
}

void EncoderBase::close() {
    if (closed_.exchange(true)) return;

    if (initialized_) {
        flush();
        initialized_ = false;
    }

    // legacy 路径确保编码器输出已读完
    if (legacy_codec_opened_ && codec_ctx_) {
        int ret;
        AVPacket* pkt = av_packet_alloc();
        if (pkt) {
            while ((ret = avcodec_receive_packet(codec_ctx_, pkt)) >= 0) {
                av_packet_unref(pkt);
            }
            av_packet_free(&pkt);
        }
    }

    if (scale_sws_ctx_) {
        sws_freeContext(scale_sws_ctx_);
        scale_sws_ctx_ = nullptr;
    }
    if (sws_ctx_) {
        sws_freeContext(sws_ctx_);
        sws_ctx_ = nullptr;
    }
    std::vector<uint8_t>().swap(packed_yuv_);
    if (av_frame_) {
        av_frame_free(&av_frame_);
    }
    if (hal_encoder_) {
        hal_encoder_->close();
        hal_encoder_.reset();
    }
    if (codec_ctx_) {
        avcodec_free_context(&codec_ctx_);
    }
    closeMuxer();
    file_open_ = false;
    legacy_codec_opened_ = false;
    LOG_INFO("[EncoderBase] Closed");
}

// ============================================================
// FileEncoder 实现
// ============================================================

bool FileEncoder::openOutput(const std::string& url, const std::string& format_name) {
    int ret = avformat_alloc_output_context2(&fmt_ctx_, nullptr, "mp4", url.c_str());
    if (ret < 0 || !fmt_ctx_) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[FileEncoder] Failed to allocate output context: {} (ret={})", errbuf, ret);
        return false;
    }
    if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
        ret = avio_open(&fmt_ctx_->pb, url.c_str(), AVIO_FLAG_WRITE);
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            LOG_ERROR_FMT("[FileEncoder] Failed to open output file: {} (ret={})", errbuf, ret);
            avformat_free_context(fmt_ctx_);
            fmt_ctx_ = nullptr;
            return false;
        }
    }
    LOG_INFO_FMT("[FileEncoder] Output opened: {}", url);
    return true;
}

// ============================================================
// RTMPEncoder 实现
// ============================================================

bool RTMPEncoder::openOutput(const std::string& url, const std::string& format_name) {
    int ret = avformat_alloc_output_context2(&fmt_ctx_, nullptr, "flv", url.c_str());
    if (ret < 0 || !fmt_ctx_) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        LOG_ERROR_FMT("[RTMPEncoder] Failed to allocate output context: {} (ret={})", errbuf, ret);
        return false;
    }
    if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
        ret = avio_open(&fmt_ctx_->pb, url.c_str(), AVIO_FLAG_WRITE);
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            LOG_ERROR_FMT("[RTMPEncoder] Failed to open output: {} (ret={})", errbuf, ret);
            avformat_free_context(fmt_ctx_);
            fmt_ctx_ = nullptr;
            return false;
        }
    }
    LOG_INFO_FMT("[RTMPEncoder] Output opened: {}", url);
    return true;
}

} // namespace nodes
} // namespace ai_stream
