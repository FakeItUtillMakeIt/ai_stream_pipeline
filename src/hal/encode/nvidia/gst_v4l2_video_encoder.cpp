// src/hal/encode/nvidia/gst_v4l2_video_encoder.cpp
// Jetson GStreamer nvv4l2 硬件 H.264 编码后端实现。
#include "gst_v4l2_video_encoder.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "ai_stream/hal/i_video_encoder.h"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>

#include <opencv2/imgproc.hpp>
#include <cstring>
#include <mutex>
#include <utility>

namespace ai_stream {
namespace hal {

namespace {
std::once_flag g_gst_init_flag;
void ensureGstInit() {
    std::call_once(g_gst_init_flag, []() { gst_init(nullptr, nullptr); });
}
} // namespace

namespace {
bool extractCodecDataFromCaps(GstCaps* caps, std::vector<uint8_t>& extradata) {
    if (!caps || gst_caps_is_empty(caps)) return false;
    const GstStructure* s = gst_caps_get_structure(caps, 0);
    if (!s) return false;
    const GValue* value = gst_structure_get_value(s, "codec_data");
    if (!value || !GST_VALUE_HOLDS_BUFFER(value)) return false;
    GstBuffer* codec_buffer = gst_value_get_buffer(value);
    if (!codec_buffer) return false;

    const gsize size = gst_buffer_get_size(codec_buffer);
    if (size < 7) return false;

    std::vector<uint8_t> data(size);
    if (gst_buffer_extract(codec_buffer, 0, data.data(), size) != size) return false;
    if (data[0] != 1) return false; // AVCDecoderConfigurationRecord

    extradata = std::move(data);
    return true;
}
} // namespace

GstV4l2VideoEncoder::GstV4l2VideoEncoder() {
    LOG_DEBUG("[GstV4l2VideoEncoder] Constructor");
}

GstV4l2VideoEncoder::~GstV4l2VideoEncoder() {
    close();
    LOG_DEBUG("[GstV4l2VideoEncoder] Destroyed");
}

bool GstV4l2VideoEncoder::isAvailable() const {
    ensureGstInit();
    return gst_element_factory_find("nvv4l2h264enc") != nullptr &&
           gst_element_factory_find("nvvidconv") != nullptr;
}

bool GstV4l2VideoEncoder::buildPipeline() {
    GstElement* conv = gst_element_factory_make("nvvidconv", "conv");
    GstElement* conv_caps_filter = gst_element_factory_make("capsfilter", "conv_caps");
    GstElement* enc = gst_element_factory_make("nvv4l2h264enc", "enc");
    GstElement* parse = gst_element_factory_make("h264parse", "parse");
    appsrc_ = gst_element_factory_make("appsrc", "src");
    appsink_ = gst_element_factory_make("appsink", "sink");
    if (!conv || !conv_caps_filter || !enc || !parse || !appsrc_ || !appsink_) {
        LOG_ERROR("[GstV4l2VideoEncoder] Failed to create pipeline elements");
        return false;
    }
    app_src_ = GST_APP_SRC(appsrc_);
    app_sink_ = GST_APP_SINK(appsink_);

    pipeline_ = gst_pipeline_new("nvv4l2enc-pipeline");

    // appsrc 输入：BGR24（bgr_input_）或 packed I420（YUV420P）。
    // BGR 模式下 nvvidconv 直接在 VIC/GPU 内完成 BGR→NV12，节点层不再跑 sws。
    char caps_str[256];
    snprintf(caps_str, sizeof(caps_str),
             "video/x-raw, format=(string)%s, width=(int)%d, height=(int)%d, "
             "framerate=(fraction)%d/1",
             bgr_input_ ? "BGR" : "I420", width_, height_, fps_);
    GstCaps* src_caps = gst_caps_from_string(caps_str);
    g_object_set(G_OBJECT(appsrc_), "caps", src_caps, "format", GST_FORMAT_TIME,
                 "is-live", FALSE, "max-bytes", (guint64)-1, nullptr);
    gst_caps_unref(src_caps);

    // nvvidconv → NVMM NV12（编码器要求 NVMM 内存）。
    // nvvidconv 没有 src-caps 属性，必须用 capsfilter 显式要求 NVMM 输出，
    // 否则默认输出系统内存，nvv4l2h264enc 会因 caps 协商失败（HAL encode failed）。
    char conv_caps_str[256];
    snprintf(conv_caps_str, sizeof(conv_caps_str),
             "video/x-raw(memory:NVMM), format=(string)NV12, width=(int)%d, height=(int)%d",
             width_, height_);
    GstCaps* conv_caps = gst_caps_from_string(conv_caps_str);
    g_object_set(G_OBJECT(conv_caps_filter), "caps", conv_caps, nullptr);
    gst_caps_unref(conv_caps);

    // VIC 不支持 RGB/BGR→YUV（nvbufsurftransform 会直接报错），BGR 直入时
    // 让 nvvidconv 走 GPU 计算单元；I420 仍用 VIC，功耗更低。
    if (bgr_input_) {
        g_object_set(G_OBJECT(conv), "compute-hw", 1, nullptr);
    }

    g_object_set(G_OBJECT(enc),
                 "bitrate", static_cast<guint>(bitrate_ * 1000),
                 "insert-sps-pps", TRUE,
                 nullptr);


    // MP4 所需的 H.264 AVC 表示：length-prefixed AU。
    // h264parse 会把 SPS/PPS 组成 AVCDecoderConfigurationRecord，放在
    // negotiated caps 的 codec_data 中，业务层直接读取该字段。
    GstCaps* sink_caps = gst_caps_from_string(
        "video/x-h264, stream-format=(string)avc, alignment=(string)au");
    g_object_set(G_OBJECT(appsink_), "caps", sink_caps, "sync", FALSE,
                 "max-buffers", 8, "drop", FALSE, nullptr);
    gst_caps_unref(sink_caps);

    gst_bin_add_many(GST_BIN(pipeline_), appsrc_, conv, conv_caps_filter, enc, parse,
                     appsink_, nullptr);
    if (!gst_element_link_many(appsrc_, conv, conv_caps_filter, enc, parse,
                               appsink_, nullptr)) {
        LOG_ERROR("[GstV4l2VideoEncoder] Failed to link pipeline");
        return false;
    }

    GstStateChangeReturn state_ret =
        gst_element_set_state(pipeline_, GST_STATE_PLAYING);
    if (state_ret == GST_STATE_CHANGE_FAILURE) {
        LOG_ERROR("[GstV4l2VideoEncoder] Failed to start pipeline");
        return false;
    }

    // V4L2 M2M 编码器在推入首帧前不会完成 READY→PLAYING 切换。
    // 推一帧黑帧驱动状态机，否则 gst_element_get_state 会一直停在 READY。
    {
        const size_t bytes = static_cast<size_t>(width_) * height_ * 3 /
                             (bgr_input_ ? 1 : 2);
        GstBuffer* seed = gst_buffer_new_allocate(nullptr, bytes, nullptr);
        GstMapInfo seed_map;
        gst_buffer_map(seed, &seed_map, GST_MAP_WRITE);
        std::memset(seed_map.data, 0, seed_map.size);
        gst_buffer_unmap(seed, &seed_map);
        GST_BUFFER_PTS(seed) = 0;
        gst_app_src_push_buffer(app_src_, seed);
    }

    GstState current_state = GST_STATE_NULL;
    GstState pending_state = GST_STATE_VOID_PENDING;
    state_ret = gst_element_get_state(pipeline_, &current_state, &pending_state,
                                      2 * GST_SECOND);
    if (state_ret == GST_STATE_CHANGE_FAILURE || current_state != GST_STATE_PLAYING) {
        LOG_ERROR_FMT("[GstV4l2VideoEncoder] Pipeline did not reach PLAYING, state={}",
                      gst_element_state_get_name(current_state));
        return false;
    }
    enc_ = enc;
    return true;
}

bool GstV4l2VideoEncoder::open(const VideoEncoderConfig& config) {
    ensureGstInit();
    bgr_input_ = config.prefer_bgr_input;
    width_ = config.width;
    height_ = config.height;
    fps_ = config.fps > 0 ? config.fps : 25;
    bitrate_ = config.bitrate_kbps;
    if (width_ <= 0 || height_ <= 0) {
        LOG_ERROR("[GstV4l2VideoEncoder] Invalid dimensions");
        return false;
    }
    if (!buildPipeline()) {
        // BGR 直入依赖 nvvidconv 的 BGR→NVMM 协商；个别 L4T/GStreamer 版本
        // 不支持时自动退回 I420 输入（节点层 sws），保证证据/推流仍可用。
        if (bgr_input_) {
            LOG_WARN("[GstV4l2VideoEncoder] BGR input pipeline failed, "
                     "falling back to I420 input");
            close();
            bgr_input_ = false;
            if (!buildPipeline()) {
                return false;
            }
        } else {
            return false;
        }
    }
    opened_ = true;
    next_pts_ = 0;
    last_pts_ = -1;

    // 预热：编码若干黑帧，让 h264parse 完成 codec_data 协商。
    const size_t frame_bytes = static_cast<size_t>(width_) * height_ * 3 /
                               (bgr_input_ ? 1 : 2);
    std::vector<uint8_t> black(frame_bytes, 0);
    std::vector<EncodedPacket> tmp;
    for (int i = 0; i < 10 && extradata_.empty(); ++i) {
        const bool ok = bgr_input_
                            ? encodeBgr(black.data(), width_, height_, width_ * 3, i, tmp)
                            : encode(black.data(), black.size(), i, tmp);
        if (!ok) {
            LOG_WARN_FMT("[GstV4l2VideoEncoder] Warmup encode failed at frame {}", i);
        }
        tmp.clear();
        pullPackets(tmp, 200);
        tmp.clear();
    }
    if (extradata_.empty()) {
        LOG_ERROR("[GstV4l2VideoEncoder] Failed to obtain h264parse codec_data during warmup");
        close();
        return false;
    }

    // drain：预热循环可能在 extradata 拿到后立即退出，pipeline 里仍残留
    // seed 帧和早期黑帧的编码输出。推几帧 dummy + 长超时拉取，确保 encoder
    // 内部缓冲排空，避免真实画面的前几帧被黑帧"顶掉"。
    for (int i = 0; i < 5; ++i) {
        if (bgr_input_) {
            encodeBgr(black.data(), width_, height_, width_ * 3, 10 + i, tmp);
        } else {
            encode(black.data(), black.size(), 10 + i, tmp);
        }
        tmp.clear();
    }
    pullPackets(tmp, 300);
    tmp.clear();
    last_pts_ = -1;

    LOG_INFO_FMT("[GstV4l2VideoEncoder] Opened: {}x{} @ {}kbps {}fps", width_, height_,
                 bitrate_, fps_);
    return true;
}

bool GstV4l2VideoEncoder::encode(const uint8_t* yuv420p, size_t size, int64_t pts,
                                 std::vector<EncodedPacket>& packets) {
    if (!opened_) {
        return false;
    }
    const size_t expect = static_cast<size_t>(width_) * height_ * 3 / 2;
    if (size < expect || !yuv420p) {
        LOG_ERROR("[GstV4l2VideoEncoder] Invalid YUV420P input size");
        return false;
    }

    GstBuffer* buf = gst_buffer_new_allocate(nullptr, size, nullptr);
    GstMapInfo map;
    gst_buffer_map(buf, &map, GST_MAP_WRITE);
    std::memcpy(map.data, yuv420p, size);
    gst_buffer_unmap(buf, &map);

    const guint64 dur = GST_SECOND / fps_;
    GST_BUFFER_PTS(buf) = static_cast<guint64>(pts) * dur;
    GST_BUFFER_DURATION(buf) = dur;

    if (gst_app_src_push_buffer(app_src_, buf) != GST_FLOW_OK) {
        LOG_WARN("[GstV4l2VideoEncoder] appsrc push failed");
        return false;
    }

    // 非阻塞拉取：编码器本身是流水线，单帧输出可能滞后一帧；
    // 不能每帧阻塞 30ms（720p25 预算只有 40ms），否则 sink 队列很快涨满丢帧。
    return pullPackets(packets, 1);
}

bool GstV4l2VideoEncoder::encodeBgr(const uint8_t* bgr, int width, int height,
                                    int step, int64_t pts,
                                    std::vector<EncodedPacket>& packets) {
    if (!opened_ || !bgr_input_ || !bgr || width <= 0 || height <= 0 || step / 3 < width) {
        return false;
    }
    // appsrc 已协商为 BGR，缩放时也必须保留该格式。
    cv::Mat resized;
    if (width != width_ || height != height_) {
        cv::Mat src(height, width, CV_8UC3, const_cast<uint8_t*>(bgr), step);
        cv::resize(src, resized, cv::Size(width_, height_));
        bgr = resized.data;
        width = width_;
        height = height_;
        step = static_cast<int>(resized.step);
    }

    // GStreamer 的 BGR caps 按 width*3 的紧凑 stride 解析缓冲区，
    // 源 step 更大时必须逐行拷成连续布局，不能保留行间 padding。
    const size_t row_bytes = static_cast<size_t>(width) * 3;
    const size_t data_size = row_bytes * height;
    GstBuffer* buf = gst_buffer_new_allocate(nullptr, data_size, nullptr);
    if (!buf) return false;
    GstMapInfo map;
    if (!gst_buffer_map(buf, &map, GST_MAP_WRITE)) {
        gst_buffer_unref(buf);
        return false;
    }
    if (static_cast<size_t>(step) == row_bytes) {
        std::memcpy(map.data, bgr, data_size);
    } else {
        for (int y = 0; y < height; ++y) {
            std::memcpy(map.data + static_cast<size_t>(y) * row_bytes,
                        bgr + static_cast<size_t>(y) * step, row_bytes);
        }
    }
    gst_buffer_unmap(buf, &map);

    const guint64 dur = GST_SECOND / fps_;
    GST_BUFFER_PTS(buf) = static_cast<guint64>(pts) * dur;
    GST_BUFFER_DURATION(buf) = dur;

    if (gst_app_src_push_buffer(app_src_, buf) != GST_FLOW_OK) {
        LOG_WARN("[GstV4l2VideoEncoder] appsrc push failed (BGR)");
        return false;
    }

    // 与 encode() 一致：非阻塞拉包，允许滞后一帧
    return pullPackets(packets, 1);
}

bool GstV4l2VideoEncoder::pullPackets(std::vector<EncodedPacket>& packets, int64_t timeout_ms) {
    out_buffers_.clear();
    for (;;) {
        GstSample* sample =
            gst_app_sink_try_pull_sample(app_sink_, timeout_ms * GST_MSECOND);
        if (!sample) break;

        // codec_data 在 sample caps 中，不在 H.264 payload 中。
        if (extradata_.empty()) {
            GstCaps* caps = gst_sample_get_caps(sample);
            if (extractCodecDataFromCaps(caps, extradata_)) {
                LOG_INFO_FMT(
                    "[GstV4l2VideoEncoder] Captured AVCC codec_data ({} bytes)",
                    extradata_.size());
                if (caps) {
                    gchar* caps_str = gst_caps_to_string(caps);
                    if (caps_str) {
                        LOG_DEBUG_FMT(
                            "[GstV4l2VideoEncoder] negotiated caps: {}", caps_str);
                        g_free(caps_str);
                    }
                }
            }
        }

        GstBuffer* buf = gst_sample_get_buffer(sample);
        if (!buf) {
            gst_sample_unref(sample);
            continue;
        }

        GstMapInfo map;
        if (!gst_buffer_map(buf, &map, GST_MAP_READ)) {
            gst_sample_unref(sample);
            continue;
        }

        // 在 unmap 前读取元数据；不要在 unmap 后使用 map.size。
        const GstClockTime pts = GST_BUFFER_PTS(buf);
        const size_t size = map.size;
        const bool keyframe =
            !GST_BUFFER_FLAG_IS_SET(buf, GST_BUFFER_FLAG_DELTA_UNIT);

        if (size == 0) {
            gst_buffer_unmap(buf, &map);
            gst_sample_unref(sample);
            continue;
        }

        // 每个包独立持有数据副本（一次 pullPackets 调用内所有包均有效）
        out_buffers_.emplace_back(map.data, map.data + map.size);
        gst_buffer_unmap(buf, &map);

        EncodedPacket p;
        if (GST_CLOCK_TIME_IS_VALID(pts)) {
            p.pts = static_cast<int64_t>(pts / (GST_SECOND / fps_));
        } else {
            p.pts = next_pts_++;
        }

        // 该编码器输出的 DTS 不可靠（实测恒为 2×PTS，导致 muxer 报
        // "pts < dts"）。编码器为 I/P-only（无 B 帧重排），输出顺序即解码
        // 顺序，直接令 dts=pts 即可满足 muxer 的 dts≤pts 且单调要求。
        p.dts = p.pts;

        // 编码器在启动瞬态可能对同一帧输出多个缓冲（pts 重复），导致
        // muxer 报 "non monotonically increasing dts"。保证 pts 严格单调。
        if (p.pts <= last_pts_) {
            p.pts = last_pts_ + 1;
        }
        last_pts_ = p.pts;
        p.dts = p.pts;

        p.keyframe = keyframe;
        p.data = out_buffers_.back().data();
        p.size = out_buffers_.back().size();

        LOG_DEBUG_FMT(
            "[GstV4l2VideoEncoder] out AVC AU: size={} pts={} dts={} key={} extradata={}",
            size, p.pts, p.dts, p.keyframe, extradata_.size());

        packets.push_back(p);
        gst_sample_unref(sample);
    }
    return true;
}

bool GstV4l2VideoEncoder::flush(std::vector<EncodedPacket>& packets) {
    if (!opened_) {
        return true;
    }
    // 注意：不能在这里发 EOS。
    // 证据录像会复用同一个编码器连续写多个文件（EncoderBase::finishFile →
    // flush → startFile 复用），appsrc 一旦收到 EOS 会进入永久的 EOS 状态，
    // 后续 push 全部返回 GST_FLOW_EOS，表现为 "appsrc push failed"、
    // "HAL encode failed"，第二个文件只有 262B 的 mp4 头。
    // 编码器是 I/P-only，直接把已产出的包拉完即可；真正的 EOS 交给 close()
    // （pipeline 置 NULL）处理。
    return pullPackets(packets, 100);
}

void GstV4l2VideoEncoder::requestKeyframe() {
    // nvv4l2h264enc 提供 force-IDR action signal：让下一帧编码为 IDR。
    // 证据录像复用编码器写多个文件时，新文件必须从 IDR 开始，
    // 否则首帧是引用上一个文件的 P 帧，播放器会黑屏（或到下一个 IDR 前无法解码）。
    if (enc_) {
        g_signal_emit_by_name(enc_, "force-IDR");
        LOG_DEBUG("[GstV4l2VideoEncoder] Requested IDR for next frame");
    }
}

void GstV4l2VideoEncoder::close() {
    if (pipeline_) {
        gst_element_set_state(pipeline_, GST_STATE_NULL);
        gst_object_unref(pipeline_);
        pipeline_ = nullptr;
        appsrc_ = nullptr;
        appsink_ = nullptr;
        enc_ = nullptr;
        app_src_ = nullptr;
        app_sink_ = nullptr;
    }
    opened_ = false;
    out_buffers_.clear();
    extradata_.clear();
}

// 注册到编码工厂（Jetson 平台）
REGISTER_VIDEO_ENCODER("nvv4l2_h264", GstV4l2VideoEncoder)

} // namespace hal
} // namespace ai_stream