// src/nodes/decode/ffmpeg_decode.cpp
#include "utils/time_util.h"
// 解码节点——使用 VideoDecoderFactory，支持多后端（NVDEC/MPP/DVPP/FFmpeg）
#include "ffmpeg_decode.h"
#include "ai_stream/core/packet.h"
#include "ai_stream/hal/video_decoder_factory.h"
#include "registry/node_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <sstream>
#include <iomanip>
#ifdef WITH_CUDA
#include "ai_stream/hal/gpu_buffer_pool.h"
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/imgutils.h>
}

namespace fs = std::filesystem;

namespace ai_stream {
namespace nodes {

FFmpegDecodeNode::FFmpegDecodeNode() : core::QueuedNode<IDecodeNode>("FFmpegDecode") {
    LOG_DEBUG_FMT("[FFmpegDecode] Constructor");
}

FFmpegDecodeNode::~FFmpegDecodeNode() {
    stop();
#ifdef WITH_CUDA
    if (cuda_stream_) {
        cudaStreamDestroy(cuda_stream_);
        cuda_stream_ = nullptr;
    }
#endif
    LOG_DEBUG_FMT("[FFmpegDecode] Destructor");
}

void FFmpegDecodeNode::setDecoderType(const std::string& codec_name) {
    decoder_type_ = codec_name;
}

void FFmpegDecodeNode::setOutputBGR(bool enable) {
    output_bgr_ = enable;
}

void FFmpegDecodeNode::setOutputNV12(bool enable) {
    output_nv12_ = enable;
    LOG_INFO_FMT("[FFmpegDecode] NV12 passthrough enabled: {}", enable);
}

size_t FFmpegDecodeNode::getActiveDecoderCount() const {
    return active_decoders_;
}

void FFmpegDecodeNode::setSnapshotEnabled(bool enabled) {
    snapshot_enabled_ = enabled;
    LOG_INFO_FMT("[FFmpegDecode] Snapshot enabled: {}", enabled);
}

void FFmpegDecodeNode::setSnapshotInterval(int interval) {
    snapshot_interval_ = interval > 0 ? interval : 100;
    LOG_INFO_FMT("[FFmpegDecode] Snapshot interval: {} frames", snapshot_interval_.load());
}

void FFmpegDecodeNode::setSnapshotDir(const std::string& dir) {
    snapshot_dir_ = dir;
    LOG_INFO_FMT("[FFmpegDecode] Snapshot directory: {}", dir);
}

void FFmpegDecodeNode::setHwDecodeEnabled(bool enabled) {
    use_hw_ = enabled;
    // 显式关闭 hw_decoder 时强制软解；开启时保持 AUTO（按平台优先级选硬件）
    if (!enabled) {
        codec_backend_ = hal::VideoDecoderBackend::FFMPEG;
    } else if (codec_backend_ == hal::VideoDecoderBackend::FFMPEG) {
        codec_backend_ = hal::VideoDecoderBackend::AUTO;
    }
    LOG_INFO_FMT("[FFmpegDecode] HW decode enabled: {}", enabled);
}

bool FFmpegDecodeNode::isHwDecodeEnabled() {
    return use_hw_.load();
}

void FFmpegDecodeNode::setDecoderBackendName(const std::string& name) {
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    hal::VideoDecoderBackend backend = hal::VideoDecoderBackend::AUTO;
    if (lower.empty() || lower == "auto") {
        backend = hal::VideoDecoderBackend::AUTO;
    } else if (lower.find("cuvid") != std::string::npos ||
               lower.find("nvdec") != std::string::npos ||
               lower.find("cuda") != std::string::npos) {
        backend = hal::VideoDecoderBackend::NVDEC;
    } else if (lower.find("vaapi") != std::string::npos ||
               lower.find("qsv") != std::string::npos ||
               lower.find("intel") != std::string::npos) {
        backend = hal::VideoDecoderBackend::VAAPI;
    } else if (lower.find("mpp") != std::string::npos ||
               lower.find("rk") != std::string::npos) {
        backend = hal::VideoDecoderBackend::MPP;
    } else if (lower.find("dvpp") != std::string::npos ||
               lower.find("ascend") != std::string::npos) {
        backend = hal::VideoDecoderBackend::DVPP;
    } else if (lower.find("vpu") != std::string::npos ||
               lower.find("horizon") != std::string::npos) {
        backend = hal::VideoDecoderBackend::HORIZON;
    } else if (lower == "ffmpeg" || lower == "software" || lower == "cpu" ||
               lower == "libavcodec") {
        backend = hal::VideoDecoderBackend::FFMPEG;
    } else {
        LOG_WARN_FMT("[FFmpegDecode] Unknown hw_decoder_type '{}', using auto", name);
        backend = hal::VideoDecoderBackend::AUTO;
    }

    codec_backend_ = backend;
    use_hw_ = (backend != hal::VideoDecoderBackend::FFMPEG);
    LOG_INFO_FMT("[FFmpegDecode] Decoder backend: {} (from '{}')",
                 static_cast<int>(backend), name);
}

void FFmpegDecodeNode::setVideoDecoderBackend(hal::VideoDecoderBackend backend) {
    codec_backend_ = backend;
    LOG_INFO_FMT("[FFmpegDecode] Video codec backend set to: {}", static_cast<int>(backend));
}

bool FFmpegDecodeNode::onStartup() {
    if (snapshot_enabled_) {
        if (!fs::exists(snapshot_dir_)) {
            try {
                fs::create_directories(snapshot_dir_);
                LOG_INFO_FMT("[FFmpegDecode] Created snapshot directory: {}", snapshot_dir_);
            } catch (const std::exception& e) {
                LOG_ERROR_FMT("[FFmpegDecode] Failed to create snapshot directory: {}", e.what());
                snapshot_enabled_ = false;
            }
        }
    }

    LOG_INFO_FMT("[FFmpegDecode] Started (backend: {}, snapshot: {}, interval: {})",
                 static_cast<int>(codec_backend_),
                 snapshot_enabled_.load(), snapshot_interval_.load());
    return true;
}

void FFmpegDecodeNode::onShutdown() {
    // 清理所有解码器
    std::lock_guard<std::mutex> lock(mutex_);
    decoders_.clear();
    active_decoders_ = 0;

    LOG_INFO_FMT("[FFmpegDecode] Stopped (total frames: {}, snapshots saved: {})",
                 frame_count_, snapshot_count_);
}

void FFmpegDecodeNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    const bool ending = packet->type == core::PacketType::STREAM_END;
    std::shared_ptr<DecoderContext> ctx;
    const auto* raw = dynamic_cast<const core::RawVideoPacket*>(packet.get());
    if (ending) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = decoders_.find(packet->stream_id);
        if (it != decoders_.end()) ctx = it->second;
    } else {
        if (!raw || raw->data.empty()) return;
        ctx = getOrCreateDecoder(raw->stream_id, raw->codec_id, raw->extradata.data(),
                                 static_cast<int>(raw->extradata.size()), raw->width, raw->height);
    }

    // 每个节点只有一个 worker。结束时先取完解码器中的延迟帧，再转发结束包。
    if (ctx) {
        do {
            in_time_ms_ = utils::TimeUtil::currentTimeMs();
            hal::DecodedFrame decoded;
            decoded.frame_id = packet->frame_id;
            decoded.timestamp_ms = packet->timestamp_ms;
            const bool ok = ending ? ctx->codec->drain(decoded)
                                   : ctx->codec->decode(raw->data.data(),
                                                        static_cast<int>(raw->data.size()), decoded);
            std::unique_ptr<uint8_t[]> owned_data(decoded.owns_data ? decoded.data : nullptr);
            if (!ok) break;
            auto frame = makeFrame(*packet, decoded, *ctx);
            if (!frame) continue;
            broadcast(frame);
            ++frame_count_;
            if (snapshot_enabled_ && frame_count_ % snapshot_interval_ == 0)
                saveSnapshot(frame, frame_count_);
        } while (ending);
    }
    if (ending) broadcast(packet);
}

std::shared_ptr<DecoderContext> FFmpegDecodeNode::getOrCreateDecoder(
    uint32_t stream_id, int codec_id,
    const uint8_t* extradata, int extradata_size,
    int width, int height) {

    std::lock_guard<std::mutex> lock(mutex_);

    auto it = decoders_.find(stream_id);
    if (it != decoders_.end()) {
        return it->second;
    }

    // 创建新的解码器上下文
    auto ctx = std::make_shared<DecoderContext>();

    // 通过 HAL 工厂创建视频编解码器。显式指定的后端未编入当前构建时
    // （例如 Intel 机器上的旧配置仍写着 h264_cuvid）回退 AUTO。
    hal::VideoDecoderBackend requested = codec_backend_;
    if (requested != hal::VideoDecoderBackend::AUTO &&
        !hal::VideoDecoderFactory::instance().isBackendAvailable(requested)) {
        LOG_WARN_FMT("[FFmpegDecode] Backend {} not available in this build, falling back to AUTO",
                     static_cast<int>(requested));
        requested = hal::VideoDecoderBackend::AUTO;
    }
    ctx->codec = hal::VideoDecoderFactory::instance().create(requested);
    if (!ctx->codec) {
        LOG_ERROR("[FFmpegDecode] Failed to create video codec from factory");
        return nullptr;
    }

    // 初始化解码器
    std::string codec_name = "h264";
    if (codec_id == AV_CODEC_ID_HEVC) {
        codec_name = "hevc";
    }

    ctx->codec->setSourceResolution(width, height);
    LOG_INFO_FMT("[FFmpegDecode] Source resolution: {}x{}", width, height);

    if (!ctx->codec->init(codec_name, extradata, extradata_size)) {
        // AUTO 模式下硬件后端可能因驱动/权限/编码规格不支持而初始化失败，
        // 此时回退到软件解码，避免整条管道起不来。
        if (requested == hal::VideoDecoderBackend::AUTO) {
            LOG_WARN_FMT("[FFmpegDecode] Backend '{}' init failed, falling back to FFmpeg software decode",
                         ctx->codec->getName());
            ctx->codec = hal::VideoDecoderFactory::instance().create(
                hal::VideoDecoderBackend::FFMPEG);
            if (!ctx->codec ||
                !ctx->codec->init(codec_name, extradata, extradata_size)) {
                LOG_ERROR_FMT("[FFmpegDecode] Software decode init also failed for stream {}",
                              stream_id);
                return nullptr;
            }
        } else {
            LOG_ERROR_FMT("[FFmpegDecode] Failed to initialize codec for stream {}", stream_id);
            return nullptr;
        }
    }

    decoders_[stream_id] = ctx;
    active_decoders_++;

    LOG_INFO_FMT("[FFmpegDecode] Created decoder for stream {} (backend: {})",
                 stream_id, ctx->codec->getName());
    return ctx;
}

std::shared_ptr<core::VideoFramePacket> FFmpegDecodeNode::makeFrame(
    const core::BasePacket& packet, const hal::DecodedFrame& decoded, DecoderContext& ctx) {
    const int width = decoded.width;
    const int height = decoded.height;
    if (width <= 0 || height <= 0 || av_image_check_size(width, height, 0, nullptr) < 0) {
        LOG_ERROR("[FFmpegDecode] Invalid frame size");
        return nullptr;
    }

#ifdef WITH_CUDA
    // 硬件解码帧留在显存：本调用内 D2D 复制到池化缓冲，供 resize_normalize
    // 的 GPU 路径零拷贝消费（NPP NV12→BGR），免 H2D 整帧上传。
    // 复制必须在下次 decode() 前完成（NVDEC 帧缓冲会被复用）。
    hal::GpuBufferPool::Buffer d_y, d_uv;
    if (decoded.is_gpu && decoded.d_data && decoded.d_data_uv &&
        decoded.d_pitch > 0 && decoded.d_pitch_uv > 0) {
        if (!cuda_stream_) {
            cudaStreamCreate(&cuda_stream_);
        }
        d_y = hal::GpuBufferPool::instance().acquire(
            static_cast<size_t>(decoded.d_pitch) * decoded.height);
        d_uv = hal::GpuBufferPool::instance().acquire(
            static_cast<size_t>(decoded.d_pitch_uv) * (decoded.height / 2));
        bool y_ok = d_y && cudaMemcpy2DAsync(d_y.get(), decoded.d_pitch,
                                             decoded.d_data, decoded.d_pitch,
                                             decoded.d_pitch, decoded.height,
                                             cudaMemcpyDeviceToDevice, cuda_stream_) == cudaSuccess;
        bool uv_ok = d_uv && cudaMemcpy2DAsync(d_uv.get(), decoded.d_pitch_uv,
                                               decoded.d_data_uv, decoded.d_pitch_uv,
                                               decoded.d_pitch_uv, decoded.height / 2,
                                               cudaMemcpyDeviceToDevice, cuda_stream_) == cudaSuccess;
        if (!y_ok || !uv_ok) {
            d_y.reset();
            d_uv.reset();
        }
    }
#endif

    cv::Mat mat;

    // ---- NV12 直通：构造紧凑 NV12（Y + UV），供 NV12 输入模型消费 ----
    // output_bgr=false + output_nv12=true 时完全跳过 BGR 转换，交给
    // resize_normalize 的 NPP NV12→BGR 路径处理。
    const bool nv12_source = (decoded.format == AV_PIX_FMT_NV12 ||
                              decoded.format == AV_PIX_FMT_CUDA) &&
                             decoded.data && decoded.data_uv &&
                             decoded.pitch >= width && decoded.pitch_uv >= width &&
                             width % 2 == 0 && height % 2 == 0;
    const bool nv12_only = output_nv12_ && !output_bgr_ && nv12_source;
    std::shared_ptr<std::vector<uint8_t>> nv12_buf;
    if (output_nv12_ && nv12_source) {
        nv12_buf = std::make_shared<std::vector<uint8_t>>(
            static_cast<size_t>(width) * height * 3 / 2);
        uint8_t* dst = nv12_buf->data();
        const uint8_t* ysrc = decoded.data;
        for (int r = 0; r < height; ++r)
            memcpy(dst + static_cast<size_t>(r) * width,
                   ysrc + static_cast<size_t>(r) * decoded.pitch, width);
        uint8_t* udst = dst + static_cast<size_t>(width) * height;
        const uint8_t* uvs = decoded.data_uv;
        for (int r = 0; r < height / 2; ++r)
            memcpy(udst + static_cast<size_t>(r) * width,
                   uvs + static_cast<size_t>(r) * decoded.pitch_uv, width);
    }

    // NV12 直通取决于实际解码格式。退回软解时仍需交付有效的 BGR。
    if (!nv12_only) {
        mat = ctx.toBgr(decoded);
        if (mat.empty()) {
            LOG_ERROR_FMT("[FFmpegDecode] Cannot convert {}x{} format={} to BGR",
                          width, height, decoded.format);
            return nullptr;
        }
    }

    auto new_frame = std::make_shared<core::VideoFramePacket>();
    new_frame->stream_id = packet.stream_id;
    new_frame->source_id = packet.source_id;
    new_frame->timestamp_ms = decoded.timestamp_ms;
    new_frame->mat = std::make_shared<cv::Mat>(std::move(mat));
    // NV12-only 模式没有 CPU BGR，下游必须使用 d_bgr_ptr 或 NV12 字段
    new_frame->source_mat = nv12_only ? nullptr : new_frame->mat;
    new_frame->width = width;
    new_frame->height = height;
    new_frame->channels = 3;
    new_frame->frame_id = decoded.frame_id;
    if (nv12_buf) {
        new_frame->is_nv12 = true;
        new_frame->nv12 = nv12_buf;
        new_frame->nv12_width = width;
        new_frame->nv12_height = height;
    }
#ifdef WITH_CUDA
    // GPU NV12 平面随包传递（池化所有权），is_gpu 供 GPU 预处理零拷贝消费
    if (d_y && d_uv) {
        new_frame->is_gpu = true;
        new_frame->d_ptr = d_y.get();
        new_frame->d_pitch = decoded.d_pitch;
        new_frame->d_width = width;
        new_frame->d_height = height;
        new_frame->d_buf_owner = d_y;
        new_frame->d_data_uv = d_uv.get();
        new_frame->d_pitch_uv = decoded.d_pitch_uv;
        new_frame->d_uv_owner = d_uv;
        LOG_DEBUG_FMT("[FFmpegDecode] GPU NV12 frame {}x{} (pitch={}/{})",
                      width, height, decoded.d_pitch, decoded.d_pitch_uv);
    }
#endif
    new_frame->cost_ms = utils::TimeUtil::currentTimeMs() - in_time_ms_;
    new_frame->cost_time_map = packet.cost_time_map;
    new_frame->cost_time_map.insert({name_, utils::TimeUtil::currentTimeMs() - in_time_ms_});

    return new_frame;
}

void FFmpegDecodeNode::saveSnapshot(std::shared_ptr<core::VideoFramePacket> frame, int frame_num) {
    if (!frame || !frame->mat || frame->mat->empty()) {
        return;
    }

    try {
        auto now = std::chrono::system_clock::now();
        auto time_t = std::chrono::system_clock::to_time_t(now);
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            now.time_since_epoch()).count() % 1000000;

        std::tm tm_buf = utils::TimeUtil::safeLocaltime(time_t);

        std::stringstream ss;
        ss << snapshot_dir_ << "/"
           << "stream_" << frame->stream_id << "_"
           << "frame_" << std::setfill('0') << std::setw(6) << frame_num << "_"
           << std::put_time(&tm_buf, "%Y%m%d_%H%M%S") << "_"
           << std::setfill('0') << std::setw(6) << us
           << ".jpg";

        std::string filename = ss.str();

        bool success = cv::imwrite(filename, *frame->mat);

        if (success) {
            snapshot_count_++;
            LOG_INFO_FMT("[FFmpegDecode] Snapshot saved: {} (frame #{}, total: {})",
                         filename, frame_num, snapshot_count_);
        }
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[FFmpegDecode] Exception saving snapshot: {}", e.what());
    }
}

REGISTER_NODE("ffmpeg_decode", FFmpegDecodeNode)

} // namespace nodes
} // namespace ai_stream
