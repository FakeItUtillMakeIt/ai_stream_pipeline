#include "media_color.h"

#include "ai_stream/core/packet.h"
#include "ai_stream/hal/gpu_buffer_pool.h"
#include "ai_stream/hal/image_accelerator_factory.h"
#include "registry/node_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <opencv2/opencv.hpp>

#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace ai_stream {
namespace nodes {

namespace {
constexpr int kChannels = 3;
}

MediaColorNode::MediaColorNode()
    : core::QueuedNode<core::Node>("MediaColor") {}

MediaColorNode::~MediaColorNode() {
    stop();
}

bool MediaColorNode::configureImpl(const std::string& /*node_id*/,
                                   const nlohmann::json& params) {
    try {
        ensure_cpu_bgr_ = params.value("ensure_cpu_bgr", ensure_cpu_bgr_);
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[MediaColor] bad params: {}", e.what());
        return false;
    }
    return true;
}

bool MediaColorNode::onStartup() {
#ifdef WITH_CUDA
    if (!getGpuAccelerator()) {
        LOG_WARN("[MediaColor] GPU image accelerator unavailable; NV12 frames pass through");
    }
#endif
    LOG_INFO("[MediaColor] Started");
    return true;
}

void MediaColorNode::onShutdown() {
#ifdef WITH_CUDA
    if (cuda_stream_ && owns_cuda_stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream_));
        cudaStreamDestroy(static_cast<cudaStream_t>(cuda_stream_));
    }
#endif
    cuda_stream_ = nullptr;
    owns_cuda_stream_ = false;
    gpu_accel_.reset();
    gpu_backend_checked_ = false;
    LOG_INFO("[MediaColor] Stopped");
}

hal::IImageAccelerator* MediaColorNode::getGpuAccelerator() {
    if (gpu_backend_checked_) {
        return gpu_accel_.get();
    }
    gpu_backend_checked_ = true;

    auto accel = hal::ImageAcceleratorFactory::instance()
        .create(hal::ImageAcceleratorBackend::NPP);
    if (!accel) {
        LOG_ERROR("[MediaColor] NPP backend not available");
        return nullptr;
    }
    gpu_accel_ = std::move(accel);
    LOG_INFO_FMT("[MediaColor] GPU backend: {}", gpu_accel_->getName());
    return gpu_accel_.get();
}

void MediaColorNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    if (packet->type != core::PacketType::DECODED_FRAME) {
        broadcast(packet);
        return;
    }

    auto frame = std::static_pointer_cast<core::VideoFramePacket>(packet);
    if (!frame) {
        broadcast(packet);
        return;
    }

    // 已有 BGR（CPU 或 GPU）就透传：颜色转换在全链路只做一次。
    const bool has_cpu_bgr =
        (frame->mat && !frame->mat->empty() && frame->mat->type() == CV_8UC3) ||
        (frame->source_mat && !frame->source_mat->empty() &&
         frame->source_mat->type() == CV_8UC3);
    const bool has_gpu_bgr =
        frame->d_bgr_ptr && frame->d_bgr_width > 0 && frame->d_bgr_height > 0;
    if (has_cpu_bgr || has_gpu_bgr) {
        broadcast(packet);
        return;
    }

    std::shared_ptr<core::VideoFramePacket> out;
    if (convertGpuNv12ToBgr(frame, out)) {
        broadcast(std::move(out));
        return;
    }

    // 无法转换（非 GPU NV12 输入或 CUDA 关闭）：保持透传，由下游按原有路径处理。
    broadcast(packet);
}

bool MediaColorNode::convertGpuNv12ToBgr(
        const std::shared_ptr<core::VideoFramePacket>& frame,
        std::shared_ptr<core::VideoFramePacket>& out) {
#ifdef WITH_CUDA
    if (!frame->is_gpu || !frame->d_ptr || !frame->d_data_uv ||
        frame->d_pitch <= 0 || frame->d_pitch_uv <= 0 ||
        frame->d_width <= 0 || frame->d_height <= 0) {
        return false;
    }

    auto* accelerator = getGpuAccelerator();
    if (!accelerator) return false;

    if (!cuda_stream_) {
        cudaStream_t stream = nullptr;
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            LOG_ERROR("[MediaColor] cudaStreamCreate failed");
            return false;
        }
        cuda_stream_ = stream;
        owns_cuda_stream_ = true;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream_);

    const int w = frame->d_width;
    const int h = frame->d_height;
    const size_t bgr_pitch = static_cast<size_t>(w) * kChannels;
    auto bgr_buf = hal::GpuBufferPool::instance().acquire(
        static_cast<size_t>(h) * bgr_pitch);
    if (!bgr_buf) {
        LOG_ERROR("[MediaColor] acquire GPU BGR buffer failed");
        return false;
    }

    if (!accelerator->cvtColorNv12ToBgr(
            frame->d_ptr, frame->d_pitch,
            frame->d_data_uv, frame->d_pitch_uv,
            w, h, static_cast<uint8_t*>(bgr_buf.get()),
            static_cast<int>(bgr_pitch), stream)) {
        LOG_ERROR("[MediaColor] GPU NV12->BGR failed");
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        LOG_ERROR("[MediaColor] NV12->BGR stream sync failed");
        return false;
    }

    out = std::make_shared<core::VideoFramePacket>(*frame);
    out->d_bgr_ptr = bgr_buf.get();
    out->d_bgr_pitch = static_cast<int>(bgr_pitch);
    out->d_bgr_width = w;
    out->d_bgr_height = h;
    out->d_bgr_owner = bgr_buf;

    if (ensure_cpu_bgr_) {
        // 可选：仅在下游必须 CPU BGR（如 CPU OSD/快照）时下载一次。
        auto cpu_bgr = std::make_shared<cv::Mat>(h, w, CV_8UC3);
        bool ok = cudaMemcpy2DAsync(cpu_bgr->data, cpu_bgr->step,
                                    bgr_buf.get(), bgr_pitch,
                                    bgr_pitch, h, cudaMemcpyDeviceToHost,
                                    stream) == cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess;
        if (ok) {
            out->mat = cpu_bgr;
            out->source_mat = cpu_bgr;
        } else {
            LOG_WARN("[MediaColor] D2H BGR copy failed; media path keeps GPU BGR");
        }
    }
    return true;
#else
    (void)frame;
    (void)out;
    return false;
#endif
}

REGISTER_NODE("media_color", MediaColorNode)

} // namespace nodes
} // namespace ai_stream
