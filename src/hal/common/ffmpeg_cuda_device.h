#pragma once

#include <cuda_runtime.h>
#include <memory>

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}

namespace ai_stream::hal {

// FFmpeg 自建 CUDA 设备时会设置调度标志，和 TensorRT 已激活的主上下文可能冲突。
// 直接引用 Runtime 使用的主上下文，在最后一个硬件帧释放时归还引用。
// 通过 Runtime 取驱动入口，保留缺少 libcuda 时的软件解码回退能力。
inline AVBufferRef* sharedCudaDevice() {
#if CUDART_VERSION >= 11030
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
    void* retain = nullptr;
    void* release = nullptr;
    if (cudaGetDriverEntryPoint("cuDevicePrimaryCtxRetain", &retain, cudaEnableDefault) != cudaSuccess ||
        cudaGetDriverEntryPoint("cuDevicePrimaryCtxRelease", &release, cudaEnableDefault) != cudaSuccess ||
        !retain || !release) return nullptr;
    struct Lease {
        int device;
        decltype(&cuDevicePrimaryCtxRelease) release;
    };
    auto lease = std::make_unique<Lease>();
    lease->device = device;
    lease->release = reinterpret_cast<decltype(&cuDevicePrimaryCtxRelease)>(release);
    auto* ref = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
    if (!ref) return nullptr;
    auto* ctx = reinterpret_cast<AVHWDeviceContext*>(ref->data);
    auto* cuda = static_cast<AVCUDADeviceContext*>(ctx->hwctx);
    if (reinterpret_cast<decltype(&cuDevicePrimaryCtxRetain)>(retain)(&cuda->cuda_ctx, device) != CUDA_SUCCESS) {
        av_buffer_unref(&ref);
        return nullptr;
    }
    ctx->user_opaque = lease.release();
    ctx->free = [](AVHWDeviceContext* ctx) {
        auto* lease = static_cast<Lease*>(ctx->user_opaque);
        lease->release(lease->device);
        delete lease;
    };
    if (av_hwdevice_ctx_init(ref) < 0) av_buffer_unref(&ref);
    return ref;
#else
    return nullptr;
#endif
}

} // namespace ai_stream::hal
