#pragma once

#include <cuda_runtime.h>

namespace ai_stream::nodes {

// 在本批输入、输出缓冲区之后声明。提前返回时也要在归还缓冲区前等 GPU 完成。
class CudaStreamGuard {
public:
    explicit CudaStreamGuard(cudaStream_t stream) : stream_(stream) {}
    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
    ~CudaStreamGuard() { if (stream_) cudaStreamSynchronize(stream_); }

    cudaError_t finish() {
        const auto result = cudaStreamSynchronize(stream_);
        stream_ = nullptr;
        return result;
    }

private:
    cudaStream_t stream_;
};

} // namespace ai_stream::nodes
