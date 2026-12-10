// src/nodes/infer/detection_infer.h
// 检测推理节点——使用 HAL 抽象接口，支持多后端切换
// 【加速优化】Pinned Memory + CUDA Graph + 双流异步
#pragma once

#include "ai_stream/nodes/i_infer_node.h"
#include "ai_stream/core/queued_node.h"
#include "ai_stream/hal/i_detection_inference_engine.h"
#include "ai_stream/hal/i_detection_capabilities.h"
#include "ai_stream/hal/detection_inference_engine_factory.h"
#include "detection_engine_pool.h"
#include "shared_batch_worker.h"

#ifdef WITH_CUDA
#include <cuda_runtime_api.h>
#else
// 无 CUDA 平台（纯 CPU / RKNN / Ascend-only）的回退类型与链接桩声明。
// 实现见 cuda_stub.cpp（no-op）：引擎工厂在此类平台返回空，节点走 mock
// 路径，运行时不会真正触达这些符号；桩仅用于满足链接。
typedef void* cudaStream_t;
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
typedef int cudaError_t;
typedef int cudaMemcpyKind;
#ifndef cudaSuccess
#define cudaSuccess 0
#endif
#define cudaMemcpyHostToDevice 1
#define cudaMemcpyDeviceToHost 2
#define cudaMemcpyDeviceToDevice 3
#define cudaStreamNonBlocking 0x01
#define cudaStreamCaptureModeGlobal 0

cudaError_t cudaMalloc(void** ptr, size_t size);
cudaError_t cudaFree(void* ptr);
cudaError_t cudaMallocHostRaw(void** ptr, size_t size);
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                            cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, int mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph,
                                 void* error_node, void* log_buffer, size_t log_size);
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
const char* cudaGetErrorString(cudaError_t error);

// 兼容真实 CUDA 头的模板重载：调用方直接传 &typed_ptr
template <class T>
cudaError_t cudaMallocHost(T** ptr, size_t size) {
    return cudaMallocHostRaw(reinterpret_cast<void**>(ptr), size);
}
#endif

#include <algorithm>
#include <thread>
#include <atomic>
#include <vector>
#include <string>
#include <memory>
#include <deque>
#include <chrono>
#include <mutex>
#include <unordered_map>

namespace ai_stream {
namespace nodes {

class DetectionInferNode : public core::QueuedNode<IInferNode> {
public:
    DetectionInferNode();
    ~DetectionInferNode() override;

    bool acceptsGpuFrame() const override { return true; }

    // QueuedNode 钩子（批次收集在 worker 线程串行执行，无需额外锁）
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;
    void onIdle() override;

    bool loadModel(const std::string& model_path) override;
    void setPrecision(const std::string& precision) override;
    void setBatchSize(int batch_size) override;
    void setDeviceId(int device_id) override { device_id_ = device_id; }
    void setInputSize(int width, int height) override { input_width_ = width; input_height_ = height; }
    std::pair<int, int> getInputSize() const override;
    void setClassNames(const std::vector<std::string>& names) override { class_names_ = names; }
    std::vector<std::string> getClassNames() const override;

    // 跨流水线共享批量推理接口（由 SharedBatchWorkerPool 使用）。
    void setBatchInferenceEnabled(bool enabled);
    int getMaxSupportedBatchSize() const;
    std::vector<std::shared_ptr<core::InferenceResultPacket>> processBatchForShared(
        const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames);

    // 测试注入：跳过 pool.acquire，直接使用给定 worker。
    void setBatchWorkerForTest(std::shared_ptr<SharedBatchWorker> worker);
    // 测试注入：让下一次批推理走显式失败路径，验证共享路径向上抛异常、
    // 本地路径仍返回空结果。
    void setBatchProcessFailureForTest(bool fail);

    void setDetectorType(DetectorType type) override { detector_type_ = type; }
    DetectorType getDetectorType() const override { return detector_type_; }

    // INT8 量化支持
    void setCalibrationData(const std::vector<std::string>& data) { calibration_data_ = data; }
    void setCalibrationCache(const std::string& path) { calibration_cache_path_ = path; }

    // CUDA Graph 开关
    void setCudaGraphEnabled(bool enable) { cuda_graph_enabled_ = enable; }

    void setExtraParam(const std::string& key, const nlohmann::json& value) override {
        if (key == "cuda_graph" && value.is_boolean()) {
            cuda_graph_enabled_ = value.get<bool>();
        } else if (key == "input_nv12" && value.is_boolean()) {
            input_nv12_ = value.get<bool>();
        } else if (key == "share_model" && value.is_boolean()) {
            share_model_ = value.get<bool>();
        } else if (key == "batch_inference" && value.is_boolean()) {
            setBatchInferenceEnabled(value.get<bool>());
        } else if (key == "class_thresholds" && value.is_object()) {
            // 按类别名覆盖全局置信度阈值，未配置的类别回退 conf_threshold
            class_thresholds_.clear();
            for (auto it = value.begin(); it != value.end(); ++it) {
                if (it.value().is_number()) {
                    class_thresholds_[it.key()] = it.value().get<float>();
                }
            }
            LOG_INFO_FMT("[DetectionInfer] Per-class thresholds configured: {}", value.dump());
        }
    }

    void setInferenceBudget(bool enabled, int min_fps, int max_fps, int priority) override {
        inference_scheduling_enabled_ = enabled;
        min_inference_fps_ = std::max(1, min_fps);
        max_inference_fps_ = std::max(0, max_fps);
        inference_priority_ = std::max(0, std::min(2, priority));
    }

    void setInferenceRole(const std::string& role) override {
        if (role == "analyze" || role == "record" || role == "stream") {
            inference_role_ = role;
        } else {
            inference_role_ = "stream";
        }
    }

    // 设置置信度阈值
    void setConfidenceThreshold(float thresh) override { confidence_threshold_ = thresh; }

    // 设置推理后端类型
    void setInferenceBackend(hal::DetectionBackend backend) { backend_type_ = backend; }

    // 从 detector_config.backend 选择后端（auto/tensorrt/rknn/openvino/cpu...）
    void setInferenceBackendName(const std::string& name) override {
        if (name.empty() || name == "auto") {
            backend_type_ = hal::DetectionBackend::AUTO;
        } else if (name == "tensorrt" || name == "trt") {
            backend_type_ = hal::DetectionBackend::TENSORRT;
        } else if (name == "rknn") {
            backend_type_ = hal::DetectionBackend::RKNN;
        } else if (name == "ascend") {
            backend_type_ = hal::DetectionBackend::ASCEND;
        } else if (name == "horizon") {
            backend_type_ = hal::DetectionBackend::HORIZON;
        } else if (name == "openvino" || name == "intel") {
            backend_type_ = hal::DetectionBackend::OPENVINO;
        } else if (name == "cpu") {
            backend_type_ = hal::DetectionBackend::CPU;
        } else {
            LOG_WARN_FMT("[DetectionInfer] Unknown backend '{}', using auto", name);
            backend_type_ = hal::DetectionBackend::AUTO;
        }
        LOG_INFO_FMT("[DetectionInfer] Inference backend: {}", name);
    }

private:
    void flushBatch();
    bool initEngine(const std::string& engine_path);

    // propagate_failure=true 时（shared worker 路径）把内部推理异常/显式失败
    // 转成异常抛给 SharedBatchWorker；false 时保持本地路径“记录并返回空结果”。
    std::vector<std::shared_ptr<core::InferenceResultPacket>> processBatch(
        const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames,
        bool propagate_failure = false);

    // GPU 预处理
    void preprocessBatchGpu(const std::vector<void*>& d_ptrs, const std::vector<size_t>& pitches,
                            float* gpu_buffer, int batch_size);

    std::vector<std::vector<core::InferenceResultPacket::BBox>> postprocessBatch(
        int batch_size, int total_dets,
        const float scale_x[], const float scale_y[], float conf_thresh,
        const float letter_scale[] = nullptr,
        const int letter_pad_x[] = nullptr,
        const int letter_pad_y[] = nullptr,
        const int letterbox_used[] = nullptr,
        // 可选：直接指向 D2H 结果（pinned 等），为空则回退成员 h_* 缓冲
        const float* boxes = nullptr,
        const float* scores = nullptr,
        const int64_t* classes = nullptr,
        const int64_t* batch_ids = nullptr);

    // CUDA Graph 相关（TensorRT 特有优化）
    bool captureCudaGraph(int batch_size);
    bool executeCudaGraph();
    void destroyCudaGraph();

    // Pinned Memory 管理
    bool allocatePinnedMemory();
    void freePinnedMemory();

    // CUDA 辅助函数
    static bool cudaMallocChecked(void** ptr, size_t size, const char* name);

    // HAL 推理引擎
    hal::DetectionInferenceEnginePtr engine_;
    // 可选能力接口（避免把 TRT/NV12 细节泄漏进通用检测接口）
    hal::IGraphCapturable* graph_engine_ = nullptr;
    hal::INv12Input* nv12_engine_ = nullptr;
    hal::DetectionBackend backend_type_ = hal::DetectionBackend::AUTO;

    // P3 共享模型池：同模型多路复用一个引擎，调用侧用共享 mutex 串行化。
    bool share_model_ = false;
    std::shared_ptr<SharedDetectionEngine> shared_engine_;
    std::shared_ptr<std::mutex> engine_mutex_;

    // 双流架构：compute_stream 用于推理，transfer_stream 用于内存传输
    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t transfer_stream_ = nullptr;

    // Tensor 名称
    std::string input_name_ = "images";
    std::string boxes_name_ = "det_boxes";
    std::string scores_name_ = "det_scores";
    std::string classes_name_ = "det_classes";
    std::string batch_ids_name_ = "det_batch_ids";
    std::string num_dets_name_ = "det_num_dets";

    // GPU 缓冲区
    void* d_input_ = nullptr;
    void* d_boxes_ = nullptr;
    void* d_scores_ = nullptr;
    void* d_classes_ = nullptr;
    void* d_batch_ids_ = nullptr;
    void* d_num_dets_ = nullptr;

    // Pinned Host Memory
    float* h_pinned_input_ = nullptr;
    float* h_pinned_boxes_ = nullptr;
    float* h_pinned_scores_ = nullptr;
    int64_t* h_pinned_classes_ = nullptr;
    int64_t* h_pinned_batch_ids_ = nullptr;
    int64_t* h_pinned_num_dets_ = nullptr;

    // CPU fallback 缓冲区
    std::vector<float> h_boxes_;
    std::vector<float> h_scores_;
    std::vector<int64_t> h_classes_;
    std::vector<int64_t> h_batch_ids_;
    int64_t h_num_dets_ = 0;

    // 主机引擎路径（RKNN/Ascend）输入缓冲：host NCHW float
    std::vector<float> h_input_host_;

    // CUDA Graph 相关
    cudaGraph_t cuda_graph_ = nullptr;
    cudaGraphExec_t cuda_graph_exec_ = nullptr;
    void* cuda_graph_workspace_ = nullptr;
    int cuda_graph_batch_size_ = 0;
    std::atomic<bool> cuda_graph_enabled_{false};
    bool cuda_graph_ready_ = false;
    bool input_nv12_ = false;   // NV12 直通：直接把帧 NV12 喂给 NV12 输入模型
    std::atomic<bool> batch_inference_enabled_{false};

    // batched 模式：模型延迟到共享 worker 中加载，本节点只持有 worker lease。
    std::string model_path_;
    std::shared_ptr<SharedBatchWorker> batch_worker_;
    bool worker_client_registered_ = false;
    std::atomic<bool> force_batch_process_failure_for_test_{false};
    // worker 的 batch 上限由 AI_STREAM_BATCH_MAX 覆盖；节点本地 batch 固定 1。
    static constexpr int kDefaultSharedBatchSize = 8;

    // 常量
    static constexpr int MAX_DETS = 200;

    size_t input_size_ = 0;
    size_t out_boxes_size_ = 0;
    size_t out_scores_size_ = 0;
    size_t out_classes_size_ = 0;
    size_t out_batch_ids_size_ = 0;
    size_t out_num_dets_size_ = 0;

    int input_width_ = 640;
    int input_height_ = 640;
    int batch_size_ = 1;
    int device_id_ = 0;
    std::string precision_ = "fp16";
    DetectorType detector_type_ = DetectorType::DETECTION;

    // INT8 校准数据
    std::vector<std::string> calibration_data_;
    std::string calibration_cache_path_;

    std::vector<std::string> class_names_ = {
        "person", "head", "helmet", "clothes_red", "clothes_gray",
        "clothes_yellow", "clothes_blue", "clothes_similar",
        "clothes_reflective", "phone", "smoking", "fall_down",
        "safety_belt", "sleeping", "toy", "pad", "camera", "ring_light"
    };

    // 批次收集（仅在 worker 线程内访问，无需锁）
    std::vector<std::shared_ptr<core::VideoFramePacket>> batch_frames_;
    std::chrono::steady_clock::time_point batch_start_tp_;
    uint64_t batch_start_ms_ = 0;
    bool batch_active_ = false;

    std::chrono::milliseconds batch_timeout_ms_{20};
    std::atomic<int> max_batch_size_{1};

    // 全局推理预算：按目标 FPS 做时间门控，跳过的帧复用最近一次检测结果。
    bool inference_scheduling_enabled_ = true;
    int min_inference_fps_ = 2;
    int max_inference_fps_ = 0;   // 0 = 单路低负载不限制，多路/高负载自动降频
    int inference_priority_ = 1;
    std::string inference_role_ = "stream";
    bool scheduler_registered_ = false;
    std::string scheduled_pipeline_id_;
    std::string scheduled_node_id_;
    std::unordered_map<std::string, std::vector<core::InferenceResultPacket::BBox>>
        last_detections_;
    // 调度使用帧到达本节点的墙钟时间（与 GPU 负载的时间口径一致），
    // 不直接使用媒体 PTS：B 帧解码顺序或文件循环会让 PTS 回退。
    std::vector<int64_t> batch_decision_ts_;

    // 置信度阈值（全局）
    float confidence_threshold_ = 0.25f;
    // 按类别名覆盖的置信度阈值（为空或未命中时用全局值）
    std::unordered_map<std::string, float> class_thresholds_;

    // Mock 模式帧计数器
    mutable std::atomic<int> mock_frame_count_{0};
};

} // namespace nodes
} // namespace ai_stream
