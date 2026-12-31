// src/nodes/infer/pose_infer.cpp
#include "pose_infer.h"
#include "ai_stream/core/detection_semantics.h"
#include "pose_postprocess.h"
#include "ai_stream/core/metrics.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>

namespace ai_stream {
namespace nodes {

// ============================================================
// PoseInferNode（host 预处理路径）
// 推理通过 HAL 后端引擎完成，本节点负责业务逻辑：
// person 框收集、CPU crop+letterbox 预处理、关键点解码。
// ============================================================

PoseInferNode::PoseInferNode() : core::QueuedNode<IInferNode>("PoseInfer") {
    LOG_INFO_FMT("[PoseInfer] Constructor");
}

PoseInferNode::~PoseInferNode() {
    // 先停止并 join worker（基类 stop 幂等），再释放引擎，避免与 worker 并发
    stop();
    engine_.reset();
    LOG_INFO_FMT("[PoseInfer] Destructor");
}

bool PoseInferNode::loadModel(const std::string& model_path) {
    LOG_INFO_FMT("[PoseInfer] Loading model from: {}", model_path);
    std::ifstream file(model_path, std::ios::binary);
    if (!file.good()) {
        LOG_ERROR_FMT("[PoseInfer] Model file not found: {}", model_path);
        return false;
    }

    auto& factory = hal::PoseEstimationFactory::instance();
    hal::PoseEstimationBackend selected = hal::PoseEstimationBackend::AUTO;
    const auto ends_with = [&](const char* ext) {
        const std::string e(ext);
        return model_path.size() >= e.size() &&
               model_path.compare(model_path.size() - e.size(), e.size(), e) == 0;
    };
    if (ends_with(".om")) {
        if (factory.isBackendAvailable(hal::PoseEstimationBackend::ASCEND)) {
            selected = hal::PoseEstimationBackend::ASCEND;
        }
    } else if (ends_with(".engine")) {
        if (factory.isBackendAvailable(hal::PoseEstimationBackend::TENSORRT)) {
            selected = hal::PoseEstimationBackend::TENSORRT;
        }
    }
    engine_ = factory.create(selected);
    if (!engine_) {
        LOG_ERROR("[PoseInfer] No pose estimation backend available "
                  "(check WITH_TENSORRT/WITH_RKNN/WITH_ASCEND build options)");
        return false;
    }

    hal::PoseEstimationConfig cfg;
    cfg.model_path = model_path;
    cfg.input_width = input_width_;
    cfg.input_height = input_height_;
    cfg.max_batch = batch_size_;
    cfg.precision = precision_;
    cfg.device_id = device_id_;

    if (!engine_->loadModel(cfg)) {
        LOG_ERROR_FMT("[PoseInfer] Failed to load model via HAL backend: {}", model_path);
        engine_.reset();
        // AUTO（如旧配置仍指向 .engine，但本机只有 Ascend）降级为不推理，不阻断管道
        if (selected == hal::PoseEstimationBackend::AUTO) {
            LOG_WARN("[PoseInfer] Running without pose inference");
            return true;
        }
        return false;
    }
    LOG_INFO_FMT("[PoseInfer] Pose model loaded: {} (backend: {})",
                 model_path, engine_->getBackendName());
    return true;
}

void PoseInferNode::setPrecision(const std::string& precision) {
    precision_ = precision;
    LOG_INFO_FMT("[PoseInfer] Set precision: {}", precision);
}

void PoseInferNode::setBatchSize(int batch_size) {
    batch_size_ = batch_size;
    setQueueCapacity(static_cast<size_t>(batch_size > 0 ? batch_size * 4 : 64));
    LOG_INFO_FMT("[PoseInfer] Set max persons per frame: {}", batch_size);
}

std::pair<int, int> PoseInferNode::getInputSize() const {
    if (engine_) return engine_->getInputSize();
    return {input_width_, input_height_};
}

std::vector<std::string> PoseInferNode::getClassNames() const {
    return class_names_;
}

bool PoseInferNode::onStartup() {
    if (!engine_) {
        LOG_WARN_FMT("[PoseInfer] No model loaded, will use mock inference");
    }
    LOG_INFO_FMT("[PoseInfer] Started with max_persons={}", batch_size_);
    return true;
}

void PoseInferNode::onShutdown() {
    LOG_INFO_FMT("[PoseInfer] Stopped");
}

int PoseInferNode::effectiveStride() {
    const int64_t now = utils::TimeUtil::currentTimeMs();
    if (stride_checked_ms_ == 0 || now - stride_checked_ms_ >= 1000) {
        dynamic_stride_ = core::inferenceStrideForActivePipelines(
            core::MetricsCollector::instance().activePipelineCount());
        stride_checked_ms_ = now;
    }
    return std::max(1, dynamic_stride_);
}

void PoseInferNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    if (packet->type == core::PacketType::STREAM_END) {
        // 基类在该包处理完后统一 stop()
        LOG_INFO_FMT("[PoseInfer] Stream end");
        broadcast(packet);
        return;
    }
    if (packet->type != core::PacketType::META_DATA) {
        broadcast(packet);
        return;
    }
    auto packet_infer = std::dynamic_pointer_cast<core::InferenceResultPacket>(packet);
    if (!packet_infer) {
        broadcast(packet);
        return;
    }

    // 高路数时按动态 stride 隔帧推理；跳过帧复用上一轮姿态结果，
    // 保证下游拿到稳定关键点，同时不阻塞视频主链路。
    const int stride = effectiveStride();
    if (stride > 1 && (++pose_frame_counter_ % stride) != 0) {
        auto it = last_pose_results_.find(packet_infer->stream_id);
        if (it != last_pose_results_.end()) {
            packet_infer->pose_results = it->second;
        }
        packet_infer->inference_skipped = true;
        broadcast(packet_infer);
        return;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    processFrame(packet_infer);
    last_pose_results_[packet_infer->stream_id] = packet_infer->pose_results;
    auto t1 = std::chrono::high_resolution_clock::now();

    float infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    LOG_DEBUG_FMT("[PoseInfer] Frame processed: {} persons, total={:.2f}ms",
                 packet_infer->pose_results.size(), infer_ms);

    packet_infer->cost_ms = utils::TimeUtil::currentTimeMs() - in_time_ms_;
    if (packet_infer->source_frame) {
        packet_infer->cost_time_map = packet_infer->source_frame->cost_time_map;
    }
    packet_infer->cost_time_map.insert({name_, packet_infer->cost_ms});

    broadcast(packet_infer);
}

// ============================================================
// 单帧处理核心
// ============================================================
void PoseInferNode::processFrame(std::shared_ptr<core::InferenceResultPacket> packet) {
    if (!packet || !packet->source_frame || !packet->source_frame->source_mat) {
        LOG_ERROR_FMT("[PoseInfer] Invalid packet or missing source_mat");
        return;
    }

    const cv::Mat& source_mat = *packet->source_frame->source_mat;
    if (source_mat.empty()) {
        LOG_ERROR_FMT("[PoseInfer] Source mat is empty");
        return;
    }

    // 1. 收集该帧所有 person 检测框的索引
    std::vector<int> person_indices;
    for (int i = 0; i < static_cast<int>(packet->detections.size()); ++i) {
        const auto& det = packet->detections[i];
        if (!det.stale && (det.class_name.empty() ? det.class_id == person_class_id_
                                                  : core::isHuman(det.class_name))) {
            person_indices.push_back(i);
        }
    }

    int num_persons = static_cast<int>(person_indices.size());
    if (num_persons == 0) {
        LOG_DEBUG_FMT("[PoseInfer] No person detected in this frame");
        return;
    }

    // 2. 限制上限
    if (num_persons > batch_size_) {
        LOG_WARN_FMT("[PoseInfer] Frame has {} persons, exceeds max_batch {}, truncating",
                     num_persons, batch_size_);
        num_persons = batch_size_;
        person_indices.resize(num_persons);
    }

    // 3. GPU 路径：设备端 BGR 原图 + 检测框，后端内部完成 crop/letterbox/normalize。
    //    免去 CPU crop 与 H2D 大缓冲传输；失败或不可用时回退 host 路径。
    if (packet->source_frame->d_bgr_ptr) {
        if (inferFromGpuImage(packet, person_indices, num_persons)) {
            return;
        }
        LOG_WARN("[PoseInfer] GPU path unavailable/failed, falling back to host preprocess");
    }

    // mock 模式（未加载模型）下 engine_ 为空，跳过推理；空结果由调用方广播
    if (!engine_) {
        LOG_WARN_FMT("[PoseInfer] No engine loaded (mock mode), skipping {} persons", num_persons);
        return;
    }

    // 4. 分配 host 输入缓冲区 [num_persons, 3, 640, 640]
    const auto [input_w, input_h] = engine_->getInputSize();
    int hw = input_h * input_w;
    int person_stride = 3 * hw;
    alignas(64) static thread_local std::vector<float> host_input;
    host_input.resize(static_cast<size_t>(num_persons) * person_stride);

    // 4. 逐人 crop + letterbox preprocess（跳过失败项并压缩槽位，避免脏参数/残留输入）
    std::vector<int> valid_indices;
    valid_indices.reserve(num_persons);
    std::vector<float> h_letterbox_params;
    h_letterbox_params.reserve(static_cast<size_t>(num_persons) * 3);
    int slot = 0;
    for (int i = 0; i < num_persons; ++i) {
        int det_idx = person_indices[i];
        const auto& det = packet->detections[det_idx];

        float scale = 1.0f, pad_x = 0.0f, pad_y = 0.0f;
        if (!cropAndPreprocess(source_mat, det, host_input.data(), slot,
                               scale, pad_x, pad_y)) {
            LOG_WARN_FMT("[PoseInfer] Failed to crop person {}, skipped", det_idx);
            continue;
        }
        valid_indices.push_back(det_idx);
        h_letterbox_params.push_back(scale);
        h_letterbox_params.push_back(pad_x);
        h_letterbox_params.push_back(pad_y);
        ++slot;
    }
    const int valid_persons = static_cast<int>(valid_indices.size());
    if (valid_persons == 0) {
        LOG_DEBUG_FMT("[PoseInfer] No valid person to infer");
        return;
    }

    // 5. 通过 HAL 引擎推理
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> output_host;
    if (!engine_->inferHost(host_input.data(), valid_persons, output_host)) {
        LOG_ERROR_FMT("[PoseInfer] Engine inference failed for batch={}", valid_persons);
        return;
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    float infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    LOG_DEBUG_FMT("[PoseInfer] Backend inference: {} persons, {:.2f}ms", valid_persons, infer_ms);

    // 6. 后处理：解码关键点
    pose_postprocess::decodeFrame(packet, valid_indices, valid_persons,
                                  output_host.data(), h_letterbox_params,
                                  conf_thresh_, kpt_conf_thresh_, "PoseInfer");
}

// ============================================================
// GPU 推理路径：boxes_7 = [x1,y1,x2,y2,scale,pad_x,pad_y]（与
// cropAndPreprocess 相同的 letterbox 公式），后端 kernel 按
// src = box_origin + (dst - pad) / scale 采样，decodeFrame 用同参数反解。
// ============================================================
bool PoseInferNode::inferFromGpuImage(
    std::shared_ptr<core::InferenceResultPacket> packet,
    const std::vector<int>& person_indices,
    int num_persons) {

    if (!engine_ || num_persons <= 0) return false;

    const auto& src = *packet->source_frame;
    const void* d_bgr = src.d_bgr_ptr;
    const int src_w = src.d_bgr_width;
    const int src_h = src.d_bgr_height;
    const size_t src_pitch = src.d_bgr_pitch > 0
        ? static_cast<size_t>(src.d_bgr_pitch)
        : static_cast<size_t>(src_w) * 3;
    if (!d_bgr || src_w <= 0 || src_h <= 0) return false;

    const auto [input_w, input_h] = engine_->getInputSize();

    std::vector<float> boxes_7(static_cast<size_t>(num_persons) * 7);
    std::vector<float> letterbox_params(static_cast<size_t>(num_persons) * 3);

    for (int i = 0; i < num_persons; ++i) {
        const auto& det = packet->detections[person_indices[i]];

        int ix1 = std::max(0, static_cast<int>(det.x));
        int iy1 = std::max(0, static_cast<int>(det.y));
        int ix2 = std::min(src_w, static_cast<int>(det.x + det.w));
        int iy2 = std::min(src_h, static_cast<int>(det.y + det.h));

        if (ix1 >= ix2 || iy1 >= iy2) {
            LOG_WARN_FMT("[PoseInfer] GPU path: invalid crop box for person {}", person_indices[i]);
            return false;  // 退化框整帧回退 CPU 路径，保持行为一致
        }

        float crop_w = static_cast<float>(ix2 - ix1);
        float crop_h = static_cast<float>(iy2 - iy1);
        float scale = std::min(static_cast<float>(input_w) / crop_w,
                               static_cast<float>(input_h) / crop_h);
        float pad_x = (static_cast<float>(input_w) - crop_w * scale) / 2.0f;
        float pad_y = (static_cast<float>(input_h) - crop_h * scale) / 2.0f;

        float* box = boxes_7.data() + static_cast<size_t>(i) * 7;
        box[0] = static_cast<float>(ix1);
        box[1] = static_cast<float>(iy1);
        box[2] = static_cast<float>(ix2);
        box[3] = static_cast<float>(iy2);
        box[4] = scale;
        box[5] = pad_x;
        box[6] = pad_y;

        letterbox_params[static_cast<size_t>(i) * 3 + 0] = scale;
        letterbox_params[static_cast<size_t>(i) * 3 + 1] = pad_x;
        letterbox_params[static_cast<size_t>(i) * 3 + 2] = pad_y;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> output_host;
    if (!engine_->inferFromDeviceImage(d_bgr, src_w, src_h, src_pitch,
                                       boxes_7, num_persons, output_host)) {
        return false;
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    float infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    LOG_INFO_FMT("[PoseInfer] GPU backend inference: {} persons, {:.2f}ms",
                 num_persons, infer_ms);

    pose_postprocess::decodeFrame(packet, person_indices, num_persons,
                                  output_host.data(), letterbox_params,
                                  conf_thresh_, kpt_conf_thresh_, "PoseInfer");
    return true;
}

// ============================================================
// Crop + Letterbox Preprocess：从原图按检测框 crop，等比缩放+灰色padding，normalize
// ============================================================
bool PoseInferNode::cropAndPreprocess(
    const cv::Mat& source_mat,
    const core::InferenceResultPacket::BBox& det,
    float* host_buffer,
    int slot_idx,
    float& out_scale,
    float& out_pad_x,
    float& out_pad_y) {

    const auto [input_w, input_h] = engine_->getInputSize();

    float x1 = det.x;
    float y1 = det.y;
    float x2 = det.x + det.w;
    float y2 = det.y + det.h;

    int img_w = source_mat.cols;
    int img_h = source_mat.rows;
    int ix1 = std::max(0, static_cast<int>(x1));
    int iy1 = std::max(0, static_cast<int>(y1));
    int ix2 = std::min(img_w, static_cast<int>(x2));
    int iy2 = std::min(img_h, static_cast<int>(y2));

    if (ix1 >= ix2 || iy1 >= iy2) {
        LOG_WARN_FMT("[PoseInfer] Invalid crop box: ({},{})->({},{}) for image {}x{}",
                     ix1, iy1, ix2, iy2, img_w, img_h);
        return false;
    }

    cv::Rect roi(ix1, iy1, ix2 - ix1, iy2 - iy1);
    cv::Mat cropped = source_mat(roi).clone();

    float crop_w = static_cast<float>(cropped.cols);
    float crop_h = static_cast<float>(cropped.rows);

    out_scale = std::min(static_cast<float>(input_w) / crop_w,
                          static_cast<float>(input_h) / crop_h);
    float scaled_w = crop_w * out_scale;
    float scaled_h = crop_h * out_scale;
    out_pad_x = (input_w - scaled_w) / 2.0f;
    out_pad_y = (input_h - scaled_h) / 2.0f;

    cv::Mat resized;
    cv::resize(cropped, resized, cv::Size(static_cast<int>(scaled_w), static_cast<int>(scaled_h)));

    cv::Mat letterbox(input_h, input_w, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(letterbox(cv::Rect(static_cast<int>(out_pad_x), static_cast<int>(out_pad_y),
                                      resized.cols, resized.rows)));

    cv::Mat float_img;
    letterbox.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

    int hw = input_h * input_w;
    int batch_stride = 3 * hw;
    float* batch_ptr = host_buffer + slot_idx * batch_stride;

    std::vector<cv::Mat> chs(3);
    cv::split(float_img, chs);
    memcpy(batch_ptr + 0 * hw, chs[0].data, hw * sizeof(float));
    memcpy(batch_ptr + 1 * hw, chs[1].data, hw * sizeof(float));
    memcpy(batch_ptr + 2 * hw, chs[2].data, hw * sizeof(float));

    return true;
}

REGISTER_NODE("pose_infer", PoseInferNode)

} // namespace nodes
} // namespace ai_stream
