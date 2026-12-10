// include/ai_stream/nodes/i_infer_node.h
#pragma once

#include "ai_stream/core/node.h"
#include "ai_stream/nodes/model_metadata.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace ai_stream {
namespace nodes {

/**
 * @brief 检测器类型枚举
 *
 * 定义支持的检测器类型，用于区分不同的推理任务
 */
enum class DetectorType {
    DETECTION = 0,      /// 目标检测（框+类别）
    SEGMENTATION = 1,   /// 实例分割
    CLASSIFICATION = 2,  /// 图像分类
    POSE = 3
};

/**
 * @brief 推理节点接口
 *
 * 接收解码后的图像帧，执行深度学习模型推理，输出元数据（如检测框、分类结果）。
 */
class IInferNode : public core::Node {
public:
    using core::Node::Node;

    /**
     * @brief 加载模型文件
     * @param model_path 模型文件路径（如 .engine、.onnx）
     * @return 是否加载成功
     */
    virtual bool loadModel(const std::string& model_path) = 0;

    /**
     * @brief 设置推理精度（FP32/FP16/INT8）
     * @param precision 精度字符串
     */
    virtual void setPrecision(const std::string& precision) = 0;

    /**
     * @brief 设置批处理大小
     * @param batch_size 批大小，>1 时启用动态批处理
     */
    virtual void setBatchSize(int batch_size) = 0;

    virtual void setDeviceId(int device_id) { (void)device_id; }

    /**
     * @brief 设置模型输入尺寸要求 [宽, 高]
     * @param width 输入宽度
     * @param height 输入高度
     */
    virtual void setInputSize(int width, int height) = 0;

    /**
     * @brief 获取当前模型输入尺寸要求 [宽, 高]
     */
    virtual std::pair<int, int> getInputSize() const = 0;

    /**
     * @brief 设置模型类别名称列表
     * @param names 类别名称列表
     */
    virtual void setClassNames(const std::vector<std::string>& names) = 0;

    /**
     * @brief 获取模型类别名称列表
     */
    virtual std::vector<std::string> getClassNames() const = 0;

    /**
     * @brief 设置检测器类型
     * @param type 检测器类型枚举值
     */
    virtual void setDetectorType(DetectorType type) = 0;

    /**
     * @brief 获取当前检测器类型
     * @return 检测器类型枚举值
     */
    virtual DetectorType getDetectorType() const = 0;

    /** 模型角色：person_behavior_det / scene_det / boundary_det / ... */
    const std::string& getModelRole() const { return model_metadata_.role; }
    /** 模型支持的告警场景类别（ITEM_*） */
    const std::vector<std::string>& getModelCategories() const { return model_metadata_.categories; }
    const ModelMetadata& getModelMetadata() const { return model_metadata_; }

    bool configure(const std::string& node_id, const nlohmann::json& params) override {
        (void)node_id;
        model_metadata_.parse(params);
        if (!params.contains("detector_config")) {
            return true;
        }
        const auto& detector_config = params["detector_config"];
        if (detector_config.contains("input_size")) {
            const auto& input_size = detector_config["input_size"];
            setInputSize(input_size.value("width", 640), input_size.value("height", 640));
        }
        // batch_inference 必须先于 batch_size 解析：batched 客户端会把
        // 本地 batch_size 固定为 1，避免单个请求占满共享 worker 的 batch。
        if (detector_config.contains("batch_inference")) {
            setExtraParam("batch_inference", detector_config["batch_inference"]);
        }
        if (detector_config.contains("batch_size")) {
            setBatchSize(detector_config["batch_size"].get<int>());
        }
        if (detector_config.contains("conf_threshold")) {
            setConfidenceThreshold(detector_config["conf_threshold"].get<float>());
        }
        if (detector_config.contains("class_thresholds")) {
            setExtraParam("class_thresholds", detector_config["class_thresholds"]);
        }
        if (detector_config.contains("device_id")) {
            setDeviceId(detector_config["device_id"].get<int>());
        }
        // cuda_graph 必须在 loadModel 之前设置，因为 initEngine 内部
        // 根据 cuda_graph_enabled_ 决定是否预捕获 CUDA Graph。
        if (detector_config.contains("cuda_graph")) {
            setExtraParam("cuda_graph", detector_config["cuda_graph"]);
        }
        if (detector_config.contains("backend")) {
            setInferenceBackendName(detector_config["backend"].get<std::string>());
        }
        if (detector_config.contains("input_nv12")) {
            setExtraParam("input_nv12", detector_config["input_nv12"]);
        }
        if (detector_config.contains("share_model")) {
            setExtraParam("share_model", detector_config["share_model"]);
        }
        if (detector_config.contains("model_path")) {
            std::string model_path = detector_config["model_path"].get<std::string>();
            if (!loadModel(model_path)) {
                LOG_ERROR_FMT("[IInferNode] Failed to load model: {}", model_path);
                return false;
            }
        }
        if (detector_config.contains("model_class_names")) {
            setClassNames(detector_config["model_class_names"].get<std::vector<std::string>>());
        }
        // 推理预算：max_fps=0 表示单路低负载时不限制，多路/高负载时自动降频。
        const nlohmann::json* sched = nullptr;
        if (detector_config.contains("inference") && detector_config["inference"].is_object()) {
            sched = &detector_config["inference"];
        }
        if (sched) {
            const bool enabled = sched->value("enabled", true);
            const int min_fps = sched->value("min_fps", 2);
            const int max_fps = sched->value("max_fps", 0);
            const int priority = sched->value("priority", 1);
            setInferenceBudget(enabled, min_fps, max_fps, priority);
            setInferenceRole(sched->value("role", std::string("stream")));
        }
        return true;
    }

    // 可选：参与全局推理预算调度。默认不影响未接入调度的推理节点。
    virtual void setInferenceBudget(bool /*enabled*/, int /*min_fps*/,
                                    int /*max_fps*/, int /*priority*/) {}

    // 调度角色：stream / record / analyze。
    virtual void setInferenceRole(const std::string& /*role*/) {}

    // 子类可覆盖以处理额外参数（如 cuda_graph）
    virtual void setExtraParam(const std::string& key, const nlohmann::json& value) {
        (void)key; (void)value;
    }

    // 置信度阈值（检测类节点覆盖；其他推理节点可忽略）
    virtual void setConfidenceThreshold(float /*threshold*/) {}

    // 后端名称（"auto"/"tensorrt"/"openvino"/"cpu"...），默认忽略
    virtual void setInferenceBackendName(const std::string& /*name*/) {}

protected:
    ModelMetadata model_metadata_;
};

} // namespace nodes
} // namespace ai_stream
