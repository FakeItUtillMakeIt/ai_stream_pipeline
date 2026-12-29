#pragma once

#include "ai_stream/core/queued_node.h"
#include "ai_stream/core/packet.h"

#include <nlohmann/json.hpp>
#include <string>

namespace ai_stream {
namespace nodes {

/**
 * @brief 在 preprocess 之前标记本帧是否进入 AI 推理。
 *
 * 只写 VideoFramePacket::ai_sample_decided/ai_sample，不丢帧；视频主链路
 * 仍收到每一帧。detection 读取该标志后不再重复调用 scheduler。
 */
class AiSamplerNode : public core::QueuedNode<core::Node> {
public:
    AiSamplerNode();
    ~AiSamplerNode() override;

    bool configureImpl(const std::string& node_id,
                       const nlohmann::json& params) override;

protected:
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;

private:
    bool enabled_ = true;
    std::string detector_node_ = "infer_yolov8";
    int64_t peak_pts_ms_ = -1;
    int64_t media_time_ms_ = 0;
    int64_t last_arrival_ms_ = -1;
    int64_t sample_time_ms_ = 0;
};

} // namespace nodes
} // namespace ai_stream
