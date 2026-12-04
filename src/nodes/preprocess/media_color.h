#pragma once

#include "ai_stream/core/queued_node.h"
#include "ai_stream/hal/i_image_accelerator.h"

#include <nlohmann/json.hpp>
#include <memory>

namespace ai_stream {
namespace nodes {

/**
 * @brief 媒体面颜色准备节点。
 *
 * 双平面媒体链路（frame_tee → latest_overlay_merge → osd_draw）不经过
 * resize_normalize，NVDEC 硬解的 GPU NV12 帧没有地方转成 draw 需要的
 * BGR。该节点在分叉前做一次、且仅一次 GPU NV12→BGR：
 *
 *   decode(NV12) → media_color → frame_tee
 *                                  ├→ merge → draw(GPU BGR) → sink
 *                                  └→ ai_sampler → resize_normalize（复用 d_bgr，不再转换）
 *
 * 输入已带 CPU BGR（mat/source_mat 为 CV_8UC3）或 GPU BGR（d_bgr_ptr）时
 * 直接透传，不做任何转换；非视频包透传。
 */
class MediaColorNode : public core::QueuedNode<core::Node> {
public:
    MediaColorNode();
    ~MediaColorNode() override;

    bool acceptsGpuFrame() const override { return true; }

    bool configureImpl(const std::string& node_id,
                       const nlohmann::json& params) override;

protected:
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;

private:
    hal::IImageAccelerator* getGpuAccelerator();
    bool convertGpuNv12ToBgr(const std::shared_ptr<core::VideoFramePacket>& frame,
                             std::shared_ptr<core::VideoFramePacket>& out);

    bool ensure_cpu_bgr_ = false;

    hal::ImageAcceleratorPtr gpu_accel_;
    bool gpu_backend_checked_ = false;
    void* cuda_stream_ = nullptr;
    bool owns_cuda_stream_ = false;
};

} // namespace nodes
} // namespace ai_stream
