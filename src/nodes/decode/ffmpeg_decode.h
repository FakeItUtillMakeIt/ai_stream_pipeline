// src/nodes/decode/ffmpeg_decode.h
// 解码节点——使用 VideoDecoderFactory，支持多后端（NVDEC/MPP/DVPP/FFmpeg）
#pragma once

#include "ai_stream/nodes/i_decode_node.h"
#include "ai_stream/core/queued_node.h"
#include "ai_stream/hal/video_decoder_factory.h"
#include "decoder_pool.h"
#include <atomic>
#include <string>
#include <unordered_map>
#include <mutex>
#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace ai_stream {
namespace nodes {

class FFmpegDecodeNode : public core::QueuedNode<IDecodeNode> {
public:
    FFmpegDecodeNode();
    ~FFmpegDecodeNode() override;

    // IDecodeNode 接口实现
    void setDecoderType(const std::string& codec_name) override;
    void setOutputBGR(bool enable) override;
    size_t getActiveDecoderCount() const override;

    // QueuedNode 接口
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;
    bool onStartup() override;
    void onShutdown() override;

    // 快照配置
    void setSnapshotEnabled(bool enabled) override;
    void setSnapshotInterval(int interval) override;
    void setSnapshotDir(const std::string& dir) override;
    void setHwDecodeEnabled(bool enabled) override;
    bool isHwDecodeEnabled() override;
    void setDecoderBackendName(const std::string& name) override;

    // NV12 直通：随包附带紧凑 NV12（供 NV12 输入模型消费）
    void setOutputNV12(bool enable) override;

    // 设置视频编解码后端
    void setVideoDecoderBackend(hal::VideoDecoderBackend backend);

private:
    bool configureImpl(const std::string& node_id, const nlohmann::json& params) override;
    std::shared_ptr<DecoderContext> getOrCreateDecoder(
        uint32_t stream_id, int codec_id,
        const uint8_t* extradata, int extradata_size,
        int width, int height);

    std::shared_ptr<core::VideoFramePacket> makeFrame(
        const core::BasePacket& packet, const hal::DecodedFrame& decoded, DecoderContext& ctx);

    void saveSnapshot(std::shared_ptr<core::VideoFramePacket> frame, int frame_num);

    // 解码器管理（每个 stream_id 一个）
    std::unordered_map<uint32_t, std::shared_ptr<DecoderContext>> decoders_;
    mutable std::mutex mutex_;
    std::atomic<size_t> active_decoders_{0};

    // 配置
    hal::VideoDecoderBackend codec_backend_ = hal::VideoDecoderBackend::AUTO;
    std::string decoder_type_ = "h264";
    bool output_bgr_ = true;
    bool output_nv12_ = false;
    bool gpu_nv12_only_ = false;

    // 快照配置
    std::atomic<bool> snapshot_enabled_{false};
    std::atomic<int> snapshot_interval_{100};
    std::string snapshot_dir_ = "./snapshots";

    int snapshot_count_ = 0;
    int frame_count_ = 0;
    std::atomic<bool> use_hw_{false};
#ifdef WITH_CUDA
    cudaStream_t cuda_stream_ = nullptr;  // 复制无所有权的 NV12 平面
#endif
};

} // namespace nodes
} // namespace ai_stream
