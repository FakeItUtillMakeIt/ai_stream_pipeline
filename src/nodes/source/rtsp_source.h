// src/nodes/source/rtsp_source.h
#pragma once

#include "ai_stream/nodes/i_source_node.h"
#include <condition_variable>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <thread>
#include <atomic>
#include <string>

struct AVFormatContext;
struct AVPacket;

namespace ai_stream {
namespace nodes {

namespace detail {
// Distribute streams across a retry window without sharing RNG state. Stream
// IDs are assigned consecutively, so spread their high bits before scaling.
inline std::chrono::milliseconds reconnectDelay(uint32_t stream, uint64_t retry, int recovery_s) {
    const int base = recovery_s ? recovery_s * 1000
                                : std::min(5000, 500 << std::min<uint64_t>(retry, 4));
    const int spread = std::min(base / 5, 1000);
    const uint32_t phase = stream * 2654435761u + static_cast<uint32_t>(retry) * 2246822519u;
    const int offset = static_cast<int>((uint64_t{phase} * (spread + 1)) >> 32);
    return std::chrono::milliseconds(recovery_s ? base + offset : base - offset);
}
} // namespace detail

class RTSPSourceNode : public ISourceNode {
public:
    RTSPSourceNode();
    ~RTSPSourceNode() override;

    void setUrl(const std::string& url) override;
    void setSourceId(const std::string& id) override;
    void setSkipFrames(int skip_frames) override;
    std::string getUrl() const override;

    bool configure(const std::string& node_id, const nlohmann::json& params) override;
    bool start() override;
    void stop() override;
    bool isRunning() const override{return running_.load();}
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    void workerFunc();
    bool openInput();
    void closeInput();

    std::string url_;
    std::string source_id_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<int64_t> deadline_us_{0};
    std::thread worker_;
    std::mutex retry_mutex_;
    std::condition_variable retry_cv_;
    int64_t io_timeout_us_ = 10000000;
    int reconnect_attempts_ = 10;
    int recovery_interval_s_ = 0;

    // FFmpeg 相关
    AVFormatContext* fmt_ctx_ = nullptr;
    int video_stream_index_ = -1;
    int codec_id_ = 0;                    // 编码格式 ID
    std::vector<uint8_t> extradata_;     // 编码器 extradata (SPS/PPS/VPS)
    int width_ = 0;                       // 视频分辨率
    int height_ = 0;
    uint32_t my_stream_id_ = 0;
    
    int skip_frames_ = 1;
};

} // namespace nodes
} // namespace ai_stream
