// include/ai_stream/hal/i_video_encoder.h
// 视频硬件编码抽象接口——隔离 MPP / NVENC / DVPP 等后端
//
// 与解码侧（IVideoDecoder / VideoDecoderFactory）对称：
// - 实现位于 src/hal/<platform>/，硬件代码不进入节点层
// - 节点（sink）只通过工厂按后端创建，输入统一 YUV420P 平面数据，
//   输出 AnnexB H.264（keyframe 标记 + pts/dts），由节点负责容器封装
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ai_stream {
namespace hal {

/**
 * @brief 编码配置
 */
struct VideoEncoderConfig {
    int width = 1920;
    int height = 1080;
    int bitrate_kbps = 4000;
    int fps = 25;
    int gop = 25;
    // 硬件后端忽略；FFmpeg 后端用作 avcodec_find_encoder_by_name 的名字
    // （libx264 / h264_nvenc / hevc_nvenc ...）
    std::string codec_name = "libx264";
    int device_id = 0;
    //! 后端是否直接接受 BGR24（内部用 GPU/VIC 做色彩转换）。
    //! true 时 open() 以 BGR 协商 appsrc，节点层可跳过 CPU sws_scale。
    bool prefer_bgr_input = false;
};

/**
 * @brief 编码输出包（数据由实现持有，直到下次 encode/flush）
 */
struct EncodedPacket {
    const uint8_t* data = nullptr;
    size_t size = 0;
    int64_t pts = 0;
    int64_t dts = 0;
    bool keyframe = false;
};

/**
 * @brief 视频编码器抽象接口
 *
 * 输入：YUV420P 平面数据（连续 buffer，w*h*3/2 字节）
 * 输出：AnnexB H.264 码流
 */
class IVideoEncoder {
public:
    virtual ~IVideoEncoder() = default;

    /** 打开编码器；成功后 getExtradata() 返回 AVCC/序列头 */
    virtual bool open(const VideoEncoderConfig& config) = 0;

    /** 编码一帧 YUV420P；输出包追加到 packets */
    virtual bool encode(const uint8_t* yuv420p, size_t size, int64_t pts,
                        std::vector<EncodedPacket>& packets) = 0;

    // open 后查询实际输入模式。选中 BGR 时由后端处理行跨度和缩放，
    // encodeBgr 失败即编码失败，不能再把同一帧按 I420 重复提交。
    virtual bool acceptsBgrInput() const { return false; }

    virtual bool encodeBgr(const uint8_t* /*bgr*/, int /*width*/, int /*height*/,
                           int /*step*/, int64_t /*pts*/,
                           std::vector<EncodedPacket>& /*packets*/) {
        return false;
    }

    /** 刷出内部缓冲 */
    virtual bool flush(std::vector<EncodedPacket>& packets) { (void)packets; return true; }

    /** 请求下一帧编码为关键帧（复用编码器切分文件时使用） */
    virtual void requestKeyframe() {}

    virtual void close() = 0;

    /** 序列头（AnnexB 格式 SPS/PPS；AVCDecoderConfigurationRecord 由 muxer 生成） */
    virtual const uint8_t* getExtradata(size_t& size) const = 0;

    virtual std::string getName() const = 0;
    virtual bool isAvailable() const = 0;
};

using VideoEncoderPtr = std::unique_ptr<IVideoEncoder>;

/**
 * @brief 视频编码器工厂
 */
class VideoEncoderFactory {
public:
    using Creator = std::function<VideoEncoderPtr()>;

    static VideoEncoderFactory& instance();

    void registerBackend(const std::string& name, Creator creator);
    /**
     * 按名称创建后端：
     * - "auto"      : horizon_h264 → mpp_h264 → vaapi_h264 → dvpp_h264 → ffmpeg_h264
     * - "vaapi_h264": Intel/AMD VAAPI 硬编
     * - "dvpp_h264" : Ascend DVPP VENC H.264 硬编
     * - "mpp_h264"  : Rockchip MPP 硬编
     * - "ffmpeg_h264": FFmpeg 软编（codec_name 决定 libx264/nvenc 等）
     * 找不到/不可用返回 nullptr（节点回退默认路径）
     */
    VideoEncoderPtr create(const std::string& name);
    std::vector<std::string> getAvailableBackends() const;

private:
    VideoEncoderFactory() = default;
    std::unordered_map<std::string, Creator> creators_;
};

#define REGISTER_VIDEO_ENCODER(name, class_name) \
    static struct _VideoEncoderRegistrar_##class_name { \
        _VideoEncoderRegistrar_##class_name() { \
            VideoEncoderFactory::instance().registerBackend( \
                name, []() -> VideoEncoderPtr { \
                    return std::make_unique<class_name>(); \
                }); \
        } \
    } _video_encoder_registrar_##class_name;

} // namespace hal
} // namespace ai_stream
