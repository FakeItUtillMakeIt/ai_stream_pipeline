// include/ai_stream/hal/i_video_decoder.h
// 硬件编解码抽象接口——隔离 NVDEC / VAAPI / MPP / DVPP 等后端
#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include <string>

namespace ai_stream {
namespace hal {

/**
 * @brief 解码后的帧数据
 */
struct DecodedFrame {
    uint8_t* data = nullptr;    // YUV 或 BGR 数据（主机内存）
    int width = 0;
    int height = 0;
    int pitch = 0;
    int format = 0;             // 像素格式（如 AV_PIX_FMT_NV12）
    bool owns_data = false;     // 是否需要释放

    // 多平面格式支持（如 NV12 的 Y 和 UV 平面）
    uint8_t* data_uv = nullptr; // UV 平面数据（NV12/NV21 等）
    int pitch_uv = 0;           // UV 平面 pitch

    // GPU 帧。没有 gpu_owner 时，调用方必须在下一次解码前完成复制。
    bool is_gpu = false;        // 数据是否在设备内存
    uint8_t* d_data = nullptr;  // 设备端 Y 平面
    int d_pitch = 0;
    uint8_t* d_data_uv = nullptr;  // 设备端 UV 平面
    int d_pitch_uv = 0;

    // 调用方填入输入包的帧序号和 PTS，带重排的后端返回输出帧对应的值。
    int64_t frame_id = 0;
    int64_t timestamp_ms = 0;

    // 调用方允许只返回设备 NV12。后端无法提供持久设备平面时仍输出主机数据。
    bool prefer_device_nv12 = false;
    std::shared_ptr<void> gpu_owner;  // 同时持有 Y 和 UV，允许跨线程消费
};

/**
 * @brief 硬件视频编解码抽象接口
 *
 * 封装硬件解码器（NVDEC / MPP / DVPP），
 * 各平台提供自己的实现。如果不需要硬件解码，
 * 可直接使用 FFmpeg 软件解码（ffmpeg_decode 节点）。
 */
class IVideoDecoder {
public:
    virtual ~IVideoDecoder() = default;

    /**
     * @brief 初始化解码器
     * @param codec_name 编码格式名称（如 "h264", "h265"）
     * @param extradata 编码器 extradata（SPS/PPS/VPS）
     * @param extradata_size extradata 大小
     * @return 是否初始化成功
     */
    virtual bool init(const std::string& codec_name,
                      const uint8_t* extradata = nullptr,
                      int extradata_size = 0) = 0;

    /**
     * @brief 解码一帧
     * @param packet_data 编码数据
     * @param packet_size 编码数据大小
     * @param frame 输出帧
     * @return 是否成功
     */
    virtual bool decode(const uint8_t* packet_data, int packet_size,
                        DecodedFrame& frame) = 0;

    /**
     * @brief 释放资源
     */
    virtual void release() = 0;

    /**
     * @brief 获取编解码器名称
     */
    virtual std::string getName() const = 0;

    /**
     * @brief 检查是否可用
     */
    virtual bool isAvailable() const = 0;

    /**
     * @brief 设置源视频分辨率（部分硬件解码器需要在初始化前知道分辨率）
     * 默认空实现，供后端按需覆写。
     */
    virtual void setSourceResolution(int /*width*/, int /*height*/) {}

    // 流结束时逐帧取回延迟输出，返回 false 表示排空完成或后端不支持。
    virtual bool drain(DecodedFrame& /*frame*/) { return false; }
};

using VideoDecoderPtr = std::unique_ptr<IVideoDecoder>;

} // namespace hal
} // namespace ai_stream
