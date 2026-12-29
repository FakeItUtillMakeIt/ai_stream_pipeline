// src/nodes/sink/rtmp_sink.cpp
#include "rtmp_sink.h"
#include "ai_stream/core/encoder_budget.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "encoder_base.h"
#include "common/cpu_frame.h"
#include <opencv2/opencv.hpp>

namespace ai_stream {
namespace nodes {

RTMPSinkNode::RTMPSinkNode() : QueuedNode("RTMPSink") {}

RTMPSinkNode::~RTMPSinkNode() { stop(); }

void RTMPSinkNode::setTarget(const std::string& target) {
    output_url_ = target;
    LOG_INFO_FMT("[RTMPSink] Target: {}", output_url_);
}

void RTMPSinkNode::setEncodingParams(int bitrate, const std::string& encoder) {
    if (bitrate > 0) bitrate_ = bitrate;
    if (!encoder.empty()) encoder_name_ = encoder;
}

void RTMPSinkNode::setOutputSize(int width, int height) {
    output_width_ = width;
    output_height_ = height;
}

bool RTMPSinkNode::isConnected() const {
    return connected_;
}

bool RTMPSinkNode::onStartup() {
    if (output_url_.empty()) {
        output_url_ = "rtmp://localhost/live/out1";
        LOG_WARN_FMT("[RTMPSink] Output URL not set, using default: {}", output_url_);
    }

    // 未显式设置 output_size 时延迟到首帧，用输入视频宽高初始化
    if (output_width_ > 0 && output_height_ > 0) {
        if (!initEncoder(output_width_, output_height_)) {
            LOG_ERROR("[RTMPSink] Failed to initialize encoder");
            return false;
        }
    } else {
        LOG_INFO("[RTMPSink] Output size not set, will use first frame dimensions");
    }

    LOG_INFO_FMT("[RTMPSink] Started pushing to {}", output_url_);
    return true;
}

void RTMPSinkNode::onShutdown() {
    closeEncoder();
    LOG_INFO("[RTMPSink] Stopped");
}

void RTMPSinkNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    // STREAM_END：QueuedNode 已置 running_=false，此处只需广播给下游
    if (packet->type == core::PacketType::STREAM_END) {
        LOG_INFO("[RTMPSink] Stream end");
        // Flush the encoder before broadcasting STREAM_END so downstream
        // evidence gets the delayed tail packets before it closes the clip.
        closeEncoder();
        broadcast(packet);
        return;
    }

    if (packet->type != core::PacketType::DECODED_FRAME) return;

    auto frame = std::static_pointer_cast<core::VideoFramePacket>(packet);
    if (!frame) return;
    if (!ensureCpuBgr(frame)) return;

    // 延迟初始化：没有显式 output_size 时取首帧宽高
    if (!encoder_) {
        if (!initEncoder(frame->mat->cols, frame->mat->rows)) {
            LOG_ERROR("[RTMPSink] Failed to initialize encoder on first frame");
            return;
        }
    }

    current_stream_id_ = frame->stream_id;
    if (!encoder_->encodeFrame(frame->mat->data, frame->mat->cols, frame->mat->rows,
                               frame->mat->step, next_pts_++, frame->timestamp_ms)) {
        LOG_ERROR("[RTMPSink] Failed to encode frame");
        connected_ = false;
        return;
    }
    connected_ = true;
    recordMetrics(utils::TimeUtil::currentTimeMs() - in_time_ms_);
}

bool RTMPSinkNode::initEncoder(int width, int height) {
    int w = (output_width_ > 0 && output_height_ > 0) ? output_width_ : width;
    int h = (output_width_ > 0 && output_height_ > 0) ? output_height_ : height;
    if (w <= 0 || h <= 0) {
        LOG_ERROR_FMT("[RTMPSink] Invalid output size {}x{}", w, h);
        return false;
    }

    std::string encoder_name = encoder_name_;
    const bool wants_hardware = encoder_name.empty() ||
        encoder_name == "auto" ||
        encoder_name.find("nvenc") != std::string::npos;
    if (wants_hardware) {
        if (core::EncoderBudget::instance().acquire(pipelineId())) {
            hardware_lease_ = true;
            if (encoder_name.empty()) encoder_name = "auto";
        } else {
            LOG_WARN_FMT("[RTMPSink] NVENC session budget exhausted, falling back to libx264 "
                         "(in_use={}, limit={})",
                         core::EncoderBudget::instance().hardwareInUse(),
                         core::EncoderBudget::instance().hardwareLimit());
            core::EncoderBudget::instance().recordFallback(pipelineId());
            encoder_name = "libx264";
        }
    }

    encoder_ = std::make_unique<RTMPEncoder>();
    // Only pay the encoded-packet copy when an evidence consumer is attached.
    if (!downstreams_.empty()) {
        encoder_->setEncodedPacketCallback([this](core::EncodedFramePacket&& pkt) {
            auto out = std::make_shared<core::EncodedFramePacket>(std::move(pkt));
            out->stream_id = current_stream_id_;
            // 编码包 tap 是同一视频帧的辅助输出；sink FPS 已在 processPacket
            // 中按输入帧统计，这里不能再记一次。
            broadcastWithoutMetrics(out);
        });
    }
    const bool ok = encoder_->init(output_url_, "flv", w, h, bitrate_, encoder_name);
    if (!ok) {
        // 无条件归还：release 同时清租约与降级记录（幂等）。
        // 降级 sink 没有租约，若只在 hardware_lease_ 时归还，
        // fallback 记录会泄漏到下一次运行（误标“软编·降级”）。
        core::EncoderBudget::instance().release(pipelineId());
        hardware_lease_ = false;
    }
    return ok;
}

void RTMPSinkNode::closeEncoder() {
    connected_ = false;
    if (encoder_) {
        encoder_->close();
        encoder_.reset();
    }
    // 无条件归还预算：降级（libx264）sink 没有租约但有 fallback 记录，
    // 停止时必须一并清除，否则大屏会挂着已停管线的“软编·降级”徽标。
    core::EncoderBudget::instance().release(pipelineId());
    hardware_lease_ = false;
}

REGISTER_NODE("rtmp_sink", RTMPSinkNode)

} // namespace nodes
} // namespace ai_stream
