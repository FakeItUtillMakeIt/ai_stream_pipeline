// src/nodes/sink/rtmp_sink.cpp
#include "rtmp_sink.h"
#include "ai_stream/core/encoder_budget.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "encoder_base.h"
#include "encoded_packet_muxer.h"
#include "common/cpu_frame.h"
#include <opencv2/opencv.hpp>

namespace ai_stream {
namespace nodes {

RTMPSinkNode::RTMPSinkNode() : QueuedNode("RTMPSink") {}

RTMPSinkNode::~RTMPSinkNode() { stop(); }

void RTMPSinkNode::setTarget(const std::string& target) {
    output_url_ = target;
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

bool RTMPSinkNode::configureImpl(const std::string& node_id, const nlohmann::json& params) {
    const auto timeout = params.value("io_timeout_ms", int64_t{5000});
    if (timeout < 500 || timeout > 300000) {
        LOG_ERROR("[RTMPSink] Invalid io_timeout_ms");
        return false;
    }
    io_timeout_ms_ = static_cast<int>(timeout);
    return ISinkNode::configure(node_id, params);
}

bool RTMPSinkNode::onStartup() {
    if (output_url_.empty()) {
        output_url_ = "rtmp://localhost/live/out1";
        LOG_WARN_FMT("[RTMPSink] Output URL not set, using default: {}", output_url_);
    }

    network_output_ = output_url_.rfind("rtmp://", 0) == 0 ||
                      output_url_.rfind("rtmps://", 0) == 0;
    next_pts_ = 0;
    sequence_ = 0;
    request_keyframe_ = false;
    retry_encoder_at_ = {};
    // 未显式设置 output_size 时延迟到首帧，用输入视频宽高初始化
    if (output_width_ > 0 && output_height_ > 0) {
        if (!initEncoder(output_width_, output_height_)) {
            LOG_ERROR("[RTMPSink] Failed to initialize encoder");
            return false;
        }
    } else {
        LOG_INFO("[RTMPSink] Output size not set, will use first frame dimensions");
    }

    if (network_output_) {
        publisher_done_ = false;
        publish_queue_.reset();
        publisher_ = std::thread(&RTMPSinkNode::publishLoop, this);
    }
    return true;
}

void RTMPSinkNode::onShutdown() {
    closeEncoder();
    stopPublisher();
    LOG_INFO("[RTMPSink] Stopped");
}

void RTMPSinkNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) return;

    // 自然结束时先排空编码器和发送队列，再通知下游。
    if (packet->type == core::PacketType::STREAM_END) {
        LOG_INFO("[RTMPSink] Stream end");
        closeEncoder();
        stopPublisher();
        broadcast(packet);
        return;
    }

    if (packet->type != core::PacketType::DECODED_FRAME) return;

    auto frame = std::static_pointer_cast<core::VideoFramePacket>(packet);
    if (!frame) return;
    if (!encoder_ && Clock::now() < retry_encoder_at_) {
        recordDropped();
        return;
    }
    if (!ensureCpuBgr(frame)) return;

    // 延迟初始化：没有显式 output_size 时取首帧宽高
    if (!encoder_) {
        if (!initEncoder(frame->mat->cols, frame->mat->rows)) {
            LOG_ERROR("[RTMPSink] Failed to initialize encoder on first frame");
            retry_encoder_at_ = Clock::now() + std::chrono::seconds(1);
            recordDropped();
            return;
        }
    }

    current_stream_id_ = frame->stream_id;
    if (request_keyframe_.exchange(false)) encoder_->requestKeyframe();
    if (!encoder_->encodeFrame(frame->mat->data, frame->mat->cols, frame->mat->rows,
                               frame->mat->step, next_pts_++, frame->timestamp_ms)) {
        LOG_ERROR("[RTMPSink] Failed to encode frame");
        if (!network_output_) connected_ = false;
        recordDropped();
        return;
    }
    if (!network_output_) {
        connected_ = true;
        recordMetrics(utils::TimeUtil::currentTimeMs() - in_time_ms_);
    }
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
    if (network_output_ || !downstreams_.empty()) {
        encoder_->setEncodedPacketCallback([this](core::EncodedFramePacket&& pkt) {
            auto out = std::make_shared<core::EncodedFramePacket>(std::move(pkt));
            out->stream_id = current_stream_id_;
            if (network_output_) {
                const auto result = publish_queue_.pushDroppingOldest({out, Clock::now(), ++sequence_});
                if (result != decltype(publish_queue_)::PushResult::Pushed) recordDropped();
            }
            if (!downstreams_.empty()) broadcastWithoutMetrics(out);
        });
    }
    const bool ok = network_output_
        ? encoder_->initPackets(w, h, bitrate_, encoder_name)
        : encoder_->init(output_url_, "flv", w, h, bitrate_, encoder_name);
    if (!ok) {
        // 失败后清除租约和降级记录，下一帧重试时必须重新初始化。
        core::EncoderBudget::instance().release(pipelineId());
        encoder_.reset();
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
}

void RTMPSinkNode::stopPublisher() {
    if (!publisher_.joinable()) return;
    publisher_done_ = true;
    publish_queue_.stop();
    publisher_.join();
    publish_queue_.clear();
    connected_ = false;
}

void RTMPSinkNode::publishLoop() {
    const auto pid = pipelineId();
    auto& metrics = core::MetricsCollector::instance();
    metrics.setStreamState(pid, name_, "connecting");
    ScopedLogContext log_ctx(pid, name_);
    EncodedPacketMuxer muxer;
    muxer.setNetworkTimeout(running_, io_timeout_ms_);
    Clock::time_point retry_at{};
    auto delay = std::chrono::milliseconds(500);
    uint64_t previous = 0;
    bool waiting_key = true;
    bool requested = false;
    for (;;) {
        PendingPacket item;
        if (!publish_queue_.pop(item)) {
            if (publisher_done_ && publish_queue_.size() == 0) break;
            continue;
        }
        if (!running_) break;
        const auto now = Clock::now();
        const auto& packet = *item.packet;
        if (item.sequence != previous + 1) waiting_key = true;
        previous = item.sequence;

        // 连接阻塞时跳过过期包。中间丢包后，不能继续发送依赖旧参考帧的 P/B 帧。
        if (now < retry_at || now - item.queued > std::chrono::seconds(1)) {
            waiting_key = true;
            recordDropped();
            continue;
        }
        if (waiting_key && !packet.keyframe) {
            if (!requested) {
                request_keyframe_ = true;
                requested = true;
            }
            recordDropped();
            continue;
        }

        if (!muxer.isOpen() && retry_at != Clock::time_point{}) metrics.recordReconnect(pid, name_);
        if (!muxer.isOpen() && muxer.open(output_url_, "flv", packet) &&
            Clock::now() - item.queued > std::chrono::seconds(1)) {
            // 握手本身也可能很慢。首包过期时保持连接，等待新关键帧归零时间戳。
            request_keyframe_ = true;
            requested = true;
            recordDropped();
            continue;
        }
        if (!muxer.isOpen() || !muxer.write(packet)) {
            connected_ = false;
            muxer.close();
            recordDropped();
            if (!running_) break;
            metrics.setStreamState(pid, name_, "reconnecting");
            LOG_WARN_FMT("[RTMPSink] Publish interrupted, retry in {} ms", delay.count());
            retry_at = Clock::now() + delay;
            delay = std::min(delay * 2, std::chrono::milliseconds(5000));
            waiting_key = true;
            requested = false;
            continue;
        }

        if (!connected_.exchange(true)) {
            metrics.setStreamState(pid, name_, "connected");
            LOG_INFO("[RTMPSink] Publishing");
        }
        waiting_key = false;
        requested = false;
        delay = std::chrono::milliseconds(500);
        recordMetrics(std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - item.queued).count());
    }
    metrics.setStreamState(pid, name_, "stopped");
}

REGISTER_NODE("rtmp_sink", RTMPSinkNode)

} // namespace nodes
} // namespace ai_stream
