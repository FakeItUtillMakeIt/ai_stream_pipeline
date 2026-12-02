#pragma once

#include "sink/encoder_base.h"
#include "ai_stream/core/packet.h"
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <vector>

inline std::vector<ai_stream::core::EncodedFramePacket> makeTestEncodedPackets(
        const std::string& flv, int frames = 20) {
    using namespace ai_stream;
    std::error_code ec;
    const auto parent = std::filesystem::path(flv).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    nodes::RTMPEncoder enc;
    std::vector<core::EncodedFramePacket> out;
    if (!enc.init(flv, "flv", 64, 64, 500, "libx264")) return out;
    enc.setEncodedPacketCallback([&](const core::EncodedFramePacket& p) {
        out.push_back(p);
    });
    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
    for (int i = 0; i < frames; ++i) {
        enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                        static_cast<int>(bgr.step), i, 1000 + i * 40);
    }
    enc.flush();
    enc.close();
    return out;
}

inline std::shared_ptr<ai_stream::core::InferenceResultPacket> makeTestAlert(int64_t ts) {
    using namespace ai_stream;
    auto p = std::make_shared<core::InferenceResultPacket>();
    p->timestamp_ms = ts;
    rules::AlertResult a;
    a.rule_name = "test";
    p->alert_result.push_back(a);
    return p;
}
