#pragma once

#include "ai_stream/core/packet.h"
#include <deque>
#include <unordered_map>
#include <unordered_set>

class MovingPhonecallDetector {
public:
    bool update(const ai_stream::core::InferenceResultPacket::BBox& body, int64_t timestamp_ms);
    void cleanup(const std::unordered_set<int>& active);

private:
    struct Sample { float x, y, height; int64_t time; };
    std::unordered_map<int, std::deque<Sample>> history_;
};
