#include "moving_phonecall_detector.h"
#include <cmath>

bool MovingPhonecallDetector::update(const ai_stream::core::InferenceResultPacket::BBox& body,
                                    int64_t timestamp_ms) {
    auto& history = history_[body.track_id];
    if (!history.empty() && timestamp_ms <= history.back().time) history.clear();
    while (!history.empty() && timestamp_ms - history.front().time > 1000) history.pop_front();
    history.push_back({body.x + body.w/2, body.y + body.h/2, body.h, timestamp_ms});

    // Net displacement over a time window rejects jitter and is independent of FPS.
    const auto& first = history.front();
    const auto& last = history.back();
    const auto dt = last.time - first.time;
    if (dt < 250) return false;
    const float distance = std::hypot(last.x - first.x, last.y - first.y);
    constexpr float heights_per_second = 0.5f;
    return distance >= heights_per_second * (first.height + last.height) * 0.5f * dt / 1000.f;
}

void MovingPhonecallDetector::cleanup(const std::unordered_set<int>& active) {
    for (auto it = history_.begin(); it != history_.end();) {
        if (!active.count(it->first)) it = history_.erase(it);
        else ++it;
    }
}
