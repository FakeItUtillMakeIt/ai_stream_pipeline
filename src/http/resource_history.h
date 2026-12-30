#pragma once

#include "ai_stream/core/metrics.h"
#include <nlohmann/json.hpp>
#include <array>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>

namespace ai_stream::http {

// One hour in memory. A missing sensor is never averaged as 0% utilization.
class ResourceHistory {
    using Json = nlohmann::json;
    static constexpr std::array<const char*, 5> names = {"cpu", "gpu", "ram", "vram", "disk"};
    struct Sample {
        int64_t timestamp;
        std::array<int, names.size()> values;
    };
    struct Alarm {
        int high = 0;
        int low = 0;
        int64_t since = 0;
    };
    std::array<Alarm, names.size()> alarms_{};
    std::array<int, names.size()> limits_;
    std::deque<Sample> samples_;
    mutable std::mutex mutex_;

    static int limit(const char* key, int fallback) {
        const char* value = std::getenv(key);
        if (!value) return fallback;
        const auto end = value + std::strlen(value);
        int n = 0;
        const auto r = std::from_chars(value, end, n);
        return r.ec == std::errc{} && r.ptr == end && n >= 0 && n <= 100 ? n : fallback;
    }

    static int percent(double used, double total) {
        if (!std::isfinite(used) || !std::isfinite(total) || used < 0 || total <= 0 || used > total)
            return -1;
        return static_cast<int>(100.0 * used / total);
    }

public:
    static constexpr int interval = 5;
    using Limits = std::array<int, names.size()>;
    ResourceHistory() : limits_{limit("AI_STREAM_WARN_CPU", 95), limit("AI_STREAM_WARN_GPU", 98),
                                limit("AI_STREAM_WARN_RAM", 90), limit("AI_STREAM_WARN_VRAM", 95),
                                limit("AI_STREAM_WARN_DISK", 90)} {}
    explicit ResourceHistory(Limits limits) : limits_(limits) {}

    int diskLimit() const { return limits_.back(); }

    void record(int64_t timestamp, const core::MetricsCollector::SystemMetrics& s) {
        Sample sample{timestamp, {s.cpu_usage_percent, s.gpu_util_percent,
            percent(s.memory_used_mb, s.memory_total_mb),
            percent(s.gpu_memory_mb, s.gpu_memory_total_mb),
            percent(s.disk_used_gb, s.disk_total_gb)}};
        std::lock_guard<std::mutex> lock(mutex_);
        if (!samples_.empty() && timestamp < samples_.back().timestamp) {
            samples_.clear();
            alarms_ = {};
        }
        for (size_t i = 0; i < names.size(); ++i) {
            auto& alarm = alarms_[i];
            auto& v = sample.values[i];
            if (v < 0 || v > 100) v = -1;
            if (v < 0 || !limits_[i]) {
                alarm = {};
                continue;
            }
            if (!alarm.since) {
                alarm.high = v >= limits_[i] ? alarm.high + 1 : 0;
                if (alarm.high == 3) alarm.since = timestamp;
            } else {
                alarm.low = v <= std::max(0, limits_[i] - 5) ? alarm.low + 1 : 0;
                if (alarm.low == 2) alarm = {};
            }
        }
        samples_.push_back(sample);
        while (samples_.size() > 3600 / interval || samples_.front().timestamp <= timestamp - 3600000)
            samples_.pop_front();
    }

    Json summary() const {
        std::lock_guard<std::mutex> lock(mutex_);
        Json data = {{"warnings", Json::array()}, {"window_seconds", 300}, {"interval_seconds", interval}};
        if (samples_.empty()) return data;
        const auto& last = samples_.back();
        data["timestamp_ms"] = last.timestamp;
        for (size_t i = 0; i < names.size(); ++i) {
            int count = 0, sum = 0, peak = 0;
            for (auto it = samples_.rbegin(); it != samples_.rend() && it->timestamp > last.timestamp - 300000; ++it) {
                const auto v = it->values[i];
                if (v < 0) continue;
                ++count;
                sum += v;
                peak = std::max(peak, v);
            }
            Json metric = {{"samples", count}, {"limit", limits_[i]}};
            if (last.values[i] >= 0) metric["current"] = last.values[i];
            if (count) {
                metric["avg"] = std::round(10.0 * sum / count) / 10.0;
                metric["peak"] = peak;
            }
            if (alarms_[i].since) {
                metric["since_ms"] = alarms_[i].since;
                data["warnings"].push_back(names[i]);
            }
            data[names[i]] = std::move(metric);
        }
        return data;
    }

    Json history(int minutes) const {
        std::deque<Sample> copy;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            copy = samples_;
        }
        Json rows = Json::array();
        for (const auto& s : copy) {
            if (s.timestamp <= copy.back().timestamp - 60000LL * minutes) continue;
            Json row = {{"timestamp_ms", s.timestamp}};
            for (size_t i = 0; i < names.size(); ++i)
                if (s.values[i] >= 0) row[names[i]] = s.values[i];
            rows.push_back(std::move(row));
        }
        return {{"interval_seconds", interval}, {"samples", std::move(rows)}};
    }
};
} // namespace ai_stream::http
