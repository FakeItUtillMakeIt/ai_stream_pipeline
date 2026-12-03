#include "ai_stream/core/encoder_budget.h"

#include <algorithm>
#include <cstdlib>

namespace ai_stream {
namespace core {

namespace {
int envLimit() {
    const char* raw = std::getenv("AI_STREAM_MAX_NVENC_SESSIONS");
    if (!raw || !*raw) return 12;
    try {
        return std::stoi(raw);
    } catch (...) {
        return 12;
    }
}
} // namespace

EncoderBudget& EncoderBudget::instance() {
    static EncoderBudget budget;
    return budget;
}

EncoderBudget::EncoderBudget() : limit_(envLimit()) {}

bool EncoderBudget::acquire(const std::string& pipeline_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pipeline_id.empty()) return false;
    auto it = leases_.find(pipeline_id);
    if (it != leases_.end()) return it->second;

    if (limit_ <= 0 ||
        static_cast<int>(leases_.size()) < limit_) {
        leases_[pipeline_id] = true;
        fallback_.erase(pipeline_id);
        return true;
    }
    return false;
}

void EncoderBudget::release(const std::string& pipeline_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    leases_.erase(pipeline_id);
    fallback_.erase(pipeline_id);
}

int EncoderBudget::hardwareInUse() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int>(leases_.size());
}

int EncoderBudget::hardwareLimit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return limit_;
}

void EncoderBudget::resetForTest(int limit) {
    std::lock_guard<std::mutex> lock(mutex_);
    leases_.clear();
    fallback_.clear();
    limit_ = limit;
}

void EncoderBudget::recordFallback(const std::string& pipeline_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pipeline_id.empty()) return;
    fallback_.insert(pipeline_id);
}

nlohmann::json EncoderBudget::snapshotJson() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json s;
    s["hw_used"] = static_cast<int>(leases_.size());
    s["hw_limit"] = limit_;
    s["unlimited"] = (limit_ <= 0);
    
    nlohmann::json hw_arr = nlohmann::json::array();
    for (const auto& [pid, _] : leases_) {
        hw_arr.push_back(pid);
    }
    s["hw_pipelines"] = hw_arr;
    
    nlohmann::json fb_arr = nlohmann::json::array();
    for (const auto& pid : fallback_) {
        fb_arr.push_back(pid);
    }
    s["fallback_pipelines"] = fb_arr;
    
    return s;
}

} // namespace core
} // namespace ai_stream
