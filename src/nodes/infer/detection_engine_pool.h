// src/nodes/infer/detection_engine_pool.h
// 共享检测引擎池：同模型配置的多路 pipeline 复用同一个推理引擎，
// 避免 16 路各加载一份模型导致显存翻倍。引擎调用由共享 mutex 串行化；
// 占用方全部释放后条目自动回收。
#pragma once

#include "ai_stream/hal/i_detection_inference_engine.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ai_stream {
namespace nodes {

struct SharedDetectionEngine {
    hal::DetectionInferenceEnginePtr engine;
    std::shared_ptr<std::mutex> mutex = std::make_shared<std::mutex>();
};

class DetectionEnginePool {
public:
    static DetectionEnginePool& instance() {
        static DetectionEnginePool pool;
        return pool;
    }

    // 同一 key 命中时直接返回已加载引擎，不重复调用 create/load。
    // load 失败返回 nullptr，且不缓存失败条目，后续可重试。
    std::shared_ptr<SharedDetectionEngine> acquire(
        const std::string& key,
        const std::function<hal::DetectionInferenceEnginePtr()>& create,
        const std::function<bool(hal::IDetectionInferenceEngine&)>& load) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            auto existing = it->second.lock();
            if (existing && existing->engine) return existing;
        }

        auto engine = create();
        if (!engine) return nullptr;
        if (load && !load(*engine)) return nullptr;

        auto shared = std::make_shared<SharedDetectionEngine>();
        shared->engine = std::move(engine);
        entries_[key] = shared;
        return shared;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
    }

private:
    DetectionEnginePool() = default;
    std::mutex mutex_;
    std::unordered_map<std::string, std::weak_ptr<SharedDetectionEngine>> entries_;
};

} // namespace nodes
} // namespace ai_stream
