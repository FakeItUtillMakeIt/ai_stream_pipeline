#pragma once

#include "ai_stream/core/metrics.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <chrono>

namespace ai_stream::core {

// 资源监控线程独占。管线全部停下时尽快归还空闲页，持续空闲只保留周期检查。
class AllocatorTrimSchedule {
public:
    using Clock = std::chrono::steady_clock;

    explicit AllocatorTrimSchedule(int interval_s = mallocTrimIntervalS(),
                                   Clock::time_point start = Clock::now())
        : interval_(interval_s), last_trim_(start) {}

    bool due(int active, Clock::time_point now) {
        if (interval_.count() <= 0) return false;
        const bool became_idle = was_active_ && active == 0;
        if (active >= 0) was_active_ = active > 0;  // -1 表示本次未取得管线锁
        if (!became_idle && now - last_trim_ < interval_) return false;
        last_trim_ = now;
        return true;
    }

    void sample(int active) {
        if (due(active, Clock::now())) {
            const int before = processRssMb();
            trimAllocator();
            const int after = processRssMb();
            if (before != after) {
                LOG_INFO_FMT("[SystemMetrics] malloc_trim: RSS {} MB -> {} MB", before, after);
            }
            MetricsCollector::instance().setMemoryMb(after);
        } else {
            MetricsCollector::instance().setMemoryMb(processRssMb());
        }
    }

private:
    std::chrono::seconds interval_;
    Clock::time_point last_trim_;
    bool was_active_ = false;
};

} // namespace ai_stream::core
