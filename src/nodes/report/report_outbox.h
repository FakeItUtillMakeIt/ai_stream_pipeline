#pragma once

#include "ai_stream/nodes/i_report_node.h"
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

namespace ai_stream::nodes {

// A single sender owns each destination. Only the serialized webhook body is
// persisted. Credentials and routing are supplied by the running node.
class ReportOutbox {
public:
    ~ReportOutbox();
    bool start(const ReportConfig& config, const std::string& pipeline, const std::string& node);
    bool enqueue(const std::string& body);
    void drainReady();
    void stop();

private:
    using Clock = std::chrono::steady_clock;
    struct Job {
        std::filesystem::path path;
        uintmax_t bytes;
        int attempts = 0;
    };
    void sendLoop();
    void finish(const Job& job);

    ReportConfig config_;
    std::filesystem::path dir_;
    int lock_fd_ = -1;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = true;
    bool sending_ = false;
    std::thread sender_;
    std::multimap<Clock::time_point, Job> jobs_;
    uintmax_t bytes_ = 0;
    size_t count_ = 0;
};

} // namespace ai_stream::nodes
