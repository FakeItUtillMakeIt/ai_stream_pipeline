// src/nodes/evidence/video_rollover.cpp
#include "video_rollover.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <filesystem>

namespace ai_stream {
namespace nodes {

VideoRollover::VideoRollover() = default;

VideoRollover::~VideoRollover() {
    stop();
}

void VideoRollover::configure(const VideoRolloverConfig& config) {
    config_ = config;
    if (config_.check_interval_min == 0) config_.check_interval_min = 10;
    LOG_INFO_FMT("[VideoRollover] Configured: dir={}, snapshot_dir={}, retention={}h, interval={}min",
                 config_.video_dir,
                 config_.snapshot_dir.empty() ? std::string("-") : config_.snapshot_dir,
                 config_.retention_hours, config_.check_interval_min);
}

void VideoRollover::start() {
    if (!config_.enabled || config_.retention_hours == 0) {
        LOG_INFO("[VideoRollover] Disabled, not starting");
        return;
    }

    if (running_) return;

    running_ = true;
    stop_flag_ = false;
    worker_ = std::thread(&VideoRollover::rolloverLoop, this);
    LOG_INFO("[VideoRollover] Started");
}

void VideoRollover::stop() {
    if (!running_.exchange(false)) return;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_flag_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    LOG_INFO("[VideoRollover] Stopped");
}

void VideoRollover::forceCheck() {
    cleanupExpiredFiles();
}

void VideoRollover::rolloverLoop() {
    ScopedLogContext log_ctx(log_pipeline_, log_node_);
    // 启动时先检查并清理一次过期文件，之后按周期清理
    cleanupExpiredFiles();
    while (!stop_flag_) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait_for(lock, std::chrono::minutes(config_.check_interval_min),
                         [this] { return stop_flag_.load(); });
        }
        if (stop_flag_) break;
        cleanupExpiredFiles();
    }
}

void VideoRollover::cleanupExpiredFiles() {
    namespace fs = std::filesystem;
    if (!config_.enabled || config_.retention_hours == 0) return;
    const auto now = fs::file_time_type::clock::now();
    const auto retention = std::chrono::hours(config_.retention_hours);
    size_t deleted = 0;

    const std::string dirs[] = {config_.video_dir, config_.snapshot_dir};
    for (int i = 0; i < 2; ++i) {
        const auto& dir = dirs[i];
        if (dir.empty() || (i == 1 && dir == dirs[0])) continue;
        std::error_code ec;
        if (!fs::is_directory(fs::symlink_status(dir, ec))) continue;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (stop_flag_) break;
            const auto& file = *it;
            const auto ext = file.path().extension();
            if (!((ext == ".mp4" && dir == config_.video_dir) ||
                  (ext == ".jpg" && dir == config_.snapshot_dir))) continue;
            std::error_code error;
            if (!fs::is_regular_file(file.symlink_status(error))) continue;
            const auto modified = file.last_write_time(error);
            if (error || modified >= now) continue;
            // 避免将超长保留期转换为纳秒导致溢出。
            if (std::chrono::duration_cast<std::chrono::hours>(now - modified) < retention) continue;
            if (fs::remove(file.path(), error)) ++deleted;
            else if (error) LOG_WARN_FMT("[VideoRollover] Cannot remove {}: {}",
                                         file.path().string(), error.message());
        }
        if (ec) LOG_WARN_FMT("[VideoRollover] Cannot scan {}: {}", dir, ec.message());
    }

    if (deleted > 0) {
        const auto total = deleted_count_.fetch_add(deleted) + deleted;
        LOG_INFO_FMT("[VideoRollover] Cleaned up {} expired files (total: {})", deleted, total);
    }
}

} // namespace nodes
} // namespace ai_stream
