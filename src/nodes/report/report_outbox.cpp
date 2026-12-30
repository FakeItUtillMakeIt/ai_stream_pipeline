#include "report_outbox.h"
#include "utils/http_util.h"
#include "utils/time_util.h"
extern "C" {
#include <libavutil/mem.h>
#include <libavutil/sha.h>
}
#include <algorithm>
#include <fcntl.h>
#include <fstream>
#include <sys/file.h>
#include <unistd.h>

namespace ai_stream::nodes {
namespace fs = std::filesystem;
namespace {
constexpr size_t maxJobs = 256;
constexpr uintmax_t maxBytes = 64 * 1024 * 1024;
constexpr int64_t maxAgeMs = 24 * 3600 * 1000;

// Include authorization in the destination identity to avoid replaying a
// previous tenant's alerts when an endpoint or credential changes.
std::string destination(const ReportConfig& config, const std::string& pipeline,
                        const std::string& node) {
    auto key = nlohmann::json::array({pipeline, node, config.url, config.source,
                                     config.api_key, config.headers}).dump();
    auto* sha = av_sha_alloc();
    if (!sha) return {};
    av_sha_init(sha, 256);
    av_sha_update(sha, reinterpret_cast<const uint8_t*>(key.data()), key.size());
    uint8_t digest[32];
    av_sha_final(sha, digest);
    av_free(sha);
    std::string id;
    constexpr char hex[] = "0123456789abcdef";
    for (uint8_t b : digest) {
        id += hex[b >> 4];
        id += hex[b & 15];
    }
    return id;
}

// <epoch_ms>-<mkstemp suffix>.json
bool validName(const std::string& name) {
    return name.size() == 25 && name[13] == '-' && name.substr(20) == ".json" &&
        std::all_of(name.begin(), name.begin() + 13, [](unsigned char c) { return std::isdigit(c); }) &&
        std::all_of(name.begin() + 14, name.begin() + 20, [](unsigned char c) { return std::isalnum(c); });
}

bool expired(const fs::path& path) {
    return utils::TimeUtil::currentTimeMs() - std::stoll(path.filename().string().substr(0, 13)) >= maxAgeMs;
}

bool writeJob(const fs::path& dir, const std::string& body, fs::path& path) {
    auto temp = (dir / (std::to_string(utils::TimeUtil::currentTimeMs()) + "-XXXXXX.tmp")).string();
    const int fd = ::mkstemps(temp.data(), 4);
    if (fd < 0) return false;
    bool written = false;
    if (auto file = ::fdopen(fd, "wb")) {
        const bool ok = std::fwrite(body.data(), 1, body.size(), file) == body.size();
        written = std::fclose(file) == 0 && ok;
    } else {
        ::close(fd);
    }
    path = fs::path(temp).replace_extension(".json");
    if (written && ::rename(temp.c_str(), path.c_str()) == 0) return true;
    ::unlink(temp.c_str());
    return false;
}
} // namespace

ReportOutbox::~ReportOutbox() { stop(); }

bool ReportOutbox::start(const ReportConfig& config, const std::string& pipeline,
                         const std::string& node) {
    stop();
    const auto id = destination(config, pipeline, node);
    if (id.empty()) return false;
    const char* state = std::getenv("AI_STREAM_STATE_DIR");
    dir_ = fs::path(state && *state ? state : "./api_state") / "report_outbox" / id;
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) return false;
    lock_fd_ = ::open(dir_.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (lock_fd_ < 0 || ::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
        stop();
        return false;
    }
    config_ = config;
    if (!config_.api_key.empty()) config_.headers.push_back("Authorization: Bearer " + config_.api_key);
    for (fs::directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
        const auto& path = it->path();
        if (!fs::is_regular_file(it->symlink_status(ec))) continue;
        if (path.extension() == ".tmp" &&
            validName(fs::path(path.filename()).replace_extension(".json").string())) {
            fs::remove(path, ec);
            continue;
        }
        if (!validName(path.filename().string())) continue;
        if (expired(path)) {
            fs::remove(path, ec);
            LOG_WARN("[Report] Expired pending delivery");
            continue;
        }
        auto size = it->file_size(ec);
        if (ec || size > maxBytes - bytes_ || count_ >= maxJobs) {
            stop();
            return false;
        }
        jobs_.emplace(Clock::time_point{}, Job{path, size});
        ++count_;
        bytes_ += size;
    }
    if (ec) {
        stop();
        return false;
    }
    stopping_ = false;
    sender_ = std::thread(&ReportOutbox::sendLoop, this);
    return true;
}

// Natural end of a finite source: allow ready deliveries to finish, but do
// not wait for future backoff timers or an indefinitely unavailable receiver.
void ReportOutbox::drainReady() {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto cutoff = Clock::now();
    wake_.wait_for(lock, std::chrono::seconds(3), [&] {
        return !sending_ && (jobs_.empty() || jobs_.begin()->first > cutoff);
    });
}

void ReportOutbox::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    if (sender_.joinable()) sender_.join();
    jobs_.clear();
    bytes_ = count_ = 0;
    if (lock_fd_ >= 0) ::close(lock_fd_);
    lock_fd_ = -1;
}

bool ReportOutbox::enqueue(const std::string& body) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || count_ >= maxJobs || body.size() > maxBytes - bytes_) return false;
    fs::path path;
    if (!writeJob(dir_, body, path)) return false;
    jobs_.emplace(Clock::now(), Job{path, body.size()});
    bytes_ += body.size();
    ++count_;
    wake_.notify_one();
    return true;
}

void ReportOutbox::finish(const Job& job) {
    std::error_code ec;
    fs::remove(job.path, ec);
    if (ec) {
        LOG_ERROR("[Report] Cannot remove completed delivery, check storage");
        return;
    }
    bytes_ -= job.bytes;
    --count_;
}

void ReportOutbox::sendLoop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stopping_) {
        wake_.notify_all();
        if (jobs_.empty()) {
            wake_.wait(lock);
            continue;
        }
        const auto due = jobs_.begin()->first;
        if (due > Clock::now()) {
            wake_.wait_until(lock, due);
            continue;
        }
        auto job = std::move(jobs_.begin()->second);
        jobs_.erase(jobs_.begin());
        if (expired(job.path)) {
            LOG_WARN("[Report] Expired pending delivery");
            finish(job);
            continue;
        }
        sending_ = true;
        lock.unlock();
        utils::http::Response response;
        try {
            std::ifstream file(job.path, std::ios::binary);
            std::string body(job.bytes, '\0');
            if (!file.read(body.data(), body.size()) || !nlohmann::json::accept(body)) {
                LOG_ERROR("[Report] Cannot read pending delivery");
                response.err = "pending body unavailable";
            } else {
                auto headers = config_.headers;
                headers.push_back("X-AI-Stream-Delivery: " + job.path.stem().string());
                response = utils::http::postJson(config_.url, body, headers,
                                                config_.timeout_ms, config_.connect_timeout_ms, false);
            }
        } catch (...) {
            response.err = "send failed";
        }
        lock.lock();
        sending_ = false;
        ++job.attempts;
        if (response.ok()) {
            LOG_INFO_FMT("[Report] Delivered (http {}, attempts={})", response.status, job.attempts);
            finish(job);
            continue;
        }
        const bool transient = !response.err.empty() || response.status == 408 ||
                               response.status == 429 || response.status >= 500;
        const bool quick = job.attempts <= config_.retries;
        if (!transient || (!quick && (!config_.replay || !config_.retries))) {
            LOG_WARN_FMT("[Report] Delivery failed (http {}, attempts={})", response.status, job.attempts);
            finish(job);
            continue;
        }
        const auto seconds = quick ? 1 << std::min(job.attempts - 1, 4)
                                   : std::min(900, 30 << std::min(job.attempts - config_.retries - 1, 5));
        LOG_WARN_FMT("[Report] Delivery delayed (http {}, retry in {}s)", response.status, seconds);
        jobs_.emplace(Clock::now() + std::chrono::seconds(seconds), std::move(job));
    }
}
} // namespace ai_stream::nodes
