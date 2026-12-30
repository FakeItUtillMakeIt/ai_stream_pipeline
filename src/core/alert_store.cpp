// src/core/alert_store.cpp
#include "ai_stream/core/alert_store.h"
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <ctime>
#include <cstdio>
#include <limits>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <sys/stat.h>
#include <chrono>
#include <unordered_map>

namespace fs = std::filesystem;
using nlohmann::json;

namespace ai_stream {
namespace core {

namespace {

constexpr int64_t dayMs = 86400000LL;

int64_t clockMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// 单写者在锁内追加。分隔上次异常退出留下的半行，短写时尽量回滚。
bool appendLine(const std::string& path, const std::string& line) {
    const int fd = ::open(path.c_str(), O_RDWR | O_APPEND | O_CREAT | O_CLOEXEC |
                          O_NOFOLLOW | O_NONBLOCK, 0600);
    if (fd < 0) return false;
    struct stat st {};
    bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode);
    char last = '\n';
    if (ok && st.st_size > 0) ok = ::pread(fd, &last, 1, st.st_size - 1) == 1;
    if (ok) {
        if (last != '\n') ok = ::write(fd, "\n", 1) == 1;
        size_t done = 0;
        while (ok && done < line.size()) {
            auto n = ::write(fd, line.data() + done, line.size() - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) ok = false;
            else done += static_cast<size_t>(n);
        }
        if (!ok && ::ftruncate(fd, st.st_size) != 0) {
            ::close(fd);
            return false;
        }
    }
    return ::close(fd) == 0 && ok;
}

int64_t midnight(int64_t now, int days = 0) {
    auto t = static_cast<std::time_t>(now / 1000);
    std::tm local{};
    localtime_r(&t, &local);
    local.tm_hour = local.tm_min = local.tm_sec = 0;
    local.tm_isdst = -1;
    local.tm_mday += days;
    return int64_t{std::mktime(&local)} * 1000;
}

int64_t windowStart() {
    const auto now = clockMs();
    return std::min(now - dayMs, midnight(now));
}

bool isDigits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(),
                                     [](unsigned char c) { return std::isdigit(c) != 0; });
}

// alerts-YYYYMMDD[.N].jsonl
bool parseAlertFileName(const std::string& fn, std::string& date, int64_t& slice) {
    const std::string prefix = "alerts-";
    const std::string suffix = ".jsonl";
    if (fn.size() <= prefix.size() + suffix.size()) return false;
    if (fn.compare(0, prefix.size(), prefix) != 0) return false;
    if (fn.compare(fn.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
    const std::string core = fn.substr(prefix.size(), fn.size() - prefix.size() - suffix.size());
    if (core.size() < 8 || !isDigits(core.substr(0, 8))) return false;
    date = core.substr(0, 8);
    const int year = std::stoi(date.substr(0, 4));
    const int month = std::stoi(date.substr(4, 2));
    const int day = std::stoi(date.substr(6, 2));
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    const int days[] = {0, 31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (!year || month < 1 || month > 12 || day < 1 || day > days[month]) return false;
    if (core.size() == 8) { slice = 0; return true; }
    if (core[8] != '.' || core.size() == 9) return false;
    const std::string digits = core.substr(9);
    if (digits.front() == '0' || !isDigits(digits)) return false;
    try { slice = std::stoll(digits); } catch (...) { return false; }
    return true;
}

std::string jsonString(const json& r, const char* key) {
    auto it = r.find(key);
    return (it != r.end() && it->is_string()) ? it->get<std::string>() : std::string();
}

std::string storedProc(const std::map<std::string, json>& statuses, const std::string& uid) {
    auto it = statuses.find(uid);
    if (it == statuses.end()) return "new";
    const auto status = jsonString(it->second, "proc");
    return status == "ack" || status == "dismiss" || status == "resolve" ? status : "new";
}

int64_t jsonMs(const json& r, const char* key) {
    auto it = r.find(key);
    if (it == r.end() || !it->is_number()) return 0;
    if (it->is_number_unsigned()) {
        const auto value = it->get<uint64_t>();
        return value <= std::numeric_limits<int64_t>::max() ? static_cast<int64_t>(value) : 0;
    }
    if (it->is_number_integer()) return it->get<int64_t>();
    const double value = it->get<double>();
    constexpr double min_ms = std::numeric_limits<int64_t>::min();
    return value >= min_ms && value < -min_ms ? static_cast<int64_t>(value) : 0;
}

std::string localDay(int64_t ms, const char* fmt) {
    std::time_t tt = static_cast<std::time_t>(ms / 1000);
    std::tm lt{};
    localtime_r(&tt, &lt);
    char buf[16];
    std::strftime(buf, sizeof(buf), fmt, &lt);
    return buf;
}

std::string recordUidOf(const json& r) {
    std::string uid = jsonString(r, "uid");
    if (!uid.empty()) return uid;
    std::string p = jsonString(r, "pipeline");
    std::string a;
    auto it = r.find("alert");
    if (it != r.end() && it->is_object()) a = jsonString(*it, "alert_id");
    if (a.empty()) a = std::to_string(jsonMs(r, "ts"));
    return p + "#" + a;
}

struct HistoryFile {
    std::string date;
    int64_t slice;
    fs::path path;
};

std::vector<HistoryFile> historyFiles(const std::string& dir, const std::string& from_day = {},
                                      bool* failed = nullptr) {
    std::vector<HistoryFile> files;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        HistoryFile file;
        file.path = it->path();
        if (!parseAlertFileName(file.path.filename().string(), file.date, file.slice) ||
            file.date < from_day || !fs::is_regular_file(it->symlink_status(ec))) continue;
        files.push_back(std::move(file));
    }
    if (failed) *failed = static_cast<bool>(ec);
    std::sort(files.begin(), files.end(), [](const HistoryFile& a, const HistoryFile& b) {
        if (a.date != b.date) return a.date < b.date;
        return a.slice < b.slice;
    });
    return files;
}

// 启动恢复和历史统计都按日期、切片号、行号从旧到新合并同一 uid。
std::vector<json> readHistory(const std::vector<HistoryFile>& files, size_t limit, bool& truncated) {
    std::vector<json> merged;
    std::unordered_map<std::string, size_t> index;
    truncated = false;
    for (const auto& file : files) {
        std::ifstream in(file.path);
        std::string line;
        while (std::getline(in, line)) {
            auto record = json::parse(line, nullptr, false);
            if (!record.is_object() || record.empty()) continue;
            if (record.contains("ts") && !record["ts"].is_number()) continue;
            const auto uid = recordUidOf(record);
            record["uid"] = uid;
            const auto it = index.find(uid);
            if (it != index.end()) {
                merged[it->second].merge_patch(record);
            } else if (merged.size() < limit) {
                index.emplace(uid, merged.size());
                merged.push_back(std::move(record));
            } else {
                truncated = true;
            }
        }
    }
    return merged;
}

} // namespace

AlertStore& AlertStore::instance() {
    static AlertStore s;
    return s;
}

std::string AlertStore::makeUid(const std::string& pipeline, const std::string& alert_id,
                                int alert_type, int64_t detect_ms) {
    if (!alert_id.empty()) return pipeline + "#" + alert_id;
    return pipeline + "#" + std::to_string(alert_type) + "@" + std::to_string(detect_ms);
}

void AlertStore::init(const std::string& state_dir) {
    std::lock_guard<std::mutex> lk(m_);
    if (inited_) return;
    std::error_code ec;
    fs::create_directories(state_dir, ec);
    state_dir_ = state_dir;
    proc_path_ = (fs::path(state_dir) / "alert_proc.json").string();
    if (const char* e = std::getenv("AI_STREAM_ALERT_RETENTION_DAYS")) { int v = std::atoi(e); if (v > 0) retention_days_ = v; }
    if (const char* e = std::getenv("AI_STREAM_ALERT_MAX_FILE_MB")) { int v = std::atoi(e); if (v > 0) max_file_bytes_ = (long)v * 1024 * 1024; }
    if (const char* e = std::getenv("AI_STREAM_ALERT_LOAD_DAYS")) { int v = std::atoi(e); if (v > 0) load_days_ = v; }
    const auto cutoff = pruneOldLocked();
    loadLocked();
    compactProcLocked(cutoff);
    inited_ = true;
}

std::string AlertStore::todayStr() const {
    std::time_t t = std::time(nullptr);
    std::tm lt{};
    localtime_r(&t, &lt);
    char buf[16]; std::strftime(buf, sizeof(buf), "%Y%m%d", &lt);
    return buf;
}

// 当天事件文件；跨天重置切片，超 max_file_bytes_ 则当天内 .N 递增
std::string AlertStore::currentEventsFileLocked() {
    std::string d = todayStr();
    if (d != cur_date_) { cur_date_ = d; cur_slice_ = 0; }
    auto mk = [&](int64_t slice) -> std::string {
        std::string name = slice == 0 ? ("alerts-" + d + ".jsonl")
                                      : ("alerts-" + d + "." + std::to_string(slice) + ".jsonl");
        return (fs::path(state_dir_) / name).string();
    };
    std::string path = mk(cur_slice_);
    std::error_code ec;
    while (cur_slice_ < std::numeric_limits<int64_t>::max() &&
           fs::file_size(path, ec) > static_cast<std::uintmax_t>(max_file_bytes_) && !ec) {
        cur_slice_++; path = mk(cur_slice_);
    }
    return path;
}

std::string AlertStore::pruneOldLocked() {
    cleanup_failed_ = false;
    std::error_code ec;
    std::time_t t = std::time(nullptr) - (std::time_t)retention_days_ * 86400;
    std::tm lt{}; localtime_r(&t, &lt);
    char buf[16]; std::strftime(buf, sizeof(buf), "%Y%m%d", &lt);
    std::string cutoff = buf;
    const auto files = historyFiles(state_dir_, {}, &cleanup_failed_);
    if (cleanup_failed_) {
        storageFailureLocked("list");
        return cutoff;
    }
    for (const auto& file : files) {
        if (file.date < cutoff && !fs::remove(file.path, ec) && ec) {
            cleanup_failed_ = true;
            storageFailureLocked("prune");
        }
    }
    return cutoff;
}

void AlertStore::storageFailureLocked(const char* operation) {
    ++storage_errors_;
    if (storage_errors_ == 1 || storage_errors_ % 100 == 0)
        std::fprintf(stderr, "[AlertStore] %s failed, storage errors: %llu\n",
                     operation, static_cast<unsigned long long>(storage_errors_));
}

json AlertStore::storageHealth() {
    std::lock_guard<std::mutex> lk(m_);
    return {{"ok", !event_failed_ && !proc_failed_ && !cleanup_failed_},
            {"errors", storage_errors_}};
}

void AlertStore::compactProcLocked(const std::string& cutoff) {
    if (cleanup_failed_ || proc_read_failed_) return;
    // 保留未加载日期的未知状态。仅删除已确认最后一份事件文件过期的 UID。
    auto expired = [&](const std::string& uid) {
        auto it = last_file_day_.find(uid);
        return it != last_file_day_.end() && it->second < cutoff;
    };
    recs_.erase(std::remove_if(recs_.begin(), recs_.end(), [&](const json& r) {
        return expired(jsonString(r, "uid"));
    }), recs_.end());
    if (std::none_of(proc_.begin(), proc_.end(), [&](const auto& kv) {
        return expired(kv.first);
    })) return;
    json kept = json::object();
    for (const auto& kv : proc_) {
        if (!expired(kv.first)) kept[kv.first] = kv.second;
    }
    if (!writeProcLocked(kept)) {
        proc_failed_ = true;
        storageFailureLocked("compact");
        return;
    }
    for (auto it = proc_.begin(); it != proc_.end();) {
        if (expired(it->first)) it = proc_.erase(it);
        else ++it;
    }
}

void AlertStore::maintain() {
    std::lock_guard<std::mutex> lk(m_);
    if (!inited_) return;
    recent_until_ = 0;
    const auto cutoff = pruneOldLocked();
    compactProcLocked(cutoff);
    for (auto it = last_file_day_.begin(); it != last_file_day_.end();) {
        if (it->second < cutoff && !proc_.count(it->first)) it = last_file_day_.erase(it);
        else ++it;
    }
    const auto oldest = windowStart();
    for (auto it = window_.begin(); it != window_.end();) {
        if (it->second.ts < oldest) it = window_.erase(it);
        else ++it;
    }
}

std::string AlertStore::uidOf(const json& r) {
    return recordUidOf(r);
}

void AlertStore::loadLocked() {
    recs_.clear(); proc_.clear();
    std::error_code ec;
    if (fs::exists(proc_path_, ec) || ec) {
        std::ifstream in(proc_path_);
        auto j = json::parse(in, nullptr, false);
        if (j.is_object()) {
            for (auto& kv : j.items()) proc_[kv.key()] = std::move(kv.value());
        } else {
            proc_read_failed_ = proc_failed_ = true;
            storageFailureLocked("read status");
        }
    }
    bool scanFailed = false;
    auto files = historyFiles(state_dir_, {}, &scanFailed);
    if (scanFailed) {
        cleanup_failed_ = true;
        storageFailureLocked("list");
    }
    cur_date_ = todayStr();
    cur_slice_ = 0;
    // 重启或修改切片大小后继续追加到当天最后一个切片。
    for (const auto& file : files) {
        if (file.date == cur_date_) cur_slice_ = file.slice;
    }
    size_t first = files.size();
    int days = 0;
    while (first > 0) {
        if (first == files.size() || files[first - 1].date != files[first].date) {
            if (++days > load_days_) break;
        }
        --first;
    }
    // 第一遍仅保存每个 UID 的末次时间和首次出现位置。第二遍从入选记录
    // 的最早位置开始，只为最近 cap_ 条重放完整补丁，避免驻留全部图片元数据。
    struct Mark {
        int64_t ts = 0;
        size_t file = 0;
        std::streamoff offset = 0;
        size_t last = 0;
    };
    std::unordered_map<std::string, Mark> marks;
    const auto cutoff = windowStart();
    const auto fromDay = localDay(cutoff, "%Y%m%d");
    bool complete = first == 0 && !scanFailed;
    auto scan = [&](size_t start, std::streamoff offset, auto visit) {
        for (size_t i = start; i < files.size(); ++i) {
            std::ifstream in(files[i].path);
            if (offset) in.seekg(offset);
            std::string line;
            while (std::getline(in, line)) {
                auto row = json::parse(line, nullptr, false);
                if (row.is_object() && !row.empty() &&
                    (!row.contains("ts") || row["ts"].is_number()))
                    visit(i, offset, recordUidOf(row), row);
                else if (!line.empty()) complete = false;
                offset += static_cast<std::streamoff>(line.size()) + 1;
            }
            if (!in.eof() || in.bad()) {
                complete = false;
                event_failed_ = true;
                storageFailureLocked("read");
            }
            offset = 0;
        }
    };
    size_t start = first;
    while (start && files[start - 1].date >= fromDay) --start;
    scan(start, 0, [&](size_t i, std::streamoff offset, const std::string& uid, const json& row) {
        trackRecentLocked(uid, row, cutoff);
        if (proc_.count(uid)) last_file_day_[uid] = files[i].date;
        if (i < first) return;
        auto& mark = marks.try_emplace(uid, Mark{0, i, offset, i}).first->second;
        if (row.contains("ts")) mark.ts = jsonMs(row, "ts");
        mark.last = i;
    });
    if (complete && !cleanup_failed_) {
        // 处理时间也超期且全部保留切片都没有这个 UID 时，重启后可以安全回收。
        const auto oldest = clockMs() - int64_t{retention_days_} * dayMs;
        for (const auto& kv : proc_) {
            const auto ts = jsonMs(kv.second, "ts");
            if (ts > 0 && ts < oldest && !last_file_day_.count(kv.first))
                last_file_day_[kv.first] = "";
        }
    }
    using Entry = decltype(marks)::value_type;
    std::vector<const Entry*> newest;
    for (const auto& entry : marks) newest.push_back(&entry);
    const auto keep = std::min(cap_, newest.size());
    std::partial_sort(newest.begin(), newest.begin() + keep, newest.end(), [](auto a, auto b) {
        if (a->second.ts != b->second.ts) return a->second.ts > b->second.ts;
        return a->first < b->first;
    });
    newest.resize(keep);
    std::unordered_map<std::string, size_t> selected;
    std::pair<size_t, std::streamoff> begin{files.size(), 0};
    for (auto entry : newest) {
        const auto& mark = entry->second;
        begin = std::min(begin, std::make_pair(mark.file, mark.offset));
        last_file_day_[entry->first] = files[mark.last].date;
        selected.emplace(entry->first, selected.size());
    }
    marks.clear();
    recs_.resize(keep);
    scan(begin.first, begin.second, [&](size_t, std::streamoff, const std::string& uid, json& row) {
        const auto it = selected.find(uid);
        if (it == selected.end()) return;
        auto& r = recs_[it->second];
        if (r.is_null()) r = std::move(row);
        else r.merge_patch(row);
        r["uid"] = uid;
        r["proc"] = storedProc(proc_, uid);
    });
    recs_.erase(std::remove_if(recs_.begin(), recs_.end(),
                              [](const json& r) { return r.is_null(); }), recs_.end());
}

void AlertStore::trackRecentLocked(const std::string& uid, const json& row, int64_t cutoff) {
    auto found = window_.find(uid);
    if (!row.contains("ts") && found == window_.end()) return;
    const auto ts = row.contains("ts") ? jsonMs(row, "ts") : found->second.ts;
    if (ts < cutoff) {
        if (found != window_.end()) window_.erase(found);
        return;
    }
    auto& entry = window_[uid];
    entry.ts = ts;
    if (row.contains("pipeline")) entry.pipeline = jsonString(row, "pipeline");
    if (row.contains("type")) entry.type = jsonString(row, "type");
    if (row.contains("level")) entry.level = jsonString(row, "level");
}

void AlertStore::trimCacheLocked() {
    if (recs_.size() <= cap_) return;
    const auto uid = jsonString(recs_.back(), "uid");
    if (!proc_.count(uid)) last_file_day_.erase(uid);
    recs_.pop_back();
}

bool AlertStore::patchExisting(const std::string& uid, const json& patch) {
    std::lock_guard<std::mutex> lk(m_);
    return upsertLocked(uid, patch, true);
}

bool AlertStore::append(json record) {
    std::lock_guard<std::mutex> lk(m_);
    // 部分调用方（如 VLM 闸门审计）只写 post_gate，不带 ts；
    // 这里统一补当前墙钟时间，避免告警记录时间显示为 "-"。
    if (!record.is_object()) return false;
    if (jsonMs(record, "ts") <= 0) {
        record["ts"] = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }
    return upsertLocked(uidOf(record), record, false);
}

bool AlertStore::upsertLocked(const std::string& uid, const json& patch, bool existing_only) {
    if (!patch.is_object() || (patch.contains("ts") && !patch["ts"].is_number())) return false;
    auto it = std::find_if(recs_.begin(), recs_.end(), [&](const json& r) {
        return r.at("uid") == uid;
    });
    if (existing_only && it == recs_.end()) return false;
    json record;
    if (it == recs_.end()) {
        record = patch;
    } else {
        record = *it;
        record.merge_patch(patch);
    }
    record["uid"] = uid;
    record["proc"] = storedProc(proc_, uid);

    if (inited_) {
        const auto path = currentEventsFileLocked();
        const auto line = record.dump() + "\n";
        if (!appendLine(path, line)) {
            std::error_code ec;
            fs::create_directories(state_dir_, ec);
            if (ec || !appendLine(path, line)) {
                event_failed_ = true;
                storageFailureLocked("append");
                return false;
            }
        }
        event_failed_ = false;
        last_file_day_[uid] = cur_date_;
    }
    recent_until_ = 0;
    if (inited_) trackRecentLocked(uid, record, windowStart());
    if (it != recs_.end()) recs_.erase(it);
    const auto ts = jsonMs(record, "ts");
    const auto pos = std::lower_bound(recs_.begin(), recs_.end(), ts, [](const json& r, int64_t time) {
        return jsonMs(r, "ts") > time;
    });
    recs_.insert(pos, std::move(record));
    trimCacheLocked();
    return true;
}

static bool matchText(const json& r, const std::string& q) {
    if (q.empty()) return true;
    std::string hay;
    auto low = [](std::string s) { for (auto& c : s) c = (char)std::tolower((unsigned char)c); return s; };
    hay += low(jsonString(r, "pipeline")) + " ";
    hay += low(jsonString(r, "description")) + " " + low(jsonString(r, "type")) + " ";
    if (r.contains("alert") && r["alert"].is_object()) {
        const json& a = r["alert"];
        hay += low(jsonString(a, "alert_name")) + " " + low(jsonString(a, "alert_type_name")) + " " + low(jsonString(a, "description")) + " ";
    }
    return hay.find(low(q)) != std::string::npos;
}

json AlertStore::query(const std::string& pipeline, const std::string& type, const std::string& proc,
                       const std::string& decision, int64_t from_ms, int64_t to_ms,
                       const std::string& q, int limit, int offset, int& total_out) {
    std::lock_guard<std::mutex> lk(m_);
    json items = json::array();
    int total = 0, idx = 0;
    for (const auto& r : recs_) {
        if (!pipeline.empty() && jsonString(r, "pipeline") != pipeline) continue;
        std::string rtype = jsonString(r, "type");
        if (rtype.empty() && r.contains("alert") && r["alert"].is_object()) rtype = jsonString(r["alert"], "alert_type_name");
        if (!type.empty() && rtype != type) continue;
        std::string rp = r.value("proc", "new");
        if (!proc.empty() && proc != "all" && rp != proc) continue;
        std::string rdec;
        if (r.contains("post_gate") && r["post_gate"].is_object()) {
            rdec = jsonString(r["post_gate"], "decision");
        }
        if (!decision.empty() && decision != "all") {
            if (decision == "none") {
                if (!rdec.empty()) continue;
            } else if (rdec != decision) {
                continue;
            }
        }
        int64_t ts = jsonMs(r, "ts");
        if (from_ms > 0 && ts < from_ms) continue;
        if (to_ms > 0 && ts > to_ms) continue;
        if (!matchText(r, q)) continue;
        if (idx >= offset && (limit <= 0 || (int)items.size() < limit)) items.push_back(r);
        idx++; total++;
    }
    total_out = total;
    json out;
    out["total"] = total;
    out["items"] = items;
    return out;
}

bool AlertStore::setProc(const std::string& uid, const std::string& proc, const std::string& note, const std::string& by) {
    return updateProc(uid, proc, note, by) == ProcResult::Updated;
}

AlertStore::ProcResult AlertStore::updateProc(const std::string& uid, const std::string& proc,
                                               const std::string& note, const std::string& by,
                                               const std::string& expected_proc) {
    std::lock_guard<std::mutex> lk(m_);
    auto it = std::find_if(recs_.begin(), recs_.end(), [&](const json& r) {
        return r.at("uid") == uid;
    });
    if (it == recs_.end()) return ProcResult::NotFound;
    if (!expected_proc.empty() && it->value("proc", "new") != expected_proc)
        return ProcResult::Conflict;
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    json status = {{"proc", proc}, {"note", note}, {"by", by}, {"ts", now}};
    if (!persistProcLocked(uid, status)) {
        proc_failed_ = true;
        storageFailureLocked("ack");
        return ProcResult::StorageError;
    }
    proc_failed_ = false;
    proc_[uid] = std::move(status);
    (*it)["proc"] = proc;
    return ProcResult::Updated;
}

bool AlertStore::persistProcLocked(const std::string& uid, const json& status) {
    if (proc_path_.empty() || proc_read_failed_) return false;
    json all = proc_;
    all[uid] = status;
    return writeProcLocked(all);
}

bool AlertStore::writeProcLocked(const json& all) {
    const auto data = all.dump();
    // 同目录临时文件写完并关闭后再替换，失败时保留原文件和内存状态。
    std::string tmp = proc_path_ + ".XXXXXX";
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) return false;
    bool ok = false;
    if (auto* out = ::fdopen(fd, "w")) {
        const bool written = std::fwrite(data.data(), 1, data.size(), out) == data.size();
        ok = std::fclose(out) == 0 && written;
    } else {
        ::close(fd);
    }
    if (ok && std::rename(tmp.c_str(), proc_path_.c_str()) == 0) return true;
    std::remove(tmp.c_str());
    return false;
}

json AlertStore::stats(const std::string& pipeline) {
    std::lock_guard<std::mutex> lk(m_);
    json s = {{"new", 0}, {"ack", 0}, {"dismiss", 0}, {"resolve", 0}, {"total", 0}};
    std::map<std::string, int> type_counts;
    std::map<std::string, int> decision_counts;
    std::map<std::string, int> day_counts;
    for (const auto& r : recs_) {
        if (!pipeline.empty() && jsonString(r, "pipeline") != pipeline) continue;
        s["total"] = s["total"].get<int>() + 1;
        std::string p = r.value("proc", "new");
        if (s.contains(p)) s[p] = s[p].get<int>() + 1;

        std::string type = jsonString(r, "type");
        if (type.empty() && r.contains("alert") && r["alert"].is_object()) {
            type = jsonString(r["alert"], "alert_type_name");
        }
        if (!type.empty()) type_counts[type]++;

        std::string dec = "none";
        if (r.contains("post_gate") && r["post_gate"].is_object()) {
            const std::string d = jsonString(r["post_gate"], "decision");
            if (!d.empty()) dec = d;
        }
        decision_counts[dec]++;

        const int64_t ts = jsonMs(r, "ts");
        if (ts > 0) {
            std::time_t tt = static_cast<std::time_t>(ts / 1000);
            std::tm lt{};
            localtime_r(&tt, &lt);
            char buf[16];
            std::strftime(buf, sizeof(buf), "%Y-%m-%d", &lt);
            day_counts[buf]++;
        }
    }
    s["types"] = type_counts;
    s["decisions"] = decision_counts;

    json daily = json::array();
    const auto now = std::chrono::system_clock::now();
    for (int offset = 6; offset >= 0; --offset) {
        const auto tp = now - std::chrono::hours(24 * offset);
        const std::time_t tt = std::chrono::system_clock::to_time_t(tp);
        std::tm lt{};
        localtime_r(&tt, &lt);
        char buf[16];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d", &lt);
        daily.push_back({{"date", buf}, {"count", day_counts[buf]}});
    }
    s["daily"] = daily;
    return s;
}

json AlertStore::statsRange(int64_t from_ms, int64_t to_ms,
                            const std::string& pipeline, const std::string& type,
                            bool& truncated, size_t max_records) {
    std::string dir;
    json proc = json::object();
    {
        std::lock_guard<std::mutex> lk(m_);
        dir = state_dir_;
        for (const auto& kv : proc_) proc[kv.first] = kv.second;
    }
    // 聚合会扫描磁盘，放在锁外，避免阻塞 append/query。
    return aggregateAlertHistory(dir, proc, from_ms, to_ms, pipeline, type, max_records, truncated);
}

json AlertStore::recent() {
    std::lock_guard<std::mutex> lk(m_);
    const auto now = clockMs();
    if (now >= recent_at_ && now < recent_until_) return recent_cache_;
    recent_at_ = now;
    const auto today = midnight(now);
    recent_until_ = midnight(now, 1);
    struct Group { const Summary* latest = nullptr; size_t count = 0, today = 0; };
    std::unordered_map<std::string, Group> groups;
    for (auto it = window_.begin(); it != window_.end();) {
        const auto& s = it->second;
        if (s.ts < std::min(today, now - dayMs)) {
            it = window_.erase(it);
            continue;
        }
        if (s.ts > now) recent_until_ = std::min(recent_until_, s.ts);
        else if (s.ts >= now - dayMs) recent_until_ = std::min(recent_until_, s.ts + dayMs + 1);
        if (!s.pipeline.empty() && s.ts <= now) {
            auto& group = groups[s.pipeline];
            if (s.ts >= now - dayMs) ++group.count;
            if (s.ts >= today) ++group.today;
            if (!group.latest || s.ts > group.latest->ts) group.latest = &s;
        }
        ++it;
    }
    json out = json::object();
    for (const auto& kv : groups) {
        const auto& s = *kv.second.latest;
        out[kv.first] = {{"ts", s.ts}, {"type", s.type}, {"level", s.level},
                         {"count24h", kv.second.count}, {"countToday", kv.second.today}};
    }
    // 无近期告警时，仍展示详情缓存中的最后一条。
    for (const auto& r : recs_) {
        const auto p = jsonString(r, "pipeline");
        if (p.empty() || out.contains(p)) continue;
        out[p] = {{"ts", jsonMs(r, "ts")}, {"type", jsonString(r, "type")},
                  {"level", jsonString(r, "level")}, {"count24h", 0}, {"countToday", 0}};
    }
    recent_cache_ = out;
    return out;
}

json aggregateAlertHistory(const std::string& state_dir, const json& proc_status,
                           int64_t from_ms, int64_t to_ms,
                           const std::string& pipeline, const std::string& type,
                           size_t max_records, bool& truncated) {
    const auto from_day = from_ms > 0 ? localDay(from_ms, "%Y%m%d") : std::string();
    const auto merged = readHistory(historyFiles(state_dir, from_day), max_records, truncated);

    json by_status = {{"new", 0}, {"ack", 0}, {"dismiss", 0}, {"resolve", 0}};
    std::map<std::string, int> by_type;
    std::map<std::string, int> by_pipeline;
    std::map<std::string, int> by_day;
    int total = 0;
    for (const auto& r : merged) {
        const int64_t ts = jsonMs(r, "ts");
        if (from_ms > 0 && ts < from_ms) continue;
        if (to_ms > 0 && ts > to_ms) continue;

        const std::string rp = jsonString(r, "pipeline");
        if (!pipeline.empty() && rp != pipeline) continue;

        std::string rtype = jsonString(r, "type");
        auto ait = r.find("alert");
        if (rtype.empty() && ait != r.end() && ait->is_object())
            rtype = jsonString(*ait, "alert_type_name");
        if (!type.empty() && rtype != type) continue;

        const std::string uid = jsonString(r, "uid");
        std::string status;
        if (proc_status.is_object()) {
            auto pit = proc_status.find(uid);
            if (pit != proc_status.end() && pit->is_object())
                status = jsonString(*pit, "proc");
        }
        if (status.empty()) status = jsonString(r, "proc");
        if (status.empty()) status = "new";
        // 未知状态归入 new，保证 by_status 各计数之和等于 total。
        if (!by_status.contains(status)) status = "new";

        total++;
        by_status[status] = by_status[status].get<int>() + 1;
        if (!rtype.empty()) by_type[rtype]++;
        if (!rp.empty()) by_pipeline[rp]++;
        if (ts > 0) by_day[localDay(ts, "%Y-%m-%d")]++;
    }

    json days = json::array();
    for (const auto& kv : by_day) days.push_back({{"date", kv.first}, {"total", kv.second}});

    json out;
    out["total"] = total;
    out["by_status"] = by_status;
    out["by_type"] = by_type;
    out["by_pipeline"] = by_pipeline;
    out["by_day"] = days;
    out["from_ms"] = from_ms;
    out["to_ms"] = to_ms;
    out["truncated"] = truncated;
    return out;
}

} // namespace core
} // namespace ai_stream
