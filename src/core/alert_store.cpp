// src/core/alert_store.cpp
#include "ai_stream/core/alert_store.h"
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <unordered_map>

namespace fs = std::filesystem;
using nlohmann::json;

namespace ai_stream {
namespace core {

namespace {

bool isDigits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(),
                                     [](unsigned char c) { return std::isdigit(c) != 0; });
}

// alerts-YYYYMMDD[.N].jsonl
bool parseAlertFileName(const std::string& fn, std::string& date, int& slice) {
    const std::string prefix = "alerts-";
    const std::string suffix = ".jsonl";
    if (fn.size() <= prefix.size() + suffix.size()) return false;
    if (fn.compare(0, prefix.size(), prefix) != 0) return false;
    if (fn.compare(fn.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
    const std::string core = fn.substr(prefix.size(), fn.size() - prefix.size() - suffix.size());
    if (core.size() < 8 || !isDigits(core.substr(0, 8))) return false;
    date = core.substr(0, 8);
    if (core.size() == 8) { slice = 0; return true; }
    if (core[8] != '.' || core.size() == 9) return false;
    const std::string digits = core.substr(9);
    if (!isDigits(digits)) return false;
    try { slice = std::stoi(digits); } catch (...) { return false; }
    return true;
}

std::string jsonString(const json& r, const char* key) {
    auto it = r.find(key);
    return (it != r.end() && it->is_string()) ? it->get<std::string>() : std::string();
}

int64_t jsonMs(const json& r, const char* key) {
    auto it = r.find(key);
    if (it == r.end() || !it->is_number()) return 0;
    if (it->is_number_unsigned()) return static_cast<int64_t>(it->get<uint64_t>());
    if (it->is_number_integer()) return it->get<int64_t>();
    return static_cast<int64_t>(it->get<double>());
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
    loadLocked();
    pruneOldLocked();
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
    auto mk = [&](int slice) -> std::string {
        std::string name = slice == 0 ? ("alerts-" + d + ".jsonl")
                                      : ("alerts-" + d + "." + std::to_string(slice) + ".jsonl");
        return (fs::path(state_dir_) / name).string();
    };
    std::string path = mk(cur_slice_);
    std::error_code ec;
    while (fs::exists(path, ec) && fs::file_size(path, ec) > (std::uintmax_t)max_file_bytes_) {
        cur_slice_++; path = mk(cur_slice_);
    }
    return path;
}

void AlertStore::pruneOldLocked() {
    std::error_code ec;
    std::time_t t = std::time(nullptr) - (std::time_t)retention_days_ * 86400;
    std::tm lt{}; localtime_r(&t, &lt);
    char buf[16]; std::strftime(buf, sizeof(buf), "%Y%m%d", &lt);
    std::string cutoff = buf;
    if (!fs::is_directory(state_dir_, ec)) return;
    for (const auto& e : fs::directory_iterator(state_dir_, ec)) {
        std::string fn = e.path().filename().string();
        if (fn.rfind("alerts-", 0) != 0 || fn.size() < 15) continue;
        std::string date = fn.substr(7, 8);
        if (date < cutoff) fs::remove(e.path(), ec);
    }
}

std::string AlertStore::uidOf(const json& r) {
    return recordUidOf(r);
}

void AlertStore::loadLocked() {
    recs_.clear(); proc_.clear();
    std::error_code ec;
    if (fs::exists(proc_path_, ec)) {
        std::ifstream in(proc_path_); json j;
        try { in >> j; if (j.is_object()) for (auto& kv : j.items()) proc_[kv.key()] = kv.value(); } catch (...) {}
    }
    // 收集 alerts-YYYYMMDD[.N].jsonl
    std::vector<std::pair<std::string, std::string>> files;  // (date, path) 升序
    if (fs::is_directory(state_dir_, ec)) {
        for (const auto& e : fs::directory_iterator(state_dir_, ec)) {
            std::string fn = e.path().filename().string();
            if (fn.rfind("alerts-", 0) != 0 || fn.find(".jsonl") == std::string::npos) continue;
            if (fn.size() < 15) continue;
            files.push_back({fn.substr(7, 8), e.path().string()});
        }
    }
    std::sort(files.begin(), files.end());
    // 只取最近 load_days_ 个不同日期
    std::vector<std::string> dates;
    for (auto it = files.rbegin(); it != files.rend(); ++it) {
        if (dates.size() >= (size_t)load_days_) break;
        if (std::find(dates.begin(), dates.end(), it->first) == dates.end()) dates.push_back(it->first);
    }
    // 旧→新读入选文件（保证同 uid 后读的行覆盖）。
    // uid 索引避免 O(n²) 扫描：告警文件到几十 MB 时启动会从分钟级降到秒级。
    std::vector<json> merged;
    std::unordered_map<std::string, size_t> uid_index;
    for (auto& f : files) {
        if (std::find(dates.begin(), dates.end(), f.first) == dates.end()) continue;
        std::ifstream in(f.second); std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            try {
                json r = json::parse(line);
                std::string uid = uidOf(r);
                r["uid"] = uid;
                auto it = uid_index.find(uid);
                if (it != uid_index.end()) {
                    merged[it->second].merge_patch(r);
                } else {
                    uid_index.emplace(std::move(uid), merged.size());
                    merged.push_back(std::move(r));
                }
            } catch (...) {}
        }
    }
    std::sort(merged.begin(), merged.end(), [](const json& a, const json& b) {
        return a.value("ts", (int64_t)0) > b.value("ts", (int64_t)0);
    });
    if (merged.size() > cap_) {
        merged.resize(cap_);
        merged.shrink_to_fit();   // 释放大文件载入时的高水位容量
    }
    for (auto& r : merged) {
        std::string uid = r.value("uid", "");
        auto it = proc_.find(uid);
        r["proc"] = (it != proc_.end() && it->second.contains("proc")) ? it->second["proc"].get<std::string>() : std::string("new");
    }
    recs_ = std::move(merged);
    cur_date_ = todayStr(); cur_slice_ = 0;
}

bool AlertStore::patchExisting(const std::string& uid, const json& patch) {
    std::lock_guard<std::mutex> lk(m_);
    for (auto& r : recs_) {
        if (r.value("uid", "") == uid) {
            r.merge_patch(patch);
            std::string ef = currentEventsFileLocked();
            std::error_code ec; fs::create_directories(fs::path(ef).parent_path(), ec);
            std::ofstream out(ef, std::ios::app);
            if (out) out << r.dump() << "\n";
            return true;
        }
    }
    return false;
}

void AlertStore::append(json record) {
    std::lock_guard<std::mutex> lk(m_);
    // 部分调用方（如 VLM 闸门审计）只写 post_gate，不带 ts；
    // 这里统一补当前墙钟时间，避免告警记录时间显示为 "-"。
    if (!record.contains("ts") || !record["ts"].is_number() ||
        record["ts"].get<int64_t>() <= 0) {
        record["ts"] = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }
    std::string uid = uidOf(record);
    record["uid"] = uid;
    json persisted;
    bool found = false;
    for (auto& r : recs_) {
        if (r.value("uid", "") == uid) { r.merge_patch(record); persisted = r; found = true; break; }
    }
    if (!found) {
        record["proc"] = std::string("new");
        recs_.insert(recs_.begin(), record);
        if (recs_.size() > cap_) recs_.resize(cap_);
        persisted = record;
    }
    std::string ef = currentEventsFileLocked();
    std::error_code ec; fs::create_directories(fs::path(ef).parent_path(), ec);
    std::ofstream out(ef, std::ios::app);
    if (out) out << persisted.dump() << "\n";
}

static bool matchText(const json& r, const std::string& q) {
    if (q.empty()) return true;
    std::string hay;
    auto low = [](std::string s) { for (auto& c : s) c = (char)std::tolower((unsigned char)c); return s; };
    hay += low(r.value("pipeline", "")) + " ";
    hay += low(r.value("description", "")) + " " + low(r.value("type", "")) + " ";
    if (r.contains("alert") && r["alert"].is_object()) {
        const json& a = r["alert"];
        hay += low(a.value("alert_name", "")) + " " + low(a.value("alert_type_name", "")) + " " + low(a.value("description", "")) + " ";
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
        if (!pipeline.empty() && r.value("pipeline", "") != pipeline) continue;
        std::string rtype = r.value("type", "");
        if (rtype.empty() && r.contains("alert") && r["alert"].is_object()) rtype = r["alert"].value("alert_type_name", "");
        if (!type.empty() && rtype != type) continue;
        std::string rp = r.value("proc", "new");
        if (!proc.empty() && proc != "all" && rp != proc) continue;
        std::string rdec;
        if (r.contains("post_gate") && r["post_gate"].is_object()) {
            rdec = r["post_gate"].value("decision", "");
        }
        if (!decision.empty() && decision != "all") {
            if (decision == "none") {
                if (!rdec.empty()) continue;
            } else if (rdec != decision) {
                continue;
            }
        }
        int64_t ts = r.value("ts", (int64_t)0);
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
    std::lock_guard<std::mutex> lk(m_);
    bool found = false;
    for (auto& r : recs_) {
        if (r.value("uid", "") == uid) { r["proc"] = proc; found = true; break; }
    }
    if (!found) return false;
    json p = {{"proc", proc}, {"note", note}, {"by", by}, {"ts", (int64_t)0}};
    proc_[uid] = p;
    persistProcLocked();
    return true;
}

void AlertStore::persistProcLocked() {
    if (proc_path_.empty()) return;
    json j = json::object();
    for (auto& kv : proc_) j[kv.first] = kv.second;
    std::error_code ec; fs::create_directories(fs::path(proc_path_).parent_path(), ec);
    std::ofstream out(proc_path_, std::ios::trunc);
    if (out) out << j.dump(2);
}

json AlertStore::stats(const std::string& pipeline) {
    std::lock_guard<std::mutex> lk(m_);
    json s = {{"new", 0}, {"ack", 0}, {"dismiss", 0}, {"resolve", 0}, {"total", 0}};
    std::map<std::string, int> type_counts;
    std::map<std::string, int> decision_counts;
    std::map<std::string, int> day_counts;
    for (const auto& r : recs_) {
        if (!pipeline.empty() && r.value("pipeline", "") != pipeline) continue;
        s["total"] = s["total"].get<int>() + 1;
        std::string p = r.value("proc", "new");
        if (s.contains(p)) s[p] = s[p].get<int>() + 1;

        std::string type = r.value("type", "");
        if (type.empty() && r.contains("alert") && r["alert"].is_object()) {
            type = r["alert"].value("alert_type_name", "");
        }
        if (!type.empty()) type_counts[type]++;

        std::string dec = "none";
        if (r.contains("post_gate") && r["post_gate"].is_object()) {
            const std::string d = r["post_gate"].value("decision", "");
            if (!d.empty()) dec = d;
        }
        decision_counts[dec]++;

        const int64_t ts = r.value("ts", (int64_t)0);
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
    int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::system_clock::now().time_since_epoch()).count();
    const int64_t day = 86400000LL;
    json out = json::object();
    for (const auto& r : recs_) {  // 新→旧，首个即该管道最近一条
        std::string p = r.value("pipeline", "");
        if (p.empty()) continue;
        int64_t ts = r.value("ts", (int64_t)0);
        if (!out.contains(p)) {
            json e;
            e["ts"] = ts;
            e["type"] = r.value("type", "");
            e["level"] = r.value("level", "");
            e["count24h"] = 0;
            out[p] = e;
        }
        if (now - ts <= day) out[p]["count24h"] = out[p]["count24h"].get<int>() + 1;
    }
    return out;
}

json aggregateAlertHistory(const std::string& state_dir, const json& proc_status,
                           int64_t from_ms, int64_t to_ms,
                           const std::string& pipeline, const std::string& type,
                           size_t max_records, bool& truncated) {
    truncated = false;

    std::string from_day;
    if (from_ms > 0) from_day = localDay(from_ms, "%Y%m%d");

    struct HistoryFile { std::string date; int slice; std::string path; };
    std::vector<HistoryFile> files;
    std::error_code ec;
    if (fs::is_directory(state_dir, ec)) {
        for (const auto& e : fs::directory_iterator(state_dir, ec)) {
            std::string fn = e.path().filename().string();
            std::string date;
            int slice = 0;
            if (!parseAlertFileName(fn, date, slice)) continue;
            // 文件名日期早于起始日 → 不可能有范围内记录（起始日未知时不跳）
            if (!from_day.empty() && date < from_day) continue;
            files.push_back({date, slice, e.path().string()});
        }
    }
    std::sort(files.begin(), files.end(), [](const HistoryFile& a, const HistoryFile& b) {
        if (a.date != b.date) return a.date < b.date;
        return a.slice < b.slice;
    });

    // 旧→新读入，同 uid 后读的行 merge_patch 覆盖（与 loadLocked 一致）。
    std::vector<json> merged;
    std::unordered_map<std::string, size_t> uid_index;
    for (const auto& f : files) {
        std::ifstream in(f.path);
        if (!in) continue;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            try {
                json r = json::parse(line);
                if (!r.is_object()) continue;
                std::string uid = recordUidOf(r);
                r["uid"] = uid;
                auto it = uid_index.find(uid);
                if (it != uid_index.end()) {
                    merged[it->second].merge_patch(r);
                } else {
                    if (merged.size() >= max_records) { truncated = true; continue; }
                    uid_index.emplace(uid, merged.size());
                    merged.push_back(std::move(r));
                }
            } catch (...) {}
        }
    }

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
