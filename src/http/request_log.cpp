// src/http/request_log.cpp
#include "request_log.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <chrono>
#include <cstdio>
#include <unistd.h>
#include <sys/stat.h>

namespace fs = std::filesystem;

namespace ai_stream {
namespace http {

namespace {
// 只保留安全字符做文件名，避免 id 里带 '/'、'..' 造成路径穿越。
std::string legacyName(const std::string& s)
{
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')
            out += c;
        else
            out += '_';
    }
    if (out.empty()) out = "pipeline";
    return out;
}
// 对每个非文件名字符逐字节转义（包括 % 和 ~），保留不同 ID 的一一对应关系。
std::string encodedName(const std::string& id) {
    constexpr char hex[] = "0123456789ABCDEF";
    std::string name;
    for (unsigned char c : id) {
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.') {
            name += c;
        } else {
            name += '%';
            name += hex[c >> 4];
            name += hex[c & 15];
        }
    }
    return name;
}

bool writeConfig(const fs::path& path, const nlohmann::json& body) {
    const auto data = body.dump(2);
    auto tmp = (path.parent_path() / ".config-XXXXXX").string();
    int fd = ::mkstemp(tmp.data());
    if (fd < 0) return false;
    bool ok = false;
    if (auto* out = ::fdopen(fd, "w")) {
        const bool written = std::fwrite(data.data(), 1, data.size(), out) == data.size();
        ok = std::fclose(out) == 0 && written;
    } else {
        ::close(fd);
    }
    if (ok && std::rename(tmp.c_str(), path.c_str()) == 0) return true;
    std::remove(tmp.c_str());
    return false;
}

nlohmann::json readConfig(const fs::path& path, const std::string& id) {
    std::ifstream in(path);
    if (!in) return nullptr;
    auto cfg = nlohmann::json::parse(in, nullptr, false);
    if (!cfg.is_object() || !cfg.contains("id") || cfg["id"] != id) return nullptr;
    return normalizePipelineConfig(std::move(cfg));
}
}  // namespace

nlohmann::json normalizePipelineConfig(nlohmann::json cfg) {
    if (cfg.is_object() && !cfg.contains("graph") && cfg.contains("nodes")) {
        nlohmann::json graph;
        for (const auto* key : {"nodes", "edges"}) {
            if (cfg.contains(key)) {
                graph[key] = std::move(cfg[key]);
                cfg.erase(key);
            }
        }
        cfg["graph"] = std::move(graph);
    }
    return cfg;
}

RequestLog::RequestLog(std::string state_dir) : state_dir_(std::move(state_dir))
{
    log_path_ = (fs::path(state_dir_) / "requests.log").string();
    std::error_code ec;
    for (const auto* subdir : {"pipelines", "drafts"}) {
        fs::create_directories(fs::path(state_dir_) / subdir, ec);
        if (ec) LOG_WARN_FMT("[RequestLog] Cannot create {}: {}", subdir, ec.message());
    }
    for (const auto& state : finalStates())
        if (state.action != "delete") deployed_[state.id] = state.config;
}

std::string RequestLog::draftRevision(const std::string& id) const {
    // 草稿由 writeConfig 原子替换。使用文件身份和纳秒时间，重启后仍可核对版本。
    std::shared_lock<std::shared_mutex> lock(mutex_);
    const auto path = fs::path(state_dir_) / "drafts" / (encodedName(id) + ".json");
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return {};
    return std::to_string(st.st_ino) + "-" + std::to_string(st.st_mtim.tv_sec) +
           "-" + std::to_string(st.st_mtim.tv_nsec);
}

std::string RequestLog::saveDraft(const std::string& id, const nlohmann::json& body) {
    const auto path = fs::path(state_dir_) / "drafts" / (encodedName(id) + ".json");
    std::lock_guard<std::shared_mutex> lock(mutex_);
    return writeConfig(path, body) ? path.string() : std::string();
}

nlohmann::json RequestLog::configFor(const std::string& id, bool prefer_draft) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    if (prefer_draft) {
        auto draft = readConfig(fs::path(state_dir_) / "drafts" / (encodedName(id) + ".json"), id);
        if (!draft.is_null()) return draft;
    }
    auto it = deployed_.find(id);
    if (it != deployed_.end()) return readConfig(it->second, id);
    // 兼容旧版本中只保存过、尚无 build 日志的编辑稿。
    if (prefer_draft) return readConfig(fs::path(state_dir_) / "pipelines" / (legacyName(id) + ".json"), id);
    return nullptr;
}

bool RequestLog::record(const std::string& action, const std::string& id,
                        const nlohmann::json* build_body, bool clear_draft) {
    std::lock_guard<std::shared_mutex> lock(mutex_);
    const auto it = deployed_.find(id);
    std::string path = it == deployed_.end() ? std::string() : it->second;
    const auto name = encodedName(id);
    if (build_body) {
        // 两个文件交替使用。提交新日志前，旧日志指向的配置始终保持完整。
        const auto prefix = (fs::path(state_dir_) / "pipelines" / name).string();
        path = prefix + (path == prefix + "~0.json" ? "~1.json" : "~0.json");
        if (!writeConfig(path, *build_body)) return false;
    }
    nlohmann::json rec = {
        {"ts", std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()},
        {"action", action}, {"id", id}, {"config", path},
    };
    std::ofstream out(log_path_, std::ios::app);
    out << rec.dump() << "\n";
    out.close();
    if (!out) return false;
    if (action == "delete") deployed_.erase(id);
    if (build_body) deployed_[id] = path;
    if (build_body && clear_draft) {
        std::error_code ec;
        fs::remove(fs::path(state_dir_) / "drafts" / (name + ".json"), ec);
    }
    return true;
}

RequestLog::LastRecord RequestLog::last() const
{
    LastRecord r;
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::ifstream in(log_path_);
    if (!in) return r;   // 无历史文件

    std::string line, last_line;
    while (std::getline(in, line)) {
        // 取最后一条非空行
        if (line.find_first_not_of(" \t\r\n") != std::string::npos)
            last_line = line;
    }
    if (last_line.empty()) return r;

    try {
        nlohmann::json j = nlohmann::json::parse(last_line);
        r.valid = true;
        r.action = j.value("action", "");
        r.id = j.value("id", "");
        r.config = j.value("config", "");
    } catch (const std::exception& e) {
        LOG_WARN_FMT("[RequestLog] 历史末行解析失败: {}", e.what());
    }
    return r;
}

std::vector<RequestLog::PipelineState> RequestLog::finalStates() const
{
    std::vector<RequestLog::PipelineState> out;
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::ifstream in(log_path_);
    if (!in) return out;

    // 按 id 聚合：后出现的记录覆盖先前，得到每个 id 的最终状态；
    // 用 order 保留首次出现顺序，恢复时顺序稳定。
    std::unordered_map<std::string, size_t> index_of;
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos)
            continue;
        try {
            nlohmann::json j = nlohmann::json::parse(line);
            std::string id = j.value("id", "");
            if (id.empty()) continue;
            PipelineState st;
            st.id = id;
            st.action = j.value("action", "");
            st.config = j.value("config", "");
            auto it = index_of.find(id);
            if (it == index_of.end()) {
                index_of[id] = out.size();
                out.push_back(std::move(st));
            } else {
                out[it->second] = std::move(st);   // 末态覆盖
            }
        } catch (...) {
            // 跳过坏行
        }
    }
    return out;
}

}  // namespace http
}  // namespace ai_stream
