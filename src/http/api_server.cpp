// src/http/api_server.cpp
#include "api_server.h"
#include "ai_stream/core/metrics.h"
#include "src/core/allocator_trim.h"
#include "src/core/metrics_json.h"
#include "ai_stream/core/inference_scheduler.h"
#include "ai_stream/core/alert_store.h"
#include "ai_stream/core/alert_catalog.h"
#include "ai_stream/core/encoder_budget.h"
#include "ai_stream/hal/backend_diagnostics.h"
#include "utils/trt_engine_check.h"
#include "src/nodes/infer/shared_batch_worker_pool.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <cctype>
#include <fstream>
#include <sys/stat.h>
#include <limits>
#include <charconv>
#include <sstream>
#include <deque>
#include <iterator>
#include <map>
#include <regex>
#include <cerrno>
#include <sys/socket.h>
#include <netdb.h>
#include <netinet/in.h>
#include <fcntl.h>
#include <unistd.h>
#include <poll.h>
#include "utils/http_util.h"
#include "utils/evidence_path.h"
#include "utils/time_util.h"

#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace ai_stream {
namespace http {

namespace {
// 安全提取 id：缺失/非字符串均返回空串，避免 json::type_error 变成 500
std::string idOf(const json& body) {
    if (body.is_object() && body.contains("id") && body["id"].is_string()) {
        return body["id"].get<std::string>();
    }
    return "";
}

// 旧日志（无 MDC 标签）回退匹配：按 token 边界，避免 mdc_ 命中 mdc_test
// 从 query 或 JSON body 中提取 pipeline id（用于 HTTP 请求日志上下文）
std::string requestPipelineId(const httplib::Request& req) {
    if (req.has_param("pipeline")) return req.get_param_value("pipeline");
    if (req.has_param("id")) return req.get_param_value("id");
    const std::string ct = req.get_header_value("Content-Type");
    if (!req.body.empty() && req.body.size() <= 1024 * 1024 &&
        ct.find("json") != std::string::npos) {
        try {
            json j = json::parse(req.body);
            if (j.is_object() && j.contains("id") && j["id"].is_string()) {
                return j["id"].get<std::string>();
            }
        } catch (...) {
            // 非法 body 交给具体 handler 报错；这里只做日志上下文
        }
    }
    return {};
}

bool containsWordToken(const std::string& text, const std::string& token) {
    if (token.empty()) return true;
    auto is_word = [](unsigned char c) { return std::isalnum(c) != 0 || c == '_'; };
    size_t pos = 0;
    while ((pos = text.find(token, pos)) != std::string::npos) {
        const bool left_ok = pos == 0 || !is_word(static_cast<unsigned char>(text[pos - 1]));
        const size_t end = pos + token.size();
        const bool right_ok = end >= text.size() || !is_word(static_cast<unsigned char>(text[end]));
        if (left_ok && right_ok) return true;
        pos = end;
    }
    return false;
}

// 实施角色返回日志前的通用脱敏：凭据形状（Bearer/sk-/password=/URL userinfo）。
// 研发角色保持原始日志，便于排障。
std::string redactLogCredentials(const std::string& text) {
    static const std::regex bearer(
        R"((Bearer\s+)[A-Za-z0-9._~+/=-]+)", std::regex::icase);
    static const std::regex api_key(
        R"(\bsk-[A-Za-z0-9_-]{8,})", std::regex::icase);
    static const std::regex password(
        R"((password|passwd|pwd)(\s*=\s*)[^\s&]+)", std::regex::icase);
    static const std::regex userinfo(
        R"(([A-Za-z][A-Za-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@)", std::regex::icase);
    std::string out = std::regex_replace(text, bearer, "$1[redacted]");
    out = std::regex_replace(out, api_key, "[redacted]");
    out = std::regex_replace(out, password, "$1$2[redacted]");
    out = std::regex_replace(out, userinfo, "$1[redacted]@");
    return out;
}
} // namespace

ApiServer::ApiServer(bool async_mode) : async_mode_(async_mode) {
    if (async_mode_) {
        manager_ = std::make_unique<core::AsyncPipelineManager>();
        LOG_INFO_FMT("ApiServer pipeline management mode: ASYNC");
    } else {
        LOG_INFO_FMT("ApiServer pipeline management mode: SYNC");
    }
    if (const char* token = std::getenv("AI_STREAM_API_TOKEN")) {
        api_token_ = token;
        if (!api_token_.empty()) {
            LOG_WARN("ApiServer API token auth enabled (AI_STREAM_API_TOKEN)");
        }
    }
    if (const char* t = std::getenv("AI_STREAM_IMPL_TOKEN")) impl_token_ = t;
    if (!impl_token_.empty()) LOG_WARN("Impl-role token enabled (AI_STREAM_IMPL_TOKEN)");
    if (const char* url = std::getenv("AI_STREAM_AGENT_URL")) {
        agent_url_ = url;
        if (!agent_url_.empty()) LOG_INFO_FMT("Proxying /agent/* -> {}", agent_url_);
    }
    // 请求持久化状态目录（默认 ./api_state，可用 AI_STREAM_STATE_DIR 覆盖）
    {
        const char* sd = std::getenv("AI_STREAM_STATE_DIR");
        reqlog_ = std::make_unique<RequestLog>(sd && *sd ? sd : "./api_state");
    }
    core::AlertStore::instance().init(reqlog_->stateDir());   // 告警历史持久化到同一状态目录
    hal::logAvailableBackends();
    setupRoutes();
}

bool ApiServer::parseJsonBody(const httplib::Request& req, httplib::Response& res, json& out) {
    try {
        out = json::parse(req.body);
        return true;
    } catch (const json::parse_error& e) {
        res.status = 400;
        res.set_content(json{{"error", std::string("Invalid JSON: ") + e.what()}}.dump(),
                        "application/json");
        return false;
    }
}

ApiServer::~ApiServer() {
    stop();
}

bool ApiServer::recordRequest(const std::string& action, const std::string& id,
                              const json* body, bool clear_draft) {
    std::unique_lock<std::shared_mutex> deleting(config_mutex_, std::defer_lock);
    if (action == "delete") deleting.lock();
    if (reqlog_ && reqlog_->record(action, id, body, clear_draft)) {
        {
            std::lock_guard<std::mutex> recovery(recovery_mutex_);
            recovery_.erase(id); // 人工操作已成功，启动时的目标已被替代。
        }
        if (action == "delete") {
            std::lock_guard<std::mutex> lock(meta_mutex_);
            meta_.erase(id);
        }
        return true;
    }
    LOG_ERROR_FMT("[RequestLog] Failed to persist {} for '{}'", action, id);
    return false;
}

std::string ApiServer::syncAdmissionError() {
    int running = 0;
    {
        std::lock_guard<std::mutex> lock(pipelines_mutex_);
        for (const auto& [_, p] : pipelines_) {
            if (p && p->isRunning()) running++;
        }
    }
    int gpu_free_mb = -1;
#ifdef WITH_CUDA
    {
        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
            gpu_free_mb = static_cast<int>(free_mem / (1024 * 1024));
        }
    }
#endif
    auto admission = core::InferenceScheduler::instance().canAdmit(running, gpu_free_mb);
    return admission.ok ? std::string() : admission.reason;
}

void ApiServer::recoverFromState() {
    if (!reqlog_) return;
    auto states = reqlog_->finalStates();
    if (states.empty()) {
        LOG_INFO("[Recover] 无历史请求记录，等待平台下发");
        return;
    }

    int rebuilt = 0, started = 0, skipped = 0;
    const auto track = [this](const std::string& id, Recovery state) {
        std::lock_guard<std::mutex> lock(recovery_mutex_);
        recovery_[id] = state;
    };
    const auto completed = [this](const std::string& id) {
        std::lock_guard<std::mutex> lock(recovery_mutex_);
        recovery_.erase(id);
        return true;
    };
    for (const auto& st : states) {
        // 已销毁的管道不复活
        if (st.action == "delete") {
            LOG_INFO_FMT("[Recover] '{}' 末态 delete，跳过", st.id);
            skipped++;
            continue;
        }
        track(st.id, Recovery::Failed);
        json cfg = reqlog_->configFor(st.id);
        if (cfg.is_null() || !cfg.is_object() || !cfg.contains("graph")) {
            LOG_WARN_FMT("[Recover] '{}' 配置文件无效，跳过：{}", st.id, st.config);
            skipped++;
            continue;
        }
        // build/stop → 只重建不启动；start → 重建并启动
        bool should_start = (st.action == "start");

        try {
            if (async_mode_ && manager_) {
                if (!manager_->hasPipeline(st.id) && manager_->loadPipelineFromJsonAsync(cfg).empty()) {
                    ++skipped;
                    continue;
                }
                track(st.id, should_start ? Recovery::Starting : Recovery::Loading);
                // 启动任务成功时直接确认，即使短视频在第一次探测前已播放完毕。
                if (should_start && !manager_->startPipelineAsync(st.id, [completed, id = st.id] {
                        return completed(id);
                    })) {
                    track(st.id, Recovery::Failed);
                    ++skipped;
                    continue;
                }
            } else {
                std::shared_ptr<core::Pipeline> pipeline;
                {
                    std::lock_guard<std::mutex> lock(pipelines_mutex_);
                    auto it = pipelines_.find(st.id);
                    if (it != pipelines_.end()) pipeline = it->second;
                }
                if (!pipeline) {
                    pipeline = std::make_shared<core::Pipeline>(st.id);
                    if (!pipeline->buildFromJson(cfg["graph"])) {
                        LOG_WARN_FMT("[Recover] '{}' 重建失败", st.id);
                        skipped++;
                        continue;
                    }
                    std::lock_guard<std::mutex> lock(pipelines_mutex_);
                    pipelines_[st.id] = pipeline;
                }
                const auto error = should_start ? syncAdmissionError() : std::string();
                if (should_start && (!error.empty() || !pipeline->start())) {
                    LOG_WARN_FMT("[Recover] '{}' 启动失败 {}", st.id, error);
                    should_start = false;
                } else {
                    completed(st.id);
                }
            }
            rebuilt++;
            extractMeta(st.id, cfg);   // 恢复的管道同样登记 play_url / evidence 目录
            if (should_start) started++;
            LOG_INFO_FMT("[Recover] '{}' 末态={} → 重建{}", st.id, st.action,
                         should_start ? "+启动" : "（不启动）");
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[Recover] '{}' 恢复异常: {}", st.id, e.what());
            skipped++;
        }
    }
    LOG_INFO_FMT("[Recover] 完成：重建 {}（含启动 {}），跳过 {}", rebuilt, started, skipped);
}

static std::string nextRevision() {
    static std::atomic<uint64_t> sequence{0};
    return std::to_string(std::chrono::system_clock::now().time_since_epoch().count())
         + "-" + std::to_string(++sequence);
}

std::string ApiServer::configRevision(const std::string& id) {
    std::lock_guard<std::mutex> lock(meta_mutex_);
    auto it = meta_.find(id);
    return it == meta_.end() ? "" : it->second.config_revision;
}

bool ApiServer::checkRevision(const std::string& id, json& body, httplib::Response& res) {
    for (const auto* key : {"expected_revision", "expected_draft_revision"}) {
        if (!body.contains(key)) continue;
        if (!body[key].is_string()) {
            res.status = 400;
            res.set_content(json{{"error", std::string(key) + " must be a string"}}.dump(), "application/json");
            return false;
        }
        const bool draft = std::string(key) == "expected_draft_revision";
        const auto current = draft ? reqlog_->draftRevision(id) : configRevision(id);
        if (body[key] != current) {
            res.status = 409;
            res.set_content(json{{"error", draft ? "服务器草稿已变更" : "部署配置已变更"},
                                 {"code", "revision_conflict"}}.dump(), "application/json");
            return false;
        }
        body.erase(key);
    }
    return true;
}

void ApiServer::handleSaveConfig(const httplib::Request& req, httplib::Response& res) {
    if (roleOf(req) != "dev") { res.status = 403; res.set_content(R"({"error":"需要研发权限"})", "application/json"); return; }
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);
        if (pipeline_id.empty() || !body.contains("graph")) {
            res.status = 400;
            res.set_content(R"({"error":"Missing pipeline id or graph"})", "application/json");
            return;
        }
        if (!reqlog_) {
            res.status = 500;
            res.set_content(R"({"error":"RequestLog unavailable"})", "application/json");
            return;
        }
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::unique_lock<std::shared_mutex> guard(config_mutex_);
        if (manager_ && manager_->status(pipeline_id).state == core::AsyncPipelineManager::PipelineState::LOADING) {
            res.status = 409;
            res.set_content(R"({"error":"管道正在构建，请稍后重试"})", "application/json");
            return;
        }
        if (!checkRevision(pipeline_id, body, res)) return;
        std::string path = reqlog_->saveDraft(pipeline_id, body);
        if (path.empty()) {
            res.status = 500;
            res.set_content(R"({"error":"Failed to write config"})", "application/json");
            return;
        }
        json response = {{"status", "ok"}, {"id", pipeline_id}, {"config", path},
                         {"config_revision", configRevision(pipeline_id)},
                         {"draft_revision", reqlog_->draftRevision(pipeline_id)}};
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' config saved to {}", pipeline_id, path);
    } catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

void ApiServer::handleGetConfig(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.get_param_value("id");
    if (id.empty()) {
        res.status = 400; res.set_content(R"({"error":"Missing id"})", "application/json"); return;
    }
    if (!reqlog_) {
        res.status = 500; res.set_content(R"({"error":"RequestLog unavailable"})", "application/json"); return;
    }
    std::shared_lock<std::shared_mutex> guard(config_mutex_);
    json cfg = reqlog_->configFor(id, req.get_param_value("deployed") != "1");
    if (cfg.is_null() || !cfg.is_object() || !cfg.contains("graph")) {
        res.status = 404; res.set_content(json{{"error", "config not found"}, {"id", id}}.dump(), "application/json");
        return;
    }
    if (req.get_param_value("with_revision") == "1") {
        cfg["config_revision"] = configRevision(id);
        cfg["draft_revision"] = reqlog_->draftRevision(id);
    }
    res.set_content(cfg.dump(), "application/json");
}

// ===== selfcheck 辅助 =====
static bool scEndsWith(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
static bool scParseHostPort(const std::string& url, std::string& host, int& port, int defPort) {
    std::string rest = url;
    auto p = url.find("://"); if (p != std::string::npos) rest = url.substr(p + 3);
    auto slash = rest.find('/'); std::string hp = slash == std::string::npos ? rest : rest.substr(0, slash);
    auto at = hp.find('@'); if (at != std::string::npos) hp = hp.substr(at + 1);
    auto colon = hp.rfind(':');
    if (colon == std::string::npos) { host = hp; port = defPort; return !host.empty(); }
    host = hp.substr(0, colon);
    try { port = std::stoi(hp.substr(colon + 1)); } catch (...) { port = defPort; }
    return !host.empty() && port > 0;
}
static bool scTcpReachable(const std::string& host, int port, int timeoutMs) {
    struct addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) return false;
    bool ok = false;
    for (struct addrinfo* a = res; a && !ok; a = a->ai_next) {
        int fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        fcntl(fd, F_SETFL, O_NONBLOCK);
        int r = connect(fd, a->ai_addr, a->ai_addrlen);
        if (r == 0) ok = true;
        else if (errno == EINPROGRESS) {
            struct pollfd pfd{}; pfd.fd = fd; pfd.events = POLLOUT;
            if (poll(&pfd, 1, timeoutMs) > 0) {
                int err = 0; socklen_t len = sizeof(err);
                getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len); ok = (err == 0);
            }
        }
        close(fd);
    }
    freeaddrinfo(res);
    return ok;
}
static void scCollectModelFiles(const nlohmann::json& v, std::vector<std::string>& out) {
    if (v.is_object()) { for (auto& kv : v.items()) scCollectModelFiles(kv.value(), out); }
    else if (v.is_array()) { for (auto& e : v) scCollectModelFiles(e, out); }
    else if (v.is_string()) {
        std::string s = v.get<std::string>();
        for (auto* suf : {".engine", ".onnx", ".pth", ".pt", ".npz"})
            if (scEndsWith(s, suf)) { out.push_back(s); break; }
    }
}

void ApiServer::handleSelfcheck(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.get_param_value("id");
    if (id.empty()) { res.status = 400; res.set_content(R"({"error":"Missing id"})", "application/json"); return; }
    json checks = json::array();
    auto add = [&](const std::string& k, const std::string& l, const std::string& lvl, const std::string& d) {
        checks.push_back({{"key", k}, {"label", l}, {"level", lvl}, {"detail", d}});
    };

    // 运行状态
    bool running = false; std::string state = "unknown";
    if (async_mode_ && manager_) {
        const auto status = manager_->status(id);
        state = core::AsyncPipelineManager::stateToString(status.state);
        running = status.running;
    } else {
        std::lock_guard<std::mutex> lk(pipelines_mutex_);
        auto it = pipelines_.find(id);
        if (it != pipelines_.end()) { running = it->second->isRunning(); state = running ? "running" : "stopped"; }
    }
    add("state", "运行状态", state == "load_failed" ? "err" : (running ? "ok" : "idle"), state);

    // 载入配置
    json cfg; if (reqlog_) cfg = reqlog_->configFor(id);
    const bool hasCfg = cfg.is_object() && cfg.contains("graph") && cfg["graph"].contains("nodes");
    std::string sourceUrl, rtmpOut; bool hasRtmp = false; std::vector<std::string> modelFiles;
    if (hasCfg) {
        for (const auto& n : cfg["graph"]["nodes"]) {
            if (!n.is_object()) continue;
            const std::string type = n.value("type", "");
            json params = (n.contains("params") && n["params"].is_object()) ? n["params"] : json::object();
            if ((type == "file_source" || type == "rtsp_source") && sourceUrl.empty() && params.contains("url") && params["url"].is_string())
                sourceUrl = params["url"].get<std::string>();
            if (type == "rtmp_sink") { hasRtmp = true; if (params.contains("output_url") && params["output_url"].is_string()) rtmpOut = params["output_url"].get<std::string>(); }
            scCollectModelFiles(params, modelFiles);
        }
    }

    // 源
    if (sourceUrl.empty()) add("source", "拉流地址", hasCfg ? "warn" : "idle", hasCfg ? "配置中无源节点/未取到 url" : "未取到配置");
    else if (sourceUrl.rfind("file://", 0) == 0) {
        std::string path = sourceUrl.substr(7); std::error_code ec; bool ex = fs::exists(path, ec);
        add("source", "拉流地址", ex ? "ok" : "err", (ex ? "本地文件存在: " : "本地文件不存在: ") + path);
    } else {
        std::string host; int port = 0;
        int def = sourceUrl.rfind("rtsp", 0) == 0 ? 554 : (sourceUrl.rfind("rtmp", 0) == 0 ? 1935 : 0);
        bool parsed = scParseHostPort(sourceUrl, host, port, def);
        bool reach = parsed && scTcpReachable(host, port, 1500);
        add("source", "拉流地址", reach ? "ok" : "err", (reach ? "TCP 可连接: " : "TCP 连不上: ") + host + ":" + std::to_string(port));
    }

    // 引擎/模型文件
    if (!hasCfg) add("model", "引擎/模型", "idle", "未取到配置");
    else if (modelFiles.empty()) add("model", "引擎/模型", "idle", "无模型文件引用");
    else {
        std::string miss; std::error_code ec; int nmiss = 0;
        for (auto& f : modelFiles) { std::string abs = fs::absolute(f, ec).string(); if (!fs::exists(abs, ec)) { miss += f + " "; nmiss++; } }
        add("model", "引擎/模型", nmiss == 0 ? "ok" : "err",
            nmiss == 0 ? (std::to_string(modelFiles.size()) + " 个模型文件齐全") : ("缺失: " + miss));
    }

    // RTMP 推流目标
    if (!hasRtmp) add("push", "RTMP推流", "idle", "未推流（无 rtmp_sink）");
    else {
        std::string host; int port = 0; bool parsed = scParseHostPort(rtmpOut, host, port, 1935);
        bool reach = parsed && scTcpReachable(host, port, 1500);
        add("push", "RTMP推流", reach ? "ok" : "err", (reach ? "推流目标可达: " : "推流目标连不上: ") + host + ":" + std::to_string(port));
    }

    // 播放地址（用 meta_ 的 play_url 实际 HTTP 探测）
    std::string play;
    { std::lock_guard<std::mutex> lk(meta_mutex_); auto it = meta_.find(id); if (it != meta_.end()) play = it->second.play_url; }
    if (!hasRtmp) add("play", "播放地址", "idle", "未推流，无需播放地址");
    else if (play.empty()) add("play", "播放地址", "warn", "推流开但未配置 play_url");
    else if (play.find("://") == std::string::npos) {
        // 相对路径：浏览器按同源/反向代理解析可播，但服务端无 base 无法探测，不误报"连不上"
        add("play", "播放地址", "idle", "相对播放地址（浏览器同源/反代解析，服务端不探测）：" + play);
    } else {
        auto r = ai_stream::utils::http::get(play, {}, 3000, 2000, true);
        std::string lvl, det;
        if (!r.err.empty()) { lvl = "err"; det = "连不上(" + r.err + ")：" + play; }
        else if (r.status == 404) { lvl = "warn"; det = "404 无 publisher（流没推上/路径不对）：" + play; }
        else if (r.status >= 200 && r.status < 300) { lvl = "ok"; det = "HTTP " + std::to_string(r.status) + " 可播：" + play; }
        else { lvl = "warn"; det = "HTTP " + std::to_string(r.status) + "：" + play; }
        add("play", "播放地址", lvl, det);
    }

    // 证据目录（用 meta_ 的 evidence_dirs，解析绝对路径 + 统计文件数）
    std::vector<std::string> dirs;
    { std::lock_guard<std::mutex> lk(meta_mutex_); auto it = meta_.find(id); if (it != meta_.end()) dirs = it->second.evidence_dirs; }
    if (dirs.empty()) add("evidence", "证据目录", "warn", "未配置证据目录");
    else {
        // 证据可能挂载在独立分区。每个目录只抽查前 1000 项，避免自检遍历整盘。
        std::sort(dirs.begin(), dirs.end());
        dirs.erase(std::unique(dirs.begin(), dirs.end()), dirs.end());
        int total = 0;
        bool truncated = false, missing = false, readable = false, warning = false, full = false;
        std::string detail;
        for (const auto& dir : dirs) {
            std::error_code ec;
            const auto abs = fs::absolute(dir, ec);
            if (!detail.empty()) detail += " · ";
            detail += ec ? dir : abs.string();
            if (ec || !fs::is_directory(abs, ec)) {
                missing = true;
                detail += " 不存在或无法访问";
                continue;
            }
            const auto space = fs::space(abs, ec);
            if (ec || !space.capacity || space.available > space.capacity) {
                warning = true;
                detail += " 可用空间未知";
            } else {
                const auto used = static_cast<int>(100.0 * (space.capacity - space.available) / space.capacity);
                const bool high = history_.diskLimit() > 0 && used >= history_.diskLimit();
                full |= space.available == 0;
                warning |= high;
                detail += " 可用 " + std::to_string(space.available / (1024 * 1024)) +
                          " MiB，已用 " + std::to_string(used) + "%" + (high ? "（达到预警阈值）" : "");
            }
            int visited = 0;
            for (fs::directory_iterator it(abs, ec), end; !ec && it != end; it.increment(ec)) {
                if (++visited > 1000) { truncated = true; break; }
                std::error_code error;
                if (fs::is_regular_file(it->symlink_status(error))) ++total;
            }
            if (ec) {
                warning = true;
                detail += " 无法完成目录检查";
            } else readable = true;
        }
        const auto level = full || !readable ? "err" : (missing || warning || total == 0 ? "warn" : "ok");
        add("evidence", "证据目录", level, std::to_string(total) +
            (truncated ? " 个文件（部分统计） · " : " 个文件 · ") + detail);
    }

    json out = {{"id", id}, {"checks", checks}};
    res.set_content(out.dump(), "application/json");
}

// 模板名安全：非空、无路径分隔/..，仅允许常见文件名字符
static bool scValidTemplateName(const std::string& n) {
    if (n.empty() || n.size() > 128) return false;
    if (n.find('/') != std::string::npos || n.find('\\') != std::string::npos || n.find("..") != std::string::npos)
        return false;
    for (char c : n) {
        bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.' ||
                  static_cast<unsigned char>(c) >= 0x80;  // 允许 UTF-8 中文名
        if (!ok) return false;
    }
    return true;
}

std::string ApiServer::templatesDir() const {
    std::string base = reqlog_ ? reqlog_->stateDir() : std::string("api_state");
    return base + "/templates";
}

void ApiServer::handleTemplatesList(const httplib::Request&, httplib::Response& res) {
    json arr = json::array();
    std::error_code ec;
    fs::path dir(templatesDir());
    fs::create_directories(dir, ec);
    if (fs::is_directory(dir, ec)) {
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (e.path().extension() != ".json") continue;
            std::ifstream in(e.path()); json t;
            try { in >> t; } catch (...) { continue; }
            if (!t.is_object()) continue;
            arr.push_back({
                {"name", t.value("name", e.path().stem().string())},
                {"version", t.value("version", "")},
                {"description", t.value("description", "")},
            });
        }
    }
    res.set_content(json{{"templates", arr}}.dump(), "application/json");
}

void ApiServer::handleTemplatesGet(const httplib::Request& req, httplib::Response& res) {
    const std::string name = req.get_param_value("name");
    if (!scValidTemplateName(name)) { res.status = 400; res.set_content(R"({"error":"bad name"})", "application/json"); return; }
    std::error_code ec; fs::path f = fs::path(templatesDir()) / (name + ".json");
    std::ifstream in(f); if (!in) { res.status = 404; res.set_content(json{{"error", "template not found"}, {"name", name}}.dump(), "application/json"); return; }
    json t; try { in >> t; } catch (...) { res.status = 500; res.set_content(R"({"error":"bad template json"})", "application/json"); return; }
    res.set_content(t.dump(), "application/json");
}

void ApiServer::handleTemplatesSave(const httplib::Request& req, httplib::Response& res) {
    if (roleOf(req) != "dev") { res.status = 403; res.set_content(R"({"error":"需要研发权限"})", "application/json"); return; }
    json body; if (!parseJsonBody(req, res, body)) return;
    try {
        std::string name = body.value("name", "");
        if (!scValidTemplateName(name)) { res.status = 400; res.set_content(R"({"error":"Missing or invalid template name"})", "application/json"); return; }
        if (!body.contains("doc") || !body["doc"].is_object() || !body["doc"].contains("graph")) {
            res.status = 400; res.set_content(R"({"error":"template.doc.graph required"})", "application/json"); return;
        }
        if (!body.contains("version")) body["version"] = "1";
        std::error_code ec; fs::path dir(templatesDir()); fs::create_directories(dir, ec);
        fs::path f = dir / (name + ".json");
        std::ofstream out(f, std::ios::trunc);
        if (!out) { res.status = 500; res.set_content(json{{"error", "write failed"}, {"path", f.string()}}.dump(), "application/json"); return; }
        out << body.dump(2);
        LOG_INFO_FMT("Template '{}' saved to {}", name, f.string());
        res.set_content(json{{"status", "ok"}, {"name", name}, {"path", f.string()}}.dump(), "application/json");
    } catch (const std::exception& e) { res.status = 500; res.set_content(json{{"error", e.what()}}.dump(), "application/json"); }
}

void ApiServer::handleTemplatesDelete(const httplib::Request& req, httplib::Response& res) {
    if (roleOf(req) != "dev") { res.status = 403; res.set_content(R"({"error":"需要研发权限"})", "application/json"); return; }
    json body; if (!parseJsonBody(req, res, body)) return;
    std::string name = body.value("name", "");
    if (!scValidTemplateName(name)) { res.status = 400; res.set_content(R"({"error":"bad name"})", "application/json"); return; }
    std::error_code ec; fs::path f = fs::path(templatesDir()) / (name + ".json");
    if (!fs::exists(f, ec) || !fs::remove(f, ec)) { res.status = 404; res.set_content(json{{"error", "template not found"}, {"name", name}}.dump(), "application/json"); return; }
    res.set_content(json{{"status", "ok"}, {"name", name}}.dump(), "application/json");
}

void ApiServer::extractMeta(const std::string& pipeline_id, const json& body, const std::string& revision) {
    PipelineMeta m;
    try {
        if (body.contains("graph") && body["graph"].contains("nodes") && body["graph"]["nodes"].is_array()) {
            for (const auto& n : body["graph"]["nodes"]) {
                if (!n.is_object()) continue;
                const std::string type = n.value("type", "");
                json params = n.contains("params") && n["params"].is_object() ? n["params"] : json::object();
                // 播放地址：取自输出侧 sink 节点的 play_url
                if ((type == "rtmp_sink" || type == "mp4_save" || type == "hls_sink") &&
                    params.contains("play_url") && params["play_url"].is_string())
                    m.play_url = params["play_url"].get<std::string>();
                // 证据目录：evidence 节点 video/snapshot 的 output_dir
                if (type == "evidence") {
                    auto addDir = [&](const json& sub, const char* kind) {
                        if (sub.is_object() && sub.contains("output_dir") && sub["output_dir"].is_string()) {
                            std::string d = sub["output_dir"].get<std::string>();
                            if (!d.empty()) {
                                m.evidence_dirs.push_back(utils::evidenceSubdir(d, pipeline_id));
                                m.evidence_dir_kinds.push_back(kind);
                            }
                        }
                    };
                    if (params.contains("video")) addDir(params["video"], "video");
                    if (params.contains("snapshot")) addDir(params["snapshot"], "snapshot");
                    // rollover 未配置时 evidence 节点默认 24h；显式 enabled=false 表示不清理
                    int retention = 24;
                    if (params.contains("rollover") && params["rollover"].is_object()) {
                        const auto& r = params["rollover"];
                        if (r.contains("enabled") && r["enabled"].is_boolean() && !r["enabled"].get<bool>()) {
                            retention = 0;
                        } else if (r.contains("retention_hours") && r["retention_hours"].is_number_integer()) {
                            retention = std::max(0, r["retention_hours"].get<int>());
                        }
                    }
                    m.retention_hours = std::max(m.retention_hours, retention);
                }
                // 编码包复用的新证据节点：目录同样按实例隔离并登记到 meta。
                if (type == "evidence_recorder") {
                    const std::string d = params.value("output_dir", std::string("./evidence"));
                    if (!d.empty()) {
                        // 与 recorder 布局一致：video/ 片段 + snapshots/ 快照
                        m.evidence_dirs.push_back(utils::evidenceSubdir(
                            (fs::path(d) / "video").generic_string(), pipeline_id));
                        m.evidence_dir_kinds.push_back("event");
                        std::string sn = (fs::path(d) / "snapshots").generic_string();
                        if (params.contains("snapshot") && params["snapshot"].is_object())
                            sn = params["snapshot"].value("output_dir", sn);
                        m.evidence_dirs.push_back(utils::evidenceSubdir(sn, pipeline_id));
                        m.evidence_dir_kinds.push_back("snapshot");
                    }
                    int retention = 24;
                    if (params.contains("retention_hours") &&
                        params["retention_hours"].is_number_integer()) {
                        retention = std::max(0, params["retention_hours"].get<int>());
                    }
                    m.retention_hours = std::max(m.retention_hours, retention);
                }
            }
        }
    } catch (const std::exception& e) {
        LOG_WARN_FMT("extractMeta '{}' 异常: {}", pipeline_id, e.what());
    }
    std::lock_guard<std::mutex> lk(meta_mutex_);
    // 部署或服务恢复时换版本。单独保存草稿不影响运行中的实例。
    m.config_revision = revision.empty() ? nextRevision() : revision;
    meta_[pipeline_id] = std::move(m);
}

static std::string evidenceKind(const std::string& name) {
    auto dot = name.find_last_of('.');
    std::string ext = dot == std::string::npos ? "" : name.substr(dot + 1);
    for (auto& c : ext) c = static_cast<char>(std::tolower(c));
    if (ext == "jpg" || ext == "jpeg" || ext == "png") return "image";
    if (ext == "mp4" || ext == "mkv" || ext == "webm" || ext == "ts") return "video";
    return "other";
}
static const char* evidenceMime(const std::string& name) {
    auto dot = name.find_last_of('.');
    std::string ext = dot == std::string::npos ? "" : name.substr(dot + 1);
    for (auto& c : ext) c = static_cast<char>(std::tolower(c));
    if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
    if (ext == "png") return "image/png";
    if (ext == "mp4") return "video/mp4";
    if (ext == "webm") return "video/webm";
    return "application/octet-stream";
}

// 模型类别 → 目录映射（列表/上传共用；目录归位见 2026-12-04 设计文档）
static const std::map<std::string, std::string>& modelCategoryDirs() {
    static const std::map<std::string, std::string> m = {
        {"detect", "yolo_detect"}, {"pose", "yolo_pose"},
        {"action", "action"},     {"relation", "relation"}};
    return m;
}

// models 根目录：服务可能从 build/ 启动（CWD 无 models/），回退上一级。
static fs::path modelsRoot() {
    std::error_code ec;
    if (fs::is_directory("models", ec)) return fs::path("models");
    if (fs::is_directory("../models", ec)) return fs::path("../models");
    return fs::path("models");
}

void ApiServer::handleModelsList(const httplib::Request& req, httplib::Response& res) {
    const std::string cat = req.get_param_value("category");
    const auto& dirs = modelCategoryDirs();
    auto it = dirs.find(cat);
    if (it == dirs.end()) {
        res.status = 400;
        res.set_content(R"json({"error":"invalid category (detect|pose|action|relation)"})json", "application/json");
        return;
    }
    const fs::path dir = modelsRoot() / it->second;
    json files = json::array();
    std::error_code ec;
    if (fs::is_directory(dir, ec)) {
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (!e.is_regular_file(ec)) continue;
            const std::string name = e.path().filename().string();
            if (!name.empty() && name[0] == '.') continue;  // 上传中的临时文件不列出
            json f;
            f["name"] = name;
            // 绝对路径：管线配置在任意 CWD 下都可解析（与运行态配置一致）
            f["path"] = fs::absolute(dir / name, ec).lexically_normal().generic_string();
            f["size"] = static_cast<long long>(e.file_size(ec));
            const auto ft = e.last_write_time(ec);
            if (!ec) {
                const auto sctp = std::chrono::time_point_cast<std::chrono::milliseconds>(
                    ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
                f["mtime_ms"] = sctp.time_since_epoch().count();
            } else {
                f["mtime_ms"] = 0;
            }
            files.push_back(std::move(f));
        }
    }
    std::sort(files.begin(), files.end(), [](const json& a, const json& b) {
        return a.value("mtime_ms", (int64_t)0) > b.value("mtime_ms", (int64_t)0);
    });
    json out = {{"category", cat}, {"dir", fs::absolute(dir, ec).lexically_normal().generic_string()}, {"files", files}};
    res.set_content(out.dump(), "application/json");
}

void ApiServer::handleModelsUpload(const httplib::Request& req, httplib::Response& res) {
    auto fail = [&](int code, const std::string& msg) {
        res.status = code;
        res.set_content(json{{"error", msg}}.dump(), "application/json");
    };
    if (roleOf(req) != "dev") { fail(403, "需要研发权限"); return; }

    const std::string cat = req.get_param_value("category");
    const std::string name = req.get_param_value("name");
    const auto& dirs = modelCategoryDirs();
    auto it = dirs.find(cat);
    if (it == dirs.end()) { fail(400, "invalid category"); return; }

    // 文件名消毒：仅 [A-Za-z0-9._-]，禁 ".."，防路径穿越
    if (name.empty() || name.find("..") != std::string::npos) { fail(400, "bad name"); return; }
    for (char c : name) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-')) {
            fail(400, "bad name"); return;
        }
    }
    static const std::vector<std::string> kExt = {
        ".engine", ".onnx", ".pt", ".pth", ".json", ".npz", ".om"};
    const auto dot = name.find_last_of('.');
    std::string ext = dot == std::string::npos ? "" : name.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (std::find(kExt.begin(), kExt.end(), ext) == kExt.end()) {
        fail(400, "extension not allowed"); return;
    }
    if (req.body.empty()) { fail(400, "empty body"); return; }
    if (req.body.size() > 2ull * 1024 * 1024 * 1024) { fail(413, "too large (>2GB)"); return; }

    std::error_code ec;
    const fs::path dir = modelsRoot() / it->second;
    fs::create_directories(dir, ec);
    const fs::path target = dir / name;

    // 上传串行化：engine 校验会占用 GPU，避免并发反序列化
    static std::mutex upload_mutex;
    std::lock_guard<std::mutex> lk(upload_mutex);

    // 重名检查必须在锁内：锁外检查会让并发同名上传经 rename 静默覆盖
    if (fs::exists(target, ec)) { fail(409, "file exists"); return; }

    const fs::path tmp = dir / ("." + name + ".uploading");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) { fail(500, "cannot write temp file"); return; }
        out.write(req.body.data(), static_cast<std::streamsize>(req.body.size()));
        out.close();
        if (!out) { fs::remove(tmp, ec); fail(500, "write failed"); return; }
    }

    // engine 真校验：本机 TensorRT 反序列化，失败拒收且无残留
    if (ext == ".engine") {
        std::string err;
        if (!utils::checkTrtEngineFile(tmp.string(), err)) {
            fs::remove(tmp, ec);
            fail(400, "engine validation failed: " + err);
            return;
        }
    }

    fs::rename(tmp, target, ec);
    if (ec) { fs::remove(tmp, ec); fail(500, "rename failed: " + ec.message()); return; }

    json f;
    f["name"] = name;
    f["path"] = fs::absolute(target, ec).lexically_normal().generic_string();
    f["size"] = static_cast<long long>(fs::file_size(target, ec));
    const auto ft = fs::last_write_time(target, ec);
    if (!ec) {
        const auto sctp = std::chrono::time_point_cast<std::chrono::milliseconds>(
            ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
        f["mtime_ms"] = sctp.time_since_epoch().count();
    } else {
        f["mtime_ms"] = 0;
    }
    LOG_INFO_FMT("[Models] Uploaded {} ({} bytes, category={})", name, req.body.size(), cat);
    res.set_content(f.dump(), "application/json");
}

void ApiServer::handleEvidenceList(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.get_param_value("pipeline");
    PipelineMeta m;
    {
        std::lock_guard<std::mutex> lk(meta_mutex_);
        auto it = meta_.find(id);
        if (it != meta_.end()) m = it->second;
    }
    const auto category = req.get_param_value("category");
    const auto kind = req.get_param_value("kind");
    const auto lower = [](std::string text) {
        std::transform(text.begin(), text.end(), text.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return text;
    };
    const auto query = lower(req.get_param_value("q"));
    std::vector<std::string> prefixes;
    if (!query.empty()) {
        for (const auto& rule : core::alertRules())
            if (lower(rule.label).find(query) != std::string::npos) prefixes.push_back(rule.type + "_");
        // 与旧版证据文件的标签兼容，保留新目录中相同中文名称的所有规则。
        static const std::pair<const char*, const char*> aliases[] = {
            {"child_near_wall_", "儿童靠近边界"}, {"loitering_", "人员徘徊"},
            {"climb_", "攀爬"}, {"helmet_", "未戴安全帽"}, {"work_clothes_", "未穿工作服"},
            {"phone_", "玩手机"}, {"safety_belt_", "未系安全带"}, {"sleeping_", "睡岗"},
        };
        for (const auto& [prefix, label] : aliases)
            if (std::string(label).find(query) != std::string::npos) prefixes.emplace_back(prefix);
    }
    const auto number = [&](const char* key, int64_t& out) {
        const auto text = req.get_param_value(key);
        if (text.empty()) return true;
        const auto p = std::from_chars(text.data(), text.data() + text.size(), out);
        return p.ec == std::errc{} && p.ptr == text.data() + text.size() && out >= 0;
    };
    int64_t limit = 0, offset = 0, from = 0, to = 0;
    if (!number("limit", limit) || !number("offset", offset) || !number("from", from) ||
        !number("to", to) || (to && to < from) ||
        (category != "" && category != "all" && category != "snapshot" &&
         category != "video" && category != "event")) {
        res.status = 400;
        res.set_content(R"({"error":"Invalid evidence filter or pagination"})", "application/json");
        return;
    }

    // 先筛选，再用堆保留当前页所需的最新记录。未指定 limit 时兼容全量查询。
    struct File {
        size_t dir;
        std::string name;
        int64_t mtime;
        int64_t size;
    };
    const auto newer = [](const File& a, const File& b) {
        if (a.mtime != b.mtime) return a.mtime > b.mtime;
        if (a.dir != b.dir) return a.dir < b.dir;
        return a.name < b.name;
    };
    const uint64_t capacity = limit ? uint64_t(offset) + uint64_t(limit)
                                    : std::numeric_limits<uint64_t>::max();
    std::vector<File> matches;
    size_t total = 0;
    for (size_t i = 0; i < m.evidence_dirs.size(); ++i) {
        if (!category.empty() && category != "all" &&
            (i >= m.evidence_dir_kinds.size() || m.evidence_dir_kinds[i] != category)) continue;
        std::error_code ec;
        const auto& dir = m.evidence_dirs[i];
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            auto name = it->path().filename().string();
            if (!kind.empty() && kind != "all" && evidenceKind(name) != kind) continue;
            if (!query.empty() && lower(name).find(query) == std::string::npos &&
                std::none_of(prefixes.begin(), prefixes.end(), [&](const auto& prefix) {
                    return name.rfind(prefix, 0) == 0;
                })) continue;
            struct stat st {};
            if (::lstat(it->path().c_str(), &st) || !S_ISREG(st.st_mode)) continue;
            const int64_t mtime = st.st_mtim.tv_sec * int64_t{1000} + st.st_mtim.tv_nsec / 1000000;
            if ((from && mtime < from) || (to && mtime > to)) continue;
            ++total;
            File file{i, std::move(name), mtime, st.st_size};
            if (matches.size() == capacity) {
                if (!newer(file, matches.front())) continue;
                std::pop_heap(matches.begin(), matches.end(), newer);
                matches.pop_back();
            }
            matches.push_back(std::move(file));
            std::push_heap(matches.begin(), matches.end(), newer);
        }
    }
    std::sort_heap(matches.begin(), matches.end(), newer);
    json page = json::array();
    for (size_t i = static_cast<size_t>(offset); i < matches.size(); ++i) {
        const auto& f = matches[i];
        page.push_back({{"dir_index", f.dir}, {"name", f.name}, {"kind", evidenceKind(f.name)},
                        {"category", f.dir < m.evidence_dir_kinds.size() ? m.evidence_dir_kinds[f.dir] : ""},
                        {"size", f.size}, {"mtime_ms", f.mtime}});
    }
    const bool has_more = matches.size() < total;

    json resp = {
        {"pipeline", id},
        {"play_url", m.play_url},
        {"files", std::move(page)},
        {"total", total},
        {"has_more", has_more},
        {"retention_hours", m.retention_hours},
        // 与 evidence/list 文件 dir_index 对齐的目录用途（前端分组标签用）。
        {"evidence_dir_kinds", m.evidence_dir_kinds},
    };
    res.set_content(resp.dump(), "application/json");
}

void ApiServer::handleEvidenceFile(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.get_param_value("pipeline");
    const std::string name = req.get_param_value("name");
    int dir_index = std::atoi(req.get_param_value("dir").c_str());
    // 安全：文件名不得含路径分隔/..
    if (name.empty() || name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find("..") != std::string::npos) {
        res.status = 400; res.set_content(R"({"error":"bad name"})", "application/json"); return;
    }
    PipelineMeta m;
    {
        std::lock_guard<std::mutex> lk(meta_mutex_);
        auto it = meta_.find(id);
        if (it != meta_.end()) m = it->second;
    }
    if (dir_index < 0 || dir_index >= static_cast<int>(m.evidence_dirs.size())) {
        res.status = 400; res.set_content(R"({"error":"bad dir"})", "application/json"); return;
    }
    std::error_code ec;
    fs::path base = fs::absolute(m.evidence_dirs[dir_index], ec);
    fs::path full = base / name;
    std::string absFull = fs::absolute(full, ec).lexically_normal().string();
    std::string absBase = base.lexically_normal().string();
    if (absFull.compare(0, absBase.size(), absBase) != 0) {  // 越界防护
        res.status = 403; res.set_content(R"({"error":"forbidden"})", "application/json"); return;
    }
    std::error_code eok;
    if (!fs::exists(absFull, eok)) { res.status = 404; res.set_content(R"({"error":"not found"})", "application/json"); return; }
    std::ifstream in(absFull, std::ios::binary);
    if (!in) { res.status = 404; res.set_content(R"({"error":"not found"})", "application/json"); return; }
    std::stringstream ss; ss << in.rdbuf();
    const std::string content = ss.str();

    // httplib 的 apply_ranges() 会原样使用 Range 里的 -1 作为开区间结束值，
    // 生成 "bytes 0-/total" / "bytes -N/total" 这类浏览器不接受的 Content-Range。
    // 在交给 httplib 之前把开区间/后缀区间规范成闭区间。
    const auto total = static_cast<ssize_t>(content.size());
    auto& ranges = const_cast<httplib::Request&>(req).ranges;
    for (auto& range : ranges) {
        if (range.first == -1 && range.second != -1) {
            range.first = std::max<ssize_t>(0, total - range.second);
            range.second = total - 1;
        } else if (range.first != -1 && range.second == -1) {
            range.second = total - 1;
        }
    }
    if (ranges.size() == 1) {
        const auto& range = ranges.front();
        if (range.first < 0 || range.first >= total || range.second < range.first) {
            ranges.clear();
            res.status = 416;
            res.set_header("Content-Range", "bytes */" + std::to_string(total));
            res.set_header("Accept-Ranges", "bytes");
            res.set_content("", evidenceMime(name));
            return;
        }
    }
    res.set_header("Accept-Ranges", "bytes");
    res.set_content(content, evidenceMime(name));   // httplib 按规范化后的 ranges 切片
}

void ApiServer::handleAlertsList(const httplib::Request& req, httplib::Response& res) {
    const std::string pipeline = req.get_param_value("pipeline");
    const std::string type = req.get_param_value("type");
    const std::string proc = req.get_param_value("proc");
    const std::string decision = req.get_param_value("decision");
    const std::string q = req.get_param_value("q");
    int64_t from = std::atoll(req.get_param_value("from").c_str());
    int64_t to = std::atoll(req.get_param_value("to").c_str());
    int limit = req.get_param_value("limit").empty() ? 50 : std::atoi(req.get_param_value("limit").c_str());
    int offset = std::atoi(req.get_param_value("offset").c_str());
    int total = 0;
    json out = core::AlertStore::instance().query(pipeline, type, proc, decision, from, to, q, limit, offset, total);
    res.set_content(out.dump(), "application/json");
}

void ApiServer::handleAlertsAck(const httplib::Request& req, httplib::Response& res) {
    json body; if (!parseJsonBody(req, res, body)) return;
    for (const auto* field : {"uid", "proc", "note", "by", "expected_proc"}) {
        if (!body.is_object() || (body.contains(field) && !body[field].is_string())) {
            res.status = 400;
            res.set_content(R"({"error":"expected string fields in alert acknowledgement"})", "application/json");
            return;
        }
    }
    const std::string uid = body.value("uid", "");
    const std::string proc = body.value("proc", "ack");
    if (uid.empty()) { res.status = 400; res.set_content(R"({"error":"Missing uid"})", "application/json"); return; }
    if (proc != "new" && proc != "ack" && proc != "dismiss" && proc != "resolve") {
        res.status = 400; res.set_content(R"({"error":"proc ∈ new|ack|dismiss|resolve"})", "application/json"); return;
    }
    const auto expected = body.value("expected_proc", "");
    if (body.contains("expected_proc") && expected != "new" && expected != "ack" &&
        expected != "dismiss" && expected != "resolve") {
        res.status = 400;
        res.set_content(R"({"error":"invalid expected_proc"})", "application/json");
        return;
    }
    const auto result = core::AlertStore::instance().updateProc(
        uid, proc, body.value("note", ""), body.value("by", ""), expected);
    if (result == core::AlertStore::ProcResult::Conflict) {
        res.status = 409;
        res.set_content(json{{"error", "alert state changed"}, {"uid", uid}}.dump(), "application/json");
        return;
    }
    if (result == core::AlertStore::ProcResult::NotFound) {
        res.status = 404;
        res.set_content(json{{"error", "alert not found"}, {"uid", uid}}.dump(), "application/json");
        return;
    }
    if (result == core::AlertStore::ProcResult::StorageError) {
        res.status = 500;
        res.set_content(R"({"error":"failed to save alert status"})", "application/json");
        return;
    }
    res.set_content(json{{"status", "ok"}, {"uid", uid}, {"proc", proc}}.dump(), "application/json");
}

void ApiServer::handleAlertsStats(const httplib::Request& req, httplib::Response& res) {
    res.set_content(core::AlertStore::instance().stats(req.get_param_value("pipeline")).dump(), "application/json");
}

void ApiServer::handleAlertsHistoryStats(const httplib::Request& req, httplib::Response& res) {
    const int64_t from = std::atoll(req.get_param_value("from").c_str());
    const int64_t to = std::atoll(req.get_param_value("to").c_str());
    constexpr int64_t kMaxSpanMs = 31LL * 86400 * 1000;   // 31 天
    if (from <= 0 || to <= 0) {
        res.status = 400;
        res.set_content(R"({"error":"from/to required and must be > 0"})", "application/json");
        return;
    }
    if (to < from || to - from > kMaxSpanMs) {
        res.status = 400;
        res.set_content(R"({"error":"to must be >= from and span must be <= 31 days"})",
                        "application/json");
        return;
    }
    bool truncated = false;
    json out = core::AlertStore::instance().statsRange(
        from, to, req.get_param_value("pipeline"), req.get_param_value("type"),
        truncated, 200000);
    res.set_content(out.dump(), "application/json");
}

void ApiServer::handleAlertsFile(const httplib::Request& req, httplib::Response& res) {
    const std::string p = req.get_param_value("path");
    if (p.empty()) { res.status = 400; res.set_content(R"({"error":"Missing path"})", "application/json"); return; }
    std::error_code ec;
    fs::path cwd = fs::current_path(ec);
    fs::path abs = fs::absolute(p, ec).lexically_normal();
    std::string absN = abs.string(), cwdN = cwd.lexically_normal().string();
    if (absN.compare(0, cwdN.size(), cwdN) != 0) {  // 只能取服务器运行目录内的文件
        res.status = 403; res.set_content(R"({"error":"forbidden"})", "application/json"); return;
    }
    std::error_code eok;
    if (!fs::exists(absN, eok)) { res.status = 404; res.set_content(R"({"error":"not found"})", "application/json"); return; }
    auto in = std::make_shared<std::ifstream>(absN, std::ios::binary);
    if (!*in) { res.status = 404; res.set_content(R"({"error":"not found"})", "application/json"); return; }
    in->seekg(0, std::ios::end);
    const long long total = static_cast<long long>(in->tellg());
    in->seekg(0, std::ios::beg);

    // Range 支持：视频拖动/续传；无 Range 也流式输出，避免整片入内存
    long long start = 0, end = total - 1;
    const std::string range = req.get_header_value("Range");
    bool partial = false;
    if (!range.empty() && range.rfind("bytes=", 0) == 0) {
        const auto spec = range.substr(6);
        const auto dash = spec.find('-');
        if (dash != std::string::npos) {
            const std::string a = spec.substr(0, dash), b = spec.substr(dash + 1);
            if (!a.empty()) {
                start = std::atoll(a.c_str());
                if (!b.empty()) end = std::atoll(b.c_str());
            } else if (!b.empty()) {
                start = std::max(0LL, total - std::atoll(b.c_str()));  // suffix range
            }
            if (start < total && end >= start) {
                end = std::min(end, total - 1);
                partial = true;
            } else {
                res.status = 416;
                res.set_header("Content-Range", "bytes */" + std::to_string(total));
                res.set_content("", "application/json");
                return;
            }
        }
    }
    const long long len = end - start + 1;
    if (partial) {
        res.status = 206;
        res.set_header("Content-Range",
                       "bytes " + std::to_string(start) + "-" + std::to_string(end) + "/" + std::to_string(total));
    }
    res.set_header("Accept-Ranges", "bytes");
    res.set_content_provider(static_cast<size_t>(len), evidenceMime(absN),
        [in, start, len](size_t offset, size_t length, httplib::DataSink& sink) {
            if (offset >= static_cast<size_t>(len)) return false;
            in->seekg(static_cast<std::streamoff>(start + offset), std::ios::beg);
            const size_t want = std::min(length, static_cast<size_t>(len) - offset);
            std::vector<char> buf(want);
            in->read(buf.data(), static_cast<std::streamsize>(want));
            const auto got = static_cast<size_t>(in->gcount());
            if (got == 0) return false;
            sink.write(buf.data(), got);
            return true;
        });
}

std::string ApiServer::roleOf(const httplib::Request& req) const {
    // 未配置任何 token → 开放，视为 dev（本地/无鉴权，向后兼容）
    if (api_token_.empty() && impl_token_.empty()) return "dev";
    const std::string auth = req.get_header_value("Authorization");
    if (!api_token_.empty() && auth == ("Bearer " + api_token_)) return "dev";
    if (!impl_token_.empty() && auth == ("Bearer " + impl_token_)) return "impl";
    return "anon";
}

bool ApiServer::isKnownPipeline(const std::string& pipeline_id) {
    if (pipeline_id.empty()) return false;
    if (async_mode_) {
        if (!manager_) return false;
        const auto ids = manager_->getAllPipelineIds();
        return std::find(ids.begin(), ids.end(), pipeline_id) != ids.end();
    }
    std::lock_guard<std::mutex> lock(pipelines_mutex_);
    return pipelines_.find(pipeline_id) != pipelines_.end();
}

void ApiServer::handleWhoami(const httplib::Request& req, httplib::Response& res) {
    json out;
    out["role"] = roleOf(req);
    out["auth_enabled"] = !(api_token_.empty() && impl_token_.empty());
    res.set_content(out.dump(), "application/json");
}

void ApiServer::setupRoutes() {
    // 请求体上限与读写超时（防超大 body / 慢连接拖垮服务）
    server_.set_payload_max_length(2ull * 1024 * 1024 * 1024);  // 2 GB（模型上传上限）
    server_.set_read_timeout(10, 0);
    server_.set_write_timeout(60, 0);

    // CORS 支持（开发环境）+ 可选 token 鉴权
    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
        if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }

        // MDC：按请求注入日志上下文（HTTP 线程复用，先清后设，post 统一清理）
        LogManager::clear_thread_context();
        {
            const std::string pid = requestPipelineId(req);
            if (!pid.empty()) LogManager::set_thread_context("pipeline", pid);
            if (!pid.empty() || req.path.rfind("/api/", 0) == 0) {
                LogManager::set_thread_context("node", "http");
            }
        }

        // 仅保护 /api/ 业务接口；/health、/metrics、/api/v1/whoami 放行（whoami 需匿名可查以决定是否弹登录）
        // 媒体取文件接口(<img>/<video> 无法带 Authorization)额外允许 ?t=<token> 查询参数鉴权。
        if ((!api_token_.empty() || !impl_token_.empty()) && req.path.rfind("/api/", 0) == 0 &&
            req.path != "/api/v1/whoami") {
            std::string tok = req.get_header_value("Authorization");
            const std::string bearer = "Bearer ";
            if (tok.rfind(bearer, 0) == 0) tok = tok.substr(bearer.size());
            const bool isMedia = req.method == "GET" &&
                (req.path == "/api/v1/evidence/file" || req.path == "/api/v1/alerts/file");
            if (isMedia && req.has_param("t")) tok = req.get_param_value("t");
            const bool ok = (!api_token_.empty() && tok == api_token_) ||
                            (!impl_token_.empty() && tok == impl_token_);
            if (!ok) {
                res.status = 401;
                res.set_content(R"({"error":"Unauthorized"})", "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server_.set_post_routing_handler([](const httplib::Request&, httplib::Response&) {
        LogManager::clear_thread_context();
    });

    // 管道管理 API
    server_.Post("/api/v1/pipeline/build", [this](const auto& req, auto& res) {
        handlePipelineBuild(req, res);
    });
    server_.Post("/api/v1/pipeline/start", [this](const auto& req, auto& res) {
        handlePipelineStart(req, res);
    });
    server_.Post("/api/v1/pipeline/stop", [this](const auto& req, auto& res) {
        handlePipelineStop(req, res);
    });
    server_.Delete("/api/v1/pipeline/delete", [this](const auto& req, auto& res) {
        handlePipelineDestroy(req, res);
    });
    server_.Get("/api/v1/pipeline/list", [this](const auto& req, auto& res) {
        handlePipelineList(req, res);
    });
    server_.Post("/api/v1/pipeline/status", [this](const auto& req, auto& res) {
        handlePipelineStatus(req, res);
    });
    // 保存管道配置文件（编辑器"保存到服务器"）：写 <state>/pipelines/<id>.json
    server_.Post("/api/v1/pipeline/save-config", [this](const auto& req, auto& res) {
        handleSaveConfig(req, res);
    });
    // 读取已保存配置（编辑器"从服务器同步/导入"）
    server_.Get("/api/v1/pipeline/get-config", [this](const auto& req, auto& res) {
        handleGetConfig(req, res);
    });
    // 实施页环境自检
    server_.Get("/api/v1/selfcheck", [this](const auto& req, auto& res) {
        handleSelfcheck(req, res);
    });
    // 模板库
    server_.Get("/api/v1/templates", [this](const auto& req, auto& res) {
        handleTemplatesList(req, res);
    });
    server_.Get("/api/v1/templates/get", [this](const auto& req, auto& res) {
        handleTemplatesGet(req, res);
    });
    server_.Post("/api/v1/templates/save", [this](const auto& req, auto& res) {
        handleTemplatesSave(req, res);
    });
    server_.Post("/api/v1/templates/delete", [this](const auto& req, auto& res) {
        handleTemplatesDelete(req, res);
    });
    // 告警场景目录 + 模型依赖（研发/实施页面分组与校验）
    server_.Get("/api/v1/alert-catalog", [](const auto&, auto& res) {
        res.set_content(core::alertCatalogJson().dump(), "application/json");
    });
    // 告警历史
    server_.Get("/api/v1/alerts", [this](const auto& req, auto& res) {
        handleAlertsList(req, res);
    });
    server_.Post("/api/v1/alerts/ack", [this](const auto& req, auto& res) {
        handleAlertsAck(req, res);
    });
    server_.Get("/api/v1/alerts/stats", [this](const auto& req, auto& res) {
        handleAlertsStats(req, res);
    });
    server_.Get("/api/v1/alerts/history/stats", [this](const auto& req, auto& res) {
        handleAlertsHistoryStats(req, res);
    });
    server_.Get("/api/v1/alerts/recent", [](const auto&, auto& res) {
        res.set_content(core::AlertStore::instance().recent().dump(), "application/json");
    });
    server_.Get("/api/v1/alerts/file", [this](const auto& req, auto& res) {
        handleAlertsFile(req, res);
    });
    // 角色查询（前端据此决定能进哪些界面）
    server_.Get("/api/v1/whoami", [this](const auto& req, auto& res) {
        handleWhoami(req, res);
    });
    // 证据查看（预览页）
    server_.Get("/api/v1/evidence/list", [this](const auto& req, auto& res) {
        handleEvidenceList(req, res);
    });
    server_.Get("/api/v1/models", [this](const auto& req, auto& res) {
        handleModelsList(req, res);
    });
    server_.Post("/api/v1/models/upload", [this](const auto& req, auto& res) {
        handleModelsUpload(req, res);
    });
    server_.Get("/api/v1/evidence/file", [this](const auto& req, auto& res) {
        handleEvidenceFile(req, res);
    });
    // 日志查看（研发模式，实施台「日志」按钮）
    server_.Get("/api/v1/logs", [this](const auto& req, auto& res) {
        handleLogs(req, res);
    });

    // 健康检查
    server_.Get("/ready", [this](const auto&, auto& res) {
        const auto result = readiness();
        res.status = result["status"] == "ready" ? 200 : 503;
        res.set_content(result.dump(), "application/json");
    });
    server_.Get("/health", [this](const auto& req, auto& res) {
        handleHealth(req, res);
    });

    // ===== Agent 反向代理：/agent/* -> AI_STREAM_AGENT_URL =====
    // 只放行白名单路径；/agent 不在 /api/ 前置鉴权中间件覆盖范围内，
    // chat/confirm 的角色校验在 handleAgentProxy 内完成（health 匿名）。
    server_.Get("/agent/health", [this](const auto& req, auto& res) {
        handleAgentProxy(req, res, "/agent/health");
    });
    server_.Post("/agent/chat", [this](const auto& req, auto& res) {
        handleAgentProxy(req, res, "/agent/chat");
    });
    server_.Post("/agent/confirm", [this](const auto& req, auto& res) {
        handleAgentProxy(req, res, "/agent/confirm");
    });
    // 其余 /agent/* 一律 404（含未配置 AI_STREAM_AGENT_URL 时的白名单路径）
    server_.Get(R"(/agent/.*)", [](const auto&, auto& res) {
        res.status = 404;
        res.set_content(R"({"error":{"code":"not_found","message":"not found"}})",
                        "application/json");
    });
    server_.Post(R"(/agent/.*)", [](const auto&, auto& res) {
        res.status = 404;
        res.set_content(R"({"error":{"code":"not_found","message":"not found"}})",
                        "application/json");
    });

    // 指标监控
    server_.Get("/metrics", [this](const auto& req, auto& res) {
        handleMetricsPrometheus(req, res);
    });
    server_.Get("/api/v1/metrics/history", [this](const auto& req, auto& res) {
        const auto value = req.has_param("minutes") ? req.get_param_value("minutes") : std::string("15");
        int minutes = 0;
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, minutes);
        if (parsed.ec != std::errc{} || parsed.ptr != end || minutes < 1 || minutes > 60) {
            res.status = 400;
            res.set_content(R"({"error":"minutes must be 1..60"})", "application/json");
            return;
        }
        res.set_content(history_.history(minutes).dump(), "application/json");
    });
    server_.Get("/api/v1/metrics", [this](const auto& req, auto& res) {
        handleMetricsJson(req, res);
    });
    server_.Post("/api/v1/metrics", [this](const auto& req, auto& res) {
        handleMetricsPipeline(req, res);
    });

    // 可用后端查询
    server_.Get("/api/v1/backends", [](const auto& req, auto& res) {
        (void)req;
        try {
            res.set_content(ai_stream::hal::availableBackendsJson(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            json err = {{"error", e.what()}};
            res.set_content(err.dump(), "application/json");
        }
    });

    // ===== HLS 反向代理：/live/* -> mediamtx HLS =====
    // 浏览器只访问 http_server 的 8080，避免额外暴露 8888（防火墙/NAT）
    // 以及跨端口的 CORS/Cookie 问题。上游可用 AI_STREAM_HLS_UPSTREAM 覆盖。
    {
        const char* up = std::getenv("AI_STREAM_HLS_UPSTREAM");
        const std::string upstream = (up && *up) ? up : "127.0.0.1:8888";
        const auto pos = upstream.rfind(':');
        const std::string hls_host = pos == std::string::npos ? upstream : upstream.substr(0, pos);
        const int hls_port = pos == std::string::npos ? 8888 : std::atoi(upstream.c_str() + pos + 1);

        server_.Get(R"(/live/.*)", [hls_host, hls_port](const httplib::Request& req, httplib::Response& res) {
            httplib::Client cli(hls_host, hls_port);
            cli.set_connection_timeout(2, 0);
            cli.set_read_timeout(30, 0);
            cli.set_follow_location(true);

            httplib::Headers headers;
            for (const char* key : {"Cookie", "Origin", "Referer", "Range", "User-Agent"}) {
                if (req.has_header(key)) headers.emplace(key, req.get_header_value(key));
            }

            auto r = cli.Get(req.target, headers);
            if (!r) {
                res.status = 502;
                res.set_content("hls upstream unavailable", "text/plain");
                return;
            }
            res.status = r->status;
            std::string content_type = "application/octet-stream";
            for (const auto& hdr : r->headers) {
                if (hdr.first == "Transfer-Encoding" || hdr.first == "Connection" ||
                    hdr.first == "Content-Type") {
                    if (hdr.first == "Content-Type") content_type = hdr.second;
                    continue;
                }
                res.set_header(hdr.first.c_str(), hdr.second.c_str());
            }
            res.set_content(r->body, content_type);
        });
        LOG_INFO_FMT("Proxying HLS /live/* -> http://{}:{}", hls_host, hls_port);
    }

    // ===== 静态托管：Web 管道编辑器（同源，免 CORS）=====
    // 根目录用 AI_STREAM_WEB_ROOT 指定，默认 ./web/pipeline-editor/dist
    {
        const char* wr = std::getenv("AI_STREAM_WEB_ROOT");
        std::string root = (wr && *wr) ? wr : "./web/pipeline-editor/dist";
        std::error_code ec;
        if (fs::exists(root, ec) && fs::is_directory(root, ec)) {
            // 静态资源（js/css/图标等）由 mount 提供
            server_.set_mount_point("/", root);
            // SPA 根路径回退到 index.html
            server_.Get("/", [root](const httplib::Request&, httplib::Response& res) {
                std::ifstream idx((fs::path(root) / "index.html").string(), std::ios::binary);
                if (idx) { std::stringstream ss; ss << idx.rdbuf(); res.set_content(ss.str(), "text/html"); }
                else { res.status = 404; res.set_content("index.html not found", "text/plain"); }
            });
            LOG_INFO_FMT("Serving web editor from {}", root);
        } else {
            LOG_WARN_FMT("web root 不存在，跳过静态托管: {}（先构建编辑器再放到该路径）", root);
        }
    }
}

void ApiServer::monitorSystemResources() {
    auto& mc = core::MetricsCollector::instance();
    LOG_INFO("[SystemMetrics] Resource monitor started");
    auto last_time = std::chrono::steady_clock::now();
    unsigned long long last_idle = 0;
    unsigned long long last_total = 0;
    core::AllocatorTrimSchedule trim;
    while (resource_running_.load()) {
        // GPU 专用内存：优先本进程 NvMap（Jetson，与 jtop 口径一致）；
        // x86 没有 /run/nvmap 时退回 CUDA 全局显存，保持原有指标可用。
        int gpu_mb = core::processGpuMemoryMb();
        int gpu_total_mb = 0;
#ifdef WITH_CUDA
        {
            size_t free_mem = 0, total_mem = 0;
            if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && total_mem > 0) {
                gpu_total_mb = static_cast<int>(total_mem / (1024 * 1024));
                if (gpu_mb < 0) {
                    gpu_mb = static_cast<int>((total_mem - free_mem) / (1024 * 1024));
                }
            }
        }
#endif
        const int gpu_util = core::gpuUtilizationPercent();
        mc.setGpuMemoryMb(gpu_mb);
        mc.setGpuMemoryTotalMb(gpu_total_mb);
        mc.setGpuUtilPercent(gpu_util);
        trim.sample(updateSyncPipelineCounts(true));

        const auto now = std::chrono::steady_clock::now();
        const int process_cpu = core::processCpuPercentSample();
        mc.setProcessCpuPercent(process_cpu);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - last_time).count();
        if (elapsed >= 1000) {
#ifdef __linux__
            std::ifstream stat_file("/proc/stat");
            if (stat_file.is_open()) {
                std::string line;
                if (std::getline(stat_file, line)) {
                    std::istringstream iss(line);
                    std::string cpu_label;
                    unsigned long long user = 0, nice = 0, system = 0, idle = 0;
                    unsigned long long iowait = 0, irq = 0, softirq = 0, steal = 0;
                    if (iss >> cpu_label >> user >> nice >> system >> idle
                            >> iowait >> irq >> softirq >> steal) {
                        const unsigned long long current_idle = idle + iowait;
                        const unsigned long long current_total =
                            user + nice + system + idle + iowait + irq + softirq + steal;
                        if (last_total != 0 && current_total > last_total) {
                            const unsigned long long total_diff = current_total - last_total;
                            const unsigned long long idle_diff = current_idle - last_idle;
                            const int usage = static_cast<int>(
                                100.0 * static_cast<double>(total_diff - idle_diff) / total_diff);
                            mc.setCpuUsagePercent(std::clamp(usage, 0, 100));
                        }
                        last_idle = current_idle;
                        last_total = current_total;
                    }
                }
            }
#endif
            last_time = now;
        }

        const int cores = static_cast<int>(std::thread::hardware_concurrency());
        core::InferenceScheduler::instance().tick(
            static_cast<int64_t>(utils::TimeUtil::currentTimeMs()),
            gpu_mb, gpu_total_mb, gpu_util, process_cpu, cores > 0 ? cores : 1);

        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    LOG_INFO("[SystemMetrics] Resource monitor stopped");
}

bool ApiServer::start(const std::string& host, int port) {
    if (running_.exchange(true)) return true;
    {
        std::lock_guard<std::mutex> lock(recovery_mutex_);
        recovery_.clear();
        restoring_ = true;
    }

    // 同步和异步模式都只读已有传感器快照，不重复触发 GPU 采样或调度。
    history_thread_ = std::thread([this] {
        std::unique_lock<std::mutex> lock(history_mutex_);
        bool initial = true;
        auto nextMaintenance = std::chrono::steady_clock::now() + std::chrono::hours(1);
        while (running_) {
            auto sample = core::MetricsCollector::instance().getSystemMetrics();
            // 首次采样时 CPU 还没有两个时间点可供计算，避免把初始值记为 0%。
            if (initial) sample.cpu_usage_percent = -1;
            initial = false;
            history_.record(utils::TimeUtil::currentTimeMs(), sample);
            if (std::chrono::steady_clock::now() >= nextMaintenance) {
                core::AlertStore::instance().maintain();
                nextMaintenance = std::chrono::steady_clock::now() + std::chrono::hours(1);
            }
            history_stop_.wait_for(lock, std::chrono::seconds(ResourceHistory::interval),
                                   [this] { return !running_.load(); });
        }
    });

    // 同步模式没有 AsyncPipelineManager 的资源监控线程，这里补一个。
    // 异步模式继续由 AsyncPipelineManager 统一采样，避免重复。
    if (!async_mode_) {
        resource_running_ = true;
        resource_thread_ = std::thread(&ApiServer::monitorSystemResources, this);
    }

    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    server_thread_ = std::thread([this, host, port]() {
        LOG_INFO_FMT("HTTP server listening on {}:{}", host, port);
        server_.listen(host.c_str(), port);
        running_ = false;
    });

    // 轮询等待服务就绪或线程退出，替代固定 sleep（避免慢机器误判与竞态）
    for (int i = 0; i < 100 && running_.load(); ++i) {
        if (server_.is_running()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    // 服务就绪后，尝试按历史最后一条请求自动恢复（仅 start 才恢复）
    if (server_.is_running()) {
        recoverFromState();
        std::lock_guard<std::mutex> lock(recovery_mutex_);
        restoring_ = false;
    }
    return server_.is_running();
}

void ApiServer::stop() {
    // 无论 running_ 状态如何都必须 join 线程（listen 失败/启动中途停止时
    // running_ 可能为 false，但 server_thread_ 仍 joinable，否则析构触发 terminate）
    running_ = false;
    resource_running_ = false;
    {
        std::lock_guard<std::mutex> lock(history_mutex_);
        history_stop_.notify_all();
    }
    if (history_thread_.joinable()) history_thread_.join();
    server_.stop();
    if (server_thread_.joinable()) {
        server_thread_.join();
    }
    if (resource_thread_.joinable()) {
        resource_thread_.join();
    }
    // 停止所有管道（异步模式由 manager 析构统一停止）
    if (!async_mode_) {
        std::lock_guard<std::mutex> lock(pipelines_mutex_);
        for (auto& [id, pipeline] : pipelines_) {
            pipeline->stop();
        }
        pipelines_.clear();
    } else {
        manager_.reset();
    }
    LOG_INFO_FMT("HTTP server stopped");
}

// ==============================================================================
// 模式分发
// ==============================================================================

void ApiServer::handlePipelineBuild(const httplib::Request& req, httplib::Response& res) {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    if (async_mode_) handlePipelineBuildAsync(req, res);
    else handlePipelineBuildSync(req, res);
}

void ApiServer::handlePipelineStart(const httplib::Request& req, httplib::Response& res) {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    if (async_mode_) handlePipelineStartAsync(req, res);
    else handlePipelineStartSync(req, res);
}

void ApiServer::handlePipelineStop(const httplib::Request& req, httplib::Response& res) {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    if (async_mode_) handlePipelineStopAsync(req, res);
    else handlePipelineStopSync(req, res);
}

void ApiServer::handlePipelineDestroy(const httplib::Request& req, httplib::Response& res) {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    if (async_mode_) handlePipelineDestroyAsync(req, res);
    else handlePipelineDestroySync(req, res);
}

void ApiServer::handlePipelineList(const httplib::Request& req, httplib::Response& res) {
    if (async_mode_) handlePipelineListAsync(req, res);
    else handlePipelineListSync(req, res);
}

void ApiServer::handlePipelineStatus(const httplib::Request& req, httplib::Response& res) {
    if (async_mode_) handlePipelineStatusAsync(req, res);
    else handlePipelineStatusSync(req, res);
}

// ==============================================================================
// 同步模式实现
// ==============================================================================

void ApiServer::handlePipelineBuildSync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);
        if (pipeline_id.empty()) {
            res.status = 400;
            res.set_content(R"({"error":"Missing pipeline id"})", "application/json");
            return;
        }
        if (!body.contains("graph")) {
            res.status = 400;
            res.set_content(R"({"error":"Missing graph configuration"})", "application/json");
            return;
        }

        const bool clearDraft = roleOf(req) == "dev" &&
            (body.contains("expected_draft_revision") || !body.contains("expected_revision"));
        {
            std::shared_lock<std::shared_mutex> guard(config_mutex_);
            if (!checkRevision(pipeline_id, body, res)) return;
        }
        std::shared_ptr<core::Pipeline> old;
        {
            std::lock_guard<std::mutex> lock(pipelines_mutex_);
            auto it = pipelines_.find(pipeline_id);
            if (it != pipelines_.end()) {
                if (!body.value("replace", false)) {
                    res.status = 409;
                    res.set_content(R"({"error":"Pipeline id already exists"})", "application/json");
                    return;
                }
                old = it->second;
            }
        }
        // 构建和落盘都成功后才切换。失败请求不会停止旧管道或写入 delete。
        auto pipeline = std::make_shared<core::Pipeline>(pipeline_id);
        if (!pipeline->buildFromJson(body["graph"], false)) {
            res.status = 400;
            json err = {{"error", "Invalid pipeline configuration"}};
            if (!pipeline->buildError().empty()) err["detail"] = pipeline->buildError();
            res.set_content(err.dump(), "application/json");
            return;
        }

        std::unique_lock<std::shared_mutex> guard(config_mutex_);
        if (!recordRequest("build", pipeline_id, &body, clearDraft)) {
            res.status = 500;
            res.set_content(R"({"error":"Failed to persist pipeline configuration"})", "application/json");
            return;
        }
        const auto revision = nextRevision();
        extractMeta(pipeline_id, body, revision);
        guard.unlock();
        if (old) old->stop();
        core::MetricsCollector::instance().reset(pipeline_id);
        pipeline->publishMetrics();
        {
            std::lock_guard<std::mutex> lock(pipelines_mutex_);
            pipelines_[pipeline_id] = pipeline;
        }

        json response = {
            {"status", "ok"},
            {"id", pipeline_id},
            {"config_revision", revision},
            {"message", "Pipeline built successfully"}
        };
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' built via API", pipeline_id);
    } catch (const std::exception& e) {
        res.status = 500;
        json err = {{"error", e.what()}};
        res.set_content(err.dump(), "application/json");
    }
}

void ApiServer::handlePipelineStartSync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        std::shared_ptr<core::Pipeline> pipeline;
        {
            std::lock_guard<std::mutex> lock(pipelines_mutex_);
            auto it = pipelines_.find(pipeline_id);
            if (it == pipelines_.end()) {
                res.status = 404;
                res.set_content(R"({"error":"Pipeline not found"})", "application/json");
                return;
            }
            pipeline = it->second;
        }

        if (pipeline->isRunning()) {
            res.set_content(json{{"status", "ok"}, {"id", pipeline_id}, {"running", true}}.dump(),
                            "application/json");
            return;
        }

        const auto error = syncAdmissionError();
        if (!error.empty()) {
            res.status = 503;
            res.set_content(json{{"error", error}}.dump(), "application/json");
            return;
        }

        // 启动（可能涉及线程/资源）放在锁外
        if (!pipeline->start()) {
            res.status = 500;
            res.set_content(R"({"error":"Failed to start pipeline"})", "application/json");
            return;
        }

        if (!recordRequest("start", pipeline_id)) {
            pipeline->stop();
            res.status = 500;
            res.set_content(R"({"error":"Failed to persist start, pipeline stopped"})", "application/json");
            return;
        }
        json response = {{"status", "ok"}, {"id", pipeline_id}, {"running", true}};
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' started via API", pipeline_id);
    } catch (const std::exception& e) {
        res.status = 500;
        json err = {{"error", e.what()}};
        res.set_content(err.dump(), "application/json");
    }
}

void ApiServer::handlePipelineStopSync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        std::shared_ptr<core::Pipeline> pipeline;
        {
            std::lock_guard<std::mutex> lock(pipelines_mutex_);
            auto it = pipelines_.find(pipeline_id);
            if (it == pipelines_.end()) {
                res.status = 404;
                res.set_content(R"({"error":"Pipeline not found"})", "application/json");
                return;
            }
            pipeline = it->second;
        }

        pipeline->stop();
        if (!recordRequest("stop", pipeline_id)) {
            res.status = 500;
            res.set_content(R"({"error":"Pipeline stopped, failed to persist stop"})", "application/json");
            return;
        }
        json response = {{"status", "ok"}, {"id", pipeline_id}, {"running", false}};
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' stopped via API", pipeline_id);
    } catch (const std::exception& e) {
        res.status = 500;
        json err = {{"error", e.what()}};
        res.set_content(err.dump(), "application/json");
    }
}

void ApiServer::handlePipelineDestroySync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        std::shared_ptr<core::Pipeline> pipeline;
        {
            std::lock_guard<std::mutex> lock(pipelines_mutex_);
            auto it = pipelines_.find(pipeline_id);
            if (it == pipelines_.end()) {
                res.status = 404;
                res.set_content(R"({"error":"Pipeline not found"})", "application/json");
                return;
            }
            pipeline = it->second;
        }
        if (!recordRequest("delete", pipeline_id)) {
            res.status = 500;
            res.set_content(R"({"error":"Failed to persist deletion"})", "application/json");
            return;
        }
        {
            std::lock_guard<std::mutex> lock(pipelines_mutex_);
            pipelines_.erase(pipeline_id);
        }

        if (pipeline) pipeline->stop();
        // 清理该管道的指标，避免 metrics_ 无界增长
        core::MetricsCollector::instance().reset(pipeline_id);

        json response = {{"status", "ok"}, {"id", pipeline_id}, {"message", "Pipeline destroyed"}};
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' destroyed via API", pipeline_id);
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

void ApiServer::handlePipelineListSync(const httplib::Request& /*req*/, httplib::Response& res) {
    try {
        std::lock_guard<std::mutex> lock(pipelines_mutex_);
        json list = json::array();
        for (const auto& [id, pipeline] : pipelines_) {
            json item = {{"id", id}, {"running", pipeline->isRunning()}};
            {
                std::lock_guard<std::mutex> mlk(meta_mutex_);
                auto mit = meta_.find(id);
                if (mit != meta_.end()) {
                    item["config_revision"] = mit->second.config_revision;
                    item["play_url"] = mit->second.play_url;
                    item["evidence_dirs"] = mit->second.evidence_dirs;
                    item["evidence_dir_kinds"] = mit->second.evidence_dir_kinds;
                }
            }
            list.push_back(item);
        }
        json response = {{"pipelines", list}};
        res.set_content(response.dump(), "application/json");
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

void ApiServer::handlePipelineStatusSync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        std::lock_guard<std::mutex> lock(pipelines_mutex_);
        auto it = pipelines_.find(pipeline_id);
        if (it == pipelines_.end()) {
            res.status = 404;
            json response = {{"status", "error"}, {"message", "Pipeline not found"}, {"id", pipeline_id}};
            res.set_content(response.dump(), "application/json");
            return;
        }

        json response = {
            {"id", pipeline_id},
            {"running", it->second->isRunning()}
        };
        res.set_content(response.dump(), "application/json");
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

// ==============================================================================
// 异步模式实现（任务提交后立即返回，状态通过 status 接口轮询）
// ==============================================================================

void ApiServer::handlePipelineBuildAsync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        body = normalizePipelineConfig(std::move(body));
        const auto id = idOf(body);
        if (id.empty() || !body.contains("graph")) {
            res.status = 400;
            res.set_content(R"({"error":"Missing pipeline id or graph"})", "application/json");
            return;
        }
        std::shared_lock<std::shared_mutex> guard(config_mutex_);
        const bool clearDraft = roleOf(req) == "dev" &&
            (body.contains("expected_draft_revision") || !body.contains("expected_revision"));
        if (!checkRevision(id, body, res)) return;
        const auto revision = nextRevision();
        const auto pipeline_id = manager_->loadPipelineFromJsonAsync(
            body, body.value("replace", false), [this, id, body, revision, clearDraft] {
                std::unique_lock<std::shared_mutex> guard(config_mutex_);
                if (!recordRequest("build", id, &body, clearDraft)) return false;
                extractMeta(id, body, revision);
                return true;
            });
        if (pipeline_id.empty()) {
            res.status = 409;
            res.set_content(R"({"error":"Pipeline already exists or has a pending build or delete"})", "application/json");
            return;
        }

        res.status = 202;
        json response = {
            {"status", "accepted"},
            {"id", pipeline_id},
            {"state", "loading"},
            {"config_revision", revision},
            {"message", "Pipeline build submitted, poll /api/v1/pipeline/status for progress"}
        };
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' build submitted via API (async)", pipeline_id);
    } catch (const std::exception& e) {
        res.status = 500;
        json err = {{"error", e.what()}};
        res.set_content(err.dump(), "application/json");
    }
}

void ApiServer::handlePipelineStartAsync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        if (!manager_->startPipelineAsync(pipeline_id, [this, pipeline_id] {
                return recordRequest("start", pipeline_id);
            })) {
            res.status = manager_->hasPipeline(pipeline_id) ? 409 : 404;
            res.set_content(json{{"error", res.status == 409 ? "Pipeline unavailable" : "Pipeline not found"}}.dump(),
                            "application/json");
            return;
        }

        res.status = 202;
        json response = {{"status", "accepted"}, {"id", pipeline_id}, {"state", "starting"}};
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' start submitted via API (async)", pipeline_id);
    } catch (const std::exception& e) {
        res.status = 500;
        json err = {{"error", e.what()}};
        res.set_content(err.dump(), "application/json");
    }
}

void ApiServer::handlePipelineStopAsync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        if (!manager_->stopPipelineAsync(pipeline_id, [this, pipeline_id] {
                return recordRequest("stop", pipeline_id);
            })) {
            res.status = manager_->hasPipeline(pipeline_id) ? 409 : 404;
            res.set_content(json{{"error", res.status == 409 ? "Pipeline unavailable" : "Pipeline not found"}}.dump(),
                            "application/json");
            return;
        }

        res.status = 202;
        json response = {{"status", "accepted"}, {"id", pipeline_id}, {"state", "stopping"}};
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' stop submitted via API (async)", pipeline_id);
    } catch (const std::exception& e) {
        res.status = 500;
        json err = {{"error", e.what()}};
        res.set_content(err.dump(), "application/json");
    }
}

void ApiServer::handlePipelineDestroyAsync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        if (!manager_->removePipeline(pipeline_id, [this, pipeline_id] {
                return recordRequest("delete", pipeline_id);
            })) {
            res.status = manager_->hasPipeline(pipeline_id) ? 409 : 404;
            res.set_content(json{{"error", res.status == 409 ? "Pipeline unavailable" : "Pipeline not found"}}.dump(),
                            "application/json");
            return;
        }

        res.status = 202;
        json response = {{"status", "accepted"}, {"id", pipeline_id}, {"message", "Pipeline destroy submitted"}};
        res.set_content(response.dump(), "application/json");
        LOG_INFO_FMT("Pipeline '{}' destroy submitted via API (async)", pipeline_id);
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

void ApiServer::handlePipelineListAsync(const httplib::Request& /*req*/, httplib::Response& res) {
    try {
        json list = json::array();
        for (const auto& id : manager_->getAllPipelineIds()) {
            const auto status = manager_->status(id);
            if (status.state == core::AsyncPipelineManager::PipelineState::UNKNOWN) continue;
            json item = {
                {"id", id},
                {"state", core::AsyncPipelineManager::stateToString(status.state)},
                {"running", status.running}
            };
            const auto& last_error = status.last_error;
            if (!last_error.empty()) item["last_error"] = last_error;
            {
                std::lock_guard<std::mutex> mlk(meta_mutex_);
                auto mit = meta_.find(id);
                if (mit != meta_.end()) {
                    item["config_revision"] = mit->second.config_revision;
                    item["play_url"] = mit->second.play_url;
                    item["evidence_dirs"] = mit->second.evidence_dirs;
                    item["evidence_dir_kinds"] = mit->second.evidence_dir_kinds;
                }
            }
            list.push_back(item);
        }
        json response = {{"pipelines", list}};
        res.set_content(response.dump(), "application/json");
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

void ApiServer::handlePipelineStatusAsync(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try {
        std::string pipeline_id = idOf(body);

        const auto status = manager_->status(pipeline_id);
        if (status.state == core::AsyncPipelineManager::PipelineState::UNKNOWN) {
            res.status = 404;
            json response = {{"status", "error"}, {"message", "Pipeline not found"}, {"id", pipeline_id}};
            res.set_content(response.dump(), "application/json");
            return;
        }

        json response = {
            {"id", pipeline_id},
            {"state", core::AsyncPipelineManager::stateToString(status.state)},
            {"running", status.running}
        };
        const auto& last_error = status.last_error;
        if (!last_error.empty()) response["last_error"] = last_error;
        res.set_content(response.dump(), "application/json");
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

// ==============================================================================
// 研发日志查看
// ==============================================================================

void ApiServer::handleLogs(const httplib::Request& req, httplib::Response& res) {
    const std::string role = roleOf(req);
    const std::string pipeline = req.has_param("pipeline") ? req.get_param_value("pipeline") : std::string();
    if (role != "dev") {
        if (role != "impl" || pipeline.empty()) {
            res.status = 403;
            res.set_content(R"({"error":"需要研发权限，或实施角色必须指定 pipeline"})", "application/json");
            return;
        }
        // impl 只能查询当前运行时确实存在的管线；未知/保留 token（info、http、
        // node 等）不会进入后面的日志扫描。
        if (!isKnownPipeline(pipeline)) {
            res.status = 403;
            res.set_content(R"({"error":"未知管线，或该管线不在运行实例中"})", "application/json");
            return;
        }
    }

    const std::string levels = req.has_param("levels") ? req.get_param_value("levels")
                                                       : std::string("info,warn,error");
    // 增量拉取：只返回 ts >= since 的行（ts 格式固定，可按字符串比较）
    const std::string since = req.has_param("since") ? req.get_param_value("since") : std::string();
    int limit = 500;
    if (req.has_param("limit")) {
        try { limit = std::stoi(req.get_param_value("limit")); } catch (...) { limit = 500; }
    }
    if (limit <= 0) limit = 500;
    if (limit > 5000) limit = 5000;

    bool want_info = false, want_warn = false, want_error = false;
    {
        std::stringstream ss(levels);
        std::string item;
        while (std::getline(ss, item, ',')) {
            while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
            while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
            if (item == "info") want_info = true;
            else if (item == "warn" || item == "warning") want_warn = true;
            else if (item == "error" || item == "err" || item == "critical") want_error = true;
        }
    }
    if (!want_info && !want_warn && !want_error) want_info = want_warn = want_error = true;

    std::string log_dir = LogManager::get_instance().get_log_dir();
    if (log_dir.empty()) log_dir = "logs";
    std::error_code ec;
    fs::path dir = fs::absolute(log_dir, ec);
    fs::path newest;
    fs::file_time_type newest_time{};
    if (fs::is_directory(dir, ec)) {
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".log") continue;
            auto mt = entry.last_write_time(ec);
            if (ec) { ec.clear(); continue; }
            if (newest.empty() || mt > newest_time) {
                newest = entry.path();
                newest_time = mt;
            }
        }
    }
    if (newest.empty()) {
        res.status = 404;
        res.set_content(json{{"error", "log file not found"}, {"dir", dir.string()}}.dump(),
                        "application/json");
        return;
    }

    // 只读取文件尾部，避免大日志一次性载入
    std::ifstream in(newest, std::ios::binary);
    if (!in) {
        res.status = 500;
        res.set_content(R"({"error":"open log failed"})", "application/json");
        return;
    }
    in.seekg(0, std::ios::end);
    std::streamoff size = in.tellg();
    if (size < 0) size = 0;
    constexpr std::streamoff kTailBytes = 4 * 1024 * 1024;
    const std::streamoff start = size > kTailBytes ? size - kTailBytes : 0;
    in.seekg(start, std::ios::beg);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (start > 0) {
        const size_t nl = data.find('\n');
        if (nl != std::string::npos) data.erase(0, nl + 1);
    }

    std::deque<json> ring;
    size_t matched = 0;
    size_t begin = 0;
    while (begin <= data.size()) {
        const size_t end = data.find('\n', begin);
        std::string line = data.substr(begin, (end == std::string::npos ? data.size() : end) - begin);
        begin = (end == std::string::npos) ? data.size() + 1 : end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        // 解析 spdlog 格式：[ts] [level] [src:line] msg
        std::string ts, level_raw, rest = line;
        const size_t p1 = line.find("] [");
        if (p1 != std::string::npos) {
            ts = line.substr(1, p1 - 1);
            const size_t p2 = line.find("] [", p1 + 3);
            if (p2 != std::string::npos) {
                level_raw = line.substr(p1 + 3, p2 - (p1 + 3));
                // p2 指向 level 与 src 之间的 "] ["，跳过 "] "（2 字符）后
                // rest 形如 "src:line] message"
                rest = line.substr(p2 + 2);
            }
        }
        if (!since.empty() && (ts.empty() || ts < since)) continue;
        std::string lv;
        for (char c : level_raw) lv.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        std::string norm;
        if (lv == "info") norm = "info";
        else if (lv == "warn" || lv == "warning") norm = "warn";
        else if (lv == "err" || lv == "error" || lv == "critical") norm = "error";
        else norm = "debug";
        if (norm == "debug") continue;  // 界面仅过滤 info/warn/error
        if ((norm == "info" && !want_info) || (norm == "warn" && !want_warn) ||
            (norm == "error" && !want_error)) continue;

        std::string src, msg = rest;
        if (!rest.empty() && rest.front() == '[') {
            const size_t rb = rest.find(']');
            if (rb != std::string::npos) {
                src = rest.substr(1, rb - 1);
                msg = rest.substr(rb + 1);
                if (!msg.empty() && msg.front() == ' ') msg.erase(0, 1);
            }
        }

        // 解析 MDC 上下文标签：[pipeline=x][node=y]（旧日志无标签，保持兼容）
        std::string ctx_pipeline, ctx_node;
        while (!msg.empty() && msg.front() == '[') {
            const size_t rb = msg.find(']');
            if (rb == std::string::npos) break;
            const size_t eq = msg.find('=', 1);
            if (eq == std::string::npos || eq > rb) break;   // 非 key=value，视为普通消息
            const std::string key = msg.substr(1, eq - 1);
            const std::string val = msg.substr(eq + 1, rb - eq - 1);
            msg = msg.substr(rb + 1);
            if (!msg.empty() && msg.front() == ' ') msg.erase(0, 1);
            if (key == "pipeline") ctx_pipeline = val;
            else if (key == "node") ctx_node = val;
        }

        if (!pipeline.empty()) {
            if (role == "impl") {
                // 实施角色只接受精确 MDC 标签；旧日志/无标签行可能含全局
                // 系统内容，不能退回整行子串（[info]/[node=http] 会误命中）。
                if (ctx_pipeline != pipeline) continue;
            } else if (!ctx_pipeline.empty()) {
                if (ctx_pipeline != pipeline) continue;     // 精确匹配
            } else if (!containsWordToken(line, pipeline)) {
                continue;                                    // 兼容无标签的旧日志（按 token 边界）
            }
        }
        if (role == "impl") msg = redactLogCredentials(msg);
        if (msg.size() > 4000) msg.resize(4000);  // 防止单行过大

        json e;
        e["ts"] = ts;
        e["level"] = norm;
        e["src"] = src;
        e["pipeline"] = ctx_pipeline;
        e["node"] = ctx_node;
        e["msg"] = msg;
        ring.push_back(std::move(e));
        ++matched;
        while (ring.size() > static_cast<size_t>(limit)) ring.pop_front();
    }

    json out;
    out["file"] = newest.filename().string();
    out["dir"] = dir.string();
    out["pipeline"] = pipeline;
    out["levels"] = levels;
    out["since"] = since;
    out["matched"] = matched;
    out["lines"] = json::array();
    for (const auto& e : ring) out["lines"].push_back(e);
    res.set_content(out.dump(), "application/json");
}

// ==============================================================================
// 健康检查与指标
// ==============================================================================

json ApiServer::readiness() {
    using State = core::AsyncPipelineManager::PipelineState;
    std::lock_guard<std::mutex> lock(recovery_mutex_);
    if (restoring_) return {{"status", "starting"}, {"pending", recovery_.size()}, {"failed", 0}};
    size_t pending = 0, failed = 0;
    for (auto it = recovery_.begin(); it != recovery_.end();) {
        if (it->second != Recovery::Failed && manager_) {
            const auto status = manager_->status(it->first);
            if (status.state == State::LOAD_FAILED || status.state == State::UNKNOWN ||
                !status.last_error.empty()) {
                it->second = Recovery::Failed;
            } else if (status.state != State::LOADING &&
                       (it->second == Recovery::Loading || status.running)) {
                it = recovery_.erase(it);
                continue;
            }
        }
        if (it->second == Recovery::Failed) ++failed;
        else ++pending;
        ++it;
    }
    const char* status = pending ? "starting" : failed ? "degraded" : "ready";
    return {{"status", status}, {"pending", pending}, {"failed", failed}};
}

void ApiServer::handleHealth(const httplib::Request& /*req*/, httplib::Response& res) {
    try {
        json health = {
            {"status", "healthy"},
            {"recovery", readiness()},
            {"alert_storage", core::AlertStore::instance().storageHealth()},
            {"mode", async_mode_ ? "async" : "sync"},
            {"timestamp", std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count()},
            {"checks", {
                {"mediamtx_hls", scTcpReachable("127.0.0.1", 8888, 300)},
                {"mediamtx_rtmp", scTcpReachable("127.0.0.1", 1935, 300)}
            }}
        };
        res.set_content(health.dump(), "application/json");
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

void ApiServer::handleAgentProxy(const httplib::Request& req, httplib::Response& res,
                                 const std::string& upstream_path) {
    auto sendError = [&res](int status, const char* code, const char* message) {
        res.status = status;
        json err = {{"error", {{"code", code}, {"message", message}}}};
        res.set_content(err.dump(), "application/json");
    };

    // 未配置上游时整个 /agent/* 保持 404（不做探测，也不报 503）。
    if (agent_url_.empty()) {
        sendError(404, "agent_not_configured", "agent service not configured");
        return;
    }
    // health 匿名；chat/confirm 在启用鉴权时要求 dev/impl。
    // 未启用任何 token 时 roleOf 按既有约定返回 dev。
    if (upstream_path != "/agent/health") {
        const std::string role = roleOf(req);
        if (role != "dev" && role != "impl") {
            sendError(401, "unauthorized", "dev or impl role required");
            return;
        }
    }
    // 上游 body 上限 1MB（早于任何网络 IO 拒绝）。
    if (req.body.size() > 1024 * 1024) {
        sendError(413, "payload_too_large", "request body exceeds 1MB");
        return;
    }

    // 生成上游追踪 ID：req_<毫秒时间戳>_<进程内递增序号>
    static std::atomic<unsigned long long> request_seq{0};
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    const std::string request_id = "req_" + std::to_string(now_ms) + "_" +
                                   std::to_string(request_seq.fetch_add(1));

    httplib::Headers headers;
    if (req.has_header("Authorization")) {
        headers.emplace("Authorization", req.get_header_value("Authorization"));
    }
    if (req.has_header("Content-Type")) {
        headers.emplace("Content-Type", req.get_header_value("Content-Type"));
    }
    headers.emplace("X-Request-Id", request_id);

    try {
        httplib::Client cli(agent_url_);
        cli.set_connection_timeout(2, 0);   // 连接上游最多 2s
        cli.set_read_timeout(90, 0);        // 上游（含 LLM）最多 90s
        cli.set_write_timeout(90, 0);

        httplib::Result result;
        if (req.method == "GET") {
            result = cli.Get(upstream_path, headers);
        } else {
            // content_type 传空：已转发的 Content-Type 头不再重复设置
            result = cli.Post(upstream_path, headers, req.body, "");
        }
        if (!result) {
            sendError(503, "agent_unavailable", "agent service unavailable");
            return;
        }

        std::string content_type = "application/json";
        for (const auto& h : result->headers) {
            std::string key = h.first;
            std::transform(key.begin(), key.end(), key.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            if (key == "content-type") {
                content_type = h.second;
                break;
            }
        }
        // 上游已响应：原样回传状态码 / Content-Type / body（含非 2xx）。
        res.status = result->status;
        res.set_content(result->body, content_type);
    } catch (const std::exception&) {
        // 地址配置非法 / 客户端构造失败等，统一按上游不可用处理。
        sendError(503, "agent_unavailable", "agent service unavailable");
    }
}

// 监控线程不能因管线构建占用管理锁而延迟调度；显式查询仍返回最新计数。
int ApiServer::updateSyncPipelineCounts(bool try_only) {
    std::unique_lock<std::mutex> lock(pipelines_mutex_, std::defer_lock);
    if (try_only) {
        if (!lock.try_lock()) return -1;
    } else {
        lock.lock();
    }
    int active = 0;
    for (const auto& [_, pipeline] : pipelines_) {
        if (pipeline && pipeline->isRunning()) ++active;
    }
    auto& mc = core::MetricsCollector::instance();
    mc.setActivePipelines(active);
    mc.setTotalPipelines(static_cast<int>(pipelines_.size()));
    return active;
}

void ApiServer::handleMetricsPrometheus(const httplib::Request& /*req*/, httplib::Response& res) {
    auto& mc = core::MetricsCollector::instance();

    // 同步模式下手动更新管道计数；异步模式由 AsyncPipelineManager 监控线程更新
    if (!async_mode_) updateSyncPipelineCounts(false);

    std::string body = mc.formatPrometheus();
    body += nodes::SharedBatchWorkerPool::instance().formatPrometheus();
    const auto resources = history_.summary();
    body += "\n# HELP ai_stream_resource_warning Sustained high resource usage (1=warning)\n"
            "# TYPE ai_stream_resource_warning gauge\n";
    for (const auto* key : {"cpu", "gpu", "ram", "vram", "disk"}) {
        if (!resources.contains(key) || !resources[key].contains("current")) continue;
        body += std::string("ai_stream_resource_warning{resource=\"") + key + "\"} " +
                (resources[key].contains("since_ms") ? "1\n" : "0\n");
    }
    res.set_content(body, "text/plain; charset=utf-8");
}

void ApiServer::handleMetricsJson(const httplib::Request& /*req*/, httplib::Response& res) {
    auto& mc = core::MetricsCollector::instance();

    if (!async_mode_) updateSyncPipelineCounts(false);

    auto metrics = core::metricsSnapshot(mc);
    try {
        metrics["inference"]["batch_workers"] =
            nodes::SharedBatchWorkerPool::instance().snapshot();
        metrics["resources"] = history_.summary();
        metrics["alert_storage"] = core::AlertStore::instance().storageHealth();
        metrics["encoder"] = core::EncoderBudget::instance().snapshotJson();
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[Metrics] attach runtime details failed: {}", e.what());
    }
    res.set_content(metrics.dump(), "application/json");
}

void ApiServer::handleMetricsPipeline(const httplib::Request& req, httplib::Response& res) {
    json body;
    if (!parseJsonBody(req, res, body)) return;
    try{
        std::string pipeline_id = idOf(body);

        auto& mc = core::MetricsCollector::instance();
        auto nodes = mc.getPipelineMetrics(pipeline_id);

        if (nodes.empty()) {
            res.status = 404;
            json err = {{"error", "No metrics found for pipeline"}, {"pipeline_id", pipeline_id}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        json nodes_json = json::array();
        for (const auto& m : nodes) {
            double avg = m.total_packets > 0
                ? static_cast<double>(m.total_latency_ms) / m.total_packets : 0.0;
            // min 用哨兵（UINT64_MAX）表示未设置，对外统一输出 0
            uint64_t minv = m.total_packets > 0 ? m.min_latency_ms : 0;
            nodes_json.push_back({
                {"node_name", m.node_name},
                {"type", m.node_type},
                {"total_packets", m.total_packets},
                {"dropped_packets", m.dropped_packets},
                {"latency_ms", {
                    {"avg", avg},
                    {"min", minv},
                    {"max", m.max_latency_ms},
                    {"last", m.last_latency_ms}
                }},
                {"fps", m.fps},
                {"last_packet_age_ms", m.last_packet_age_ms},
                {"stream_state", m.stream_state},
                {"reconnect_attempts", m.reconnect_attempts},
                {"consecutive_failures", m.consecutive_failures}
            });
        }

        json response = {
            {"pipeline_id", pipeline_id},
            {"nodes", nodes_json}
        };
        res.set_content(response.dump(2), "application/json");
    }
    catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
}

} // namespace http
} // namespace ai_stream
