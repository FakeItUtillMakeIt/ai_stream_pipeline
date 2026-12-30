// src/http/request_log.h
#pragma once

#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>
#include <unordered_map>
#include <nlohmann/json.hpp>

namespace ai_stream {
namespace http {

// 兼容旧版扁平配置，持久化和恢复统一使用 graph。
nlohmann::json normalizePipelineConfig(nlohmann::json config);


/**
 * @brief 平台请求持久化（掉线/重启后自动恢复用）
 *
 * - 历史文件 <state>/requests.log：文本，每行一条 JSON 记录
 *   {"ts":..,"action":"build|start|stop|delete","id":"..","config":"<state>/pipelines/<encoded-id>~N.json"}
 *   最新请求在最后一行。
 * - 配置文件 <state>/pipelines/<encoded-id>~N.json：保存 build 请求体（含 id + graph），
 *   恢复时据此重建管道。
 *
 * 线程安全：HTTP 多线程处理请求，内部加锁。
 */
class RequestLog {
public:
    explicit RequestLog(std::string state_dir);

    std::string draftRevision(const std::string& id) const;
    std::string saveDraft(const std::string& id, const nlohmann::json& body);
    bool record(const std::string& action, const std::string& id,
                const nlohmann::json* build_body = nullptr, bool clear_draft = true);
    nlohmann::json configFor(const std::string& id, bool prefer_draft = false) const;

    struct LastRecord {
        bool valid = false;
        std::string action;
        std::string id;
        std::string config;
    };

    // 读取最后一条记录（无则 valid=false）。
    LastRecord last() const;

    // 每个 pipeline 的最终状态（按 id 聚合，取该 id 的最后一条记录）。
    struct PipelineState {
        std::string id;
        std::string action;    // build|start|stop|delete
        std::string config;    // 配置文件路径
    };
    // 扫描整个历史，返回每个 id 的最后状态（按首次出现顺序）。恢复用。
    std::vector<PipelineState> finalStates() const;

    const std::string& stateDir() const { return state_dir_; }

private:
    std::unordered_map<std::string, std::string> deployed_;
    std::string state_dir_;
    std::string log_path_;
    mutable std::shared_mutex mutex_;
};

}  // namespace http
}  // namespace ai_stream
