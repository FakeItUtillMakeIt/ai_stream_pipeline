// src/nodes/alert/alert_node.cpp
#include "utils/time_util.h"
#include "alert_node.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include "rules/alert/alert_rule_factory.h"
#include "rules/alert/human_frame.h"
#include "rules/alert/absence_rule.h"
#include "rules/alert/climbing_rule.h"
#include "rules/alert/fall_down_rule.h"
#include "rules/alert/human_gathering_rule.h"
#include "rules/alert/missing_helmet_rule.h"
#include "rules/alert/missing_safety_belt_rule.h"
#include "rules/alert/person_intrusion_rule.h"
#include "rules/alert/phone_call_rule.h"
#include "rules/alert/sleeping_on_duty_rule.h"
#include "rules/alert/smoking_rule.h"
#include "rules/alert/fire_lane_occupancy_rule.h"
#include "rules/alert/discover_crystal_rule.h"
#include "rules/alert/discover_visible_fire_rule.h"
#include "rules/alert/discover_smoke_rule.h"
#include "rules/alert/discover_hose_cutoff_rule.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include <opencv2/opencv.hpp>
#include <future>
#include <thread>
#include <algorithm>

namespace ai_stream {
namespace nodes {

AlertNode::AlertNode() : core::QueuedNode<core::Node>("AlertNode") {
    LOG_INFO("[AlertNode] Constructor");
}

AlertNode::~AlertNode() {
    stop();
    LOG_DEBUG("[AlertNode] Destructor");
}

bool AlertNode::onStartup() {
    size_t rule_count = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        rule_count = rules_.size();
    }
    if (!snapshot_dir_.empty()) {
        std::filesystem::create_directories(snapshot_dir_);
    }
    if (enable_parallel_.load() && rule_count > 1) startPool(rule_count);
    LOG_INFO_FMT("[AlertNode] Started with {} rules", rule_count);
    return true;
}

void AlertNode::onShutdown() {
    stopPool();
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : rules_) r->reset();
    last_alert_results_.clear();
    previous_owners_.clear();
    LOG_INFO("[AlertNode] Stopped");
}

void AlertNode::startPool(size_t rule_count) {
    size_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    size_t threads = std::max<size_t>(1, std::min(rule_count, std::min<size_t>(hw, 8)));
    pool_ = std::make_unique<ThreadPool>(threads);
    LOG_INFO_FMT("[AlertNode] Thread pool started with {} threads", threads);
}

void AlertNode::stopPool() {
    if (pool_) {
        pool_.reset();  // 析构会置 stop 并 join，且处理完已提交任务
    }
}

bool AlertNode::configureImpl(const std::string& node_id, const nlohmann::json& params) {
    if (params.contains("process_type")) {
        enable_parallel_ = (params["process_type"].get<std::string>() == "parallel");
    }

    if (!params.contains("rules")) return true;
    if (!params["rules"].is_array()) return false;
    std::vector<rules::AlertRulePtr> configured;
    for (const auto& cfg : params["rules"]) {
        try {
            const auto type = cfg.value("type", "");
            auto rule = rules::AlertRuleFactory::instance().create(type);
            if (!rule || !rule->initialize(cfg.value("params", nlohmann::json::object()))) {
                LOG_ERROR_FMT("[AlertNode {}] Invalid rule or zones: {}", node_id, type);
                return false;
            }
            configured.push_back(std::move(rule));
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[AlertNode {}] Invalid rule: {}", node_id, e.what());
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    rules_ = std::move(configured);
    return true;
}

void AlertNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (packet->type == core::PacketType::STREAM_END)
    {
        LOG_INFO_FMT("[Alert] Received stream end");
        // STREAM_END：由 worker 处理完本帧后基类统一 stop()；此处仅转发(broadcast)
        broadcast(packet);
        return;
    }

    if (packet->type != core::PacketType::META_DATA) {
        broadcast(packet);
        return;
    }

    auto infer_packet = std::dynamic_pointer_cast<core::InferenceResultPacket>(packet);
    if (!infer_packet) {
        broadcast(packet);
        return;
    }

    // 本帧没有真实推理：只通知规则记录观测中断，并把上一帧结果挂回去供绘制。
    if (infer_packet->inference_failed) {
        processRules(infer_packet);
        infer_packet->alert_result = last_alert_results_;
        broadcast(infer_packet);
        return;
    }
    if (infer_packet->inference_skipped) {
        processRules(infer_packet);
        infer_packet->alert_result = last_alert_results_;
        broadcast(infer_packet);
        return;
    }

    // 融合包可能混合新鲜框与缓存框；规则只消费新鲜观测。
    std::shared_ptr<core::InferenceResultPacket> rule_packet = infer_packet;
    const bool has_stale = std::any_of(
        infer_packet->detections.begin(), infer_packet->detections.end(),
        [](const core::InferenceResultPacket::BBox& det) { return det.stale; });
    if (has_stale) {
        auto filtered = std::make_shared<core::InferenceResultPacket>(*infer_packet);
        filtered->detections.erase(
            std::remove_if(filtered->detections.begin(), filtered->detections.end(),
                           [](const core::InferenceResultPacket::BBox& det) { return det.stale; }),
            filtered->detections.end());
        if (filtered->detections.empty() && !filtered->human_source) {
            infer_packet->alert_result = last_alert_results_;
            broadcast(infer_packet);
            return;
        }
        rule_packet = std::move(filtered);
    }

    auto all_alert_results = processRules(rule_packet);
    rule_packet->human_frame.reset();
    for (const auto& result : all_alert_results) {
        for (const auto& event : result.alert_events) {
            // 持续告警仍逐帧传给下游，INFO 只记录事件边界。
            if (event.status == rules::AlertStatus::ALERT_STATUS_OCCUR ||
                event.status == rules::AlertStatus::ALERT_STATUS_END) {
                LOG_INFO_FMT("[AlertNode] Alert: {} zone={} status={} {}",
                             event.alert_name, static_cast<int>(event.zone_no),
                             static_cast<int>(event.status), event.description);
            }
        }
    }
    infer_packet->alert_result = all_alert_results;
    last_alert_results_ = std::move(all_alert_results);
    // Cached frames are display-only. Never replay a boundary to downstream consumers.
    for (auto& result : last_alert_results_) {
        auto& events = result.alert_events;
        events.erase(std::remove_if(events.begin(), events.end(), [](const auto& e) {
            return e.status == rules::AlertStatus::ALERT_STATUS_END;
        }), events.end());
        for (auto& e : events) {
            e.status = rules::AlertStatus::ALERT_STATUS_LAST;
            e.description = e.alert_name + " last";
        }
        result.alert_count = events.size();
    }
    broadcast(infer_packet);
}

void AlertNode::addRule(rules::AlertRulePtr rule) {
    std::lock_guard<std::mutex> lock(mutex_);
    rules_.push_back(std::move(rule));
    LOG_INFO_FMT("[AlertNode] Added rule: {} ({})", rules_.back()->getName(), rules_.back()->getName());
}

void AlertNode::setAlertCallback(AlertCallback callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    callback_ = std::move(callback);
}

void AlertNode::setSnapshotDir(const std::string& dir) {
    snapshot_dir_ = dir;
}

std::vector<rules::AlertResult> AlertNode::processRules(std::shared_ptr<core::InferenceResultPacket> packet)
{
    std::vector<rules::AlertResult> all_alert_results;

    std::vector<rules::AlertRulePtr> rules_snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        rules_snapshot = rules_;
    }

    const bool needs_people = std::any_of(rules_snapshot.begin(), rules_snapshot.end(),
        [](const auto& rule) { return rule->requiresHumanFrame(); });
    if (needs_people && !packet->human_unobserved &&
        !packet->inference_failed && !packet->inference_skipped)
        packet->human_frame = std::make_shared<rules::HumanFrame>(packet->detections, &previous_owners_);
    all_alert_results.reserve(rules_snapshot.size());
    // 节点已有消费线程。单规则直接执行，避免每帧提交任务再阻塞等候。
    if (!pool_ || rules_snapshot.size() < 2 || !enable_parallel_.load()) {
        for (const auto& rule : rules_snapshot) {
            all_alert_results.push_back(process_single_alert(rule, packet));
        }
        return all_alert_results;
    }

    std::vector<std::future<rules::AlertResult>> futures;
    futures.reserve(rules_snapshot.size());
    // 线程池复用：提交时捕获管道/节点，任务内 RAII 设置并恢复上下文
    const std::string log_pid = pipelineId();
    const std::string log_node = name_;
    for (auto& rule : rules_snapshot)
    {
        auto rule_copy = rule;
        futures.push_back(pool_->enqueue([this, rule_copy, packet, log_pid, log_node]() {
            ScopedLogContext log_ctx(log_pid, log_node);
            return process_single_alert(rule_copy, packet);
        }));
    }

    for (auto& future : futures) {
        try
        {
            all_alert_results.push_back(future.get());
        }
        catch(const std::exception& e)
        {
            LOG_ERROR_FMT("[AlertNode] Failed to process alert task: {}", e.what());
            rules::AlertResult failed_result;
            failed_result.rule_name = "Unknown";
            failed_result.rule_status = rules::RuleStatus::RULE_STATUS_FAIL;
            failed_result.alert_type = rules::AlertType::ALERT_UNKNOWN;
            failed_result.error_message= e.what();
            all_alert_results.push_back(failed_result);
        }
    }
    return all_alert_results;
}

rules::AlertResult AlertNode::process_single_alert(const rules::AlertRulePtr& rule,
                                    std::shared_ptr<core::InferenceResultPacket> packet)
{
    rules::AlertResult alert_result;
    alert_result.rule_name = rule->getName();
    auto start_time = utils::TimeUtil::currentTimeMs();
    try
    {
        alert_result.rule_status = rule->process(packet, alert_result);
        alert_result.process_time_ms = utils::TimeUtil::currentTimeMs() - start_time;
        if (alert_result.rule_status == rules::RuleStatus::RULE_STATUS_OK)
            LOG_DEBUG_FMT("[AlertNode] Rule {} processed in {} ms", alert_result.rule_name, alert_result.process_time_ms);
        else
            LOG_WARN_FMT("Alert {} processed failed, status code: {}", rule->getName(), static_cast<int>(alert_result.rule_status));
    }
    catch(const std::exception& e)
    {
        alert_result.rule_status = rules::RuleStatus::RULE_STATUS_FAIL;
        LOG_ERROR_FMT("Failed to process alert {}: {}", rule->getName() ,e.what());
    }
    catch(...)
    {
        alert_result.rule_status = rules::RuleStatus::RULE_STATUS_FAIL;
        LOG_ERROR_FMT("Failed to process alert {}", rule->getName());
    }

    return alert_result;
}

nlohmann::json AlertNode::getStatistics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json stats;
    for (const auto& r : rules_) {
        stats[r->getName()] = r->getStatistics();
    }
    return stats;
}

REGISTER_NODE("alert", AlertNode)

} // namespace nodes
} // namespace ai_stream
