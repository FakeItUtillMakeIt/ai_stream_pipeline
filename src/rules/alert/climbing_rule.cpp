// src/rules/alert/climbing_rule.cpp
#include "climbing_rule.h"
#include "alert_rule_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace ai_stream
{
    namespace rules
    {

        ClimbingRule::ClimbingRule() : climbing_detector_(ClimbingDetector::Config())
        {
            LOG_INFO("ClimbingRule::ClimbingRule()");
            action_recognition_mode_ = ActionRecongnitionType::ACTION_RECOGNITION_MODEL;
            // P0：动作类规则默认确认窗口从 100ms 提高到 500ms（可由 config 覆盖）
            alert_duration_ms_ = 500;
        }

        bool ClimbingRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("ClimbingRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
                if (config.contains("action_recongnition_mode") && config["action_recongnition_mode"].is_string())
                {
                    std::string mode = config.value("action_recongnition_mode", "");
                    if (mode == "model")
                    {
                        action_recognition_mode_ = ActionRecongnitionType::ACTION_RECOGNITION_MODEL;
                    }
                    else if (mode == "pose")
                    {
                        action_recognition_mode_ = ActionRecongnitionType::ACTION_RECOGNITION_POSE;
                    }
                    else return false;
                }
                // climbing 一次保持时长(ms)：桥接动作模型逐窗抖动，默认 0（不保持）
                if (config.contains("climb_hold_ms"))
                    climb_hold_ms_ = config["climb_hold_ms"].get<int64_t>();
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("ClimbingRule::initialize() exception: {}", e.what());
                return false;
            }
            if (config.contains("duration_ms") && !config.contains("alert_duration_ms"))
                alert_duration_ms_ = std::max<int64_t>(0, config.at("duration_ms").get<int64_t>());
            return parseZones(config);
        }

        void ClimbingRule::onPreProcess(const std::shared_ptr<core::InferenceResultPacket> &packet)
        {
            if (action_recognition_mode_ == ActionRecongnitionType::ACTION_RECOGNITION_MODEL)
            {
                const auto now = packet->timestamp_ms;
                bool detected = false;
                std::vector<int> ids;
                for (const auto &action : packet->action_results)
                {
                    if (action.action_label != "climbing") continue;
                    detected = true;
                    if (action.track_id >= 0) ids.push_back(action.track_id);
                }
                if (detected)
                {
                    last_climbing_ts_ = now;
                    last_climb_track_ids_ = std::move(ids);
                }
                last_is_climbing_ = detected || (climb_hold_ms_ > 0 && last_climbing_ts_ >= 0 &&
                    now >= last_climbing_ts_ && now - last_climbing_ts_ <= climb_hold_ms_);
                if (!last_is_climbing_) last_climb_track_ids_.clear();
                return;
            }

            std::vector<core::InferenceResultPacket::BBox> boxes;
            for (const auto &box : packet->detections)
                if (core::isHuman(box.class_name) && box.has_keypoints && box.track_id >= 0)
                    boxes.push_back(box);
            auto result = climbing_detector_.process(boxes);
            last_is_climbing_ = result.is_climbing && !result.active_track_ids.empty();
            last_climb_track_ids_ = std::move(result.active_track_ids);
        }

        void ClimbingRule::reset()
        {
            LOG_INFO_FMT("ClimbingRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
            climbing_detector_.reset();
            last_climbing_ts_ = -1;
            last_climb_track_ids_.clear();
            last_is_climbing_ = false;
        }

        nlohmann::json ClimbingRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            LOG_INFO_FMT("ClimbingRule::getStatistics()");
            return nlohmann::json();
        }

        RuleStatus ClimbingRule::rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points)
        {
            if (!last_is_climbing_) return RuleStatus::RULE_STATUS_OK;
            auto ids = filterIdsInZone(packet, zone_points, last_climb_track_ids_);
            // Frame-level actions without subject IDs cannot be attributed to an ROI.
            if (!zone_points.empty() && ids.size() < 1) return RuleStatus::RULE_STATUS_OK;
            updateZoneEvent(zone_no, packet, ids);
            return RuleStatus::RULE_STATUS_OK;
        }

        REGISTER_ALERT_RULE("climbing", ClimbingRule)
        // 兼容历史拼写错误的旧配置名
        REGISTER_ALERT_RULE("clambing", ClimbingRule)
    }
}
