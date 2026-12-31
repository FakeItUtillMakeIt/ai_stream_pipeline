// src/rules/alert/fighting_rule.cpp
#include "fighting_rule.h"
#include "alert_rule_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <algorithm>
#include <vector>

namespace ai_stream
{
    namespace rules
    {

        FightingRule::FightingRule() : fighting_detector_(FightingDetector::Config())
        {
            LOG_INFO("FightingRule::FightingRule()");
            action_recognition_mode_ = ActionRecongnitionType::ACTION_RECOGNITION_MODEL;
        }

        bool FightingRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("FightingRule::initialize()");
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
                // fighting 一次保持时长(ms)：桥接动作模型逐窗抖动，默认 0（不保持）
                if (config.contains("fight_hold_ms"))
                    fight_hold_ms_ = config["fight_hold_ms"].get<int64_t>();
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("FightingRule::initialize() exception: {}", e.what());
                return false;
            }
            if (config.contains("duration_ms") && !config.contains("alert_duration_ms"))
                alert_duration_ms_ = std::max<int64_t>(0, config.at("duration_ms").get<int64_t>());
            return parseZones(config);
        }

        void FightingRule::onPreProcess(const std::shared_ptr<core::InferenceResultPacket> &packet)
        {
            if (action_recognition_mode_ == ActionRecongnitionType::ACTION_RECOGNITION_MODEL)
            {
                const auto now = packet->timestamp_ms;
                bool detected = false;
                std::vector<int> ids;
                for (const auto &action : packet->action_results)
                {
                    if (action.action_label != "fighting") continue;
                    detected = true;
                    if (action.track_id >= 0) ids.push_back(action.track_id);
                }
                if (detected)
                {
                    last_fighting_ts_ = now;
                    last_fight_track_ids_ = std::move(ids);
                }
                last_is_fighting_ = detected || (fight_hold_ms_ > 0 && last_fighting_ts_ >= 0 &&
                    now >= last_fighting_ts_ && now - last_fighting_ts_ <= fight_hold_ms_);
                if (!last_is_fighting_) last_fight_track_ids_.clear();
                return;
            }

            std::vector<core::InferenceResultPacket::BBox> boxes;
            for (const auto &box : packet->detections)
                if (core::isHuman(box.class_name) && box.has_keypoints && box.track_id >= 0)
                    boxes.push_back(box);
            auto result = fighting_detector_.process(boxes);
            last_is_fighting_ = result.is_fighting && !result.active_track_ids.empty();
            last_fight_track_ids_ = std::move(result.active_track_ids);
        }

        void FightingRule::reset()
        {
            LOG_INFO_FMT("FightingRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
            fighting_detector_.reset();
            last_fighting_ts_ = -1;
            last_fight_track_ids_.clear();
            last_is_fighting_ = false;
        }

        nlohmann::json FightingRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            LOG_INFO_FMT("FightingRule::getStatistics()");
            return nlohmann::json();
        }

        RuleStatus FightingRule::rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points)
        {
            if (!last_is_fighting_) return RuleStatus::RULE_STATUS_OK;
            auto ids = filterIdsInZone(packet, zone_points, last_fight_track_ids_);
            // Frame-level actions without subject IDs cannot be attributed to an ROI.
            if (!zone_points.empty() && ids.size() < 2) return RuleStatus::RULE_STATUS_OK;
            if (std::count_if(packet->detections.begin(), packet->detections.end(),
                    [](const auto &box) { return core::isHuman(box.class_name); }) < 2)
                return RuleStatus::RULE_STATUS_OK;
            updateZoneEvent(zone_no, packet, ids);
            return RuleStatus::RULE_STATUS_OK;
        }

        REGISTER_ALERT_RULE("fighting", FightingRule)
    }
}
