// src/rules/alert/missing_safety_belt_rule.cpp
#include "missing_safety_belt_rule.h"
#include "alert_rule_factory.h"
#include "human_frame.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace ai_stream
{
    namespace rules
    {

        MissingSafetyBeltRule::MissingSafetyBeltRule()
        {
            LOG_INFO("MissingSafetyBeltRule::MissingSafetyBeltRule()");
        }

        bool MissingSafetyBeltRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("MissingSafetyBeltRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
                if (config.contains("min_person_h") && config["min_person_h"].is_number_integer())
                {
                    min_person_h_ = config["min_person_h"].get<int>();
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("MissingSafetyBeltRule::initialize() exception: {}", e.what());
                return false;
            }
            return parseZones(config);
        }

        void MissingSafetyBeltRule::reset()
        {
            LOG_INFO_FMT("MissingSafetyBeltRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
        }

        nlohmann::json MissingSafetyBeltRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            nlohmann::json stats;
            stats["active_alerts"] = zone_alert_map_.size();
            return stats;
        }

        RuleStatus MissingSafetyBeltRule::rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points)
        {
            const auto frame = humans(*packet);
            const auto &boxes = packet->detections;
            std::vector<int> ids;
            for (const auto &target : frame->people)
            {
                const auto &body = boxes[target.body];
                if (target.head < 0 || !boxInZone(body, zone_points)) continue;
                if (body.h < min_person_h_) continue;
                if (target.belt < 0) ids.push_back(body.track_id);
            }
            if (!ids.empty()) updateZoneEvent(zone_no, packet, ids);
            return RuleStatus::RULE_STATUS_OK;
        }
        REGISTER_ALERT_RULE("missing_safety_belt", MissingSafetyBeltRule)
    }
}