// src/rules/alert/phone_call_rule.cpp
#include "phone_call_rule.h"
#include "alert_rule_factory.h"
#include "human_frame.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace ai_stream
{
    namespace rules
    {

        PhoneCallRule::PhoneCallRule()
        {
            LOG_INFO("PhoneCallRule::PhoneCallRule()");
        }

        bool PhoneCallRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("PhoneCallRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("PhoneCallRule::initialize() exception: {}", e.what());
                return false;
            }
            return parseZones(config);
        }

        void PhoneCallRule::reset()
        {
            LOG_INFO_FMT("PhoneCallRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
        }

        nlohmann::json PhoneCallRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            nlohmann::json stats;
            stats["active_alerts"] = zone_alert_map_.size();
            return stats;
        }

        RuleStatus PhoneCallRule::rule_logic(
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
                if (target.phone >= 0) ids.push_back(body.track_id);
            }
            if (!ids.empty()) updateZoneEvent(zone_no, packet, ids);
            return RuleStatus::RULE_STATUS_OK;
        }
        REGISTER_ALERT_RULE("phone_call", PhoneCallRule)
    }
}