// src/rules/alert/missing_helmet_rule.cpp
#include "missing_helmet_rule.h"
#include "alert_rule_factory.h"
#include "human_frame.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace ai_stream
{
    namespace rules
    {

        MissingHelmetRule::MissingHelmetRule()
        {
            LOG_INFO("MissingHelmetRule::MissingHelmetRule()");
        }

        bool MissingHelmetRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("MissingHelmetRule::initialize()");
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
                LOG_WARN_FMT("MissingHelmetRule::initialize() exception: {}", e.what());
                return false;
            }
            return parseZones(config);
        }

        void MissingHelmetRule::reset()
        {
            LOG_INFO_FMT("MissingHelmetRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
        }

        nlohmann::json MissingHelmetRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            nlohmann::json stats;
            stats["active_alerts"] = zone_alert_map_.size();
            return stats;
        }

        RuleStatus MissingHelmetRule::rule_logic(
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
                if (boxes[target.head].class_name == "head") ids.push_back(body.track_id);
            }
            if (!ids.empty()) updateZoneEvent(zone_no, packet, ids);
            return RuleStatus::RULE_STATUS_OK;
        }
        REGISTER_ALERT_RULE("missing_helmet", MissingHelmetRule)
    }
}