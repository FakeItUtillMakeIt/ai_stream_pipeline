// src/rules/alert/sleeping_on_duty_rule.cpp
#include "sleeping_on_duty_rule.h"
#include <set>
#include "alert_rule_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace ai_stream
{
    namespace rules
    {

        SleepingOnDutyRule::SleepingOnDutyRule() = default;

        bool SleepingOnDutyRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("SleepingOnDutyRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
                if (config.contains("sleeping_duration_ms") &&
                    config["sleeping_duration_ms"].is_number_integer())
                {
                    sleeping_duration_ms_ = config["sleeping_duration_ms"].get<int64_t>();
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("SleepingOnDutyRule::initialize() exception: {}", e.what());
                return false;
            }
            return sleeping_duration_ms_ >= 0 && parseZones(config);
        }

        void SleepingOnDutyRule::reset()
        {
            LOG_INFO_FMT("SleepingOnDutyRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
            unknown_since_ = -1;
            m_sleeping_start_ms_.clear();
        }

        nlohmann::json SleepingOnDutyRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            nlohmann::json stats;
            stats["active_alerts"] = zone_alert_map_.size();
            return stats;
        }

        RuleStatus SleepingOnDutyRule::rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points)
        {
            LOG_DEBUG_FMT("SleepingOnDutyRule::rule_logic()");
            // A configured polygon is a duty area. Empty means the entire frame.
            const auto now = packet->timestamp_ms;
            std::set<int> present;
            std::vector<int> sleeping;
            for (const auto &box : packet->detections) {
                if (core::bodyState(box.class_name) != core::BodyState::Sleeping ||
                    !boxInZone(box, zone_points) || !present.insert(box.track_id).second) continue;
                auto key = std::make_pair(zone_no, box.track_id);
                auto &start = m_sleeping_start_ms_.try_emplace(key, now).first->second;
                if (now < start) start = now;
                if (now - start >= sleeping_duration_ms_) sleeping.push_back(box.track_id);
            }
            for (auto it = m_sleeping_start_ms_.begin(); it != m_sleeping_start_ms_.end();) {
                if (it->first.first == zone_no && !present.count(it->first.second))
                    it = m_sleeping_start_ms_.erase(it);
                else ++it;
            }
            if (!sleeping.empty()) updateZoneEvent(zone_no, packet, sleeping);
            return RuleStatus::RULE_STATUS_OK;
        }
        REGISTER_ALERT_RULE("sleep_on_duty", SleepingOnDutyRule)
    }
}