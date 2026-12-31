// src/rules/alert/absence_rule.cpp
#include "absence_rule.h"
#include "alert_rule_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace ai_stream
{
    namespace rules
    {

        AbsenceRule::AbsenceRule() : station_detector_(), absent_duration_ms_(2000)
        {
            LOG_INFO("AbsenceRule::AbsenceRule()");
            station_detector_.setMinStayDuration(5000); // 设置最小停留时长为5秒
        }

        bool AbsenceRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("AbsenceRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
                if (config.contains("absent_duration_ms") &&
                    config["absent_duration_ms"].is_number_integer())
                {
                    absent_duration_ms_ = config["absent_duration_ms"].get<int64_t>();
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("AbsenceRule::initialize() exception: {}", e.what());
                return false;
            }
            return absent_duration_ms_ >= 0 && parseZones(config);
        }

        void AbsenceRule::onPreProcess(const std::shared_ptr<core::InferenceResultPacket> &packet)
        {
            if (valid_intrusion_zones_.empty())
                all_station_regions_ = station_detector_.getAllStations(packet->detections, packet->timestamp_ms);
        }

        void AbsenceRule::reset()
        {
            LOG_INFO_FMT("AbsenceRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
            unknown_since_ = -1;
            m_absent_start_ms_.clear();
            station_detector_.clearAllStations();
            learned_zones_.clear();
            all_station_regions_.clear();
        }

        nlohmann::json AbsenceRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            nlohmann::json stats;
            stats["active_alerts"] = zone_alert_map_.size();
            return stats;
        }

        RuleStatus AbsenceRule::rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points)
        {
            LOG_DEBUG_FMT("AbsenceRule::rule_logic()");
            const auto now = packet->timestamp_ms;
            auto check = [&](int station, const ZonePoints& region, uint8_t event_zone) {
                for (const auto &box : packet->detections) {
                    if (core::isHuman(box.class_name) && boxInZone(box, region)) {
                        m_absent_start_ms_.erase(station);
                        return;
                    }
                }
                auto &start = m_absent_start_ms_.try_emplace(station, now).first->second;
                if (now < start) start = now;
                if (now - start >= absent_duration_ms_)
                    updateZoneEvent(event_zone, packet, {});
            };
            if (!zone_points.empty()) {
                check(zone_no, zone_points, zone_no);
            } else {
                // Stable numbering independent of track IDs and their sort order.
                for (const auto &station : all_station_regions_) {
                    const auto id = station.track_id;
                    auto zone = learned_zones_.try_emplace(id, learned_zones_.size() + 1).first->second;
                    check(id, station.region, zone);
                }
            }
            return RuleStatus::RULE_STATUS_OK;
        }
        REGISTER_ALERT_RULE("absence", AbsenceRule)
    }
}