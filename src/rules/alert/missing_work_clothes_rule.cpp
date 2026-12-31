// src/rules/alert/missing_work_clothes_rule.cpp
#include "missing_work_clothes_rule.h"
#include "alert_rule_factory.h"
#include "human_frame.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <algorithm>
#include <cmath>

namespace ai_stream
{
    namespace rules
    {
        MissingWorkClothesRule::MissingWorkClothesRule()
        {
            LOG_INFO("MissingWorkClothesRule::MissingWorkClothesRule()");
        }

        bool MissingWorkClothesRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("MissingWorkClothesRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
                if (config.contains("cover_ratio") && config["cover_ratio"].is_number())
                {
                    cover_ratio_ = config["cover_ratio"].get<float>();
                }
                if (config.contains("min_person_h") && config["min_person_h"].is_number_integer())
                {
                    min_person_h_ = config["min_person_h"].get<int>();
                }
                if (config.contains("min_conf") && config["min_conf"].is_number())
                {
                    min_conf_ = config["min_conf"].get<float>();
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("MissingWorkClothesRule::initialize() exception: {}", e.what());
                return false;
            }
            LOG_INFO_FMT("MissingWorkClothesRule::initialize() cover_ratio={}, min_person_h={}, min_conf={}",
                         cover_ratio_, min_person_h_, min_conf_);
            return parseZones(config);
        }

        void MissingWorkClothesRule::reset()
        {
            LOG_INFO_FMT("MissingWorkClothesRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
        }

        nlohmann::json MissingWorkClothesRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            nlohmann::json stats;
            stats["active_alerts"] = zone_alert_map_.size();
            return stats;
        }

        RuleStatus MissingWorkClothesRule::rule_logic(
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
                if (body.confidence < min_conf_ || boxes[target.head].confidence < min_conf_) continue;
                float cover = 0;
                if (target.clothes >= 0 && boxes[target.clothes].confidence >= min_conf_)
                    cover = HumanFrame::intersection(body, boxes[target.clothes]) / (body.w * body.h);
                if (cover < cover_ratio_) ids.push_back(body.track_id);
            }
            if (!ids.empty()) updateZoneEvent(zone_no, packet, ids);
            return RuleStatus::RULE_STATUS_OK;
        }
        REGISTER_ALERT_RULE("missing_work_clothes", MissingWorkClothesRule)
    }
}