// src/rules/alert/unlicensed_verdor_rule.cpp
#include "unlicensed_verdor_rule.h"
#include "alert_rule_factory.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace ai_stream
{
    namespace rules
    {

        UnlicensedVendorRule::UnlicensedVendorRule()
        {
            LOG_INFO("UnlicensedVendorRule::UnlicensedVendorRule()");
        }

        bool UnlicensedVendorRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("UnlicensedVendorRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("UnlicensedVendorRule::initialize() exception: {}", e.what());
                return false;
            }
            return parseZones(config);
        }

        void UnlicensedVendorRule::reset()
        {
            LOG_INFO_FMT("UnlicensedVendorRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
        }

        nlohmann::json UnlicensedVendorRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            LOG_INFO_FMT("UnlicensedVendorRule::getStatistics()");
            return nlohmann::json();
        }

        RuleStatus UnlicensedVendorRule::rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points)
        {
            LOG_DEBUG_FMT("UnlicensedVendorRule::rule_logic()");
            std::vector<ai_stream::core::InferenceResultPacket::BBox> person_boxes;
            std::vector<ai_stream::core::InferenceResultPacket::BBox> toy_boxes;
            std::vector<int> person_track_ids;
            for (const auto &detection : packet->detections)
            {
                bool in_zone = zone_points.empty() ? true : ZoneValidator::pointInPolygon(PixelPoint(detection.x + detection.w / 2, detection.y + detection.h / 2), zone_points);

                if (!in_zone)
                {
                    continue;
                }
                if (detection.class_name == "person")
                {
                    person_boxes.push_back(detection);
                }
                if (detection.class_name == "toy")
                {
                    toy_boxes.push_back(detection);
                }
            }

            if (person_boxes.empty() || toy_boxes.empty())
                return RuleStatus::RULE_STATUS_OK;
            bool is_person_toy_intersect = false;
            // 当前只检测 人+玩具 （人腰围挎着一堆玩具）-> 人框和玩具框重叠IOU > 0.5
            for (const auto &person_box : person_boxes)
            {
                for (const auto &toy_box : toy_boxes)
                {
                    if (ZoneValidator::iouExceedsThreshold(
                            std::vector<PixelPoint>{PixelPoint(person_box.x, person_box.y), PixelPoint(person_box.x + person_box.w, person_box.y), PixelPoint(person_box.x + person_box.w, person_box.y + person_box.h), PixelPoint(person_box.x, person_box.y + person_box.h)},
                            std::vector<PixelPoint>{PixelPoint(toy_box.x, toy_box.y), PixelPoint(toy_box.x + toy_box.w, toy_box.y), PixelPoint(toy_box.x + toy_box.w, toy_box.y + toy_box.h), PixelPoint(toy_box.x, toy_box.y + toy_box.h)},
                            0.5f))
                    {
                        is_person_toy_intersect = true;
                        person_track_ids.push_back(person_box.track_id);
                        break;
                    }
                }
            }
            if (!is_person_toy_intersect)
            {
                return RuleStatus::RULE_STATUS_OK;
            }
            updateZoneEvent(zone_no, packet, person_track_ids);

            return RuleStatus::RULE_STATUS_OK;
        }

        REGISTER_ALERT_RULE("unlicensed_verdor", UnlicensedVendorRule)
    }
}
