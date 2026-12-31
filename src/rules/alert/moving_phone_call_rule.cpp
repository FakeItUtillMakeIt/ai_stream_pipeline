// src/rules/alert/moving_phone_call_rule.cpp
#include "moving_phone_call_rule.h"
#include "alert_rule_factory.h"
#include "human_frame.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <unordered_set>
#include <vector>

namespace ai_stream
{
    namespace rules
    {

        MovingPhoneCallRule::MovingPhoneCallRule()
        {
            LOG_INFO("MovingPhoneCallRule::MovingPhoneCallRule()");
        }

        bool MovingPhoneCallRule::initialize(const nlohmann::json &config)
        {
            LOG_INFO_FMT("MovingPhoneCallRule::initialize()");
            try
            {
                if (config.contains("name") && config["name"].is_string())
                {
                    setName(config.value("name", ""));
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN_FMT("MovingPhoneCallRule::initialize() exception: {}", e.what());
                return false;
            }
            return parseZones(config);
        }

        void MovingPhoneCallRule::onPreProcess(const std::shared_ptr<core::InferenceResultPacket> &packet)
        {
            last_moving_phonecall_track_ids_.clear();
            const auto frame = humans(*packet);
            std::unordered_set<int> active;
            for (const auto &target : frame->people)
            {
                const auto &body = packet->detections[target.body];
                if (body.track_id < 0 || body.class_name != "person") continue;
                active.insert(body.track_id);
                const bool moving = moving_pc_detector_.update(body, packet->timestamp_ms);
                if (moving && target.phone >= 0)
                    last_moving_phonecall_track_ids_.push_back(body.track_id);
            }
            moving_pc_detector_.cleanup(active);
        }

        void MovingPhoneCallRule::reset()
        {
            LOG_INFO_FMT("MovingPhoneCallRule::reset()");
            std::lock_guard<std::mutex> lock(mutex_);
            zone_alert_map_.clear();
            moving_pc_detector_.cleanup({});
            last_moving_phonecall_track_ids_.clear();
        }

        nlohmann::json MovingPhoneCallRule::getStatistics() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            nlohmann::json stats;
            stats["active_alerts"] = zone_alert_map_.size();
            return stats;
        }

        RuleStatus MovingPhoneCallRule::rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points)
        {
            // 检测结果已在本帧 process() 中计算一次，这里只做 zone 归属聚合
            if (last_moving_phonecall_track_ids_.empty())
            {
                return RuleStatus::RULE_STATUS_OK;
            }
            // P0：按 zone 过滤缓存目标（zone 为空时原样返回）
            std::vector<int> ids = filterIdsInZone(packet, zone_points,
                                                   last_moving_phonecall_track_ids_);
            if (ids.empty())
            {
                return RuleStatus::RULE_STATUS_OK;
            }
            updateZoneEvent(zone_no, packet, ids);
            return RuleStatus::RULE_STATUS_OK;
        }
        REGISTER_ALERT_RULE("moving_phone_call", MovingPhoneCallRule)
    }
}