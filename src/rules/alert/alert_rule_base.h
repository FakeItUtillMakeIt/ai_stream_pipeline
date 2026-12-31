// src/rules/alert/alert_rule_base.h
#pragma once

#include "ai_stream/rules/i_alert_rule.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "ai_stream/core/detection_semantics.h"
#include <atomic>
#include <chrono>
#include <unordered_map>
#include <vector>
#include <algorithm>

namespace ai_stream
{
    namespace rules
    {
        /**
         * @brief 告警规则公共基类
         *
         * 收敛各规则重复的：
         *  - zone 解析/校验（parseZones）
         *  - process() 模板：加锁 → 每帧钩子 → 逐 zone 调用 rule_logic → 事件聚合/衰减
         *  - 区域事件创建/更新（updateZoneEvent）
         *
         * 派生类只需实现 rule_logic()（特征判定）、initialize()（含 parseZones）、
         * getType()/getAlertItemType()，并按需重写 onPreProcess()。
         */
        class AlertRuleBase : public IAlertRule
        {
        public:
            RuleStatus process(
                std::shared_ptr<core::InferenceResultPacket> packet,
                AlertResult &alert_result,
                int64_t current_time_ms) override
            {
                (void)current_time_ms;
                std::lock_guard<std::mutex> lock(mutex_);
                if (!packet)
                    return RuleStatus::RULE_STATUS_FAIL;

                const auto item = getAlertItemType();
                if (packet->inference_failed || packet->inference_skipped ||
                    (packet->human_unobserved &&
                     (item == AlertItemType::ITEM_PERSON_BEHAVIOR ||
                      item == AlertItemType::ITEM_ACTION_RECOGNITION)))
                {
                    if (unknown_since_ < 0)
                        unknown_since_ = packet->timestamp_ms;
                    return RuleStatus::RULE_STATUS_OK;
                }
                if (unknown_since_ >= 0)
                {
                    // Ignore prolonged missing input, but preserve the normal sampling cadence.
                    const auto gap = packet->timestamp_ms - unknown_since_;
                    unknown_since_ = -1;
                    if (gap > 1000)
                    {
                        for (auto &[zone, ev] : zone_alert_map_)
                            if (ev.status == AlertStatus::ALERT_STATUS_DEFAULT) ev.detect_ms += gap;
                        onObservationGap(gap);
                    }
                }

                hits_.clear();
                skip_finalize_ = false;
                onPreProcess(packet);

                if (valid_intrusion_zones_.empty())
                {
                    rule_logic(packet, global_zone_no_, {});
                }
                else
                {
                    for (const auto &zone : valid_intrusion_zones_)
                    {
                        rule_logic(packet, zone.first, zone.second);
                    }
                }

                // 无有效输入帧（如无岗位/无源帧）不推进告警状态机，保持原语义
                if (!skip_finalize_)
                {
                    finalizeEvents(alert_result, packet->timestamp_ms);
                }
                return RuleStatus::RULE_STATUS_OK;
            }

        protected:
            // 本帧是否跳过事件聚合/衰减（派生类在 onPreProcess/rule_logic 中置位）
            bool skip_finalize_ = false;
            int64_t unknown_since_ = -1;
            virtual void onObservationGap(int64_t) {}

            // 每帧、进入 zone 循环前的钩子（如运行有状态检测器一次）；默认空实现
            virtual void onPreProcess(const std::shared_ptr<core::InferenceResultPacket> &packet)
            {
                (void)packet;
            }

            // ============================================================
            // 区域过滤公共工具（P0：所有规则统一 zone 语义）
            // zone 为空表示全域，不做过滤
            // ============================================================
            // 检测框中心是否落在 zone 内（大多数规则统一用中心点归属）
            static bool boxInZone(const core::InferenceResultPacket::BBox &box,
                                  const ZonePoints &zone)
            {
                if (zone.empty())
                {
                    return true;
                }
                return ZoneValidator::pointInPolygon(
                    PixelPoint(box.x + box.w / 2.0f, box.y + box.h / 2.0f), zone);
            }

            // 过滤 track_id 集合：仅保留“本帧有该 track 检测且中心在 zone 内”的目标
            static std::vector<int> filterIdsInZone(
                const std::shared_ptr<core::InferenceResultPacket> &packet,
                const ZonePoints &zone, const std::vector<int> &ids)
            {
                if (zone.empty())
                {
                    return ids;
                }
                std::vector<int> out;
                out.reserve(ids.size());
                for (int id : ids)
                {
                    for (const auto &det : packet->detections)
                    {
                        if (det.track_id == id && core::isHuman(det.class_name))
                        {
                            if (boxInZone(det, zone))
                            {
                                out.push_back(id);
                            }
                            break;
                        }
                    }
                }
                return out;
            }

            static bool hasPositiveId(const std::vector<int> &ids)
            {
                for (int id : ids)
                {
                    if (id >= 0)
                    {
                        return true;
                    }
                }
                return false;
            }

            static bool hasCommonPositiveId(const std::vector<int> &a,
                                            const std::vector<int> &b)
            {
                for (int x : a)
                {
                    if (x < 0)
                    {
                        continue;
                    }
                    if (std::find(b.begin(), b.end(), x) != b.end())
                    {
                        return true;
                    }
                }
                return false;
            }

            // 解析并校验 config["rule_zones"]，填充 intrusion_zones_/valid_intrusion_zones_
            bool parseZones(const nlohmann::json &config)
            {
                // 通用确认参数：所有规则统一在此解析，避免各规则重复/遗漏
                // （规则若已自行解析，此处结果相同）
                if (config.contains("alert_duration_ms") &&
                    config["alert_duration_ms"].is_number_integer())
                {
                    int64_t v = config["alert_duration_ms"].get<int64_t>();
                    alert_duration_ms_ = v > 0 ? static_cast<uint64_t>(v) : 0;
                }
                if (config.contains("max_disappear_count") &&
                    config["max_disappear_count"].is_number_integer())
                {
                    int v = config["max_disappear_count"].get<int>();
                    if (v > 0 && v <= 255)
                    {
                        max_disappear_count_ = static_cast<uint8_t>(v);
                    }
                    else
                    {
                        LOG_WARN_FMT("AlertRuleBase: max_disappear_count={} out of (0,255], kept {}",
                                     v, static_cast<int>(max_disappear_count_));
                    }
                }
                if (config.contains("alarm_code"))
                {
                    if (config["alarm_code"].is_number_integer())
                    {
                        int code = config["alarm_code"].get<int>();
                        if (code >= 0)
                        {
                            setAlarmCode(code);
                        }
                        else
                        {
                            LOG_WARN_FMT("AlertRuleBase: alarm_code={} out of range, using default {}",
                                         code, static_cast<int>(getType()));
                        }
                    }
                    else
                    {
                        LOG_WARN_FMT("AlertRuleBase: alarm_code must be an integer, using default {}",
                                     static_cast<int>(getType()));
                    }
                }

                valid_intrusion_zones_.clear();
                if (!config.contains("rule_zones")) return true;
                const auto &zones = config.at("rule_zones");
                if (!zones.is_array() || zones.size() > 255) return false;
                for (const auto &polygon : zones)
                {
                    if (!polygon.is_array()) return false;
                    ZonePoints points;
                    for (const auto &p : polygon)
                    {
                        if (!p.is_array() || p.size() != 2 ||
                            !p[0].is_number() || !p[1].is_number()) return false;
                        const float x = p[0].get<float>(), y = p[1].get<float>();
                        // ZoneValidator scales by 10000 before converting to int.
                        if (!std::isfinite(x) || !std::isfinite(y) ||
                            std::abs(x) > 200000 || std::abs(y) > 200000) return false;
                        points.emplace_back(x, y);
                    }
                    if (!ZoneValidator::zoneIsValid(points)) return false;
                    valid_intrusion_zones_.emplace(
                        static_cast<uint8_t>(valid_intrusion_zones_.size() + 1), std::move(points));
                }
                return true;
            }

            // 区域级事件创建/更新（rule_logic 内使用，避免重复样板）
            void updateZoneEvent(uint8_t zone_no,
                                 const std::shared_ptr<core::InferenceResultPacket> &packet,
                                 const std::vector<int> &object_ids)
            {
                (void)packet;
                hits_[zone_no] = object_ids;
            }

        private:
            std::map<uint8_t, std::vector<int>> hits_;

            static void emit(AlertEvent &event, AlertStatus status, AlertResult &out)
            {
                event.status = status;
                event.description = event.alert_name + alert_status_map.at(status);
                out.alert_events.push_back(event);
                ++out.alert_count;
            }

            // Separate event identity from the model label, track ID and video clock.
            static std::string newEventId()
            {
                static const auto epoch = std::chrono::system_clock::now().time_since_epoch().count();
                static std::atomic<uint64_t> serial{0};
                return std::to_string(epoch) + "-" +
                       std::to_string(serial.fetch_add(1, std::memory_order_relaxed));
            }

            void finalizeEvents(AlertResult &out, int64_t now)
            {
                using S = AlertStatus;
                for (auto it = zone_alert_map_.begin(); it != zone_alert_map_.end();)
                {
                    auto &ev = it->second;
                    auto hit = hits_.find(it->first);
                    const bool missing = hit == hits_.end();
                    const bool changed = !missing && hasPositiveId(ev.object_ids) &&
                        hasPositiveId(hit->second) && !hasCommonPositiveId(ev.object_ids, hit->second);
                    const bool expired = missing && ++ev.non_update_count >= max_disappear_count_;
                    if (expired || changed || now < ev.detect_ms)
                    {
                        if (ev.status != S::ALERT_STATUS_DEFAULT)
                            emit(ev, S::ALERT_STATUS_END, out);
                        it = zone_alert_map_.erase(it);
                        continue;
                    }
                    if (missing && ev.status != S::ALERT_STATUS_DEFAULT)
                        emit(ev, S::ALERT_STATUS_LAST, out);
                    ++it;
                }

                for (auto &[zone, ids] : hits_)
                {
                    auto [it, created] = zone_alert_map_.try_emplace(zone);
                    auto &ev = it->second;
                    if (created)
                    {
                        ev.zone_no = zone;
                        ev.detect_ms = now;
                    }
                    ev.duration_ms = now - ev.detect_ms;
                    ev.non_update_count = 0;
                    ev.object_ids = std::move(ids);
                    if (ev.status != S::ALERT_STATUS_DEFAULT)
                    {
                        emit(ev, S::ALERT_STATUS_LAST, out);
                    }
                    else if (static_cast<uint64_t>(ev.duration_ms) >= alert_duration_ms_)
                    {
                        ev.alert_name = getName();
                        ev.alert_type = getType();
                        ev.alert_item_type = getAlertItemType();
                        ev.alarm_code = getAlarmCode();
                        ev.alert_id = newEventId();
                        emit(ev, S::ALERT_STATUS_OCCUR, out);
                    }
                }
            }
        };
    }
}
