// src/rules/alert/sleeping_on_duty_rule.h
#pragma once

#include "alert_rule_base.h"
#include <unordered_map>
#include <mutex>

namespace ai_stream { 
namespace rules {
    class SleepingOnDutyRule : public AlertRuleBase {
    public:
        SleepingOnDutyRule() ;
        
        bool initialize(const nlohmann::json& config) override;
        void reset() override;

        AlertType getType() const override{ return AlertType::SLEEPING_ON_DUTY; };
        AlertItemType getAlertItemType() const override { return AlertItemType::ITEM_PERSON_BEHAVIOR; };
        nlohmann::json getStatistics() const override;

    private:
        void onObservationGap(int64_t gap) override {
            for (auto &entry : m_sleeping_start_ms_) entry.second += gap;
        }
        RuleStatus rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points) override;

    private:
        std::map<std::pair<uint8_t, int>, int64_t> m_sleeping_start_ms_;
        int64_t sleeping_duration_ms_ = 2000;
    };
}
}