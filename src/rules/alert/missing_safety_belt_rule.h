// src/rules/alert/missing_safety_belt_rule.h
#pragma once

#include "alert_rule_base.h"
#include <unordered_map>
#include <mutex>

namespace ai_stream { 
namespace rules {
    class MissingSafetyBeltRule : public AlertRuleBase {
    public:
        MissingSafetyBeltRule() ;
        
        bool initialize(const nlohmann::json& config) override;
        void reset() override;

        AlertType getType() const override{ return AlertType::MISSING_SAFETY_BELT; };
        AlertItemType getAlertItemType() const override { return AlertItemType::ITEM_PERSON_BEHAVIOR;}
        bool requiresHumanFrame() const override { return true; }
        nlohmann::json getStatistics() const override;

    private:
        RuleStatus rule_logic(
            const std::shared_ptr<core::InferenceResultPacket> packet,
            uint8_t zone_no, ZonePoints zone_points) override;

        // 人体框最小像素高度（1080p 下过滤远处/抖动小目标；可由 config 覆盖）
        int min_person_h_ = 60;
    };
}
}
