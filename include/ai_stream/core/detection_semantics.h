#pragma once

#include <string_view>

namespace ai_stream::core {

// Keep model labels unchanged for display, thresholds and evidence.
enum class BodyState { None, Normal, Down, Sleeping };

inline std::string_view canonicalLabel(std::string_view name) {
    if (name == "fall_down") return "down";
    if (name == "uniform") return "work_clothes";
    return name;
}

inline BodyState bodyState(std::string_view name) {
    if (name == "person") return BodyState::Normal;
    if (canonicalLabel(name) == "down") return BodyState::Down;
    if (name == "sleeping") return BodyState::Sleeping;
    return BodyState::None;
}

inline bool isHuman(std::string_view name) { return bodyState(name) != BodyState::None; }
inline bool isHead(std::string_view name) { return name == "head" || name == "helmet"; }

inline bool sameTrackFamily(std::string_view a, std::string_view b) {
    return canonicalLabel(a) == canonicalLabel(b) || (isHuman(a) && isHuman(b)) ||
           (isHead(a) && isHead(b));
}

} // namespace ai_stream::core
