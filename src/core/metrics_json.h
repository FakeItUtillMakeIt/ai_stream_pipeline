#pragma once

#include <nlohmann/json.hpp>

namespace ai_stream::core {
class MetricsCollector;

// HTTP 层补充运行信息后再序列化，避免 JSON 字符串往返。
nlohmann::json metricsSnapshot(const MetricsCollector& collector);
}
