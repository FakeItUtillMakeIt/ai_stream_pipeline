#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <string>

namespace ai_stream {
namespace nodes {
namespace vlm {

// VLM 返回 content 的规范化结果。模型可能严格按 system prompt 输出
// {"verdict":true,"confidence":0.9,"reason":"..."}，也可能把 key 翻译成中文
// （例如 {"是否存在人员入侵":true,"依据":"..."}）。这里统一归一，避免把
// 语义正确的回答误判成 missing verdict → HOLD。
struct ParsedContent {
    bool verdict = false;
    double confidence = 0.0;
    std::string reason;
    std::string error;        // 非空表示没解析成
    std::string verdict_key;  // 实际命中的字段名，便于日志观察 schema 漂移
};

// 从可能带 ```json 围栏 / 前后噪声的 content 里抠出第一个 JSON 对象。
inline std::string extractJsonObject(const std::string& text)
{
    const size_t l = text.find('{');
    const size_t r = text.rfind('}');
    if (l == std::string::npos || r == std::string::npos || r < l)
        return {};
    return text.substr(l, r - l + 1);
}

// 宽容取 bool：true/false 可能是 bool、"true"、1/0。
inline bool jsonToBool(const nlohmann::json& j, const char* key, bool& out)
{
    if (!j.contains(key))
        return false;
    const nlohmann::json& v = j[key];
    if (v.is_boolean()) { out = v.get<bool>(); return true; }
    if (v.is_number())   { out = v.get<double>() >= 0.5; return true; }
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        out = (s == "true" || s == "yes" || s == "1");
        return true;
    }
    return false;
}

inline double jsonToDouble(const nlohmann::json& j, const char* key, double def)
{
    if (!j.contains(key)) return def;
    const nlohmann::json& v = j[key];
    if (v.is_number()) return v.get<double>();
    if (v.is_string()) { try { return std::stod(v.get<std::string>()); } catch (...) {} }
    return def;
}

inline ParsedContent parseContent(const std::string& text)
{
    ParsedContent out;
    const std::string obj = extractJsonObject(text);
    if (obj.empty()) {
        out.error = "no json in content";
        return out;
    }

    nlohmann::json pj;
    try {
        pj = nlohmann::json::parse(obj);
    } catch (const std::exception& e) {
        out.error = std::string("parse fail: ") + e.what();
        return out;
    }
    if (!pj.is_object()) {
        out.error = "content json is not an object";
        return out;
    }

    // 1) 契约字段 verdict；2) 常见英文别名
    if (jsonToBool(pj, "verdict", out.verdict)) {
        out.verdict_key = "verdict";
    } else {
        for (const char* key : {"answer", "result", "is_alert", "alert", "exists", "match", "triggered"}) {
            if (jsonToBool(pj, key, out.verdict)) {
                out.verdict_key = key;
                break;
            }
        }
    }

    // 3) 顶层只有一个布尔字段：模型把字段名翻译/改写也能归一
    if (out.verdict_key.empty()) {
        std::string only_key;
        int bool_count = 0;
        for (auto it = pj.begin(); it != pj.end(); ++it) {
            if (it.value().is_boolean()) {
                ++bool_count;
                only_key = it.key();
            }
        }
        if (bool_count == 1) {
            out.verdict = pj[only_key].get<bool>();
            out.verdict_key = only_key;
        }
    }

    // 4) 中文“是否…”字段（有其他布尔字段时也能定位）
    if (out.verdict_key.empty()) {
        for (auto it = pj.begin(); it != pj.end(); ++it) {
            if (it.key().find("是否") != std::string::npos && it.value().is_boolean()) {
                out.verdict = it.value().get<bool>();
                out.verdict_key = it.key();
                break;
            }
        }
    }

    if (out.verdict_key.empty()) {
        out.error = "missing verdict field";
        return out;
    }

    double conf = -1.0;
    if (pj.contains("confidence")) conf = jsonToDouble(pj, "confidence", -1.0);
    else if (pj.contains("置信度"))  conf = jsonToDouble(pj, "置信度", -1.0);
    else if (pj.contains("score"))   conf = jsonToDouble(pj, "score", -1.0);
    out.confidence = conf >= 0.0 ? conf : (out.verdict ? 1.0 : 0.0);

    for (const char* key : {"reason", "依据", "理由", "explanation", "description"}) {
        if (pj.contains(key) && pj[key].is_string()) {
            out.reason = pj[key].get<std::string>();
            break;
        }
    }
    return out;
}

} // namespace vlm
} // namespace nodes
} // namespace ai_stream
