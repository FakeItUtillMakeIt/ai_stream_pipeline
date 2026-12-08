#include <gtest/gtest.h>
#include "ai_stream/nodes/vlm_response.h"

using ai_stream::nodes::vlm::parseContent;

// 规范化 schema：verdict/confidence/reason
TEST(VlmResponse, CanonicalSchema)
{
    const auto p = parseContent(
        R"({"verdict":true,"confidence":0.92,"reason":"有人在禁区"})");
    EXPECT_TRUE(p.error.empty());
    EXPECT_TRUE(p.verdict);
    EXPECT_NEAR(p.confidence, 0.92, 1e-6);
    EXPECT_EQ(p.reason, "有人在禁区");
    EXPECT_EQ(p.verdict_key, "verdict");
}

// 实际线上模型返回：中文 key + bool；语义正确，不能判 missing verdict
TEST(VlmResponse, ChineseSingleBooleanKey)
{
    const auto p = parseContent(
        R"({"是否存在人员入侵":true,"依据":"画面中有一名人员出现在告警区域内。"})");
    EXPECT_TRUE(p.error.empty());
    EXPECT_TRUE(p.verdict);
    EXPECT_NEAR(p.confidence, 1.0, 1e-6);
    EXPECT_EQ(p.reason, "画面中有一名人员出现在告警区域内。");
    EXPECT_EQ(p.verdict_key, "是否存在人员入侵");
}

// 多布尔字段时只看明确别名/是否键，不能猜错
TEST(VlmResponse, ChineseKeyWithOtherBooleans)
{
    const auto p = parseContent(
        R"({"cached":true,"是否存在人员入侵":false,"依据":"画面中无人"})");
    EXPECT_TRUE(p.error.empty());
    EXPECT_FALSE(p.verdict);
    EXPECT_EQ(p.verdict_key, "是否存在人员入侵");
}

// 字符串 true/false 也接受
TEST(VlmResponse, StringVerdict)
{
    const auto p = parseContent(R"({"verdict":"false","confidence":"0.2","reason":"误报"})");
    EXPECT_TRUE(p.error.empty());
    EXPECT_FALSE(p.verdict);
    EXPECT_NEAR(p.confidence, 0.2, 1e-6);
}

// 多布尔且没有 verdict/是否键 → 歧义，保持 HOLD，不瞎猜
TEST(VlmResponse, AmbiguousBooleansStayHold)
{
    const auto p = parseContent(R"({"person":true,"car":false})");
    EXPECT_FALSE(p.error.empty());
    EXPECT_EQ(p.error, "missing verdict field");
}

// JSON 被 markdown 围栏包裹时也能抠出来
TEST(VlmResponse, FencedJson)
{
    const auto p = parseContent(
        "```json\n{\"verdict\":true,\"confidence\":0.7,\"reason\":\"ok\"}\n```");
    EXPECT_TRUE(p.error.empty());
    EXPECT_TRUE(p.verdict);
    EXPECT_NEAR(p.confidence, 0.7, 1e-6);
}

TEST(VlmResponse, NoJson)
{
    const auto p = parseContent("画面里有人，但我不输出 JSON");
    EXPECT_EQ(p.error, "no json in content");
}

TEST(VlmResponse, BadJson)
{
    const auto p = parseContent("{verdict: true");
    EXPECT_FALSE(p.error.empty());
    EXPECT_NE(p.error, "missing verdict field");
}
