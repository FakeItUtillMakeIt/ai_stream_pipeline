#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include "ai_stream/core/encoder_budget.h"

using namespace ai_stream::core;
using json = nlohmann::json;

TEST(EncoderBudgetTest, LimitsHardwareSessionsAndReleases) {
    auto& budget = EncoderBudget::instance();
    budget.resetForTest(2);

    EXPECT_TRUE(budget.acquire("p1"));
    EXPECT_TRUE(budget.acquire("p2"));
    EXPECT_FALSE(budget.acquire("p3"));
    EXPECT_EQ(budget.hardwareInUse(), 2);

    // 已持有同一 pipeline 不重复计数
    EXPECT_TRUE(budget.acquire("p1"));
    EXPECT_EQ(budget.hardwareInUse(), 2);

    budget.release("p1");
    EXPECT_EQ(budget.hardwareInUse(), 1);
    EXPECT_TRUE(budget.acquire("p3"));
    EXPECT_EQ(budget.hardwareInUse(), 2);

    budget.resetForTest(0);
    EXPECT_TRUE(budget.acquire("p4"));
    EXPECT_TRUE(budget.acquire("p5"));
    budget.resetForTest(12);
}

TEST(EncoderBudgetTest, EmptyPipelineIdIsNotAdmitted) {
    auto& budget = EncoderBudget::instance();
    budget.resetForTest(2);
    EXPECT_FALSE(budget.acquire(""));
    budget.resetForTest(12);
}

TEST(EncoderBudget, SnapshotTracksLeasesAndFallbacks) {
    auto& b = EncoderBudget::instance();
    b.resetForTest(1);
    ASSERT_TRUE(b.acquire("p1"));            // p1 拿到租约
    EXPECT_FALSE(b.acquire("p2"));           // 超限，p2 拿不到
    b.recordFallback("p2");                  // p2 降级 libx264
    json s = b.snapshotJson();
    EXPECT_EQ(s["hw_used"].get<int>(), 1);
    EXPECT_EQ(s["hw_limit"].get<int>(), 1);
    EXPECT_FALSE(s["unlimited"].get<bool>());
    EXPECT_EQ(s["hw_pipelines"], json::array({"p1"}));
    EXPECT_EQ(s["fallback_pipelines"], json::array({"p2"}));
    b.release("p1");                         // release p1
    b.release("p2");                         // release 同时清该 pipeline 的 fallback 记录
    s = b.snapshotJson();
    EXPECT_EQ(s["hw_used"].get<int>(), 0);
    EXPECT_TRUE(s["fallback_pipelines"].empty());
}
TEST(EncoderBudget, SnapshotUnlimited) {
    EncoderBudget::instance().resetForTest(0);
    EXPECT_TRUE(EncoderBudget::instance().snapshotJson()["unlimited"].get<bool>());
    EXPECT_TRUE(EncoderBudget::instance().acquire("anything"));  // 不限模式恒成功
}
