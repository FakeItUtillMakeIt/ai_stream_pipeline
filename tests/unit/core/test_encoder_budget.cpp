#include <gtest/gtest.h>
#include "ai_stream/core/encoder_budget.h"

using namespace ai_stream::core;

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
