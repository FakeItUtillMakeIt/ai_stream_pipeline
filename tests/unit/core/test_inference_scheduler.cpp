// tests/unit/core/test_inference_scheduler.cpp
#include <gtest/gtest.h>

#include "ai_stream/core/inference_scheduler.h"

#include <cstdlib>
#include <chrono>

using ai_stream::core::InferenceScheduler;

namespace {

nlohmann::json findNode(const nlohmann::json& snap, const std::string& pipeline,
                        const std::string& node) {
    for (const auto& n : snap.at("nodes")) {
        if (n.value("pipeline", "") == pipeline && n.value("node", "") == node) {
            return n;
        }
    }
    return nlohmann::json::object();
}

} // namespace

class InferenceSchedulerTest : public ::testing::Test {
protected:
    void SetUp() override {
        unsetenv("AI_STREAM_MAX_PIPELINES");
        unsetenv("AI_STREAM_MIN_FREE_GPU_MB");
        InferenceScheduler::instance().reset();
    }

    void TearDown() override {
        InferenceScheduler::instance().reset();
    }

    InferenceScheduler& scheduler() { return InferenceScheduler::instance(); }
};

TEST_F(InferenceSchedulerTest, UnlimitedByDefaultBeforeFirstTick) {
    scheduler().registerNode("p1", "infer", 2, 0, 1);

    EXPECT_TRUE(scheduler().shouldRun("p1", "infer", 1000));
    EXPECT_TRUE(scheduler().shouldRun("p1", "infer", 1000));
}

TEST_F(InferenceSchedulerTest, SingleNodeStaysUnlimitedWhenLoadIsLow) {
    scheduler().registerNode("p1", "infer", 2, 0, 1);

    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    auto node = findNode(scheduler().snapshot(), "p1", "infer");
    ASSERT_FALSE(node.empty());
    EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 0.0);
}

TEST_F(InferenceSchedulerTest, SamePipelineMultipleNodesStayUnlimitedWhenLowLoad) {
    scheduler().registerNode("p1", "infer_a", 2, 0, 1);
    scheduler().registerNode("p1", "infer_b", 2, 0, 1);

    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    auto snap = scheduler().snapshot();
    EXPECT_FALSE(snap.value("constrained", true));
    EXPECT_DOUBLE_EQ(findNode(snap, "p1", "infer_a").value("target_fps", -1.0), 0.0);
    EXPECT_DOUBLE_EQ(findNode(snap, "p1", "infer_b").value("target_fps", -1.0), 0.0);
}

TEST_F(InferenceSchedulerTest, MultiPipelineSharesBudget) {
    for (int i = 0; i < 4; ++i) {
        scheduler().registerNode("p" + std::to_string(i), "infer", 2, 15, 1);
    }

    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    for (int i = 0; i < 4; ++i) {
        auto node = findNode(scheduler().snapshot(), "p" + std::to_string(i), "infer");
        EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 7.5);
    }
}

TEST_F(InferenceSchedulerTest, BatchedNodesIgnoreFairShareButHonorExplicitMax) {
    scheduler().registerNode("p1", "a", 2, 0, 1, true);
    scheduler().registerNode("p2", "b", 2, 0, 1, true);
    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    auto snap = scheduler().snapshot();
    EXPECT_DOUBLE_EQ(findNode(snap, "p1", "a").value("target_fps", -1.0), 0.0);
    EXPECT_DOUBLE_EQ(findNode(snap, "p2", "b").value("target_fps", -1.0), 0.0);
    EXPECT_TRUE(findNode(snap, "p1", "a").value("batched", false));

    scheduler().registerNode("p3", "c", 2, 10, 1, true);
    scheduler().tick(2000, 100, 8000, 10, 100, 16);
    snap = scheduler().snapshot();
    EXPECT_DOUBLE_EQ(findNode(snap, "p3", "c").value("target_fps", -1.0), 10.0);

    // batched 节点不走 GPU 压力降频：显式 max_fps 在高负载下保持不变。
    scheduler().tick(3000, 100, 8000, 95, 100, 16);
    snap = scheduler().snapshot();
    EXPECT_DOUBLE_EQ(findNode(snap, "p3", "c").value("target_fps", -1.0), 10.0);

    // 混合部署：batched 节点不能把非 batched 的公平分配分母抬高。
    // 低负载下只有 p4/p5 两个非 batched pipeline，target = 15/sqrt(2)。
    scheduler().registerNode("p4", "d", 2, 15, 1, false);
    scheduler().registerNode("p5", "e", 2, 15, 1, false);
    scheduler().tick(4000, 100, 8000, 10, 100, 16);
    snap = scheduler().snapshot();
    EXPECT_DOUBLE_EQ(findNode(snap, "p4", "d").value("target_fps", -1.0),
                     10.606601717798211);
    EXPECT_DOUBLE_EQ(findNode(snap, "p5", "e").value("target_fps", -1.0),
                     10.606601717798211);
}

TEST_F(InferenceSchedulerTest, HighGpuLoadReducesTargetImmediately) {
    scheduler().registerNode("p1", "infer", 2, 15, 1);

    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    EXPECT_DOUBLE_EQ(findNode(scheduler().snapshot(), "p1", "infer").value("target_fps", -1.0), 15.0);

    scheduler().tick(2000, 100, 8000, 92, 100, 16);
    EXPECT_DOUBLE_EQ(findNode(scheduler().snapshot(), "p1", "infer").value("target_fps", -1.0), 7.5);
}

TEST_F(InferenceSchedulerTest, LoadHysteresisAvoidsFrequentOscillation) {
    scheduler().registerNode("p1", "infer", 2, 0, 1);

    scheduler().tick(1000, 100, 8000, 92, 100, 16);
    EXPECT_DOUBLE_EQ(findNode(scheduler().snapshot(), "p1", "infer").value("target_fps", -1.0), 7.5);

    // 回落到 65%：仍保留约束，不立刻切回“不限速”。
    scheduler().tick(2000, 100, 8000, 65, 100, 16);
    auto mid = scheduler().snapshot();
    EXPECT_TRUE(mid.value("constrained", false));
    EXPECT_GT(findNode(mid, "p1", "infer").value("target_fps", -1.0), 0.0);

    // 低于 55% 才退出约束。
    scheduler().tick(3000, 100, 8000, 50, 100, 16);
    auto low = scheduler().snapshot();
    EXPECT_FALSE(low.value("constrained", false));
    EXPECT_DOUBLE_EQ(findNode(low, "p1", "infer").value("target_fps", -1.0), 0.0);
}

TEST_F(InferenceSchedulerTest, PriorityGetsMoreBudget) {
    scheduler().registerNode("low", "infer", 2, 15, 0);
    scheduler().registerNode("mid", "infer", 2, 15, 1);
    scheduler().registerNode("high", "infer", 2, 15, 2);
    scheduler().registerNode("filler", "infer", 2, 15, 1);

    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    auto snap = scheduler().snapshot();
    const double low = findNode(snap, "low", "infer").value("target_fps", -1.0);
    const double mid = findNode(snap, "mid", "infer").value("target_fps", -1.0);
    const double high = findNode(snap, "high", "infer").value("target_fps", -1.0);
    EXPECT_LT(low, mid);
    EXPECT_LT(mid, high);
}

TEST_F(InferenceSchedulerTest, SlowInferenceCapsTargetByLatency) {
    for (int i = 0; i < 4; ++i) {
        scheduler().registerNode("p" + std::to_string(i), "infer", 2, 0, 1);
    }

    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    scheduler().reportInference("p0", "infer", 500.0);
    scheduler().tick(2000, 100, 8000, 10, 100, 16);

    auto node = findNode(scheduler().snapshot(), "p0", "infer");
    EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 2.0);
}

TEST_F(InferenceSchedulerTest, BatchedManyClientsStartAtMinFpsBeforeCapacityKnown) {
    // 容量未上报前，>4 路不能按 target=0 满速提交，否则会瞬间打满 worker。
    for (int i = 0; i < 5; ++i) {
        scheduler().registerNode("boot" + std::to_string(i), "infer", 4, 0, 1,
                                 true, "workerBoot");
    }
    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    for (int i = 0; i < 5; ++i) {
        auto node = findNode(scheduler().snapshot(), "boot" + std::to_string(i), "infer");
        EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 4.0);
    }

    // 1~4 路仍保持不限制（target=0），首个 tick 后自动满帧。
    for (int i = 0; i < 4; ++i) {
        scheduler().registerNode("smallBoot" + std::to_string(i), "infer", 4, 0, 1,
                                 true, "workerSmallBoot");
    }
    scheduler().tick(2000, 100, 8000, 10, 100, 16);
    for (int i = 0; i < 4; ++i) {
        auto node = findNode(scheduler().snapshot(), "smallBoot" + std::to_string(i), "infer");
        EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 0.0);
    }
}

TEST_F(InferenceSchedulerTest, BatchedCapacityKeepsSmallDeploymentsFullAndSharesLargeOnes) {
    // 1~4 路：不因容量估算降采样，少路优先画质/召回。
    for (int i = 0; i < 4; ++i) {
        scheduler().registerNode("small" + std::to_string(i), "infer", 2, 0, 1,
                                 true, "workerA");
    }
    scheduler().setBatchedCapacity("workerA", 120.0, 4);
    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    for (int i = 0; i < 4; ++i) {
        auto node = findNode(scheduler().snapshot(), "small" + std::to_string(i), "infer");
        EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 0.0);
    }

    // 8 路：按 worker 实际容量 / 活跃客户端数分配。
    for (int i = 0; i < 8; ++i) {
        scheduler().registerNode("large" + std::to_string(i), "infer", 2, 0, 1,
                                 true, "workerB");
    }
    scheduler().setBatchedCapacity("workerB", 120.0, 8);
    scheduler().tick(2000, 100, 8000, 10, 100, 16);
    for (int i = 0; i < 8; ++i) {
        auto node = findNode(scheduler().snapshot(), "large" + std::to_string(i), "infer");
        EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 13.5);
    }

    // 显式 max_fps 始终优先。
    scheduler().registerNode("explicit", "infer", 2, 10, 1, true, "workerB");
    scheduler().tick(3000, 100, 8000, 10, 100, 16);
    auto explicit_node = findNode(scheduler().snapshot(), "explicit", "infer");
    EXPECT_DOUBLE_EQ(explicit_node.value("target_fps", -1.0), 10.0);
}

TEST_F(InferenceSchedulerTest, BatchedMixedRolesReserveVideoFloor) {
    // 8 路推流保底 4 FPS，8 路纯分析吃剩余容量。
    for (int i = 0; i < 8; ++i) {
        scheduler().registerNode("video" + std::to_string(i), "infer", 4, 0, 1,
                                 true, "workerMixed", "stream");
        scheduler().registerNode("analyze" + std::to_string(i), "infer", 1, 0, 1,
                                 true, "workerMixed", "analyze");
    }
    scheduler().setBatchedCapacity("workerMixed", 100.0, 16);
    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    for (int i = 0; i < 8; ++i) {
        auto video = findNode(scheduler().snapshot(), "video" + std::to_string(i), "infer");
        auto analyze = findNode(scheduler().snapshot(), "analyze" + std::to_string(i), "infer");
        EXPECT_DOUBLE_EQ(video.value("target_fps", -1.0), 4.0);
        EXPECT_DOUBLE_EQ(analyze.value("target_fps", -1.0), 7.25);
    }
}

TEST_F(InferenceSchedulerTest, BatchedMixedRolesPauseAnalysisWhenVideoFloorWins) {
    for (int i = 0; i < 8; ++i) {
        scheduler().registerNode("videoLow" + std::to_string(i), "infer", 4, 0, 1,
                                 true, "workerLow", "stream");
    }
    for (int i = 0; i < 4; ++i) {
        scheduler().registerNode("analyzeLow" + std::to_string(i), "infer", 1, 0, 1,
                                 true, "workerLow", "analyze");
    }
    scheduler().setBatchedCapacity("workerLow", 20.0, 12);
    scheduler().tick(1000, 100, 8000, 10, 100, 16);

    auto video = findNode(scheduler().snapshot(), "videoLow0", "infer");
    auto analyze = findNode(scheduler().snapshot(), "analyzeLow0", "infer");
    EXPECT_DOUBLE_EQ(video.value("target_fps", -1.0), 2.25);
    EXPECT_LE(analyze.value("target_fps", -1.0), 0.02);
    EXPECT_GT(analyze.value("target_fps", -1.0), 0.0);
}

TEST_F(InferenceSchedulerTest, GatingFollowsTargetFps) {
    scheduler().registerNode("p1", "infer", 2, 10, 1);
    scheduler().tick(1000, 100, 8000, 92, 100, 16);

    auto node = findNode(scheduler().snapshot(), "p1", "infer");
    ASSERT_DOUBLE_EQ(node.value("target_fps", -1.0), 5.0);

    EXPECT_TRUE(scheduler().shouldRun("p1", "infer", 1000));
    EXPECT_FALSE(scheduler().shouldRun("p1", "infer", 1100));
    EXPECT_TRUE(scheduler().shouldRun("p1", "infer", 1200));
}

TEST_F(InferenceSchedulerTest, UnregisterRemovesNode) {
    scheduler().registerNode("p1", "infer", 2, 15, 1);
    scheduler().unregisterNode("p1", "infer");

    auto snap = scheduler().snapshot();
    EXPECT_TRUE(snap.at("nodes").empty());
    EXPECT_TRUE(scheduler().shouldRun("p1", "infer", 1000));
}

TEST_F(InferenceSchedulerTest, AdmissionRejectsBeyondPipelineLimit) {
    EXPECT_TRUE(scheduler().canAdmit(15, 4096).ok);
    auto rejected = scheduler().canAdmit(16, 4096);
    EXPECT_FALSE(rejected.ok);
    EXPECT_FALSE(rejected.reason.empty());
}

TEST_F(InferenceSchedulerTest, AdmissionRejectsWhenGpuMemoryIsTight) {
    setenv("AI_STREAM_MIN_FREE_GPU_MB", "512", 1);
    EXPECT_FALSE(scheduler().canAdmit(1, 256).ok);
    EXPECT_TRUE(scheduler().canAdmit(1, 4096).ok);
    EXPECT_TRUE(scheduler().canAdmit(1, -1).ok);
}

TEST_F(InferenceSchedulerTest, LowRateBudgetDoesNotTreatSkippedFramesAsClockJumps) {
    scheduler().registerNode("video", "infer", 4, 0, 1, true, "worker", "stream");
    scheduler().registerNode("analysis", "infer", 1, 0, 1, true, "worker", "analyze");
    scheduler().setBatchedCapacity("worker", 2.0, 2);
    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    int runs = 0;
    for (int t = 1000; t < 101000; t += 40)
        if (scheduler().shouldRun("analysis", "infer", t)) ++runs;
    auto stats = findNode(scheduler().snapshot(), "analysis", "infer");
    EXPECT_DOUBLE_EQ(stats.at("target_fps").get<double>(), 0.01);
    EXPECT_EQ(runs, 1);
    EXPECT_EQ(stats.at("jump_count").get<int>(), 0);
    EXPECT_TRUE(scheduler().shouldRun("analysis", "infer", 101000));
}

TEST_F(InferenceSchedulerTest, WarmupCapsAllLargeBatchClientsUntilWindowEnds) {
    const char* old = std::getenv("AI_STREAM_BATCH_WARMUP_MS");
    const bool had_value = old != nullptr;
    const std::string saved = old ? old : "";
    setenv("AI_STREAM_BATCH_WARMUP_MS", "10000", 1);
    for (int i = 0; i < 8; ++i)
        scheduler().registerNode(std::to_string(i), "infer", 6, i == 0 ? 1 : 0, 1, true, "worker");
    auto check = [&](double fps) {
        const auto snapshot = scheduler().snapshot();
        for (int i = 0; i < 8; ++i) {
            auto node = findNode(snapshot, std::to_string(i), "infer");
            EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), i == 0 ? 1.0 : fps);
        }
    };
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    check(2.0);
    scheduler().tick(now, 100, 8000, 10, 100, 16);
    check(2.0);
    // 扩路后 worker 可能仍报告扩路前的活跃路数。
    scheduler().setBatchedCapacity("worker", 400.0, 4);
    scheduler().tick(now + 500, 100, 8000, 10, 100, 16);
    check(2.0);
    scheduler().setBatchedCapacity("worker", 400.0, 8);
    scheduler().tick(now + 1000, 100, 8000, 10, 100, 16);
    check(2.0);
    scheduler().tick(now + 10000, 100, 8000, 10, 100, 16);
    check(45.0);
    if (had_value) setenv("AI_STREAM_BATCH_WARMUP_MS", saved.c_str(), 1);
    else unsetenv("AI_STREAM_BATCH_WARMUP_MS");
}

TEST_F(InferenceSchedulerTest, CapacityClearedOnlyWhenLastWorkerClientLeaves) {
    scheduler().registerNode("one", "infer", 1, 20, 1, true, "worker");
    scheduler().registerNode("two", "infer", 1, 20, 1, true, "worker");
    scheduler().setBatchedCapacity("worker", 10.0, 2);
    scheduler().unregisterNode("one", "infer");
    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    auto node = findNode(scheduler().snapshot(), "two", "infer");
    EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 4.5);
    scheduler().unregisterNode("two", "infer");
    scheduler().registerNode("new", "infer", 1, 20, 1, true, "worker");
    scheduler().tick(2000, 100, 8000, 10, 100, 16);
    node = findNode(scheduler().snapshot(), "new", "infer");
    EXPECT_DOUBLE_EQ(node.value("target_fps", -1.0), 20.0);
}

TEST_F(InferenceSchedulerTest, SamplingDoesNotAccumulateFrameQuantizationDelay) {
    scheduler().registerNode("cam", "det", 2, 2, 1, true, "worker");
    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    int runs = 0;
    for (int t = 0; t < 60000; t += 40) {
        if (scheduler().shouldRun("cam", "det", t)) ++runs;
    }
    EXPECT_EQ(runs, 120);
}

TEST_F(InferenceSchedulerTest, NoCatchupBurstAfterStallsOrClockReset) {
    scheduler().registerNode("cam", "det", 2, 2, 1, true, "worker");
    scheduler().tick(1000, 100, 8000, 10, 100, 16);
    EXPECT_TRUE(scheduler().shouldRun("cam", "det", 0));
    EXPECT_TRUE(scheduler().shouldRun("cam", "det", 520));
    EXPECT_TRUE(scheduler().shouldRun("cam", "det", 4800));
    EXPECT_FALSE(scheduler().shouldRun("cam", "det", 5280));
    EXPECT_TRUE(scheduler().shouldRun("cam", "det", 5300));
    EXPECT_TRUE(scheduler().shouldRun("cam", "det", 0));
    EXPECT_FALSE(scheduler().shouldRun("cam", "det", 480));
}

TEST_F(InferenceSchedulerTest, SeparatesAdmissionCompletionFailureAndLatency) {
    scheduler().registerNode("cam", "det", 1, 0, 1);
    scheduler().tick(1000, 0, 0, 0, 0, 1);
    for (int i = 0; i < 3; ++i) ASSERT_TRUE(scheduler().shouldRun("cam", "det", 1010 + i));
    scheduler().reportInference("cam", "det", 4, 17);
    scheduler().reportInference("cam", "det", 100, 200, false);
    scheduler().tick(2000, 0, 0, 0, 0, 1);
    auto row = findNode(scheduler().snapshot(), "cam", "det");
    EXPECT_EQ(row.at("admitted_fps"), 3.0);
    EXPECT_EQ(row.at("actual_fps"), 1.0);
    EXPECT_EQ(row.at("failed_count"), 1);
    EXPECT_EQ(row.at("ingress_samples"), 1);
    EXPECT_EQ(row.at("ingress_p95_ms"), 17);
    EXPECT_EQ(row.at("latency_ms"), 4);
    scheduler().reportInference("cam", "det", 2);
    scheduler().tick(2500, 0, 0, 0, 0, 1);
    row = findNode(scheduler().snapshot(), "cam", "det");
    EXPECT_EQ(row.at("admitted_fps"), 0);
    EXPECT_EQ(row.at("actual_fps"), 2);
    EXPECT_EQ(row.at("ingress_samples"), 1);
}

TEST(RecentSamplesTest, QuantileUsesOnlyLatest128Values) {
    ai_stream::core::RecentSamples samples;
    for (int i = 0; i < 100; ++i) samples.add(500);
    for (int i = 1; i <= 128; ++i) samples.add(i);
    EXPECT_EQ(samples.size(), 128u);
    EXPECT_EQ(samples.p95(), 122);
    EXPECT_DOUBLE_EQ(samples.mean(), 64.5);
    samples.clear();
    EXPECT_EQ(samples.size(), 0u);
}
