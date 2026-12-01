// tests/unit/nodes/test_detection_scheduler.cpp
// 检测节点时间门控回归：跳过推理时必须继续输出当前帧，并复用上一次检测结果，
// 保证下游 draw/sink 的帧率不因推理降频而下降。
#include <gtest/gtest.h>

#include "infer/detection_infer.h"
#include "ai_stream/core/inference_scheduler.h"

#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

class CollectNode : public core::Node {
public:
    CollectNode() : core::Node("collect") {}

    bool start() override {
        running_ = true;
        return true;
    }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        std::lock_guard<std::mutex> lock(mutex_);
        packets_.push_back(std::move(packet));
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return packets_.size();
    }
    std::shared_ptr<core::BasePacket> at(size_t i) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return i < packets_.size() ? packets_[i] : nullptr;
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<core::BasePacket>> packets_;
};

template <typename Pred>
bool waitUntil(Pred pred, int timeout_ms = 3000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
}

std::shared_ptr<core::VideoFramePacket> makeFrame(int index, int64_t ts_ms) {
    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->stream_id = 1;
    frame->source_id = "cam1";
    frame->frame_id = index;
    frame->timestamp_ms = ts_ms;
    frame->width = 640;
    frame->height = 640;
    return frame;
}

} // namespace

class DetectionSchedulerTest : public ::testing::Test {
protected:
    void SetUp() override {
        core::InferenceScheduler::instance().reset();
    }
    void TearDown() override {
        core::InferenceScheduler::instance().reset();
    }
};

TEST_F(DetectionSchedulerTest, SkippedFramesAreForwardedWithCachedDetections) {
    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();

    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 2},
            {"inference", {
                {"enabled", true},
                {"min_fps", 2},
                {"max_fps", 15},
                {"priority", 1}
            }}
        }}
    };

    infer->setName("infer_sched");
    ASSERT_TRUE(infer->configure("infer_sched", params));
    infer->addDownstream(collect);

    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    // 4 路共享预算：每路 15 / sqrt(4) = 7.5 FPS，间隔约 133ms。
    for (int i = 0; i < 3; ++i) {
        core::InferenceScheduler::instance().registerNode(
            "dummy" + std::to_string(i), "infer", 2, 15, 1);
    }
    core::InferenceScheduler::instance().tick(1000, 100, 8000, 10, 100, 16);

    for (int i = 0; i < 8; ++i) {
        infer->pushData(makeFrame(i, 1000 + i * 50));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 8; }));
    ASSERT_EQ(collect->size(), 8u);

    int runs = 0;
    int skips = 0;
    for (int i = 0; i < 8; ++i) {
        auto result = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(i));
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->source_frame);
        EXPECT_EQ(result->source_frame->frame_id, i);
        if (result->inference_skipped) {
            skips++;
            // 跳过帧仍必须带上一轮检测框，否则画面会闪烁/丢框。
            EXPECT_EQ(result->detections.size(), 3u);
        } else {
            runs++;
        }
    }

    EXPECT_EQ(runs + skips, 8);
    EXPECT_GE(runs, 1);
    EXPECT_GE(skips, 1);

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, MissingFrameTimestampDoesNotCauseClockJumpRuns) {
    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();

    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 2},
            {"inference", {
                {"enabled", true},
                {"min_fps", 2},
                {"max_fps", 15},
                {"priority", 1}
            }}
        }}
    };

    infer->setName("infer_ts");
    ASSERT_TRUE(infer->configure("infer_ts", params));
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    for (int i = 0; i < 3; ++i) {
        core::InferenceScheduler::instance().registerNode(
            "dummy" + std::to_string(i), "infer", 2, 15, 1);
    }
    core::InferenceScheduler::instance().tick(1000, 100, 8000, 10, 100, 16);

    // 混合有效时间戳与缺失时间戳：0 不能回退到墙钟，否则下一帧媒体时间
    // 会被判定为“倒退”，触发额外推理。
    const int64_t ts[8] = {1000, 0, 1040, 1080, 0, 1120, 1160, 1200};
    for (int i = 0; i < 8; ++i) {
        infer->pushData(makeFrame(i, ts[i]));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 8; }));
    ASSERT_EQ(collect->size(), 8u);

    const auto snap = core::InferenceScheduler::instance().snapshot();
    nlohmann::json node;
    for (const auto& n : snap.at("nodes")) {
        if (n.value("node", "") == "infer_ts") node = n;
    }
    ASSERT_FALSE(node.empty());
    // 只有首帧 last_run=0 被计一次 stale；时钟混用会产生多次。
    EXPECT_LE(node.value("stale_count", 999ULL), 1ULL);

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, NodeUnregistersFromSchedulerOnStop) {
    auto infer = std::make_shared<DetectionInferNode>();
    nlohmann::json params = {{"detector_config", {{"batch_size", 1}}}};

    infer->setName("infer_stop");
    ASSERT_TRUE(infer->configure("infer_stop", params));
    ASSERT_TRUE(infer->start());

    auto hasNode = [&] {
        const auto snap = core::InferenceScheduler::instance().snapshot();
        for (const auto& n : snap.at("nodes")) {
            if (n.value("node", "") == "infer_stop") return true;
        }
        return false;
    };
    EXPECT_TRUE(hasNode());
    infer->stop();
    EXPECT_FALSE(hasNode());
}

TEST_F(DetectionSchedulerTest, OutOfOrderPtsDoesNotTriggerExtraInference) {
    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();

    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 2},
            {"inference", {
                {"enabled", true},
                {"min_fps", 2},
                {"max_fps", 15},
                {"priority", 1}
            }}
        }}
    };

    infer->setName("infer_pts");
    ASSERT_TRUE(infer->configure("infer_pts", params));
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    for (int i = 0; i < 3; ++i) {
        core::InferenceScheduler::instance().registerNode(
            "dummy" + std::to_string(i), "infer", 2, 15, 1);
    }
    core::InferenceScheduler::instance().tick(1000, 100, 8000, 10, 100, 16);

    // B 帧/解码顺序导致的 PTS 回退：不能把每次回退都当作新时间轴。
    const int64_t ts[8] = {1000, 900, 1080, 1000, 1160, 1080, 1240, 1160};
    for (int i = 0; i < 8; ++i) {
        infer->pushData(makeFrame(i, ts[i]));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 8; }));
    ASSERT_EQ(collect->size(), 8u);

    const auto snap = core::InferenceScheduler::instance().snapshot();
    nlohmann::json node;
    for (const auto& n : snap.at("nodes")) {
        if (n.value("node", "") == "infer_pts") node = n;
    }
    ASSERT_FALSE(node.empty());
    EXPECT_LE(node.value("stale_count", 999ULL), 1ULL);

    infer->stop();
    collect->stop();
}
