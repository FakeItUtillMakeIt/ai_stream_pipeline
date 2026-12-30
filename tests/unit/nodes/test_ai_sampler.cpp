#include <gtest/gtest.h>
#include "preprocess/ai_sampler.h"
#include "preprocess/resize_normalize.h"
#include "ai_stream/core/inference_scheduler.h"
#include <nlohmann/json.hpp>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

class CollectNode : public core::Node {
public:
    CollectNode() : core::Node("collect") {}
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        std::lock_guard<std::mutex> lock(mutex_);
        packets_.push_back(std::move(packet));
        cv_.notify_all();
    }
    bool waitFor(size_t n, int timeout_ms = 2000) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [this, n] { return packets_.size() >= n; });
    }
    std::vector<std::shared_ptr<core::BasePacket>> packets() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return packets_;
    }
private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<core::BasePacket>> packets_;
};

std::shared_ptr<core::VideoFramePacket> makeFrame(int i) {
    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->stream_id = 1;
    frame->timestamp_ms = 1000 + i * 40;
    frame->width = 64;
    frame->height = 64;
    frame->mat = std::make_shared<cv::Mat>(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    return frame;
}

} // namespace

TEST(AiSamplerTest, MarksFramesAndForwardsAll) {
    core::InferenceScheduler::instance().reset();
    core::InferenceScheduler::instance().registerNode("", "det", 2, 5, 1);
    core::InferenceScheduler::instance().tick(1000, 100, 8000, 10, 100, 16);

    auto sampler = std::make_shared<AiSamplerNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {
        {"detector_node", "det"},
        {"enabled", true},
        {"queue", {{"capacity", 64}}}
    };
    ASSERT_TRUE(sampler->configure("sampler", params));
    sampler->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(sampler->start());

    for (int i = 0; i < 10; ++i) sampler->pushData(makeFrame(i));
    ASSERT_TRUE(collect->waitFor(10));
    sampler->stop();
    collect->stop();

    auto packets = collect->packets();
    ASSERT_EQ(packets.size(), 10u);
    int sampled = 0;
    for (const auto& p : packets) {
        auto frame = std::dynamic_pointer_cast<core::VideoFramePacket>(p);
        ASSERT_NE(frame, nullptr);
        EXPECT_TRUE(frame->ai_sample_decided);
        if (frame->ai_sample) sampled++;
    }
    EXPECT_EQ(sampled, 2);

    core::InferenceScheduler::instance().reset();
}

TEST(AiSamplerTest, PreprocessBypassesDecidedSkipForCpuBgr) {
    auto pre = std::make_shared<ResizeNormalizeNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {
        {"output_width", 640},
        {"output_height", 640},
        {"keep_aspect_ratio", true},
        {"queue", {{"capacity", 64}}}
    };
    ASSERT_TRUE(pre->configure("pre", params));
    // 模拟推理下游，避免广播时裁掉预处理生成的 GPU 张量。
    pre->addDownstream(collect, /*gpu_needed=*/true);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(pre->start());

    auto skipped = makeFrame(0);
    skipped->ai_sample_decided = true;
    skipped->ai_sample = false;
    skipped->mat = std::make_shared<cv::Mat>(128, 128, CV_8UC3, cv::Scalar(0, 0, 0));
    skipped->width = 128;
    skipped->height = 128;
    pre->pushData(skipped);
    ASSERT_TRUE(collect->waitFor(1));

    auto out = std::dynamic_pointer_cast<core::VideoFramePacket>(collect->packets().back());
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out, skipped);
    ASSERT_NE(out->mat, nullptr);
    EXPECT_EQ(out->mat->cols, 128);
    EXPECT_EQ(out->mat->rows, 128);

    auto sampled = makeFrame(1);
    sampled->ai_sample_decided = true;
    sampled->ai_sample = true;
    sampled->ingress_time = std::chrono::steady_clock::now();
    sampled->mat = std::make_shared<cv::Mat>(128, 128, CV_8UC3, cv::Scalar(0, 0, 0));
    sampled->width = 128;
    sampled->height = 128;
    pre->pushData(sampled);
    ASSERT_TRUE(collect->waitFor(2));
    out = std::dynamic_pointer_cast<core::VideoFramePacket>(collect->packets().back());
    ASSERT_NE(out, nullptr);
    EXPECT_TRUE(out->ai_sample_decided);
    EXPECT_TRUE(out->ai_sample);
    EXPECT_EQ(out->width, 640);
    EXPECT_EQ(out->height, 640);
    EXPECT_EQ(out->source_mat, sampled->mat);
    EXPECT_EQ(out->ingress_time, sampled->ingress_time);
    if (out->is_gpu) {
        // NPP 将缩放后的张量写入显存，mat 保留输入的 BGR 原图。
        EXPECT_EQ(out->mat, sampled->mat);
        EXPECT_NE(out->d_ptr, nullptr);
        EXPECT_EQ(out->d_width, 640);
        EXPECT_EQ(out->d_height, 640);
    } else {
        ASSERT_NE(out->mat, nullptr);
        EXPECT_EQ(out->mat->cols, 640);
        EXPECT_EQ(out->mat->rows, 640);
    }

    pre->stop();
    collect->stop();
}

TEST(AiSamplerTest, DisabledLeavesLegacyDecisionUnset) {
    auto sampler = std::make_shared<AiSamplerNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {
        {"detector_node", "det"},
        {"enabled", false},
        {"queue", {{"capacity", 64}}}
    };
    ASSERT_TRUE(sampler->configure("sampler", params));
    sampler->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(sampler->start());

    sampler->pushData(makeFrame(0));
    ASSERT_TRUE(collect->waitFor(1));
    sampler->stop();
    collect->stop();

    auto packets = collect->packets();
    ASSERT_EQ(packets.size(), 1u);
    auto frame = std::dynamic_pointer_cast<core::VideoFramePacket>(packets[0]);
    ASSERT_NE(frame, nullptr);
    EXPECT_FALSE(frame->ai_sample_decided);
    EXPECT_TRUE(frame->ai_sample);
}

TEST(AiSamplerTest, RepeatedZeroTimestampsStillRespectSamplingInterval) {
    auto& scheduler = core::InferenceScheduler::instance();
    scheduler.reset();
    scheduler.registerNode("", "det", 1, 10, 1);
    scheduler.tick(1000, 100, 8000, 10, 100, 16);

    struct Sampler : AiSamplerNode { using AiSamplerNode::processPacket; };
    Sampler sampler;
    ASSERT_TRUE(sampler.configure("sampler", {{"detector_node", "det"}}));
    auto sample = [&](int64_t pts = 0) {
        auto frame = makeFrame(0);
        frame->timestamp_ms = pts;
        sampler.processPacket(frame);
        EXPECT_TRUE(frame->ai_sample_decided);
        EXPECT_EQ(frame->timestamp_ms, pts);
        return frame->ai_sample;
    };
    EXPECT_TRUE(sample());
    EXPECT_FALSE(sample());
    std::this_thread::sleep_for(std::chrono::milliseconds(110));
    EXPECT_TRUE(sample());
    EXPECT_FALSE(sample(50000));
    EXPECT_FALSE(sample());
    EXPECT_FALSE(sample(50040));
    EXPECT_TRUE(sample(50140));
    scheduler.reset();
}

TEST(AiSamplerTest, AdvancingPtsAfterAStallKeepsSampling) {
    auto& scheduler = core::InferenceScheduler::instance();
    scheduler.reset();
    scheduler.registerNode("", "det", 1, 50, 1);
    scheduler.tick(1000, 100, 8000, 10, 100, 16);
    struct Sampler : AiSamplerNode { using AiSamplerNode::processPacket; };
    Sampler sampler;
    ASSERT_TRUE(sampler.configure("sampler", {{"detector_node", "det"}}));
    for (auto pts : {1000, 1000, 1001}) {
        auto frame = makeFrame(0);
        frame->timestamp_ms = pts;
        sampler.processPacket(frame);
        EXPECT_TRUE(frame->ai_sample);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    scheduler.reset();
}

TEST(AiSamplerTest, ReorderedBFrameTimestampsDoNotInflateSamplingRate) {
    auto& scheduler = core::InferenceScheduler::instance();
    scheduler.reset();
    scheduler.registerNode("", "det", 1, 2, 1);
    scheduler.tick(1000, 100, 8000, 10, 100, 16);
    struct Sampler : AiSamplerNode { using AiSamplerNode::processPacket; };
    Sampler sampler;
    ASSERT_TRUE(sampler.configure("sampler", {{"detector_node", "det"}}));
    int admitted = 0;
    for (int group = 0; group < 25; ++group) {
        for (int offset : {0, 3, 1, 2}) {
            auto frame = makeFrame(group * 4 + offset);
            sampler.processPacket(frame);
            if (frame->ai_sample) ++admitted;
        }
    }
    EXPECT_EQ(admitted, 8);
    scheduler.reset();
}
