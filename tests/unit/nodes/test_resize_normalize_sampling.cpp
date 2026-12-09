#include <gtest/gtest.h>
#include "preprocess/resize_normalize.h"
#include "ai_stream/core/packet.h"
#include <opencv2/core.hpp>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {
class CollectNode : public core::Node {
public:
    CollectNode() : core::Node("collect") {}
    bool acceptsGpuFrame() const override { return true; }
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        std::lock_guard<std::mutex> lock(mutex_);
        packets_.push_back(std::move(packet));
        cv_.notify_all();
    }
    bool waitFor(size_t n, int timeout_ms = 3000) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [this, n] { return packets_.size() >= n; });
    }
    std::shared_ptr<core::BasePacket> at(size_t i) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return i < packets_.size() ? packets_[i] : nullptr;
    }
private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<core::BasePacket>> packets_;
};

std::shared_ptr<core::VideoFramePacket> makeFrame(bool decided, bool sample) {
    auto f = std::make_shared<core::VideoFramePacket>();
    f->stream_id = 1;
    f->timestamp_ms = 1000;
    f->mat = std::make_shared<cv::Mat>(64, 64, CV_8UC3, cv::Scalar(10, 20, 30));
    f->source_mat = f->mat;
    f->ai_sample_decided = decided;
    f->ai_sample = sample;
    return f;
}
} // namespace

// resize_normalize 构造新包时必须透传 AI 采样决策。丢失会让 detection
// 再调一次 shouldRun：调度器 infer_count 双重计数（实测虚高一倍），
// 且采样器的降频决策失效。
TEST(ResizeNormalizeSampling, PreservesSampleDecisionOnNewPacket) {
    ResizeNormalizeNode node;
    nlohmann::json params = {{"output_width", 32}, {"output_height", 32}};
    ASSERT_TRUE(node.configure("rn", params));
    auto collect = std::make_shared<CollectNode>();
    node.addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(node.start());

    node.pushData(makeFrame(true, true));   // 采样帧 → 走正常预处理构造新包
    ASSERT_TRUE(collect->waitFor(1));
    auto out = std::dynamic_pointer_cast<core::VideoFramePacket>(collect->at(0));
    ASSERT_NE(out, nullptr);
    EXPECT_TRUE(out->ai_sample_decided);
    EXPECT_TRUE(out->ai_sample);

    node.stop();
    collect->stop();
}

// 跳过路径（决策不推理且媒体可用）直接透传原包，决策同样保留。
TEST(ResizeNormalizeSampling, SkipPathPreservesOriginalDecision) {
    ResizeNormalizeNode node;
    nlohmann::json params = {{"output_width", 32}, {"output_height", 32}};
    ASSERT_TRUE(node.configure("rn", params));
    auto collect = std::make_shared<CollectNode>();
    node.addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(node.start());

    auto f = makeFrame(true, false);
    node.pushData(f);
    ASSERT_TRUE(collect->waitFor(1));
    EXPECT_EQ(collect->at(0).get(), f.get());
    auto out = std::dynamic_pointer_cast<core::VideoFramePacket>(collect->at(0));
    ASSERT_NE(out, nullptr);
    EXPECT_TRUE(out->ai_sample_decided);
    EXPECT_FALSE(out->ai_sample);

    node.stop();
    collect->stop();
}
