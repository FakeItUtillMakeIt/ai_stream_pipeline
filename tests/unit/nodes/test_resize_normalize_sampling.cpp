#include <gtest/gtest.h>
#include "preprocess/resize_normalize.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include <opencv2/core.hpp>
#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif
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

TEST(OsdDrawTest, DisabledPanelPreservesPixelsAndFrameIdentity) {
    auto node = core::NodeFactory::instance().create("osd_draw", {});
    ASSERT_TRUE(node);
    ASSERT_TRUE(node->configure("draw", {{"panel", {{"enabled", false}}}}));
    auto sink = std::make_shared<CollectNode>();
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto result = std::make_shared<core::InferenceResultPacket>();
    result->source_frame = makeFrame(true, false);
    result->frame_id = 123;
    result->source_id = "camera";
    result->cost_time_map["decode"] = 7;
    node->pushData(result);
    ASSERT_TRUE(sink->waitFor(1));
    auto out = std::dynamic_pointer_cast<core::VideoFramePacket>(sink->at(0));
    ASSERT_TRUE(out && out->mat);
    EXPECT_EQ(out->frame_id, 123);
    EXPECT_EQ(out->source_id, "camera");
    EXPECT_EQ(out->cost_time_map.at("decode"), 7u);
    EXPECT_EQ(cv::norm(*out->mat, *result->source_frame->mat, cv::NORM_INF), 0);
    node->stop();
}

#ifdef WITH_CUDA
TEST(ResizeNormalizeSampling, ReusesPaddedGpuBgrBeforeHostNv12AndDrawKeepsSourceIntact) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
    auto frame = makeFrame(true, true);
    const auto reference = frame->mat;
    frame->mat.reset();
    frame->source_mat.reset();
    frame->is_nv12 = true;
    frame->nv12_width = frame->nv12_height = 64;
    frame->nv12 = std::make_shared<std::vector<uint8_t>>(64 * 64 * 3 / 2, 0);
    frame->d_bgr_width = frame->d_bgr_height = 64;
    frame->d_bgr_pitch = 64 * 3 + 32;
    ASSERT_EQ(cudaMalloc(&frame->d_bgr_ptr, frame->d_bgr_pitch * 64), cudaSuccess);
    frame->d_bgr_owner.reset(frame->d_bgr_ptr, [](void* p) { cudaFree(p); });
    ASSERT_EQ(cudaMemcpy2D(frame->d_bgr_ptr, frame->d_bgr_pitch, reference->data,
                           reference->step, 64 * 3, 64, cudaMemcpyHostToDevice), cudaSuccess);

    ResizeNormalizeNode resize;
    ASSERT_TRUE(resize.configure("resize", {{"output_width", 32}, {"output_height", 32}}));
    auto collect = std::make_shared<CollectNode>();
    resize.addDownstream(collect);
    ASSERT_TRUE(resize.start());
    resize.pushData(frame);
    ASSERT_TRUE(collect->waitFor(1));
    auto out = std::dynamic_pointer_cast<core::VideoFramePacket>(collect->at(0));
    ASSERT_TRUE(out && out->d_ptr);
    EXPECT_EQ(out->d_bgr_ptr, frame->d_bgr_ptr);
    EXPECT_EQ(out->d_bgr_owner, frame->d_bgr_owner);
    std::vector<float> nchw(32 * 32 * 3);
    ASSERT_EQ(cudaMemcpy(nchw.data(), out->d_ptr, nchw.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(nchw[0], 30.0f / 255, 1e-5f);
    EXPECT_NEAR(nchw[32 * 32 * 2], 10.0f / 255, 1e-5f);
    resize.stop();

    auto draw = core::NodeFactory::instance().create("osd_draw", {});
    ASSERT_TRUE(draw);
    ASSERT_TRUE(draw->configure("draw", {{"panel", {{"enabled", false}}}}));
    auto sink = std::make_shared<CollectNode>();
    draw->addDownstream(sink);
    ASSERT_TRUE(draw->start());
    for (int i = 0; i < 2; ++i) {
        auto result = std::make_shared<core::InferenceResultPacket>();
        result->source_frame = out;
        if (i == 0) {
            core::InferenceResultPacket::BBox box{};
            box.x = box.y = 12;
            box.w = box.h = 32;
            result->detections.push_back(box);
        }
        draw->pushData(result);
        ASSERT_TRUE(sink->waitFor(i + 1));
        auto drawn = std::dynamic_pointer_cast<core::VideoFramePacket>(sink->at(i));
        ASSERT_TRUE(drawn && drawn->mat);
        const auto diff = cv::norm(*drawn->mat, *reference, cv::NORM_INF);
        if (i == 0) {
            EXPECT_GT(diff, 0);
        } else {
            EXPECT_EQ(diff, 0);
        }
    }
    draw->stop();
}
#endif
