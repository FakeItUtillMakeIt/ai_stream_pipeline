#include <gtest/gtest.h>
#include "preprocess/media_color.h"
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
    // 声明 GPU 能力，避免 broadcast 对 GPU 帧做面向 CPU 消费者的深拷贝。
    bool acceptsGpuFrame() const override { return true; }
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
    std::shared_ptr<core::BasePacket> at(size_t i) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return i < packets_.size() ? packets_[i] : nullptr;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return packets_.size();
    }
private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<core::BasePacket>> packets_;
};

} // namespace

// 已有 CPU BGR 的帧必须原样透传（同一 packet），不做任何颜色转换。
TEST(MediaColorTest, PassesThroughCpuBgrFrame) {
    auto node = std::make_shared<MediaColorNode>();
    auto sink = std::make_shared<CollectNode>();
    node->addDownstream(sink);
    ASSERT_TRUE(sink->start());
    ASSERT_TRUE(node->start());

    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->stream_id = 1;
    frame->mat = std::make_shared<cv::Mat>(64, 64, CV_8UC3, cv::Scalar(0));
    frame->source_mat = frame->mat;
    frame->is_gpu = false;

    node->pushData(frame);
    ASSERT_TRUE(sink->waitFor(1));
    EXPECT_EQ(sink->at(0).get(), frame.get());

    node->stop();
    sink->stop();
}

// 已带 GPU BGR（media_color 已转换过）的帧也直接透传，保证全链路只转换一次。
TEST(MediaColorTest, PassesThroughFrameWithExistingGpuBgr) {
    auto node = std::make_shared<MediaColorNode>();
    auto sink = std::make_shared<CollectNode>();
    node->addDownstream(sink);
    ASSERT_TRUE(sink->start());
    ASSERT_TRUE(node->start());

    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->stream_id = 2;
    frame->is_gpu = true;
    frame->d_ptr = reinterpret_cast<void*>(0x1000);  // 假指针：仅透传路径使用
    frame->d_width = 64;
    frame->d_height = 64;
    frame->d_pitch = 64 * 3;
    frame->d_bgr_ptr = reinterpret_cast<void*>(0x2000);
    frame->d_bgr_width = 64;
    frame->d_bgr_height = 64;

    node->pushData(frame);
    ASSERT_TRUE(sink->waitFor(1));
    EXPECT_EQ(sink->at(0).get(), frame.get());

    node->stop();
    sink->stop();
}

// 非视频包（如 STREAM_END）透传，不吞包。
TEST(MediaColorTest, ForwardsNonFramePackets) {
    auto node = std::make_shared<MediaColorNode>();
    auto sink = std::make_shared<CollectNode>();
    node->addDownstream(sink);
    ASSERT_TRUE(sink->start());
    ASSERT_TRUE(node->start());

    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    node->pushData(end);
    ASSERT_TRUE(sink->waitFor(1));
    EXPECT_EQ(sink->at(0)->type, core::PacketType::STREAM_END);

    node->stop();
    sink->stop();
}

// 无 BGR 且非 GPU NV12 的空帧不满足转换条件：保持透传（由下游决定）。
TEST(MediaColorTest, PassesThroughUndecodableFrame) {
    auto node = std::make_shared<MediaColorNode>();
    auto sink = std::make_shared<CollectNode>();
    node->addDownstream(sink);
    ASSERT_TRUE(sink->start());
    ASSERT_TRUE(node->start());

    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->stream_id = 3;

    node->pushData(frame);
    ASSERT_TRUE(sink->waitFor(1));
    EXPECT_EQ(sink->at(0).get(), frame.get());

    node->stop();
    sink->stop();
}
