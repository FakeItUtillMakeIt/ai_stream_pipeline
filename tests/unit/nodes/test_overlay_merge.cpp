#include <gtest/gtest.h>
#include "fusion/overlay_publish.h"
#include "fusion/latest_overlay_merge.h"
#include "fusion/frame_tee.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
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
    std::shared_ptr<core::BasePacket> last() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return packets_.empty() ? nullptr : packets_.back();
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

core::InferenceResultPacket::BBox makeBox(float x, const std::string& cls) {
    core::InferenceResultPacket::BBox b;
    b.x = x;
    b.y = 10;
    b.w = 20;
    b.h = 20;
    b.confidence = 0.9f;
    b.class_id = 0;
    b.class_name = cls;
    return b;
}

std::shared_ptr<core::InferenceResultPacket> makeOverlay(
        uint32_t stream_id, int64_t ts, const std::string& branch,
        const std::string& cls, float x) {
    auto p = std::make_shared<core::InferenceResultPacket>();
    p->stream_id = stream_id;
    p->timestamp_ms = ts;
    p->branch_id = branch;
    p->detections.push_back(makeBox(x, cls));
    return p;
}

std::shared_ptr<core::VideoFramePacket> makeFrame(uint32_t stream_id, int64_t ts) {
    auto f = std::make_shared<core::VideoFramePacket>();
    f->stream_id = stream_id;
    f->timestamp_ms = ts;
    return f;
}

} // namespace

TEST(FrameTeeTest, ForwardsEveryFrameToBothBranches) {
    auto tee = std::make_shared<FrameTeeNode>();
    auto left = std::make_shared<CollectNode>();
    auto right = std::make_shared<CollectNode>();
    tee->addDownstream(left);
    tee->addDownstream(right);
    ASSERT_TRUE(left->start());
    ASSERT_TRUE(right->start());
    ASSERT_TRUE(tee->start());

    tee->pushData(makeFrame(1, 1000));
    tee->pushData(makeFrame(1, 1040));
    ASSERT_TRUE(left->waitFor(2));
    ASSERT_TRUE(right->waitFor(2));
    EXPECT_EQ(left->size(), 2u);
    EXPECT_EQ(right->size(), 2u);

    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    tee->pushData(end);
    tee->stop();
    left->stop();
    right->stop();
}

TEST(OverlayPublishTest, SetsBranchId) {
    auto pub = std::make_shared<OverlayPublishNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {{"branch_id", "det1"}};
    ASSERT_TRUE(pub->configure("pub", params));
    pub->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(pub->start());

    auto p = makeOverlay(1, 1000, "", "person", 1);
    pub->pushData(p);
    ASSERT_TRUE(collect->waitFor(1));
    pub->stop();
    collect->stop();

    auto out = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last());
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->branch_id, "det1");
}

TEST(LatestOverlayMergeTest, MergesLatestBranches) {
    auto merge = std::make_shared<LatestOverlayMergeNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {{"overlay_ttl_ms", 1000}};
    ASSERT_TRUE(merge->configure("merge", params));
    merge->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(merge->start());

    merge->pushData("overlay", makeOverlay(1, 1000, "det1", "person", 1));
    merge->pushData("overlay", makeOverlay(1, 1000, "det2", "helmet", 2));
    // Let the merge drain both branch overlays before the media frame.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    merge->pushData("frame", makeFrame(1, 1100));
    ASSERT_TRUE(collect->waitFor(1));
    merge->stop();
    collect->stop();

    auto out = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last());
    ASSERT_NE(out, nullptr);
    ASSERT_EQ(out->detections.size(), 2u);
    std::vector<std::string> names;
    for (const auto& det : out->detections) names.push_back(det.class_name);
    std::sort(names.begin(), names.end());
    EXPECT_EQ(names[0], "helmet");
    EXPECT_EQ(names[1], "person");
    EXPECT_FALSE(out->inference_skipped);
    ASSERT_NE(out->source_frame, nullptr);
}

TEST(LatestOverlayMergeTest, ExpiresStaleOverlay) {
    auto merge = std::make_shared<LatestOverlayMergeNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {{"overlay_ttl_ms", 1000}};
    ASSERT_TRUE(merge->configure("merge", params));
    merge->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(merge->start());

    merge->pushData("overlay", makeOverlay(1, 1000, "det1", "person", 1));
    merge->pushData("frame", makeFrame(1, 2500));
    ASSERT_TRUE(collect->waitFor(1));
    auto stale = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last());
    ASSERT_NE(stale, nullptr);
    EXPECT_TRUE(stale->detections.empty());
    EXPECT_TRUE(stale->inference_skipped);

    merge->pushData("overlay", makeOverlay(1, 2500, "det1", "person", 1));
    merge->pushData("frame", makeFrame(1, 2600));
    ASSERT_TRUE(collect->waitFor(2));
    auto fresh = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last());
    ASSERT_NE(fresh, nullptr);
    ASSERT_EQ(fresh->detections.size(), 1u);

    merge->stop();
    collect->stop();
}

TEST(LatestOverlayMergeTest, EmitsOneEndAfterTailFrameAndRestartsWithoutStop) {
    auto merge = std::make_shared<LatestOverlayMergeNode>();
    auto collect = std::make_shared<CollectNode>();
    merge->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    auto end = [] {
        auto packet = std::make_shared<core::BasePacket>();
        packet->type = core::PacketType::STREAM_END;
        return packet;
    };

    for (size_t round = 0; round < 3; ++round) {
        ASSERT_TRUE(merge->start());
        ASSERT_TRUE(merge->isRunning());
        merge->pushData("overlay", end());
        merge->pushData("overlay", end()); // 同一端口重复结束不能关闭另一个端口
        merge->pushData("frame", makeFrame(1, 1000));
        ASSERT_TRUE(collect->waitFor(round * 2 + 1));
        ASSERT_NE(std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last()), nullptr);
        EXPECT_TRUE(merge->isRunning());

        merge->pushData("frame", end());
        ASSERT_TRUE(collect->waitFor(round * 2 + 2));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (merge->isRunning() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ASSERT_FALSE(merge->isRunning());
        EXPECT_EQ(collect->size(), round * 2 + 2);
        EXPECT_EQ(collect->last()->type, core::PacketType::STREAM_END);
    }
    merge->stop();
}

TEST(LatestOverlayMergeTest, ZeroStartUsesMediaTimeForExpiry) {
    struct Merge : LatestOverlayMergeNode { using LatestOverlayMergeNode::processPacket; };
    Merge merge;
    auto collect = std::make_shared<CollectNode>();
    merge.addDownstream(collect);
    ASSERT_TRUE(merge.configure("merge", {{"overlay_ttl_ms", 1000}}));
    merge.processPacket("overlay", makeOverlay(1, 0, "det", "person", 1));
    merge.processPacket("frame", makeFrame(1, 1000));
    auto fresh = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last());
    ASSERT_NE(fresh, nullptr);
    EXPECT_EQ(fresh->detections.size(), 1u);
    merge.processPacket("frame", makeFrame(1, 1001));
    auto stale = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last());
    ASSERT_NE(stale, nullptr);
    EXPECT_TRUE(stale->inference_skipped);
    EXPECT_TRUE(stale->detections.empty());
}

TEST(LatestOverlayMergeTest, FutureAndLateResultsRespectFrameOrder) {
    struct Merge : LatestOverlayMergeNode { using LatestOverlayMergeNode::processPacket; };
    Merge merge;
    auto collect = std::make_shared<CollectNode>();
    merge.addDownstream(collect);
    // 一路只提供时间戳，另一路只有帧号。
    for (uint32_t stream : {1u, 2u}) {
        auto publish = [&](int id) {
            auto overlay = makeOverlay(stream, stream == 1 ? id * 40 : 0, "det", "person", id);
            if (stream == 2) overlay->frame_id = id;
            merge.processPacket("overlay", overlay);
        };
        auto render = [&](int id) {
            auto frame = makeFrame(stream, stream == 1 ? id * 40 : 0);
            if (stream == 2) frame->frame_id = id;
            merge.processPacket("frame", frame);
            return std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->last());
        };
        publish(135);
        auto earlier = render(125);
        ASSERT_NE(earlier, nullptr);
        EXPECT_TRUE(earlier->detections.empty());
        auto current = render(135);
        ASSERT_NE(current, nullptr);
        ASSERT_EQ(current->detections.size(), 1u);
        publish(126);
        auto next = render(136);
        ASSERT_NE(next, nullptr);
        ASSERT_EQ(next->detections.size(), 1u);
        EXPECT_FLOAT_EQ(next->detections.front().x, 135);
    }
}
