#include <gtest/gtest.h>
#include "ai_stream/core/metrics.h"
#include "ai_stream/core/pipeline.h"
#include "evidence/evidence_recorder_node.h"
#include "fusion/latest_overlay_merge.h"
#include "sink/rtmp_sink.h"
#include "encoded_test_utils.h"
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <mutex>
#include <condition_variable>
#ifdef __linux__
#include <netinet/in.h>
#include <poll.h>
#include <unistd.h>
#endif
#include <chrono>

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

class CollectNode : public core::Node {
public:
    explicit CollectNode(const std::string& name = "collect") : core::Node(name) {}
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (packet) packets_.push_back(std::move(packet));
        cv_.notify_all();
    }
    bool waitFor(size_t n, int timeout_ms = 3000) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [this, n] { return packets_.size() >= n; });
    }
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<core::BasePacket>> packets_;
};

std::shared_ptr<core::Pipeline> makePipeline(const std::string& id) {
    return std::make_shared<core::Pipeline>(id);
}

std::shared_ptr<core::VideoFramePacket> makeFrame(uint32_t stream_id, int64_t ts) {
    auto f = std::make_shared<core::VideoFramePacket>();
    f->stream_id = stream_id;
    f->timestamp_ms = ts;
    return f;
}

std::shared_ptr<core::InferenceResultPacket> makeOverlay(
        uint32_t stream_id, int64_t ts, const std::string& branch,
        const std::string& cls, float x) {
    auto p = std::make_shared<core::InferenceResultPacket>();
    p->stream_id = stream_id;
    p->timestamp_ms = ts;
    p->branch_id = branch;
    core::InferenceResultPacket::BBox b;
    b.x = x;
    b.y = 10;
    b.w = 20;
    b.h = 20;
    b.confidence = 0.9f;
    b.class_id = 0;
    b.class_name = cls;
    p->detections.push_back(b);
    return p;
}

bool waitForMetricPackets(const std::string& pipeline, const std::string& node,
                          size_t expected, int timeout_ms = 5000) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        auto m = core::MetricsCollector::instance().getNodeMetrics(pipeline, node);
        if (m.total_packets >= expected) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

} // namespace

TEST(NodeMetricsTest, RtmpSinkCountsVideoFramesOnce) {
    const auto dir = uniqueTestDir("sink_metrics");
    const auto out = (dir / "stream.flv").string();
    core::MetricsCollector::instance().reset("metrics_sink");

    auto pipe = makePipeline("metrics_sink");
    auto sink = std::make_shared<RTMPSinkNode>();
    auto collect = std::make_shared<CollectNode>();
    sink->setPipeline(pipe);
    sink->setName("sink");

    nlohmann::json params = {
        {"output_url", out},
        {"output_width", 64},
        {"output_height", 64},
        {"bitrate", 500},
        {"encoder", "libx264"},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(sink->configure("sink", params));
    sink->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(sink->start());

    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
    for (int i = 0; i < 5; ++i) {
        auto frame = std::make_shared<core::VideoFramePacket>();
        frame->stream_id = 1;
        frame->timestamp_ms = 1000 + i * 40;
        frame->mat = std::make_shared<cv::Mat>(bgr.clone());
        frame->width = 64;
        frame->height = 64;
        sink->pushData(frame);
    }
    ASSERT_TRUE(waitForMetricPackets("metrics_sink", "sink", 5));
    sink->stop();
    collect->stop();

    auto metrics = core::MetricsCollector::instance().getNodeMetrics("metrics_sink", "sink");
    EXPECT_EQ(metrics.total_packets, 5u);
    core::MetricsCollector::instance().reset("metrics_sink");
}

TEST(NodeMetricsTest, EvidenceRecorderCountsEncodedFramesOnce) {
    const auto dir = uniqueTestDir("evid_rec_metrics");
    const auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 5);
    ASSERT_FALSE(packets.empty());

    core::MetricsCollector::instance().reset("metrics_rec");
    auto pipe = makePipeline("metrics_rec");
    auto rec = std::make_shared<EvidenceRecorderNode>();
    auto collect = std::make_shared<CollectNode>();
    rec->setPipeline(pipe);
    rec->setName("rec");

    nlohmann::json params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 1},
        {"post_seconds", 2},
        {"retention_hours", 0},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", params));
    rec->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(rec->start());

    for (const auto& p : packets) {
        rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    }
    rec->pushData(makeTestAlert(2000));
    ASSERT_TRUE(waitForMetricPackets("metrics_rec", "rec", 5));

    rec->stop();
    collect->stop();

    auto metrics = core::MetricsCollector::instance().getNodeMetrics("metrics_rec", "rec");
    EXPECT_EQ(metrics.total_packets, 5u);
    core::MetricsCollector::instance().reset("metrics_rec");
}

TEST(NodeMetricsTest, OverlayMergeCountsOutputFramesOnce) {
    core::MetricsCollector::instance().reset("metrics_merge");
    auto pipe = makePipeline("metrics_merge");
    auto merge = std::make_shared<LatestOverlayMergeNode>();
    auto collect = std::make_shared<CollectNode>();
    merge->setPipeline(pipe);
    merge->setName("merge");

    nlohmann::json params = {{"overlay_ttl_ms", 2000}};
    ASSERT_TRUE(merge->configure("merge", params));
    merge->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(merge->start());

    for (int i = 0; i < 5; ++i) {
        merge->pushData("overlay", makeOverlay(1, 1000 + i * 40, "det1", "person", i));
    }
    for (int i = 0; i < 5; ++i) {
        merge->pushData("frame", makeFrame(1, 1000 + i * 40));
    }
    ASSERT_TRUE(collect->waitFor(5));
    merge->stop();
    collect->stop();

    auto metrics = core::MetricsCollector::instance().getNodeMetrics("metrics_merge", "merge");
    EXPECT_EQ(metrics.total_packets, 5u);
    core::MetricsCollector::instance().reset("metrics_merge");
}

#ifdef __linux__
TEST(NodeMetricsTest, RtmpStalledHandshakeDoesNotBlockEvidenceOrStop) {
    // 接受 TCP 连接但不回答 RTMP 握手，模拟服务端卡死。
    struct Listener {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        ~Listener() { if (fd >= 0) ::close(fd); }
    } listener;
    ASSERT_GE(listener.fd, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    ASSERT_EQ(::bind(listener.fd, reinterpret_cast<sockaddr*>(&addr), len), 0);
    ASSERT_EQ(::getsockname(listener.fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
    ASSERT_EQ(::listen(listener.fd, 2), 0);

    auto pipe = makePipeline("rtmp_stall");
    auto sink = std::make_shared<RTMPSinkNode>();
    auto evidence = std::make_shared<CollectNode>();
    sink->setPipeline(pipe);
    sink->setName("sink");
    sink->addDownstream(evidence);
    ASSERT_TRUE(sink->configure("sink", {
        {"output_url", "rtmp://127.0.0.1:" + std::to_string(ntohs(addr.sin_port)) + "/live/test"},
        {"output_width", 64}, {"output_height", 64}, {"io_timeout_ms", 10000},
        {"encoder", "libx264"}, {"queue", {{"capacity", 128}}}
    }));
    ASSERT_TRUE(evidence->start());
    ASSERT_TRUE(sink->start());
    auto send = [&](int i) {
        auto frame = makeFrame(1, 1000 + 40 * i);
        frame->mat = std::make_shared<cv::Mat>(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
        frame->width = frame->height = 64;
        sink->pushData(frame);
    };
    send(0);
    pollfd connection{listener.fd, POLLIN, 0};
    ASSERT_EQ(::poll(&connection, 1, 3000), 1);
    for (int i = 1; i < 80; ++i) send(i);
    ASSERT_TRUE(evidence->waitFor(80));
    EXPECT_FALSE(sink->isConnected());
    const auto before = std::chrono::steady_clock::now();
    sink->stop();
    EXPECT_LT(std::chrono::steady_clock::now() - before, std::chrono::seconds(2));
    auto metrics = core::MetricsCollector::instance().getNodeMetrics("rtmp_stall", "sink");
    EXPECT_EQ(metrics.total_packets, 0u);
    EXPECT_GT(metrics.dropped_packets, 0u);
    core::MetricsCollector::instance().reset("rtmp_stall");
}
#endif

TEST(NodeMetricsTest, RtmpSinkRetriesDeferredInitAndReleasesFailedEncoder) {
    const auto dir = uniqueTestDir("sink_retry");
    const auto out = dir / "missing" / "out.flv";
    auto pipe = makePipeline("rtmp_retry");
    auto sink = std::make_shared<RTMPSinkNode>();
    sink->setPipeline(pipe);
    sink->setName("sink");
    ASSERT_TRUE(sink->configure("sink", {{"output_url", out.string()}, {"encoder", "libx264"}}));
    ASSERT_TRUE(sink->start());
    auto frame = makeFrame(1, 1000);
    frame->mat = std::make_shared<cv::Mat>(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
    frame->width = frame->height = 64;
    sink->pushData(frame);
    auto& mc = core::MetricsCollector::instance();
    for (int i = 0; i < 300 && !mc.getNodeMetrics("rtmp_retry", "sink").dropped_packets; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    ASSERT_EQ(mc.getNodeMetrics("rtmp_retry", "sink").dropped_packets, 1u);
    EXPECT_FALSE(sink->isConnected());
    std::filesystem::create_directory(out.parent_path());
    for (int i = 0; i < 60 && !sink->isConnected(); ++i) {
        sink->pushData(frame);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    EXPECT_TRUE(sink->isConnected());
    sink->stop();
    EXPECT_TRUE(std::filesystem::exists(out));
    mc.reset("rtmp_retry");
    std::filesystem::remove_all(dir);
}
