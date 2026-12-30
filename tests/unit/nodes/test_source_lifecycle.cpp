// tests/unit/nodes/test_source_lifecycle.cpp
// 源节点生命周期回归测试：
// worker 线程自停（EOF/重连失败）后，stop()/析构/重启 必须安全
// （历史 bug：自停后线程未 join，析构 joinable 线程触发 std::terminate）
#include <gtest/gtest.h>
#include "source/file_source.h"
#include "source/rtsp_source.h"
#include "ai_stream/core/packet.h"
#include <chrono>
#include <filesystem>
#include <unistd.h>
#include <memory>
#include <string>
#include <thread>

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

std::string sampleVideoUrl() {
    return std::string("file://") + TEST_DATA_DIR + "/sample_5s.mp4";
}

template<typename Pred>
bool waitUntil(Pred pred, int timeout_ms = 15000) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pred();
}

} // namespace

// EOF 自停（loop=false）后：stop/析构不崩溃，且可重启
TEST(FileSourceLifecycleTest, SelfStopThenStopDestroyRestart) {
    auto node = std::make_shared<FileSourceNode>();
    nlohmann::json params = {
        {"url", sampleVideoUrl()},
        {"loop", false},
        {"realtime", false}   // 全速读完，快速触发 EOF 自停
    };
    ASSERT_TRUE(node->configure("src_test", params));
    ASSERT_TRUE(node->start());
    EXPECT_TRUE(node->isRunning());

    // 等待 worker 读到 EOF 自行退出（running_ 被 worker 置 false）
    ASSERT_TRUE(waitUntil([&] { return !node->isRunning(); }));

    // 自停后 stop 必须安全（旧实现：提前 return，线程未 join）
    node->stop();

    // 自停后重启必须安全（旧实现：对 joinable 线程赋值 → std::terminate）
    ASSERT_TRUE(node->start());
    EXPECT_TRUE(node->isRunning());
    ASSERT_TRUE(waitUntil([&] { return !node->isRunning(); }));

    // 析构路径：reset 触发 ~FileSourceNode → stop → join，不得 terminate
    node.reset();
}

// EOF 自停后【不经过 stop】直接重启（用户真实场景）：
// 旧实现残留已打开的 fmt_ctx_，avformat_open_input 复用导致段错误
TEST(FileSourceLifecycleTest, RestartDirectlyAfterSelfStop) {
    auto node = std::make_shared<FileSourceNode>();
    nlohmann::json params = {
        {"url", sampleVideoUrl()},
        {"loop", false},
        {"realtime", false}
    };
    ASSERT_TRUE(node->configure("src_direct", params));
    ASSERT_TRUE(node->start());

    ASSERT_TRUE(waitUntil([&] { return !node->isRunning(); }));

    // 直接 start，不调 stop
    ASSERT_TRUE(node->start());
    EXPECT_TRUE(node->isRunning());
    ASSERT_TRUE(waitUntil([&] { return !node->isRunning(); }));
    node->stop();
    node.reset();
}

// 运行中主动 stop：正常回收
TEST(FileSourceLifecycleTest, ActiveStopWhileRunning) {
    auto node = std::make_shared<FileSourceNode>();
    nlohmann::json params = {
        {"url", sampleVideoUrl()},
        {"loop", true},
        {"realtime", true}
    };
    ASSERT_TRUE(node->configure("src_test2", params));
    ASSERT_TRUE(node->start());
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_TRUE(node->isRunning());

    node->stop();
    EXPECT_FALSE(node->isRunning());

    // 停止后可再次启动
    ASSERT_TRUE(node->start());
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    node->stop();
    node.reset();
}

// STREAM_END 广播：EOF 自停前下游应收到 STREAM_END
TEST(FileSourceLifecycleTest, StreamEndBroadcastOnEof) {
    class StreamEndSink : public core::Node {
    public:
        StreamEndSink() : core::Node("eos_sink") {}
        bool start() override { running_ = true; return true; }
        void stop() override { running_ = false; }
        void pushData(std::shared_ptr<core::BasePacket> packet) override {
            if (packet->type == core::PacketType::STREAM_END) {
                got_eos_ = true;
            }
        }
        std::atomic<bool> got_eos_{false};
    };

    auto node = std::make_shared<FileSourceNode>();
    auto sink = std::make_shared<StreamEndSink>();
    node->addDownstream(sink);
    nlohmann::json params = {
        {"url", sampleVideoUrl()},
        {"loop", false},
        {"realtime", false}
    };
    ASSERT_TRUE(node->configure("src_test3", params));
    ASSERT_TRUE(sink->start());
    ASSERT_TRUE(node->start());

    ASSERT_TRUE(waitUntil([&] { return sink->got_eos_.load(); }));
    ASSERT_TRUE(waitUntil([&] { return !node->isRunning(); }));
    node->stop();
}

// 样本为 125 帧、25 FPS 的 H.264 视频，含显示顺序与解码顺序不同的 B 帧。
TEST(FileSourceLifecycleTest, LoopPreservesPresentationTimestampsAndRestartResetsOffset) {
    class Sink final : public core::Node {
    public:
        Sink() : core::Node("timestamps") {}
        bool start() override { return true; }
        void stop() override {}
        void pushData(std::shared_ptr<core::BasePacket> packet) override {
            if (packet->type == core::PacketType::STREAM_END) return;
            if (timestamps.size() < 127) timestamps.push_back(packet->timestamp_ms);
            if (timestamps.size() == 127) ready = true;
        }
        std::vector<int64_t> timestamps;
        std::atomic<bool> ready{false};
    };

    auto sink = std::make_shared<Sink>();
    FileSourceNode src;
    ASSERT_TRUE(src.configure("loop", {{"url", sampleVideoUrl()}, {"realtime", false}, {"loop", true}}));
    src.addDownstream(sink);
    ASSERT_TRUE(src.start());
    ASSERT_TRUE(waitUntil([&] { return sink->ready.load(); }));
    src.stop();
    EXPECT_EQ(sink->timestamps[0], 0);
    EXPECT_EQ(sink->timestamps[1], 160);
    EXPECT_EQ(sink->timestamps[125], 5000);
    EXPECT_EQ(sink->timestamps[126], 5160);

    sink->timestamps.clear();
    src.setLoopEnabled(false);
    ASSERT_TRUE(src.start());
    ASSERT_TRUE(waitUntil([&] { return !src.isRunning(); }));
    src.stop();
    ASSERT_EQ(sink->timestamps.size(), 125u);
    EXPECT_EQ(sink->timestamps.front(), 0);
}

TEST(FileSourceLifecycleTest, StopInterruptsPacingAcrossLoopsWithLargeStride) {
    class FirstFrame final : public core::Node {
    public:
        FirstFrame() : core::Node("first") {}
        bool start() override { return true; }
        void stop() override {}
        void pushData(std::shared_ptr<core::BasePacket> packet) override {
            frame_id.store(packet->frame_id);
        }
        std::atomic<int64_t> frame_id{0};
    };

    auto sink = std::make_shared<FirstFrame>();
    FileSourceNode src;
    // 256 不能截断成 8 位的 0。下一次送帧需等待 10.24 秒，停止时应立即唤醒。
    ASSERT_TRUE(src.configure("stride", {{"url", sampleVideoUrl()}, {"skip_frames", 256},
                                          {"loop", true}, {"realtime", true}}));
    src.addDownstream(sink);
    ASSERT_TRUE(src.start());
    ASSERT_TRUE(waitUntil([&] { return sink->frame_id.load() > 0; }, 3000));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto before = std::chrono::steady_clock::now();
    src.stop();
    EXPECT_LT(std::chrono::steady_clock::now() - before, std::chrono::seconds(1));
    EXPECT_EQ(sink->frame_id.load(), 256);
}

TEST(RTSPSourceLifecycleTest, ValidatesTimeoutAndRetryBudget) {
    RTSPSourceNode source;
    EXPECT_FALSE(source.configure("src", {{"io_timeout_ms", 499}}));
    EXPECT_FALSE(source.configure("src", {{"io_timeout_ms", 300001}}));
    EXPECT_FALSE(source.configure("src", {{"reconnect_attempts", -2}}));
    EXPECT_FALSE(source.configure("src", {{"recovery_interval_s", -1}}));
    EXPECT_FALSE(source.configure("src", {{"recovery_interval_s", 0.5}}));
    EXPECT_FALSE(source.configure("src", {{"recovery_interval_s", "30"}}));
    EXPECT_FALSE(source.configure("src", {{"recovery_interval_s", 3601}}));
    EXPECT_TRUE(source.configure("src", {{"io_timeout_ms", 500}, {"reconnect_attempts", -1}}));
}

// 用文件 EOF 模拟断流，每次重新打开都会从 PTS 0 开始，无需外部 RTSP 服务。
TEST(RTSPSourceLifecycleTest, ReconnectKeepsTimelineAndReferences) {
    class Sink final : public core::Node {
    public:
        bool start() override { return true; }
        void stop() override {}
        void pushData(std::shared_ptr<core::BasePacket> packet) override {
            if (auto raw = std::dynamic_pointer_cast<core::RawVideoPacket>(packet)) {
                if (packets.size() < 250) packets.push_back(raw);
                if (packets.size() == 250) ready = true;
            } else if (packet->type == core::PacketType::STREAM_END) {
                ++ends;
            }
        }
        std::vector<std::shared_ptr<core::RawVideoPacket>> packets;
        std::atomic<bool> ready{false};
        int ends = 0;
    };

    auto sink = std::make_shared<Sink>();
    RTSPSourceNode src;
    src.addDownstream(sink);
    ASSERT_TRUE(src.configure("cam", {{"url", sampleVideoUrl()}, {"skip_frames", 5},
                                      {"reconnect_attempts", 1}}));
    ASSERT_TRUE(src.start());
    ASSERT_TRUE(waitUntil([&] { return sink->ready.load(); }, 4000));
    src.stop();
    EXPECT_EQ(sink->ends, 0);
    const auto& packets = sink->packets;
    ASSERT_EQ(packets.size(), 250u);
    EXPECT_TRUE(packets.front()->is_key_frame);
    EXPECT_TRUE(packets[125]->is_key_frame);
    EXPECT_EQ(packets[125]->stream_id, packets.front()->stream_id);
    EXPECT_NE(packets[125]->connection_id, packets.front()->connection_id);
    EXPECT_EQ(packets[125]->frame_id, 126);
    EXPECT_EQ(packets[125]->decode_stride, 5);
    EXPECT_GT(packets[125]->timestamp_ms, 4960);
    for (size_t i = 0; i < 125; ++i) {
        EXPECT_EQ(packets[i + 125]->timestamp_ms - packets[125]->timestamp_ms,
                  packets[i]->timestamp_ms);
    }

    // 关闭重试后，同一个节点重新启动应在 EOF 广播一次结束包并自行退出。
    ASSERT_TRUE(src.configure("cam", {{"url", sampleVideoUrl()}, {"reconnect_attempts", 0}}));
    ASSERT_TRUE(src.start());
    ASSERT_TRUE(waitUntil([&] { return !src.isRunning(); }, 3000));
    src.stop();
    EXPECT_EQ(sink->ends, 1);
}

TEST(RTSPSourceLifecycleTest, OfflineStartAndExhaustedRetriesRecoverUntilManualStop) {
    namespace fs = std::filesystem;
    struct Sink final : core::Node {
        bool start() override { return true; }
        void stop() override {}
        void pushData(std::shared_ptr<core::BasePacket> p) override {
            if (p->type == core::PacketType::STREAM_END) ++ends;
            else ++frames;
        }
        std::atomic<int> frames{0}, ends{0};
    };
    auto sink = std::make_shared<Sink>();
    auto path = fs::path(testing::TempDir()) / ("offline-" + std::to_string(getpid()) + ".mp4");
    RTSPSourceNode src;
    src.addDownstream(sink);
    ASSERT_TRUE(src.configure("cam", {{"url", "file://" + path.string()}, {"reconnect_attempts", 0},
                                      {"recovery_interval_s", 1}}));
    ASSERT_TRUE(src.start());
    EXPECT_TRUE(src.isRunning());
    fs::copy_file(fs::path(TEST_DATA_DIR) / "sample_5s.mp4", path);
    const bool resumed = waitUntil([&] { return sink->frames >= 250; }, 5000);
    src.stop();
    fs::remove(path);
    EXPECT_TRUE(resumed);
    EXPECT_EQ(sink->ends, 0);
    EXPECT_FALSE(src.isRunning());
}

TEST(RTSPSourceLifecycleTest, EightStreamsHaveDifferentBoundedReconnectDelays) {
    using ai_stream::nodes::detail::reconnectDelay;
    for (unsigned retry : {0u, 1u, 4u, 9999u}) {
        const auto base = retry == 0 ? 500 : retry == 1 ? 1000 : 5000;
        for (unsigned stream = 1; stream <= 8; ++stream) {
            const auto delay = reconnectDelay(stream, retry, 0);
            EXPECT_GE(delay.count(), base * 8 / 10);
            EXPECT_LE(delay.count(), base);
            for (unsigned other = 1; other < stream; ++other)
                EXPECT_NE(delay, reconnectDelay(other, retry, 0));
            EXPECT_GE(reconnectDelay(stream, retry, 30).count(), 30000);
            EXPECT_LE(reconnectDelay(stream, retry, 30).count(), 31000);
        }
    }
}
