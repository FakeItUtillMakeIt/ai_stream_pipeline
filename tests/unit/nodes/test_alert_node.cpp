// tests/unit/nodes/test_alert_node.cpp
// AlertNode 常驻线程池生命周期与并行规则回归测试
#include <gtest/gtest.h>
#include "alert/alert_node.h"
#include "ai_stream/core/packet.h"
#include <chrono>
#include "3rd_party/log_mgr/log_mgr.h"
#include <fstream>
#include <memory>
#include <thread>

using namespace ai_stream;
using namespace ai_stream::core;
using namespace ai_stream::nodes;

namespace {

std::shared_ptr<InferenceResultPacket> makePacket(int64_t frame_id) {
    auto p = std::make_shared<InferenceResultPacket>();
    p->stream_id = 1;
    p->frame_id = frame_id;
    p->timestamp_ms = frame_id * 40;
    return p;
}

} // namespace

// 并行模式：线程池创建/处理/停止不崩溃，且重复 start/stop 安全
TEST(AlertNodePoolTest, ParallelStartProcessStop) {
    auto node = std::make_shared<AlertNode>();
    nlohmann::json params = {
        {"process_type", "parallel"},
        {"rules", nlohmann::json::array({
            {{"type", "person_intrusion"}, {"params", {{"name", "pi"}}}},
            {{"type", "human_gathering"},  {"params", {{"name", "hg"}}}}
        })}
    };
    ASSERT_TRUE(node->configure("alert1", params));
    ASSERT_TRUE(node->start());

    for (int i = 0; i < 20; ++i) {
        node->pushData(makePacket(i));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    node->stop();
    EXPECT_FALSE(node->isRunning());

    // 自停后可再次启动（线程池需正确重建）
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(100));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    node->stop();
    SUCCEED();
}

// 串行模式同样可用
TEST(AlertNodePoolTest, SequenceModeWorks) {
    auto node = std::make_shared<AlertNode>();
    nlohmann::json params = {
        {"process_type", "sequence"},
        {"rules", nlohmann::json::array({
            {{"type", "person_intrusion"}, {"params", {{"name", "pi"}}}}
        })}
    };
    ASSERT_TRUE(node->configure("alert2", params));
    ASSERT_TRUE(node->start());
    for (int i = 0; i < 5; ++i) node->pushData(makePacket(i));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    node->stop();
    SUCCEED();
}

// 单规则常见于多路视频。持续状态仍需逐帧送给下游，但 INFO 只记录开始和结束。
TEST(AlertNodePoolTest, SingleRuleKeepsEventsWithoutPerFrameInfoLogs) {
    LogManager::Config config;
    config.log_dir = std::filesystem::temp_directory_path().string();
    config.log_name = "alert_boundaries";
    config.include_date_in_name = false;
    config.console_output = false;
    auto& logger = LogManager::get_instance();
    ASSERT_TRUE(logger.initialize(config));
    struct Shutdown {
        ~Shutdown() { LogManager::get_instance().shutdown(); }
    } shutdown;

    auto node = std::make_shared<AlertNode>();
    node->setSnapshotDir("");
    ASSERT_TRUE(node->configure("alert", {
        {"process_type", "parallel"},
        {"rules", nlohmann::json::array({
            {{"type", "person_intrusion"}, {"params", {{"alert_duration_ms", 40}}}}
        })}
    }));
    ASSERT_TRUE(node->start());

    using Status = rules::AlertStatus;
    std::vector<Status> events;
    for (int i = 0; i < 250; ++i) {
        auto packet = makePacket(i);
        if (i < 240) {
            InferenceResultPacket::BBox box;
            box.class_name = "person";
            box.track_id = 42;
            packet->detections.push_back(box);
        }
        node->processPacket(packet);
        ASSERT_EQ(packet->alert_result.size(), 1u);
        for (const auto& event : packet->alert_result[0].alert_events) {
            events.push_back(event.status);
        }
    }
    node->stop();
    ASSERT_GT(events.size(), 230u);
    EXPECT_EQ(events.front(), Status::ALERT_STATUS_OCCUR);
    EXPECT_EQ(events.back(), Status::ALERT_STATUS_END);
    for (size_t i = 1; i + 1 < events.size(); ++i) {
        EXPECT_EQ(events[i], Status::ALERT_STATUS_LAST);
    }

    logger.flush();
    std::ifstream log(std::filesystem::path(config.log_dir) / "alert_boundaries.log");
    ASSERT_TRUE(log);
    size_t boundaries = 0, lines = 0;
    for (std::string line; std::getline(log, line); ++lines) {
        if (line.find("[AlertNode] Alert:") != std::string::npos) ++boundaries;
    }
    EXPECT_EQ(boundaries, 2u);
    EXPECT_LT(lines, 50u);
}
