// tests/unit/nodes/test_alert_node.cpp
// AlertNode 常驻线程池生命周期与并行规则回归测试
#include <gtest/gtest.h>
#include "alert/alert_node.h"
#include "ai_stream/core/packet.h"
#include <chrono>
#include "3rd_party/log_mgr/log_mgr.h"
#include <fstream>
#include <memory>
#include <set>
#include <thread>

using namespace ai_stream;
using namespace ai_stream::core;
using namespace ai_stream::nodes;

namespace {

std::shared_ptr<InferenceResultPacket> makePacketAt(int64_t timestamp_ms) {
    auto p = std::make_shared<InferenceResultPacket>();
    p->stream_id = 1;
    p->frame_id = timestamp_ms / 40;
    p->timestamp_ms = timestamp_ms;
    return p;
}

std::shared_ptr<InferenceResultPacket> makePacket(int64_t frame_id) {
    return makePacketAt(frame_id * 40);
}

InferenceResultPacket::BBox makeBox(
    float x, float y, float w, float h, const std::string& name, int track_id) {
    InferenceResultPacket::BBox box;
    box.x = x; box.y = y; box.w = w; box.h = h;
    box.confidence = 0.9f;
    box.class_id = 0;
    box.class_name = name;
    box.track_id = track_id;
    return box;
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

TEST(AlertNodePoolTest, SimultaneousRulesHaveDistinctIdsAndSkipDoesNotReplayOccur) {
    auto node = std::make_shared<AlertNode>();
    node->setSnapshotDir("");
    ASSERT_TRUE(node->configure("alert", nlohmann::json::parse(R"({
      "process_type":"parallel", "rules":[
        {"type":"person_intrusion","params":{"alert_duration_ms":0}},
        {"type":"phone_call","params":{"alert_duration_ms":0}},
        {"type":"missing_helmet","params":{"alert_duration_ms":0}}
      ]})")));
    ASSERT_TRUE(node->start());
    auto packet = makePacket(10);
    packet->detections = {{20,20,100,160,.9f,0,"person"}, {40,25,60,50,.9f,1,"head"},
                          {55,45,10,20,.9f,4,"phone"}};
    packet->detections[0].track_id = 15;
    node->processPacket(packet);
    ASSERT_EQ(packet->alert_result.size(), 3u);
    std::set<std::string> ids;
    for (const auto& result : packet->alert_result) {
        ASSERT_EQ(result.alert_events.size(), 1u);
        const auto& e = result.alert_events.front();
        EXPECT_EQ(e.status, rules::AlertStatus::ALERT_STATUS_OCCUR);
        EXPECT_EQ(e.object_ids, std::vector<int>{15});
        EXPECT_FALSE(e.alert_id.empty());
        ids.insert(e.alert_id);
    }
    EXPECT_EQ(ids.size(), 3u);
    auto skipped = makePacket(11);
    skipped->inference_skipped = true;
    node->processPacket(skipped);
    ASSERT_EQ(skipped->alert_result.size(), 3u);
    for (const auto& result : skipped->alert_result)
        EXPECT_EQ(result.alert_events.at(0).status, rules::AlertStatus::ALERT_STATUS_LAST);
    node->stop();
}

TEST(AlertNodePoolTest, SkippedFramesInformRulesWithoutCountingOutage) {
    auto node = std::make_shared<AlertNode>();
    node->setSnapshotDir("");
    ASSERT_TRUE(node->configure("alert", nlohmann::json::parse(R"({
      "process_type": "sequence",
      "rules": [{
        "type": "absence",
        "params": {
          "absent_duration_ms": 2500,
          "alert_duration_ms": 0,
          "rule_zones": [[[0,0],[200,0],[200,200],[0,200]]]
        }
      }]
    })")));

    auto first = makePacketAt(0);
    node->processPacket(first);
    ASSERT_EQ(first->alert_result.size(), 1u);
    EXPECT_TRUE(first->alert_result[0].alert_events.empty());

    for (int64_t ts : {1000, 2000}) {
        auto skipped = makePacketAt(ts);
        skipped->inference_skipped = true;
        node->processPacket(skipped);
        ASSERT_EQ(skipped->alert_result.size(), 1u);
    }

    auto resumed = makePacketAt(5000);
    node->processPacket(resumed);
    ASSERT_EQ(resumed->alert_result.size(), 1u);
    EXPECT_TRUE(resumed->alert_result[0].alert_events.empty());

    auto later = makePacketAt(7000);
    node->processPacket(later);
    ASSERT_EQ(later->alert_result.size(), 1u);
    ASSERT_EQ(later->alert_result[0].alert_events.size(), 1u);
    EXPECT_EQ(later->alert_result[0].alert_events[0].status,
              rules::AlertStatus::ALERT_STATUS_OCCUR);
}

TEST(AlertNodePoolTest, MovingPhoneCallReusesPreviousOwners) {
    auto node = std::make_shared<AlertNode>();
    node->setSnapshotDir("");
    ASSERT_TRUE(node->configure("alert", nlohmann::json::parse(R"({
      "process_type": "sequence",
      "rules": [{
        "type": "moving_phone_call",
        "params": {"alert_duration_ms": 0}
      }]
    })")));

    auto first = makePacketAt(0);
    first->detections = {
        makeBox(0, 0, 100, 160, "person", 1),
        makeBox(30, 0, 100, 160, "person", 2),
        makeBox(20, 10, 40, 40, "head", 3),
        makeBox(40, 10, 40, 40, "head", 4),
        makeBox(30, 25, 40, 15, "phone", 5),
    };
    node->processPacket(first);
    EXPECT_TRUE(first->alert_result.at(0).alert_events.empty());

    // Reverse the overlapping people while keeping the phone geometrically
    // equidistant. The history bonus must retain body track 1 as the owner.
    auto second = makePacketAt(500);
    second->detections = {
        makeBox(130, 0, 100, 160, "person", 2),
        makeBox(100, 0, 100, 160, "person", 1),
        makeBox(140, 10, 40, 40, "head", 4),
        makeBox(120, 10, 40, 40, "head", 3),
        makeBox(130, 25, 40, 15, "phone", 5),
    };
    node->processPacket(second);
    ASSERT_EQ(second->alert_result.size(), 1u);
    ASSERT_EQ(second->alert_result[0].alert_events.size(), 1u);
    EXPECT_EQ(second->alert_result[0].alert_events[0].object_ids,
              std::vector<int>{1});
}

TEST(AlertNodePoolTest, InvalidRuleDoesNotStartPartialConfiguration) {
    auto node = std::make_shared<AlertNode>();
    EXPECT_FALSE(node->configure("alert", nlohmann::json::parse(R"({
        "rules":[{"type":"smoking"},{"type":"person_intrusion","params":{"rule_zones":[[[0,0],[5,0]]]}}]
    })")));
}
