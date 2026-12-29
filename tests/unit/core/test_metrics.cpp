// tests/unit/core/test_metrics.cpp
#include <gtest/gtest.h>
#include "ai_stream/core/metrics.h"
#include "core/allocator_trim.h"
#include "http/resource_history.h"
#include <string>
#include <thread>

using namespace ai_stream::core;

TEST(MetricsTest, HotPathRecordAndReset) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.record("p1", "n1", 5);
    mc.record("p1", "n1", 15);
    auto m = mc.getNodeMetrics("p1", "n1");
    EXPECT_EQ(m.total_packets, 2u);
    EXPECT_EQ(m.total_latency_ms, 20u);
    EXPECT_EQ(m.min_latency_ms, 5u);
    EXPECT_EQ(m.max_latency_ms, 15u);
    EXPECT_EQ(m.last_latency_ms, 15u);

    mc.reset("p1");
    EXPECT_EQ(mc.getNodeMetrics("p1", "n1").total_packets, 0u);
}

TEST(MetricsTest, ZeroLatencyIsNotTreatedAsUnset) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.record("p", "n", 0);
    EXPECT_EQ(mc.getNodeMetrics("p", "n").min_latency_ms, 0u);
    // Prometheus 中 min 应输出 0 而非哨兵值
    auto s = mc.formatPrometheus();
    EXPECT_NE(s.find("type=\"min\"} 0"), std::string::npos);
}

TEST(MetricsTest, AverageLatencyKeepsFraction) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.record("p", "n", 1);
    mc.record("p", "n", 2);
    auto s = mc.formatJson();
    EXPECT_NE(s.find("1.5"), std::string::npos);
}

TEST(MetricsTest, PrometheusLabelEscaping) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    const std::string pid = "a\"} 1\nfake{x=\"y";
    mc.record(pid, "node\"x", 3);
    auto s = mc.formatPrometheus();
    // 未转义的裸引号/换行不应出现（防止注入伪造指标）
    EXPECT_EQ(s.find("a\"}"), std::string::npos);
    EXPECT_NE(s.find("a\\\"} 1\\nfake{x=\\\"y"), std::string::npos);
    mc.resetAll();
}

TEST(MetricsTest, InferenceStrideScalesWithActivePipelines) {
    EXPECT_EQ(inferenceStrideForActivePipelines(1), 1);
    EXPECT_EQ(inferenceStrideForActivePipelines(4), 1);
    EXPECT_EQ(inferenceStrideForActivePipelines(5), 2);
    EXPECT_EQ(inferenceStrideForActivePipelines(8), 2);
    EXPECT_EQ(inferenceStrideForActivePipelines(9), 4);
    EXPECT_EQ(inferenceStrideForActivePipelines(16), 4);
    EXPECT_EQ(inferenceStrideForActivePipelines(17), 6);
}

TEST(MetricsTest, DroppedCounter) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.record("p", "n", 3);
    mc.recordDropped("p", "n");
    mc.recordDropped("p", "n");
    auto m = mc.getNodeMetrics("p", "n");
    EXPECT_EQ(m.total_packets, 1u);
    EXPECT_EQ(m.dropped_packets, 2u);
    mc.resetAll();
}

TEST(MetricsTest, NodeTypeAttached) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.setNodeType("t2pipe", "sink1", "rtmp_sink");
    mc.record("t2pipe", "sink1", 3);
    auto m = mc.getNodeMetrics("t2pipe", "sink1");
    EXPECT_EQ(m.node_type, "rtmp_sink");
    mc.resetAll();
}

TEST(MetricsTest, NodeTypeUnknownDefaultsToEmpty) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.record("t2pipe2", "src1", 5);
    auto m = mc.getNodeMetrics("t2pipe2", "src1");
    EXPECT_EQ(m.node_type, "");
    mc.resetAll();
}

TEST(MetricsTest, NodeTypeEmittedInFormatJson) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.setNodeType("t2pipe3", "sink1", "rtmp_sink");
    mc.record("t2pipe3", "sink1", 1);
    auto s = mc.formatJson();
    // dump(2) 会加空格，所以匹配带空格的格式
    EXPECT_NE(s.find("\"type\": \"rtmp_sink\""), std::string::npos);
    mc.resetAll();
}

TEST(MetricsTest, TrimOnceOnIdleAndKeepPeriodicSchedule) {
    using namespace std::chrono_literals;
    const auto start = AllocatorTrimSchedule::Clock::time_point{};
    AllocatorTrimSchedule trim(300, start);
    EXPECT_FALSE(trim.due(0, start));
    EXPECT_FALSE(trim.due(4, start + 1s));
    EXPECT_FALSE(trim.due(1, start + 2s));
    EXPECT_FALSE(trim.due(-1, start + 3s));
    EXPECT_TRUE(trim.due(0, start + 4s));
    EXPECT_FALSE(trim.due(0, start + 5s));
    EXPECT_FALSE(trim.due(2, start + 300s));
    EXPECT_TRUE(trim.due(2, start + 304s));
    EXPECT_TRUE(trim.due(0, start + 305s));

    AllocatorTrimSchedule disabled(0, start);
    EXPECT_FALSE(disabled.due(2, start));
    EXPECT_FALSE(disabled.due(0, start + 400s));
}

TEST(MetricsTest, StreamOutageAndIdleDoNotReportOldFps) {
    auto& mc = MetricsCollector::instance();
    mc.resetAll();
    mc.setStreamState("p", "sink", "connecting");
    EXPECT_EQ(mc.getNodeMetrics("p", "sink").last_packet_age_ms, -1);
    mc.setStreamState("p", "sink", "connected");
    mc.recordProcessed("p", "sink");
    std::this_thread::sleep_for(std::chrono::milliseconds(1050));
    mc.recordProcessed("p", "sink");
    ASSERT_GT(mc.getNodeMetrics("p", "sink").fps, 0);
    mc.setStreamState("p", "sink", "reconnecting");
    mc.recordReconnect("p", "sink");
    auto m = mc.getNodeMetrics("p", "sink");
    EXPECT_EQ(m.fps, 0);
    EXPECT_EQ(m.consecutive_failures, 1u);
    EXPECT_EQ(m.reconnect_attempts, 1u);
    mc.setStreamState("p", "sink", "connected");
    mc.recordProcessed("p", "sink");
    EXPECT_EQ(mc.getNodeMetrics("p", "sink").fps, 0);
    EXPECT_EQ(mc.getNodeMetrics("p", "sink").reconnect_attempts, 1u);
    std::this_thread::sleep_for(std::chrono::seconds(3));
    m = mc.getNodeMetrics("p", "sink");
    EXPECT_EQ(m.fps, 0);
    EXPECT_EQ(m.stream_state, "stalled");
    EXPECT_EQ(m.consecutive_failures, 0u);
    EXPECT_NE(mc.formatJson().find("stalled"), std::string::npos);
    mc.recordProcessed("p", "sink");
    EXPECT_EQ(mc.getNodeMetrics("p", "sink").stream_state, "connected");
}

TEST(ResourceHistoryTest, SustainedPressureHysteresisAndMissingSensors) {
    ai_stream::http::ResourceHistory history({90, 0, 95, 90, 90});
    MetricsCollector::SystemMetrics s;
    s.cpu_usage_percent = 90;
    s.gpu_util_percent = 100; // disabled
    s.memory_total_mb = 100;
    s.memory_used_mb = 80;
    s.gpu_memory_mb = -1;
    s.gpu_memory_total_mb = 100;
    for (int n = 1; n <= 2; ++n) history.record(5000 * n, s);
    EXPECT_TRUE(history.summary()["warnings"].empty());
    history.record(15000, s);
    auto summary = history.summary();
    EXPECT_EQ(summary["warnings"], nlohmann::json::array({"cpu"}));
    EXPECT_EQ(summary["cpu"]["since_ms"], 15000);
    EXPECT_FALSE(summary["vram"].contains("current"));
    EXPECT_EQ(summary["ram"]["avg"], 80);
    s.cpu_usage_percent = 87;
    history.record(20000, s);
    s.cpu_usage_percent = 85;
    history.record(25000, s);
    EXPECT_FALSE(history.summary()["warnings"].empty());
    history.record(30000, s);
    EXPECT_TRUE(history.summary()["warnings"].empty());
    EXPECT_EQ(history.summary()["cpu"]["avg"], 87.8);
    EXPECT_EQ(history.summary()["cpu"]["peak"], 90);
}

TEST(ResourceHistoryTest, BoundedWindowsAndClockRollback) {
    ai_stream::http::ResourceHistory history;
    MetricsCollector::SystemMetrics s;
    for (int n = 1; n <= 800; ++n) history.record(5000 * n, s);
    EXPECT_EQ(history.history(60)["samples"].size(), 720u);
    EXPECT_EQ(history.history(1)["samples"].size(), 12u);
    EXPECT_EQ(history.summary()["cpu"]["samples"], 60);
    history.record(10000, s);
    EXPECT_EQ(history.history(60)["samples"].size(), 1u);
}
