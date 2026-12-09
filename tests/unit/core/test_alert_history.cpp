// 告警历史 JSONL 聚合回归测试
#include <gtest/gtest.h>
#include <unistd.h>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include "ai_stream/core/alert_store.h"

namespace fs = std::filesystem;
using nlohmann::json;
using namespace ai_stream::core;

class AlertHistory : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("ai_stream_alert_history_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);

        // 同一天：p#a 两次 append（第二次补 post_gate），p#b，一行坏 JSON
        write("alerts-20261207.jsonl",
              R"({"uid":"p#a","pipeline":"p","type":"person_intrusion","ts":1000})" "\n"
              R"({"uid":"p#a","pipeline":"p","type":"person_intrusion","ts":1000,"post_gate":{"decision":"accept"}})" "\n"
              R"({"uid":"p#b","pipeline":"p","type":"fall","ts":2000})" "\n"
              "{\"uid\":\"broken\",\"pipeline\":\n");
        // 当天切片文件
        write("alerts-20261207.1.jsonl",
              R"({"uid":"q#c","pipeline":"q","type":"person_intrusion","ts":1500})" "\n");
        // 范围外日期
        write("alerts-20261206.jsonl",
              R"({"uid":"old#d","pipeline":"old","type":"fall","ts":4000})" "\n");
        write("alert_proc.json", R"({"p#a":{"proc":"ack"}})");
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    void write(const std::string& name, const std::string& content) {
        std::ofstream out(dir_ / name);
        ASSERT_TRUE(out.is_open());
        out << content;
    }

    json procStatus() const {
        std::ifstream in(dir_ / "alert_proc.json");
        json j;
        in >> j;
        return j;
    }

    json stats(int64_t from_ms, int64_t to_ms,
               const std::string& pipeline = "", const std::string& type = "",
               size_t max_records = 200000, bool* truncated = nullptr) {
        bool t = false;
        json out = aggregateAlertHistory(dir_.string(), procStatus(), from_ms, to_ms,
                                         pipeline, type, max_records, t);
        if (truncated) *truncated = t;
        return out;
    }

    fs::path dir_;
};

TEST_F(AlertHistory, AllRecordsDedupAndStatus) {
    bool truncated = true;
    const json s = stats(0, 3000, "", "", 200000, &truncated);

    EXPECT_EQ(s.at("total").get<int>(), 3);
    EXPECT_EQ(s.at("by_status").at("ack").get<int>(), 1);
    EXPECT_EQ(s.at("by_status").at("new").get<int>(), 2);
    EXPECT_EQ(s.at("by_status").at("dismiss").get<int>(), 0);
    EXPECT_EQ(s.at("by_status").at("resolve").get<int>(), 0);
    EXPECT_EQ(s.at("by_type").at("person_intrusion").get<int>(), 2);
    EXPECT_EQ(s.at("by_type").at("fall").get<int>(), 1);
    EXPECT_EQ(s.at("by_pipeline").at("p").get<int>(), 2);
    EXPECT_EQ(s.at("by_pipeline").at("q").get<int>(), 1);
    EXPECT_FALSE(truncated);
    EXPECT_FALSE(s.at("truncated").get<bool>());
    EXPECT_EQ(s.at("from_ms").get<int64_t>(), 0);
    EXPECT_EQ(s.at("to_ms").get<int64_t>(), 3000);

    // by_day 为 [{date,total}]，总计数应等于 total
    ASSERT_TRUE(s.at("by_day").is_array());
    int day_sum = 0;
    for (const auto& d : s.at("by_day")) day_sum += d.at("total").get<int>();
    EXPECT_EQ(day_sum, 3);
}

TEST_F(AlertHistory, FiltersAndSlices) {
    EXPECT_EQ(stats(0, 3000, "p").at("total").get<int>(), 2);
    EXPECT_EQ(stats(0, 3000, "", "fall").at("total").get<int>(), 1);

    const json window = stats(1500, 2500);
    EXPECT_EQ(window.at("total").get<int>(), 2);
    // 切片文件 alerts-20261207.1.jsonl 中的 q#c 必须被读到
    EXPECT_EQ(window.at("by_pipeline").at("q").get<int>(), 1);
    EXPECT_EQ(window.at("by_pipeline").at("p").get<int>(), 1);
}

TEST_F(AlertHistory, Truncated) {
    bool truncated = false;
    const json s = stats(0, 3000, "", "", 2, &truncated);

    EXPECT_TRUE(truncated);
    EXPECT_TRUE(s.at("truncated").get<bool>());
    EXPECT_LE(s.at("total").get<int>(), 2);
}

TEST_F(AlertHistory, BadLinesSkipped) {
    bool truncated = false;
    const json s = stats(0, 3000, "", "", 200000, &truncated);

    // 坏行被 try/catch 跳过，不应减少有效记录数
    EXPECT_EQ(s.at("total").get<int>(), 3);
    EXPECT_FALSE(truncated);
}

// Task 1 审查遗留：aggregateAlertHistory 已被直接覆盖，但 statsRange 包装器
// 尚未走过真实的 alert_proc.json -> proc_ 路径。单例只初始化一次，因此用
// 独立状态目录并写入当天的 JSONL，避免固定夹具日期日后被保留期清理。
TEST_F(AlertHistory, StoreStatsRangeMergesProcFile) {
    const fs::path store = dir_ / "store";
    fs::create_directories(store);
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
    const std::time_t tt = static_cast<std::time_t>(now / 1000);
    std::tm lt{};
    localtime_r(&tt, &lt);
    char day[16];
    std::strftime(day, sizeof(day), "%Y%m%d", &lt);
    {
        std::ofstream out(store / ("alerts-" + std::string(day) + ".jsonl"));
        ASSERT_TRUE(out.is_open());
        out << json{{"uid", "s#a"}, {"pipeline", "s"}, {"type", "fall"}, {"ts", now}}.dump()
            << "\n";
    }
    {
        std::ofstream out(store / "alert_proc.json");
        ASSERT_TRUE(out.is_open());
        out << R"({"s#a":{"proc":"ack"}})";
    }

    AlertStore::instance().init(store.string());

    bool truncated = true;
    const json s = AlertStore::instance().statsRange(now - 1000, now + 1000, "", "", truncated,
                                                     200000);
    EXPECT_EQ(s.at("total").get<int>(), 1);
    EXPECT_EQ(s.at("by_status").at("ack").get<int>(), 1);
    EXPECT_EQ(s.at("by_status").at("new").get<int>(), 0);
    EXPECT_EQ(s.at("by_pipeline").at("s").get<int>(), 1);
    EXPECT_FALSE(truncated);
}
