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

// 独立目录中写入当天的 JSONL，避免固定夹具日期被保留期清理。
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

    AlertStore alerts(store.string());

    bool truncated = true;
    const json s = alerts.statsRange(now - 1000, now + 1000, "", "", truncated);
    EXPECT_EQ(s.at("total").get<int>(), 1);
    EXPECT_EQ(s.at("by_status").at("ack").get<int>(), 1);
    EXPECT_EQ(s.at("by_status").at("new").get<int>(), 0);
    EXPECT_EQ(s.at("by_pipeline").at("s").get<int>(), 1);
    EXPECT_FALSE(truncated);
}

class AlertStoreDisk : public ::testing::Test {
protected:
    fs::path dir;
    std::string base;

    void SetUp() override {
        auto pattern = (fs::temp_directory_path() / "alert_store_XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        dir = pattern;
        const auto now = std::time(nullptr);
        std::tm local{};
        localtime_r(&now, &local);
        char day[16];
        std::strftime(day, sizeof(day), "%Y%m%d", &local);
        base = "alerts-" + std::string(day);
    }

    void TearDown() override { if (!dir.empty()) fs::remove_all(dir); }

    json items(AlertStore& store) {
        int total = 0;
        return store.query("", "", "", "", 0, 0, "", 10, 0, total).at("items");
    }
};

TEST_F(AlertStoreDisk, RestartReadsAndAppendsInNumericSliceOrder) {
    for (int i : {0, 2, 10}) {
        const auto suffix = i == 0 ? ".jsonl" : "." + std::to_string(i) + ".jsonl";
        std::ofstream(dir / (base + suffix)) << json{{"uid","a"},{"ts",100+i},{"type",std::to_string(i)}} << '\n';
    }
    {
        AlertStore store(dir.string());
        EXPECT_EQ(items(store).at(0).at("type"), "10");
        store.append({{"uid","a"},{"ts",120},{"type","updated"}});
        bool truncated = false;
        EXPECT_EQ(store.statsRange(0, 0, "", "updated", truncated).at("total"), 1);
    }
    AlertStore reopened(dir.string());
    EXPECT_EQ(items(reopened).at(0).at("type"), "updated");
}

TEST_F(AlertStoreDisk, CleanupOnlyRemovesExpiredEventFiles) {
    for (const auto& name : {"alerts-20000101.jsonl", "alerts-20000101.2.jsonl",
                             "alerts-20000101.jsonl.bak", "alerts-20000101.notes", "alerts-20000230.jsonl"})
        std::ofstream(dir / name) << R"({"uid":"old","ts":1})" << '\n';
    fs::create_directory(dir / "alerts-20000101.3.jsonl");
    std::ofstream(dir / (base + ".jsonl.bak")) << R"({"uid":"backup","ts":20})" << '\n';
    AlertStore store(dir.string());
    EXPECT_FALSE(fs::exists(dir / "alerts-20000101.jsonl"));
    EXPECT_FALSE(fs::exists(dir / "alerts-20000101.2.jsonl"));
    EXPECT_TRUE(fs::exists(dir / "alerts-20000101.jsonl.bak"));
    EXPECT_TRUE(fs::exists(dir / "alerts-20000101.notes"));
    EXPECT_TRUE(fs::exists(dir / "alerts-20000230.jsonl"));
    EXPECT_TRUE(fs::is_directory(dir / "alerts-20000101.3.jsonl"));
    EXPECT_TRUE(items(store).empty());
}

TEST_F(AlertStoreDisk, MalformedFieldsDoNotPreventRecovery) {
    std::ofstream(dir / (base + ".jsonl"))
        << R"({"uid":"a","ts":100,"pipeline":"p","type":"ok"})" << '\n'
        << R"({"uid":"a","ts":"bad","type":"wrong"})" << '\n'
        << R"({"uid":"b","ts":200,"pipeline":"p","type":null})" << '\n'
        << R"({"uid":"c","ts":50,"pipeline":"p"})" << '\n';
    std::ofstream(dir / "alert_proc.json") << R"({"a":{"proc":123},"b":{"proc":"ack"},"c":{"proc":"total"}})";
    AlertStore store(dir.string());
    auto result = items(store);
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result.at(1).at("type"), "ok");
    EXPECT_EQ(store.stats("p").at("total"), 3);
    EXPECT_EQ(store.stats("p").at("new"), 2);
    EXPECT_EQ(store.stats("p").at("ack"), 1);
    EXPECT_EQ(store.recent().at("p").at("ts"), 200);
    bool truncated = false;
    EXPECT_EQ(store.statsRange(0, 0, "p", "ok", truncated).at("total"), 1);
}

TEST_F(AlertStoreDisk, UpdatesAndBackfillsKeepNewestFirst) {
    AlertStore store(dir.string());
    store.append({{"uid","a"},{"pipeline","p"},{"ts",100}});
    store.append({{"uid","b"},{"pipeline","p"},{"ts",200}});
    store.append({{"uid","a"},{"pipeline","p"},{"ts",300}});
    EXPECT_EQ(store.recent().at("p").at("ts"), 300);
    store.append({{"uid","c"},{"pipeline","p"},{"ts",50}});
    EXPECT_EQ(items(store).at(0).at("uid"), "a");
    ASSERT_TRUE(store.patchExisting("a", {{"ts",150}}));
    EXPECT_EQ(items(store).at(0).at("uid"), "b");
    EXPECT_EQ(items(store).at(1).at("uid"), "a");
}

TEST_F(AlertStoreDisk, FailedAcknowledgementPreservesPreviousStatus) {
    AlertStore store(dir.string());
    store.append({{"uid","a"},{"ts",123}});
    ASSERT_TRUE(store.setProc("a", "ack", "", "test"));
    fs::rename(dir / "alert_proc.json", dir / "previous.json");
    fs::create_directory(dir / "alert_proc.json");
    EXPECT_FALSE(store.setProc("a", "resolve", "", "test"));
    EXPECT_EQ(items(store).at(0).at("proc"), "ack");
    bool truncated = false;
    EXPECT_EQ(store.statsRange(0, 0, "", "", truncated).at("by_status").at("ack"), 1);
}

TEST_F(AlertStoreDisk, CacheKeepsNewestAndRestoresStatusAfterEviction) {
    {
        AlertStore store(dir.string());
        store.append({{"uid","first"},{"ts",1}});
        ASSERT_TRUE(store.setProc("first", "ack", "checked", "test"));
        for (int i = 2; i <= 501; ++i)
            store.append({{"uid",std::to_string(i)},{"ts",i}});
        EXPECT_FALSE(store.patchExisting("first", {{"event_clip","old.mp4"}}));
        store.append({{"uid","late"},{"ts",1}});
        EXPECT_FALSE(store.patchExisting("late", {{"event_clip","late.mp4"}}));
        store.append({{"uid","first"},{"ts",502}});
        EXPECT_EQ(items(store).at(0).at("proc"), "ack");
    }
    AlertStore reopened(dir.string());
    EXPECT_EQ(reopened.stats("").at("total"), 500);
    EXPECT_EQ(items(reopened).at(0).at("uid"), "first");
    EXPECT_EQ(items(reopened).at(0).at("proc"), "ack");
}

TEST_F(AlertStoreDisk, StaleAcknowledgementPreservesResolution) {
    AlertStore store(dir.string());
    store.append({{"uid","a"},{"ts",123}});
    using Result = AlertStore::ProcResult;
    ASSERT_EQ(store.updateProc("a", "resolve", "", "first", "new"), Result::Updated);
    EXPECT_EQ(store.updateProc("a", "ack", "", "second", "new"), Result::Conflict);
    EXPECT_EQ(items(store).at(0).at("proc"), "resolve");
}

TEST_F(AlertStoreDisk, FailedWritesLeaveCacheAndSummaryUnchanged) {
    const auto path = dir / (base + ".jsonl");
    {
        AlertStore store(dir.string());
        ASSERT_TRUE(store.append({{"uid","u"},{"pipeline","A"},{"type","old"}}));
        fs::rename(path, dir / "saved");
        fs::create_directory(path);
        EXPECT_FALSE(store.patchExisting("u", {{"type","lost"}}));
        EXPECT_FALSE(store.append({{"uid","lost"},{"pipeline","A"}}));
        EXPECT_EQ(store.storageHealth().at("ok"), false);
        EXPECT_EQ(store.storageHealth().at("errors"), 2);
        EXPECT_EQ(items(store).size(), 1u);
        EXPECT_EQ(items(store).at(0).at("type"), "old");
        EXPECT_EQ(store.recent().at("A").at("count24h"), 1);
        fs::remove(path);
        fs::rename(dir / "saved", path);
        std::ofstream(path, std::ios::app) << R"({"uid":"partial)";
        EXPECT_TRUE(store.append({{"uid","next"},{"pipeline","B"}}));
        EXPECT_EQ(store.storageHealth().at("ok"), true);
    }
    AlertStore reopened(dir.string());
    EXPECT_EQ(items(reopened).size(), 2u);
    EXPECT_EQ(reopened.recent().at("A").at("type"), "old");
    EXPECT_EQ(reopened.recent().at("B").at("count24h"), 1);
}

TEST_F(AlertStoreDisk, RollingCountsDeduplicateAndIgnoreExpiredRowsAfterRestart) {
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    auto verify = [](AlertStore& store) {
        auto recent = store.recent();
        ASSERT_EQ(recent.at("A").at("count24h"), 101);
        EXPECT_EQ(recent.at("B").at("count24h"), 500);
        EXPECT_EQ(recent.at("A").at("type"), "patched");
        EXPECT_LE(recent.at("A").at("countToday").get<int>(), 101);
        EXPECT_EQ(store.stats("").at("total"), 500);
    };
    {
        AlertStore store(dir.string());
        for (int i = 0; i < 601; ++i) {
            ASSERT_TRUE(store.append({{"uid",std::to_string(i)},{"pipeline",i<101?"A":"B"},
                                      {"ts",now-1000+i}}));
        }
        ASSERT_TRUE(store.append({{"uid","100"},{"pipeline","A"},{"type","patched"},{"ts",now-900}}));
        ASSERT_TRUE(store.append({{"uid","old"},{"pipeline","A"},{"ts",now-86400001}}));
        verify(store);
    }
    AlertStore reopened(dir.string());
    verify(reopened);
}

TEST_F(AlertStoreDisk, CompactionPreservesReferencedAndRecentStatuses) {
    std::ofstream(dir / (base + ".jsonl")) << R"({"uid":"active","ts":1})" << '\n';
    std::ofstream(dir / "alert_proc.json") << json{
        {"expired", {{"ts",1},{"proc","ack"}}},
        {"active", {{"ts",1},{"proc","resolve"}}},
        {"legacy", {{"proc","ack"}}}};
    AlertStore store(dir.string());
    json states;
    std::ifstream(dir / "alert_proc.json") >> states;
    EXPECT_FALSE(states.contains("expired"));
    EXPECT_TRUE(states.contains("legacy"));
    EXPECT_EQ(items(store).at(0).at("proc"), "resolve");
}

TEST_F(AlertStoreDisk, ReplaysSparsePatchesWithoutTimestampAcrossSlices) {
    std::ofstream(dir / (base + ".jsonl"))
        << R"({"uid":"s","ts":12,"pipeline":"p","alert":{"a":1,"b":2}})" << '\n';
    std::ofstream(dir / (base + ".1.jsonl"))
        << R"({"uid":"s","alert":{"a":3}})" << '\n';
    AlertStore store(dir.string());
    EXPECT_EQ(items(store).at(0).at("alert"), (json{{"a",3},{"b",2}}));
}

TEST_F(AlertStoreDisk, MaintenanceWhileRunningOnlyRemovesExpiredSlices) {
    AlertStore store(dir.string());
    ASSERT_TRUE(store.append({{"uid","live"},{"pipeline","A"}}));
    ASSERT_TRUE(store.setProc("live", "ack", "", "test"));
    std::ofstream(dir / "alerts-20000101.2.jsonl") << "{}";
    std::ofstream(dir / "alerts-20000101.jsonl.bak") << "backup";
    store.maintain();
    EXPECT_FALSE(fs::exists(dir / "alerts-20000101.2.jsonl"));
    EXPECT_TRUE(fs::exists(dir / "alerts-20000101.jsonl.bak"));
    EXPECT_EQ(items(store).at(0).at("proc"), "ack");
    EXPECT_EQ(store.recent().at("A").at("count24h"), 1);
}

TEST_F(AlertStoreDisk, DamagedStatusFileIsNotOverwrittenOnAcknowledgement) {
    std::ofstream(dir / "alert_proc.json") << "{broken";
    AlertStore store(dir.string());
    ASSERT_TRUE(store.append({{"uid","a"}}));
    EXPECT_FALSE(store.setProc("a","ack","","test"));
    EXPECT_EQ(store.storageHealth().at("ok"), false);
    std::string original;
    std::ifstream(dir / "alert_proc.json") >> original;
    EXPECT_EQ(original, "{broken");
}
