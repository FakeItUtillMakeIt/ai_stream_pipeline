#include <gtest/gtest.h>
#include "nodes/report/report_sink_node.h"
#include "ai_stream/core/alert_store.h"
#include "3rd_party/httplib/httplib.h"
#include <fstream>
#include <optional>

using namespace ai_stream;
using namespace ai_stream::nodes;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {
class ReportDelivery : public testing::Test {
protected:
    httplib::Server server;
    std::thread listener;
    ReportConfig config;
    fs::path root;
    std::optional<std::string> previous;
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::string> ids;
    std::atomic<int> first{503};
    bool hold = false;

    void SetUp() override {
        if (auto* dir = std::getenv("AI_STREAM_STATE_DIR")) previous = dir;
        root = fs::temp_directory_path() / "delivery";
        ASSERT_EQ(setenv("AI_STREAM_STATE_DIR", root.c_str(), 1), 0);
        server.Post("/events", [&](const auto& req, auto& res) {
            std::unique_lock<std::mutex> lock(mutex);
            ids.push_back(req.get_header_value("X-AI-Stream-Delivery"));
            res.status = ids.size() == 1 ? first.load() : 200;
            changed.notify_all();
            changed.wait_for(lock, 3s, [&] { return !hold; });
        });
        const auto port = server.bind_to_any_port("127.0.0.1");
        ASSERT_GT(port, 0);
        config.url = "http://127.0.0.1:" + std::to_string(port) + "/events";
        config.api_key = "test-credential";
        config.attach_image = false;
        listener = std::thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
    }

    bool received(size_t n) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, 4s, [&] { return ids.size() >= n; });
    }

    std::vector<fs::path> pending() {
        std::vector<fs::path> files;
        for (const auto& entry : fs::recursive_directory_iterator(root / "report_outbox"))
            if (entry.path().extension() == ".json") files.push_back(entry.path());
        return files;
    }

    void TearDown() override {
        server.stop();
        if (listener.joinable()) listener.join();
        if (previous) setenv("AI_STREAM_STATE_DIR", previous->c_str(), 1);
        else unsetenv("AI_STREAM_STATE_DIR");
    }
};

TEST_F(ReportDelivery, RetryUsesStableIdAndRemovesDeliveredBody) {
    ReportOutbox box;
    ASSERT_TRUE(box.start(config, "p", "node"));
    ASSERT_TRUE(box.enqueue(R"({"event":1})"));
    ASSERT_TRUE(received(2));
    box.stop();
    ASSERT_EQ(ids.size(), 2u);
    EXPECT_FALSE(ids[0].empty());
    EXPECT_EQ(ids[0], ids[1]);
    EXPECT_TRUE(pending().empty());
}

TEST_F(ReportDelivery, RestartReplaysOnlyMatchingDestination) {
    ReportOutbox box;
    ASSERT_TRUE(box.start(config, "p", "node"));
    ReportOutbox other;
    EXPECT_FALSE(other.start(config, "p", "node"));
    ASSERT_TRUE(box.enqueue(R"({"event":2})"));
    ASSERT_TRUE(received(1));
    box.stop();
    auto files = pending();
    ASSERT_EQ(files.size(), 1u);
    std::ifstream in(files[0]);
    std::string line;
    std::getline(in, line);
    EXPECT_EQ(line, R"({"event":2})");
    auto different = config;
    different.api_key = "new-credential";
    ASSERT_TRUE(other.start(different, "p", "node"));
    ASSERT_TRUE(box.start(config, "p", "node"));
    ASSERT_TRUE(received(2));
    box.stop();
    other.stop();
    EXPECT_EQ(ids[0], ids[1]);
    EXPECT_TRUE(pending().empty());
}

TEST_F(ReportDelivery, PermanentFailureIsNotReplayed) {
    first = 400;
    ReportOutbox box;
    ASSERT_TRUE(box.start(config, "p", "node"));
    ASSERT_TRUE(box.enqueue(R"({"event":3})"));
    ASSERT_TRUE(received(1));
    box.stop();
    EXPECT_TRUE(pending().empty());
    EXPECT_EQ(ids.size(), 1u);
}

TEST_F(ReportDelivery, ZeroRetriesDoesNotKeepTransientFailures) {
    config.retries = 0;
    ReportOutbox box;
    ASSERT_TRUE(box.start(config, "p", "node"));
    ASSERT_TRUE(box.enqueue(R"({"event":4})"));
    box.drainReady();
    box.stop();
    EXPECT_TRUE(pending().empty());
    EXPECT_EQ(ids.size(), 1u);
}

TEST_F(ReportDelivery, RestartRemovesOnlyExpiredJobs) {
    ReportOutbox box;
    ASSERT_TRUE(box.start(config, "p", "node"));
    box.stop();
    const auto folder = fs::directory_iterator(root / "report_outbox")->path();
    auto expired = folder / "1000000000000-ABCxyz.json";
    auto other = folder / "untouched.json";
    std::ofstream(expired) << "{}";
    std::ofstream(other) << "{}";
    ASSERT_TRUE(box.start(config, "p", "node"));
    box.stop();
    EXPECT_FALSE(fs::exists(expired));
    EXPECT_TRUE(fs::exists(other));
    EXPECT_TRUE(ids.empty());
}

TEST_F(ReportDelivery, BlockedWebhookDoesNotDelayFollowingLocalRecord) {
    first = 200;
    { std::lock_guard<std::mutex> lock(mutex); hold = true; }
    auto& store = core::AlertStore::instance();
    store.init(root.string());
    ReportSinkNode node;
    node.setName("sink");
    node.setReportConfig(config);
    ASSERT_TRUE(node.start());
    auto emit = [&](const std::string& id) {
        auto packet = std::make_shared<core::InferenceResultPacket>();
        rules::AlertResult result;
        rules::AlertEvent event;
        event.alert_id = id;
        event.alert_type = rules::AlertType::PERSON_INTRUSION;
        event.status = rules::AlertStatus::ALERT_STATUS_OCCUR;
        result.alert_events.push_back(event);
        packet->alert_result.push_back(result);
        node.pushData(packet);
    };
    emit("one");
    ASSERT_TRUE(received(1));
    emit("two");
    for (int i = 0; i < 100 && store.stats("sink").at("total") != 2; ++i)
        std::this_thread::sleep_for(10ms);
    EXPECT_EQ(store.stats("sink").at("total"), 2);
    {
        std::lock_guard<std::mutex> lock(mutex);
        hold = false;
        changed.notify_all();
    }
    EXPECT_TRUE(received(2));
    node.stop();
}
} // namespace
