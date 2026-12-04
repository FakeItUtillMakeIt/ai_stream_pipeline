#include <gtest/gtest.h>
#include "ai_stream/core/alert_store.h"
#include <filesystem>

using namespace ai_stream;

namespace {
std::string tmpState(const std::string& name) {
    auto d = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(d);
    std::filesystem::create_directories(d);
    return d.string();
}
} // namespace

// 回填只允许合并已存在记录：uid 不存在时不得创建 stub（cap 逐出后回填场景）。
TEST(AlertStorePatch, UnknownUidDoesNotCreateStub) {
    core::AlertStore::instance().init(tmpState("alert_patch_a"));
    nlohmann::json patch = {{"event_clip", "x.mp4"}, {"ts", 123}};
    EXPECT_FALSE(core::AlertStore::instance().patchExisting("nope#1", patch));
    int total = 0;
    auto q = core::AlertStore::instance().query("", "", "", "", 0, 0, "", 10, 0, total);
    EXPECT_EQ(total, 0);
}

TEST(AlertStorePatch, KnownUidMergesAndKeepsFields) {
    core::AlertStore::instance().init(tmpState("alert_patch_b"));
    nlohmann::json rec = {{"uid", "p#1"}, {"pipeline", "p"}, {"type", "person_intrusion"}, {"ts", 100}};
    core::AlertStore::instance().append(rec);
    EXPECT_TRUE(core::AlertStore::instance().patchExisting("p#1", {{"event_clip", "c.mp4"}}));
    int total = 0;
    auto q = core::AlertStore::instance().query("", "", "", "", 0, 0, "", 10, 0, total);
    ASSERT_EQ(total, 1);
    EXPECT_EQ(q["items"][0]["pipeline"], "p");
    EXPECT_EQ(q["items"][0]["type"], "person_intrusion");
    EXPECT_EQ(q["items"][0]["event_clip"], "c.mp4");
    EXPECT_EQ(q["items"][0]["ts"], 100);   // 回填不覆盖原 ts
}
