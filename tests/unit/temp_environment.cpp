#include <gtest/gtest.h>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

namespace {

// CTest 会并行启动多个进程，CPU/CUDA 构建也可能共用同一 TMPDIR。
// 为每个进程单独分配目录，使录像、截图和模型测试可以安全地使用固定文件名。
class TempEnvironment final : public testing::Environment {
public:
    void SetUp() override {
        if (const char* tmp = std::getenv("TMPDIR")) previous_ = tmp;
        std::string pattern = (std::filesystem::temp_directory_path() / "ai-stream-XXXXXX").string();
        ASSERT_NE(mkdtemp(pattern.data()), nullptr);
        dir_ = pattern;
        ASSERT_EQ(setenv("TMPDIR", dir_.c_str(), 1), 0);
    }

    void TearDown() override {
        if (dir_.empty()) return;
        if (previous_) EXPECT_EQ(setenv("TMPDIR", previous_->c_str(), 1), 0);
        else EXPECT_EQ(unsetenv("TMPDIR"), 0);
        std::filesystem::remove_all(dir_);
        dir_.clear();
        previous_.reset();
    }

private:
    std::filesystem::path dir_;
    std::optional<std::string> previous_;
};

auto* const temp_environment = testing::AddGlobalTestEnvironment(new TempEnvironment);

} // namespace
