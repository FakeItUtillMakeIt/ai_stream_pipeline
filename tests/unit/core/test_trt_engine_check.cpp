#include <gtest/gtest.h>
#include "ai_stream/hal/trt_engine_check.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
std::string writeTemp(const std::string& name, const std::string& bytes) {
    auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream out(p, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    return p.string();
}
} // namespace

// 损坏/非 engine 内容必须校验失败并给出错误信息（TRT 构建反序列化失败；
// CPU 构建 stub 拒绝）。
TEST(TrtEngineCheck, RejectsGarbageFile) {
    const std::string path = writeTemp("trt_check_garbage.engine", std::string(64, '\xAB'));
    std::string err;
    EXPECT_FALSE(ai_stream::hal::checkTrtEngineFile(path, err));
    EXPECT_FALSE(err.empty());
    std::filesystem::remove(path);
}

TEST(TrtEngineCheck, RejectsMissingFile) {
    std::string err;
    EXPECT_FALSE(ai_stream::hal::checkTrtEngineFile("/nonexistent/x.engine", err));
    EXPECT_FALSE(err.empty());
}

#ifndef WITH_TENSORRT
// CPU-only 构建：stub 恒拒绝并明示 TensorRT 未启用（上传端点据此拒收 engine）。
TEST(TrtEngineCheck, StubReportsUnavailable) {
    std::string err;
    EXPECT_FALSE(ai_stream::hal::checkTrtEngineFile("/nonexistent.engine", err));
    EXPECT_NE(err.find("TensorRT"), std::string::npos);
}
#endif
