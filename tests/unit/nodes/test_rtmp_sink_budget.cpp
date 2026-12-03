#include <gtest/gtest.h>
#include "sink/rtmp_sink.h"
#include "ai_stream/core/encoder_budget.h"
#include "ai_stream/core/pipeline.h"
#include "ai_stream/core/packet.h"
#include <chrono>
#include <memory>
#include <thread>

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {
bool fallbackHas(const std::string& id) {
    auto s = core::EncoderBudget::instance().snapshotJson();
    for (const auto& v : s["fallback_pipelines"]) if (v == id) return true;
    return false;
}
void waitMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
} // namespace

// init 失败路径：降级记录后编码器初始化失败，必须立即清掉 fallback，
// 不能留给下一次（可能主动配置 libx264 的）运行误标“软编·降级”。
// 注意：acquire/recordFallback 对空 pipeline id 是 no-op，必须挂真实 Pipeline。
TEST(RtmpSinkBudget, InitFailureClearsFallback) {
    auto& b = core::EncoderBudget::instance();
    b.resetForTest(1);
    ASSERT_TRUE(b.acquire("other"));   // 占满预算，迫使 sink 降级

    auto pipe = std::make_shared<core::Pipeline>("fb_pipe_init");
    RTMPSinkNode sink;
    sink.setPipeline(pipe);
    nlohmann::json params = {
        {"output_url", "rtmp://127.0.0.1:1/budget_test"},  // 端口 1 拒绝连接，init 必失败
        {"output_width", 64}, {"output_height", 64},
        {"encoder", "auto"},                             // 显式走硬件申请路径
    };
    ASSERT_TRUE(sink.configure("fb_sink", params));
    sink.start();   // onStartup → initEncoder：acquire 失败 → recordFallback → init 失败
    waitMs(300);
    EXPECT_FALSE(fallbackHas("fb_pipe_init")) << "init 失败后 fallback 记录泄漏";
    sink.stop();
    b.release("other");
    b.resetForTest(12);
}

// 停止路径：运行中的降级 sink（无硬件租约）收到 STREAM_END/stop 时，
// closeEncoder 必须无条件 release，清掉 fallback 记录。
TEST(RtmpSinkBudget, StreamEndClearsFallbackWithoutLease) {
    auto& b = core::EncoderBudget::instance();
    b.resetForTest(2);
    auto pipe = std::make_shared<core::Pipeline>("fb_pipe_stop");
    // 模拟此前降级：记录 fallback 但无租约（真实降级 sink 的状态）
    b.recordFallback("fb_pipe_stop");
    ASSERT_TRUE(fallbackHas("fb_pipe_stop"));

    RTMPSinkNode sink;
    sink.setPipeline(pipe);
    nlohmann::json params = {
        {"output_url", "rtmp://127.0.0.1:1/budget_test2"},
        {"encoder", "auto"},
    };
    // 不设 output_size → onStartup 延迟初始化，不触网即可 running
    ASSERT_TRUE(sink.configure("fb_sink2", params));
    ASSERT_TRUE(sink.start());

    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    sink.pushData(end);
    waitMs(300);
    sink.stop();
    EXPECT_FALSE(fallbackHas("fb_pipe_stop"))
        << "停止后 fallback 记录泄漏（closeEncoder 只在有租约时 release）";
    b.resetForTest(12);
}
