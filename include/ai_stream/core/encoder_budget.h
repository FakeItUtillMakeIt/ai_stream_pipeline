#pragma once

#include <mutex>
#include <string>
#include <unordered_map>

namespace ai_stream {
namespace core {

/**
 * @brief 进程级硬件编码器会话预算。
 *
 * GeForce 等消费卡的 NVENC 并发会话有限。sink 在打开硬件编码器前先申请；
 * 申请失败时 sink 降级 libx264，不影响直播。v1 只做启动时静态准入，不做
 * 运行中抢占/迁移。
 */
class EncoderBudget {
public:
    static EncoderBudget& instance();

    // 为 pipeline 申请一个硬件编码会话；已持有则返回 true。
    bool acquire(const std::string& pipeline_id);
    void release(const std::string& pipeline_id);

    int hardwareInUse() const;
    int hardwareLimit() const;

    // 测试/进程重启清理；limit <= 0 表示不限制。
    void resetForTest(int limit);

private:
    EncoderBudget();

    mutable std::mutex mutex_;
    int limit_ = 12;
    std::unordered_map<std::string, bool> leases_;
};

} // namespace core
} // namespace ai_stream
