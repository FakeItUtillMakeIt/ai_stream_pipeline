// include/ai_stream/core/alert_store.h
#pragma once
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <mutex>
#include <nlohmann/json.hpp>

namespace ai_stream {
namespace core {

/**
 * @brief 告警历史存储
 *  - 由 report_sink 在告警发生时 append（按 uid upsert，含 snapshot/vlm 等完整字段）
 *  - 由 ApiServer 提供查询/确认接口
 *  - 事件追加到 <state>/alerts-YYYYMMDD[.N].jsonl，处理状态写入 <state>/alert_proc.json
 *  - 内存保留最近 cap 条用于快速检索
 */
class AlertStore {
public:
    static AlertStore& instance();
    // 独立状态目录可使用独立实例。同一目录只能有一个写入实例。
    explicit AlertStore(const std::string& state_dir) { init(state_dir); }

    // 统一 uid 生成：alert_id 非空用 pipeline#alert_id；否则用 pipeline#type#detect_ms
    // （detect_ms 在一次告警存续期稳定，occur/last/end 归并为一行，不同告警分开）
    static std::string makeUid(const std::string& pipeline, const std::string& alert_id,
                               int alert_type, int64_t detect_ms);

    // 设定状态目录并加载历史（幂等；HTTP 服务启动时调用）
    void init(const std::string& state_dir);

    // 追加/更新一条告警（record 需含 uid 或由本函数生成；proc 字段由确认接口维护）
    bool append(nlohmann::json record);

    // 低频维护线程调用。清理过期切片和对应处理状态。
    void maintain();
    nlohmann::json storageHealth();

    // 仅合并已存在记录（uid 不存在返回 false，不创建 stub）——
    // 用于事件片段等回填，避免 cap 逐出后产生无 pipeline/type 的残记录。
    bool patchExisting(const std::string& uid, const nlohmann::json& patch);

    // 查询：按 pipeline/type/proc/判决/时间范围/关键字过滤，返回 {total, items[]}（新→旧）
    nlohmann::json query(const std::string& pipeline, const std::string& type, const std::string& proc,
                         const std::string& decision, int64_t from_ms, int64_t to_ms,
                         const std::string& q, int limit, int offset, int& total_out);

    // 更新处理状态：proc ∈ new|ack|dismiss|resolve
    enum class ProcResult { Updated, NotFound, StorageError, Conflict };
    ProcResult updateProc(const std::string& uid, const std::string& proc, const std::string& note,
                          const std::string& by, const std::string& expected_proc = "");
    bool setProc(const std::string& uid, const std::string& proc, const std::string& note, const std::string& by);

    // 各处理状态计数：{new, ack, dismiss, resolve}
    nlohmann::json stats(const std::string& pipeline);

    // 历史区间统计：跨天 JSONL 聚合（from/to 毫秒，<=0 视为不限）
    nlohmann::json statsRange(int64_t from_ms, int64_t to_ms,
                              const std::string& pipeline, const std::string& type,
                              bool& truncated, size_t max_records = 200000);

    // 每管道最近一条告警摘要：{ pipeline: {ts,type,level,count24h,countToday} }
    nlohmann::json recent();

private:
    AlertStore() = default;
    void loadLocked();
    void trackRecentLocked(const std::string& uid, const nlohmann::json& row, int64_t cutoff);
    void compactProcLocked(const std::string& cutoff);
    void trimCacheLocked();
    bool writeProcLocked(const nlohmann::json& all);
    void storageFailureLocked(const char* operation);
    bool persistProcLocked(const std::string& uid, const nlohmann::json& status);
    bool upsertLocked(const std::string& uid, const nlohmann::json& patch, bool existing_only);
    std::string uidOf(const nlohmann::json& r);
    std::string todayStr() const;                 // 本地 YYYYMMDD
    std::string currentEventsFileLocked();        // 当天文件(必要时按量切片 .N)，必要时轮转
    std::string pruneOldLocked();                        // 删除超过保留天数的旧文件

    std::mutex m_;
    std::vector<nlohmann::json> recs_;          // 新→旧
    std::map<std::string, nlohmann::json> proc_;// uid -> {proc,note,by,ts}
    struct Summary {
        int64_t ts = 0;
        std::string pipeline, type, level;
    };
    std::unordered_map<std::string, Summary> window_;
    // 仅跟踪详情缓存和已处理告警实际所在的最新切片日期。
    std::unordered_map<std::string, std::string> last_file_day_;
    nlohmann::json recent_cache_;
    int64_t recent_at_ = 0;
    int64_t recent_until_ = 0;
    bool proc_read_failed_ = false;
    uint64_t storage_errors_ = 0;
    bool event_failed_ = false, proc_failed_ = false, cleanup_failed_ = false;
    std::string state_dir_, proc_path_;
    std::string cur_date_;                       // 当前写入的日期串
    int64_t cur_slice_ = 0;                      // 当天第几个切片
    bool inited_ = false;
    size_t cap_ = 500;                          // 内存保留条数
    long max_file_bytes_ = 50L * 1024 * 1024;    // 单文件上限(超出当天内切片)
    int load_days_ = 90;                          // 启动加载最近 N 天（与保留期一致；内存由 cap 兜底）
    int retention_days_ = 90;                    // 保留天数
};

// 跨天 JSONL 告警历史聚合（不依赖单例，便于单测）：
// 按 uid 去重、合并 alert_proc 状态，再按时间/pipeline/type 过滤统计。
nlohmann::json aggregateAlertHistory(
    const std::string& state_dir,
    const nlohmann::json& proc_status,   // uid -> {proc: "new|ack|dismiss|resolve"}
    int64_t from_ms, int64_t to_ms,
    const std::string& pipeline, const std::string& type,
    size_t max_records, bool& truncated);

} // namespace core
} // namespace ai_stream
