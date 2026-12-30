// tests/unit/nodes/test_shared_batch_worker.cpp
// SharedBatchWorker 回归测试：并发请求合批、按请求拆分结果、超时返回、
// 异常传播、销毁唤醒与指标快照。
#include <gtest/gtest.h>

#include "infer/shared_batch_worker.h"
#include "infer/shared_batch_worker_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

using FramePtr = std::shared_ptr<core::VideoFramePacket>;
using ResultPtr = std::shared_ptr<core::InferenceResultPacket>;
using Results = std::vector<ResultPtr>;

FramePtr makeTestFrame(int64_t frame_id) {
    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->frame_id = frame_id;
    frame->timestamp_ms = frame_id * 10;
    frame->stream_id = 1;
    return frame;
}

Results echoProcess(const std::vector<FramePtr>& frames) {
    Results out;
    out.reserve(frames.size());
    for (const auto& frame : frames) {
        auto result = std::make_shared<core::InferenceResultPacket>();
        result->frame_id = frame->frame_id;
        result->source_frame = frame;
        out.push_back(result);
    }
    return out;
}

bool waitUntil(const std::function<bool()>& pred, int timeout_ms = 3000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return pred();
}

size_t countOccurrences(const std::string& haystack, const std::string& needle) {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

// 临时设置环境变量，析构时恢复原值，避免污染同进程内其他测试。
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        const char* old = std::getenv(name);
        if (old) {
            had_value_ = true;
            old_value_ = old;
        }
        if (value) {
            ::setenv(name_.c_str(), value, 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }

    ~ScopedEnv() {
        if (had_value_) {
            ::setenv(name_.c_str(), old_value_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    std::string old_value_;
    bool had_value_ = false;
};

// 让所有线程在同一时刻提交，避免线程启动抖动导致偶发只看到 1 个请求。
class StartGate {
public:
    explicit StartGate(int count) : remaining_(count) {}

    void arriveAndWait() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (--remaining_ == 0) {
            released_ = true;
            cv_.notify_all();
            return;
        }
        cv_.wait(lock, [this] { return released_; });
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    int remaining_;
    bool released_ = false;
};

} // namespace

TEST(SharedBatchWorkerTest, BatchesConcurrentRequests) {
    std::mutex mu;
    int max_seen = 0;
    SharedBatchWorker worker("test", 8, 50,
        [&](const std::vector<FramePtr>& frames) {
            std::lock_guard<std::mutex> lock(mu);
            max_seen = std::max(max_seen, static_cast<int>(frames.size()));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return echoProcess(frames);
        });

    constexpr int kRequests = 8;
    StartGate gate(kRequests);
    std::vector<std::thread> threads;
    std::vector<Results> results(kRequests);
    for (int i = 0; i < kRequests; ++i) {
        threads.emplace_back([&, i] {
            gate.arriveAndWait();
            results[i] = worker.submit({makeTestFrame(i)});
        });
    }
    for (auto& thread : threads) thread.join();

    EXPECT_GE(max_seen, 2);
    for (int i = 0; i < kRequests; ++i) {
        ASSERT_EQ(results[i].size(), 1u) << "request " << i;
        ASSERT_TRUE(results[i][0]);
        EXPECT_EQ(results[i][0]->frame_id, i);
        ASSERT_TRUE(results[i][0]->source_frame);
        EXPECT_EQ(results[i][0]->source_frame->frame_id, i);
    }
}

TEST(SharedBatchWorkerTest, RespectsMaxBatch) {
    std::mutex mu;
    std::vector<size_t> batch_sizes;
    SharedBatchWorker worker("max", 4, 30,
        [&](const std::vector<FramePtr>& frames) {
            {
                std::lock_guard<std::mutex> lock(mu);
                batch_sizes.push_back(frames.size());
            }
            return echoProcess(frames);
        });

    constexpr int kRequests = 8;
    StartGate gate(kRequests);
    std::vector<std::thread> threads;
    std::vector<Results> results(kRequests);
    for (int i = 0; i < kRequests; ++i) {
        threads.emplace_back([&, i] {
            gate.arriveAndWait();
            results[i] = worker.submit({makeTestFrame(i)});
        });
    }
    for (auto& thread : threads) thread.join();

    std::lock_guard<std::mutex> lock(mu);
    ASSERT_GE(batch_sizes.size(), 2u);
    size_t total_frames = 0;
    for (size_t size : batch_sizes) {
        EXPECT_LE(size, 4u);
        EXPECT_GE(size, 1u);
        total_frames += size;
    }
    EXPECT_EQ(total_frames, 8u);

    for (int i = 0; i < kRequests; ++i) {
        ASSERT_EQ(results[i].size(), 1u);
        EXPECT_EQ(results[i][0]->frame_id, i);
    }
}

TEST(SharedBatchWorkerTest, TimeoutReturnsSingle) {
    SharedBatchWorker worker("timeout", 4, 30, echoProcess);
    // 4 个活跃客户端时动态等待窗口为 20ms。
    for (int i = 0; i < 4; ++i) worker.addClient();

    const auto start = std::chrono::steady_clock::now();
    auto results = worker.submit({makeTestFrame(7)});
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();

    ASSERT_EQ(results.size(), 1u);
    ASSERT_TRUE(results[0]);
    EXPECT_EQ(results[0]->frame_id, 7);
    // 单个请求必须等到动态 wait 窗口结束才被单独派发，但不能无限等待。
    EXPECT_GE(elapsed_ms, 15);
    EXPECT_LT(elapsed_ms, 3000);
    for (int i = 0; i < 4; ++i) worker.removeClient();
}

TEST(SharedBatchWorkerTest, ProcessExceptionFailsSubmit) {
    SharedBatchWorker worker("boom", 1, 0,
        [](const std::vector<FramePtr>&) -> Results {
            throw std::runtime_error("infer exploded");
        });

    try {
        worker.submit({makeTestFrame(1)});
        FAIL() << "submit should throw when process_fn throws";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("infer exploded"), std::string::npos);
    }
}

TEST(SharedBatchWorkerTest, DestroyWakesPendingRequests) {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool released = false;
    std::atomic<bool> process_started{false};

    auto worker = std::make_unique<SharedBatchWorker>("destroy", 1, 1000,
        [&](const std::vector<FramePtr>& frames) {
            process_started.store(true);
            std::unique_lock<std::mutex> lock(gate_mu);
            gate_cv.wait(lock, [&] { return released; });
            return echoProcess(frames);
        });

    std::exception_ptr first_error;
    std::exception_ptr pending_error;
    Results first_results;

    std::thread first([&] {
        try {
            first_results = worker->submit({makeTestFrame(1)});
        } catch (...) {
            first_error = std::current_exception();
        }
    });
    ASSERT_TRUE(waitUntil([&] { return process_started.load(); }));

    std::thread pending([&] {
        try {
            worker->submit({makeTestFrame(2)});
        } catch (...) {
            pending_error = std::current_exception();
        }
    });
    ASSERT_TRUE(waitUntil([&] {
        return worker->snapshot().value("queue_depth", 0ULL) >= 1;
    }));

    std::thread destroyer([&] { worker.reset(); });

    // 销毁时必须立刻唤醒队列中的请求，而不是等 5 秒 submit 超时。
    pending.join();
    ASSERT_NE(pending_error, nullptr);
    bool pending_was_runtime_error = false;
    try {
        std::rethrow_exception(pending_error);
    } catch (const std::runtime_error&) {
        pending_was_runtime_error = true;
    } catch (...) {
    }
    EXPECT_TRUE(pending_was_runtime_error);

    {
        std::lock_guard<std::mutex> lock(gate_mu);
        released = true;
    }
    gate_cv.notify_all();

    destroyer.join();
    first.join();

    EXPECT_EQ(first_error, nullptr);
    ASSERT_EQ(first_results.size(), 1u);
    EXPECT_EQ(first_results[0]->frame_id, 1);
}

TEST(SharedBatchWorkerTest, SnapshotReportsAverages) {
    SharedBatchWorker worker("snap-model", 2, 5, echoProcess);

    auto results = worker.submit({makeTestFrame(11), makeTestFrame(12)});
    ASSERT_EQ(results.size(), 2u);

    auto snap = worker.snapshot();
    EXPECT_EQ(snap.value("label", std::string()), "snap-model");
    EXPECT_EQ(snap.value("max_batch", 0), 2);
    EXPECT_EQ(snap.value("wait_ms", -1), 5);
    EXPECT_EQ(snap.value("queue_depth", 1ULL), 0ULL);
    EXPECT_EQ(snap.value("batches", 0ULL), 1ULL);
    EXPECT_EQ(snap.value("frames", 0ULL), 2ULL);
    EXPECT_DOUBLE_EQ(snap.value("avg_batch", 0.0), 2.0);
    EXPECT_EQ(snap.at("recent_batches"), 1);
    EXPECT_EQ(snap.at("recent_avg_batch"), 2);
    EXPECT_EQ(snap.at("recent_p95_wait_ms"), snap.at("avg_wait_ms"));
    EXPECT_EQ(snap.at("recent_p95_infer_ms"), snap.at("avg_infer_ms"));
    EXPECT_EQ(snap.at("failed_batches"), 0);
    EXPECT_GE(snap.value("avg_wait_ms", -1.0), 0.0);
    EXPECT_GE(snap.value("avg_infer_ms", -1.0), 0.0);
}

TEST(SharedBatchWorkerTest, MissingResultsBecomeEmptyPerRequest) {
    SharedBatchWorker worker("short", 2, 200,
        [](const std::vector<FramePtr>& frames) {
            Results out;
            if (!frames.empty()) {
                auto result = std::make_shared<core::InferenceResultPacket>();
                result->frame_id = frames.front()->frame_id;
                result->source_frame = frames.front();
                out.push_back(result);
            }
            return out;
        });

    StartGate gate(2);
    Results first;
    Results second;
    std::thread a([&] {
        gate.arriveAndWait();
        first = worker.submit({makeTestFrame(1)});
    });
    std::thread b([&] {
        gate.arriveAndWait();
        second = worker.submit({makeTestFrame(2)});
    });
    a.join();
    b.join();

    // process 只返回了 1 个结果：收到结果的请求保留数据，另一个请求得到空结果。
    EXPECT_EQ(first.size() + second.size(), 1u);
    EXPECT_TRUE(first.empty() || second.empty());
}

TEST(SharedBatchWorkerTest, RejectsInvalidArguments) {
    SharedBatchWorker worker("validate", 2, 0, echoProcess);

    EXPECT_THROW(worker.submit({}), std::invalid_argument);
    EXPECT_THROW(
        worker.submit({makeTestFrame(1), makeTestFrame(2), makeTestFrame(3)}),
        std::invalid_argument);

    EXPECT_THROW((SharedBatchWorker("bad", 0, 10, echoProcess)), std::invalid_argument);
    EXPECT_THROW((SharedBatchWorker("bad", 2, -1, echoProcess)), std::invalid_argument);
    EXPECT_THROW((SharedBatchWorker("bad", 2, 10, BatchProcessFn{})), std::invalid_argument);
}

TEST(SharedBatchWorkerTest, DynamicSettingsFollowActiveClients) {
    SharedBatchWorker worker("dynamic", 8, 25, echoProcess);

    EXPECT_EQ(worker.activeClients(), 0);
    EXPECT_EQ(worker.effectiveWaitMs(), 5);
    EXPECT_EQ(worker.effectiveMaxBatch(), 2);

    worker.addClient();
    EXPECT_EQ(worker.effectiveWaitMs(), 0);
    worker.addClient();
    EXPECT_EQ(worker.activeClients(), 2);
    EXPECT_EQ(worker.effectiveWaitMs(), 5);
    EXPECT_EQ(worker.effectiveMaxBatch(), 2);

    worker.addClient();
    worker.addClient();
    EXPECT_EQ(worker.activeClients(), 4);
    EXPECT_EQ(worker.effectiveWaitMs(), 20);
    EXPECT_EQ(worker.effectiveMaxBatch(), 4);

    for (int i = 0; i < 4; ++i) worker.addClient();
    EXPECT_EQ(worker.activeClients(), 8);
    EXPECT_EQ(worker.effectiveWaitMs(), 25);
    EXPECT_EQ(worker.effectiveMaxBatch(), 8);

    for (int i = 0; i < 8; ++i) worker.removeClient();
    EXPECT_EQ(worker.activeClients(), 0);
    EXPECT_EQ(worker.capacityFps(), 0.0);
}

TEST(SharedBatchWorkerTest, PartialBatchesShortenWaitAndFullBatchesRestoreIt) {
    SharedBatchWorker worker("adaptive", 8, 25, echoProcess);
    for (int i = 0; i < 8; ++i) worker.addClient();
    for (int i = 0; i < 4; ++i) worker.submit({makeTestFrame(i)});
    EXPECT_EQ(worker.effectiveWaitMs(), 5);
    EXPECT_EQ(worker.snapshot().value("effective_wait_ms", -1), 5);
    const std::vector<FramePtr> full(8, makeTestFrame(5));
    for (int i = 0; i < 24; ++i) worker.submit(full);
    EXPECT_EQ(worker.effectiveWaitMs(), 25);
    for (int i = 0; i < 30; ++i) worker.submit({makeTestFrame(i)});
    EXPECT_EQ(worker.effectiveWaitMs(), 5);
    for (int i = 0; i < 8; ++i) worker.removeClient();
    for (int i = 0; i < 8; ++i) worker.addClient();
    EXPECT_EQ(worker.effectiveWaitMs(), 25);
}

TEST(SharedBatchWorkerTest, AdaptiveWaitHonorsExplicitShortWindow) {
    SharedBatchWorker worker("short-window", 4, 2, echoProcess);
    for (int i = 0; i < 4; ++i) worker.addClient();
    for (int i = 0; i < 5; ++i) worker.submit({makeTestFrame(i)});
    EXPECT_EQ(worker.effectiveWaitMs(), 2);
}

TEST(SharedBatchWorkerTest, QueueTimeConsumesBatchWindow) {
    using Clock = std::chrono::steady_clock;
    std::promise<void> entered, release;
    auto gate = release.get_future();
    Clock::time_point first_done, second_started;
    SharedBatchWorker worker("backlog", 8, 25, [&](const auto& frames) {
        if (frames.front()->frame_id == 1) {
            entered.set_value();
            gate.wait_for(std::chrono::seconds(2));
            first_done = Clock::now();
        } else {
            second_started = Clock::now();
        }
        return echoProcess(frames);
    });
    for (int i = 0; i < 8; ++i) worker.addClient();
    auto first = std::async(std::launch::async, [&] {
        return worker.submit(std::vector<FramePtr>(8, makeTestFrame(1)));
    });
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(1)), std::future_status::ready);
    auto second = std::async(std::launch::async, [&] {
        return worker.submit({makeTestFrame(2)});
    });
    ASSERT_TRUE(waitUntil([&] { return worker.snapshot().value("queue_depth", 0) == 1; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    release.set_value();
    EXPECT_EQ(first.get().size(), 8u);
    ASSERT_EQ(second.get().size(), 1u);
    // 两个时刻均由同一工作线程记录，避免把提交线程的唤醒延迟算入间隔。
    EXPECT_LT(second_started - first_done, std::chrono::milliseconds(20));
}

TEST(SharedBatchWorkerTest, PrometheusUsesModelLabel) {
    SharedBatchWorker worker("yolov8n", 4, 0, echoProcess);
    worker.submit({makeTestFrame(1), makeTestFrame(2)});

    const std::string text = worker.formatPrometheus();
    const std::string label = "model=\"yolov8n\"";

    // worker 只输出样本行；HELP/TYPE 元数据由 pool 统一输出一次，
    // 否则多 worker 汇总后会出现重复的 HELP/TYPE，导致 Prometheus scrape 失败。
    EXPECT_EQ(text.find("# HELP"), std::string::npos);
    EXPECT_EQ(text.find("# TYPE"), std::string::npos);
    EXPECT_NE(text.find("ai_stream_batch_worker_frames_total{" + label + "} 2"),
              std::string::npos);
    EXPECT_NE(text.find("ai_stream_batch_worker_batches_total{" + label + "} 1"),
              std::string::npos);
    EXPECT_NE(text.find("ai_stream_batch_worker_avg_batch{" + label + "}"),
              std::string::npos);
    EXPECT_NE(text.find("ai_stream_batch_worker_avg_wait_ms{" + label + "}"),
              std::string::npos);
    EXPECT_NE(text.find("ai_stream_batch_worker_avg_infer_ms{" + label + "}"),
              std::string::npos);

    // 只有 5 条样本行，且每行都以指标名开头。
    size_t lines = 0;
    std::istringstream stream(text);
    std::string line;
    while (std::getline(stream, line)) {
        ASSERT_FALSE(line.empty());
        EXPECT_EQ(line.rfind("ai_stream_batch_worker_", 0), 0u) << line;
        ++lines;
    }
    EXPECT_EQ(lines, 8u);
    EXPECT_NE(text.find("ai_stream_batch_worker_recent_p95_wait_ms{" + label + "}"), std::string::npos);
    EXPECT_NE(text.find("ai_stream_batch_worker_recent_p95_infer_ms{" + label + "}"), std::string::npos);
    EXPECT_NE(text.find("ai_stream_batch_worker_failed_batches_total{" + label + "} 0"), std::string::npos);
}

// ============================================================
// SharedBatchWorkerPool
// ============================================================

TEST(SharedBatchWorkerPoolTest, SameSpecSharesKeyAndDifferentSpecDoesNot) {
    SharedBatchWorkerSpec a;
    a.model_path = "/models/a.engine";
    a.input_width = 640;
    a.input_height = 640;
    a.max_batch = 8;
    a.class_names = {"person", "helmet"};

    SharedBatchWorkerSpec b = a;
    EXPECT_EQ(a.key(), b.key());

    b.precision = "fp32";
    EXPECT_NE(a.key(), b.key());

    b = a;
    b.class_names = {"person"};
    EXPECT_NE(a.key(), b.key());

    b = a;
    b.input_nv12 = true;
    EXPECT_NE(a.key(), b.key());

    b = a;
    b.confidence = 0.4f;
    EXPECT_NE(a.key(), b.key());
}

TEST(SharedBatchWorkerPoolTest, KeyCoversEverySpecField) {
    SharedBatchWorkerSpec base;
    base.model_path = "/models/a.engine";
    base.precision = "fp16";
    base.input_width = 640;
    base.input_height = 640;
    base.device_id = 0;
    base.max_batch = 8;
    base.backend = 1;
    base.input_nv12 = false;
    base.class_names = {"person", "helmet"};
    base.confidence = 0.25f;

    const std::string expected = base.key();
    const auto changed = [&](auto mutate) {
        SharedBatchWorkerSpec spec = base;
        mutate(spec);
        return spec.key() != expected;
    };

    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.model_path = "/models/b.engine"; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.precision = "fp32"; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.input_width = 1280; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.input_height = 1280; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.device_id = 1; }));
    // max_batch 不进入 key：同模型不同批次上限仍复用同一份引擎，实际批次在 acquire 内收敛。
    EXPECT_FALSE(changed([](SharedBatchWorkerSpec& s) { s.max_batch = 4; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.backend = 2; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.input_nv12 = true; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.class_names.push_back("vest"); }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.confidence = 0.5f; }));
    EXPECT_TRUE(changed([](SharedBatchWorkerSpec& s) { s.class_thresholds["person"] = 0.4f; }));
}

TEST(SharedBatchWorkerPoolTest, PerClassThresholdsSeparateWorkersRegardlessOfConfigOrder) {
    SharedBatchWorkerSpec a, b;
    a.class_names = b.class_names = {"person", "helmet"};
    a.class_thresholds = {{"person", 0.35f}, {"helmet", 0.6f}};
    b.class_thresholds = {{"helmet", 0.6f}, {"person", 0.35f}};
    EXPECT_EQ(a.key(), b.key());
    EXPECT_EQ(detail::workerLabel(a), detail::workerLabel(b));
    b.class_thresholds["helmet"] = 0.6000001f;
    EXPECT_NE(a.key(), b.key());
    EXPECT_NE(detail::workerLabel(a), detail::workerLabel(b));
}

TEST(SharedBatchWorkerPoolTest, PrometheusMetadataEmittedOnceWithoutWorkers) {
    auto& pool = SharedBatchWorkerPool::instance();
    pool.reset();

    const nlohmann::json snapshot = pool.snapshot();
    ASSERT_TRUE(snapshot.is_array());
    EXPECT_TRUE(snapshot.empty());

    const std::string text = pool.formatPrometheus();
    for (const char* metric : {
             "ai_stream_batch_worker_frames_total",
             "ai_stream_batch_worker_batches_total",
             "ai_stream_batch_worker_avg_batch",
             "ai_stream_batch_worker_avg_wait_ms",
             "ai_stream_batch_worker_avg_infer_ms",
             "ai_stream_batch_worker_recent_p95_wait_ms",
             "ai_stream_batch_worker_recent_p95_infer_ms",
             "ai_stream_batch_worker_failed_batches_total",
         }) {
        const std::string name(metric);
        EXPECT_EQ(countOccurrences(text, "# HELP " + name + " "), 1u) << name;
        EXPECT_EQ(countOccurrences(text, "# TYPE " + name + " "), 1u) << name;
    }
}

TEST(SharedBatchWorkerPoolTest, AcquireReturnsNullWhenBackendCannotBatch) {
    auto& pool = SharedBatchWorkerPool::instance();
    pool.reset();

    // 有效路径 + AUTO 后端：CPU 构建会落到 mock 模式，最大 batch 为 1，
    // acquire 必须返回 nullptr，且失败结果不能进入 pool 缓存。
    const std::string path = testing::TempDir() + "/shared_batch_pool_probe.engine";
    {
        std::ofstream out(path, std::ios::binary);
        out << "not a real engine";
    }

    SharedBatchWorkerSpec spec;
    spec.model_path = path;
    spec.max_batch = 8;
    spec.backend = 0;  // hal::DetectionBackend::AUTO

    EXPECT_EQ(pool.acquire(spec), nullptr);
    EXPECT_EQ(pool.acquire(spec), nullptr);
    EXPECT_TRUE(pool.snapshot().empty());

    std::remove(path.c_str());
    pool.reset();
}

TEST(SharedBatchWorkerPoolTest, EnvOverridesWaitAndClampsMaxBatch) {
    {
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", nullptr);
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 25);
    }
    {
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", "5");
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 5);
    }
    {
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", "0");
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 0);
    }
    {
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", "200");
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 200);
    }
    {
        // 必须小于 submit 超时：超过上限的配置 clamp 到 200，而不是透传。
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", "999");
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 200);
    }
    {
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", "999999");
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 200);
    }
    {
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", "-3");
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 25);
    }
    {
        ScopedEnv wait("AI_STREAM_BATCH_WAIT_MS", "not-a-number");
        EXPECT_EQ(sharedBatchWaitMsFromEnv(), 25);
    }

    {
        ScopedEnv max("AI_STREAM_BATCH_MAX", nullptr);
        EXPECT_EQ(resolveSharedBatchMax(8), 8);
        EXPECT_EQ(resolveSharedBatchMax(0), 1);
        EXPECT_EQ(resolveSharedBatchMax(100), 32);
    }
    {
        ScopedEnv max("AI_STREAM_BATCH_MAX", "16");
        EXPECT_EQ(resolveSharedBatchMax(4), 16);
    }
    {
        ScopedEnv max("AI_STREAM_BATCH_MAX", "64");
        EXPECT_EQ(resolveSharedBatchMax(8), 32);
    }
    {
        ScopedEnv max("AI_STREAM_BATCH_MAX", "0");
        EXPECT_EQ(resolveSharedBatchMax(8), 1);
    }
}

TEST(SharedBatchWorkerPoolTest, WorkerLabelDisambiguatesSameModelConfig) {
    SharedBatchWorkerSpec a;
    a.model_path = "/models/a.engine";
    a.precision = "fp16";
    a.class_names = {"person", "helmet"};

    SharedBatchWorkerSpec b = a;
    b.confidence = 0.4f;

    EXPECT_EQ(detail::workerLabel(a), detail::workerLabel(a));
    EXPECT_NE(detail::workerLabel(a), detail::workerLabel(b));
    EXPECT_EQ(detail::workerLabel(a).rfind(a.model_path + "#", 0), 0u);
    EXPECT_EQ(detail::workerLabel(b).rfind(b.model_path + "#", 0), 0u);
}

TEST(SharedBatchWorkerTest, TimedOutQueuedRequestIsRemovedBeforeDispatch) {
    std::promise<void> entered, release;
    auto gate = release.get_future();
    std::vector<int64_t> processed;
    SharedBatchWorker worker("expiry", 1, 0, [&](const auto& frames) {
        processed.push_back(frames.front()->frame_id);
        if (frames.front()->frame_id == 1) {
            entered.set_value();
            gate.wait_for(std::chrono::seconds(10));
        }
        return echoProcess(frames);
    });
    auto first = std::async(std::launch::async, [&] {
        return worker.submit({makeTestFrame(1)});
    });
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_THROW(worker.submit({makeTestFrame(2)}), std::runtime_error);
    EXPECT_EQ(worker.snapshot().at("queue_depth").get<size_t>(), 0u);
    EXPECT_THROW(first.get(), std::runtime_error);
    release.set_value();
    ASSERT_EQ(worker.submit({makeTestFrame(3)}).size(), 1u);
    EXPECT_EQ(processed, (std::vector<int64_t>{1, 3}));
    EXPECT_EQ(worker.snapshot().at("frames").get<int>(), 2);
}

TEST(SharedBatchWorkerTest, SchedulingCapacityExcludesIdleTimeAndFailedCalls) {
    bool fail = false;
    SharedBatchWorker worker("budget", 1, 0, [&](const std::vector<FramePtr>& frames) {
        if (fail) throw std::runtime_error("backend unavailable");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        return echoProcess(frames);
    });
    worker.addClient();
    EXPECT_DOUBLE_EQ(worker.schedulingCapacityFps(), 0);
    worker.submit({makeTestFrame(1)});
    const double capacity = worker.schedulingCapacityFps();
    EXPECT_GT(capacity, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(220));
    EXPECT_GT(capacity, worker.capacityFps());
    fail = true;
    EXPECT_THROW(worker.submit({makeTestFrame(2)}), std::runtime_error);
    EXPECT_DOUBLE_EQ(worker.schedulingCapacityFps(), capacity);
    worker.removeClient();
    worker.addClient();
    EXPECT_DOUBLE_EQ(worker.schedulingCapacityFps(), 0);
    worker.removeClient();
}
