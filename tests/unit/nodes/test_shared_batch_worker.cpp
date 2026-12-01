// tests/unit/nodes/test_shared_batch_worker.cpp
// SharedBatchWorker 回归测试：并发请求合批、按请求拆分结果、超时返回、
// 异常传播、销毁唤醒与指标快照。
#include <gtest/gtest.h>

#include "infer/shared_batch_worker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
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

    const auto start = std::chrono::steady_clock::now();
    auto results = worker.submit({makeTestFrame(7)});
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();

    ASSERT_EQ(results.size(), 1u);
    ASSERT_TRUE(results[0]);
    EXPECT_EQ(results[0]->frame_id, 7);
    // 单个请求必须等到 wait_ms 窗口结束才被单独派发，但不能无限等待。
    EXPECT_GE(elapsed_ms, 20);
    EXPECT_LT(elapsed_ms, 3000);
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
    EXPECT_EQ(lines, 5u);
}
