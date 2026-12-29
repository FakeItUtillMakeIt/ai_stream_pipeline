// tests/unit/nodes/test_detection_scheduler.cpp
// 检测节点时间门控回归：跳过推理时必须继续输出当前帧，并复用上一次检测结果，
// 保证下游 draw/sink 的帧率不因推理降频而下降。
#include <gtest/gtest.h>

#include "infer/detection_infer.h"
#include "infer/shared_batch_worker.h"
#include "ai_stream/core/inference_scheduler.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unistd.h>

#ifdef WITH_CUDA
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#endif

using namespace ai_stream;
using namespace ai_stream::nodes;

namespace {

class CollectNode : public core::Node {
public:
    CollectNode() : core::Node("collect") {}

    bool start() override {
        running_ = true;
        return true;
    }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        std::lock_guard<std::mutex> lock(mutex_);
        packets_.push_back(std::move(packet));
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return packets_.size();
    }
    std::shared_ptr<core::BasePacket> at(size_t i) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return i < packets_.size() ? packets_[i] : nullptr;
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<core::BasePacket>> packets_;
};

template <typename Pred>
bool waitUntil(Pred pred, int timeout_ms = 3000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
}

std::shared_ptr<core::VideoFramePacket> makeFrame(int index, int64_t ts_ms) {
    auto frame = std::make_shared<core::VideoFramePacket>();
    frame->stream_id = 1;
    frame->source_id = "cam1";
    frame->frame_id = index;
    frame->timestamp_ms = ts_ms;
    frame->width = 640;
    frame->height = 640;
    return frame;
}

std::vector<std::shared_ptr<core::InferenceResultPacket>> echoInference(
    const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
    std::vector<std::shared_ptr<core::InferenceResultPacket>> out;
    out.reserve(frames.size());
    for (const auto& frame : frames) {
        auto result = std::make_shared<core::InferenceResultPacket>();
        result->frame_id = frame->frame_id;
        result->source_frame = frame;
        out.push_back(result);
    }
    return out;
}

} // namespace

class DetectionSchedulerTest : public ::testing::Test {
protected:
    void SetUp() override {
        core::InferenceScheduler::instance().reset();
    }
    void TearDown() override {
        core::InferenceScheduler::instance().reset();
    }
};

#ifdef WITH_CUDA
TEST_F(DetectionSchedulerTest, TensorRtReusesBuffersAcrossGpuAndPaddedCpuInputs) {
    const char* path = std::getenv("AI_STREAM_TEST_DETECTION_ENGINE");
    if (!path || !*path) GTEST_SKIP() << "requires a 640x640 dynamic batch TensorRT detector";

    DetectionInferNode node;
    node.setBatchInferenceEnabled(false);
    node.setInferenceBackend(hal::DetectionBackend::TENSORRT);
    node.setInputSize(640, 640);
    node.setBatchSize(2);
    node.setConfidenceThreshold(0.1f);
    ASSERT_TRUE(node.loadModel(path));
    ASSERT_GE(node.getMaxSupportedBatchSize(), 2);

    auto image = cv::imread(std::string(TEST_DATA_DIR) + "/../../resources/ref.jpg");
    ASSERT_FALSE(image.empty());
    cv::resize(image, image, {640, 640});
    cv::Mat padded(640, 660, CV_32FC3, cv::Scalar::all(0));
    auto cpu = makeFrame(1, 40);
    cpu->mat = std::make_shared<cv::Mat>(padded.colRange(0, 640));
    image.convertTo(*cpu->mat, CV_32FC3, 1.0 / 255);
    ASSERT_FALSE(cpu->mat->isContinuous());

    std::vector<cv::Mat> channels;
    cv::split(*cpu->mat, channels);
    cv::Mat rgb;
    cv::vconcat(std::vector<cv::Mat>{channels[2], channels[1], channels[0]}, rgb);
    const size_t bytes = rgb.total() * rgb.elemSize();
    auto gpu = makeFrame(2, 80);
    gpu->is_gpu = true;
    ASSERT_EQ(cudaMalloc(&gpu->d_ptr, bytes), cudaSuccess);
    gpu->d_buf_owner.reset(gpu->d_ptr, [](void* ptr) { cudaFree(ptr); });
    ASSERT_EQ(cudaMemcpy(gpu->d_ptr, rgb.data, bytes, cudaMemcpyHostToDevice), cudaSuccess);

    // 测试数据在默认流上准备，检测节点的非阻塞流不会隐式等待它。
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    auto reference = node.processBatchForShared({gpu, gpu});
    ASSERT_EQ(reference.size(), 2u);
    const auto& expected = reference[1]->detections;
    ASSERT_FALSE(expected.empty());
    ASSERT_EQ(cudaMemset(gpu->d_ptr, 0, bytes), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    auto invalid = makeFrame(3, 120);
    invalid->mat = std::make_shared<cv::Mat>(32, 32, CV_32FC3);
    EXPECT_THROW(node.processBatchForShared({gpu, invalid}), std::runtime_error);
    EXPECT_THROW(node.processBatchForShared({gpu, gpu, gpu}), std::runtime_error);
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(node.processBatchForShared({gpu}).size(), 1u);
        auto mixed = node.processBatchForShared({cpu, gpu});
        ASSERT_EQ(mixed.size(), 2u);
        EXPECT_EQ(mixed[0]->source_frame, cpu);
        EXPECT_EQ(mixed[1]->source_frame, gpu);
        ASSERT_EQ(mixed[0]->detections.size(), expected.size());
        for (size_t j = 0; j < expected.size(); ++j) {
            const auto& box = mixed[0]->detections[j];
            EXPECT_EQ(box.class_id, expected[j].class_id);
            EXPECT_FLOAT_EQ(box.confidence, expected[j].confidence);
            EXPECT_EQ(box.x, expected[j].x);
            EXPECT_EQ(box.y, expected[j].y);
            EXPECT_EQ(box.w, expected[j].w);
            EXPECT_EQ(box.h, expected[j].h);
        }
    }
}
#endif

TEST_F(DetectionSchedulerTest, SkippedFramesAreForwardedWithCachedDetections) {
    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();

    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 2},
            {"inference", {
                {"enabled", true},
                {"min_fps", 2},
                {"max_fps", 15},
                {"priority", 1}
            }}
        }}
    };

    infer->setName("infer_sched");
    ASSERT_TRUE(infer->configure("infer_sched", params));
    infer->addDownstream(collect);

    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    // 4 路共享预算：每路 15 / sqrt(4) = 7.5 FPS，间隔约 133ms。
    for (int i = 0; i < 3; ++i) {
        core::InferenceScheduler::instance().registerNode(
            "dummy" + std::to_string(i), "infer", 2, 15, 1);
    }
    core::InferenceScheduler::instance().tick(1000, 100, 8000, 10, 100, 16);

    for (int i = 0; i < 8; ++i) {
        infer->pushData(makeFrame(i, 1000 + i * 50));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 8; }));
    ASSERT_EQ(collect->size(), 8u);

    int runs = 0;
    int skips = 0;
    for (int i = 0; i < 8; ++i) {
        auto result = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(i));
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->source_frame);
        EXPECT_EQ(result->source_frame->frame_id, i);
        if (result->inference_skipped) {
            skips++;
            // 跳过帧仍必须带上一轮检测框，否则画面会闪烁/丢框。
            EXPECT_EQ(result->detections.size(), 3u);
        } else {
            runs++;
        }
    }

    EXPECT_EQ(runs + skips, 8);
    EXPECT_GE(runs, 1);
    EXPECT_GE(skips, 1);

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, MissingFrameTimestampDoesNotCauseClockJumpRuns) {
    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();

    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 2},
            {"inference", {
                {"enabled", true},
                {"min_fps", 2},
                {"max_fps", 15},
                {"priority", 1}
            }}
        }}
    };

    infer->setName("infer_ts");
    ASSERT_TRUE(infer->configure("infer_ts", params));
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    for (int i = 0; i < 3; ++i) {
        core::InferenceScheduler::instance().registerNode(
            "dummy" + std::to_string(i), "infer", 2, 15, 1);
    }
    core::InferenceScheduler::instance().tick(1000, 100, 8000, 10, 100, 16);

    // 混合有效时间戳与缺失时间戳：0 不能回退到墙钟，否则下一帧媒体时间
    // 会被判定为“倒退”，触发额外推理。
    const int64_t ts[8] = {1000, 0, 1040, 1080, 0, 1120, 1160, 1200};
    for (int i = 0; i < 8; ++i) {
        infer->pushData(makeFrame(i, ts[i]));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 8; }));
    ASSERT_EQ(collect->size(), 8u);

    const auto snap = core::InferenceScheduler::instance().snapshot();
    nlohmann::json node;
    for (const auto& n : snap.at("nodes")) {
        if (n.value("node", "") == "infer_ts") node = n;
    }
    ASSERT_FALSE(node.empty());
    // 只有首帧 last_run=0 被计一次 stale；时钟混用会产生多次。
    EXPECT_LE(node.value("stale_count", 999ULL), 1ULL);

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, NodeUnregistersFromSchedulerOnStop) {
    auto infer = std::make_shared<DetectionInferNode>();
    nlohmann::json params = {{"detector_config", {{"batch_size", 1}}}};

    infer->setName("infer_stop");
    ASSERT_TRUE(infer->configure("infer_stop", params));
    ASSERT_TRUE(infer->start());

    auto hasNode = [&] {
        const auto snap = core::InferenceScheduler::instance().snapshot();
        for (const auto& n : snap.at("nodes")) {
            if (n.value("node", "") == "infer_stop") return true;
        }
        return false;
    };
    EXPECT_TRUE(hasNode());
    infer->stop();
    EXPECT_FALSE(hasNode());
}

TEST_F(DetectionSchedulerTest, OutOfOrderPtsDoesNotTriggerExtraInference) {
    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();

    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 2},
            {"inference", {
                {"enabled", true},
                {"min_fps", 2},
                {"max_fps", 15},
                {"priority", 1}
            }}
        }}
    };

    infer->setName("infer_pts");
    ASSERT_TRUE(infer->configure("infer_pts", params));
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    for (int i = 0; i < 3; ++i) {
        core::InferenceScheduler::instance().registerNode(
            "dummy" + std::to_string(i), "infer", 2, 15, 1);
    }
    core::InferenceScheduler::instance().tick(1000, 100, 8000, 10, 100, 16);

    // B 帧/解码顺序导致的 PTS 回退：不能把每次回退都当作新时间轴。
    const int64_t ts[8] = {1000, 900, 1080, 1000, 1160, 1080, 1240, 1160};
    for (int i = 0; i < 8; ++i) {
        infer->pushData(makeFrame(i, ts[i]));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 8; }));
    ASSERT_EQ(collect->size(), 8u);

    const auto snap = core::InferenceScheduler::instance().snapshot();
    nlohmann::json node;
    for (const auto& n : snap.at("nodes")) {
        if (n.value("node", "") == "infer_pts") node = n;
    }
    ASSERT_FALSE(node.empty());
    EXPECT_LE(node.value("stale_count", 999ULL), 1ULL);

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, BatchFailureReusesCachedDetections) {
    int calls = 0;
    auto fake = std::make_shared<SharedBatchWorker>("fake", 8, 1,
        [&](const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
            if (++calls == 2) throw std::runtime_error("fake batch failure");
            auto r = std::make_shared<core::InferenceResultPacket>();
            r->frame_id = frames[0]->frame_id;
            r->source_frame = frames[0];
            for (int i = 0; i < 3; ++i) {
                core::InferenceResultPacket::BBox box;
                box.confidence = 0.9f;
                r->detections.push_back(box);
            }
            return std::vector<std::shared_ptr<core::InferenceResultPacket>>{r};
        });

    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 8},
            {"batch_inference", true}
        }}
    };

    infer->setName("infer_batch_fail");
    ASSERT_TRUE(infer->configure("infer_batch_fail", params));
    infer->setBatchWorkerForTest(fake);
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    infer->pushData(makeFrame(1, 1000));
    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 1; }));
    infer->pushData(makeFrame(2, 2000));
    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 2; }));

    // 失败帧必须复用上一轮缓存并标记 skipped，不能把缓存清空。
    auto first = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(0));
    auto second = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(1));
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    ASSERT_TRUE(first->source_frame);
    ASSERT_TRUE(second->source_frame);
    EXPECT_EQ(first->source_frame->frame_id, 1);
    EXPECT_EQ(second->source_frame->frame_id, 2);
    EXPECT_FALSE(first->inference_skipped);
    EXPECT_EQ(first->detections.size(), 3u);
    EXPECT_TRUE(second->inference_skipped);
    EXPECT_EQ(second->detections.size(), 3u);
    for (const auto& det : second->detections) {
        EXPECT_TRUE(det.stale);
    }

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, SharedBatchProcessFailurePropagatesThroughWorker) {
    auto executor = std::make_shared<DetectionInferNode>();
    executor->setBatchProcessFailureForTest(true);

    SharedBatchWorker worker("propagate", 8, 0,
        [executor](const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
            return executor->processBatchForShared(frames);
        });

    // 共享路径内部显式失败必须抛给 worker，而不是返回空 detections 冒充成功。
    EXPECT_THROW(worker.submit({makeFrame(1, 1000)}), std::runtime_error);
    EXPECT_EQ(worker.snapshot().at("failed_batches"), 1);
}

TEST_F(DetectionSchedulerTest, LocalBatchProcessFailureStillReturnsEmptyResults) {
    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {{"queue", {{"capacity", 64}}}};

    infer->setName("infer_local_fail");
    ASSERT_TRUE(infer->configure("infer_local_fail", params));
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    infer->setBatchProcessFailureForTest(true);
    infer->pushData(makeFrame(1, 1000));
    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 1; }));

    // 非共享路径保持原行为：记录错误并返回空结果，不抛到节点线程。
    auto result = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(0));
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->detections.empty());
    EXPECT_TRUE(result->inference_failed);
    EXPECT_FALSE(result->inference_skipped);

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, BatchedClientSubmitsSingleFramePerRequest) {
    std::mutex mu;
    std::vector<size_t> submit_sizes;
    auto fake = std::make_shared<SharedBatchWorker>("fake_single", 8, 1,
        [&](const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
            std::lock_guard<std::mutex> lock(mu);
            submit_sizes.push_back(frames.size());
            return echoInference(frames);
        });

    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {
        {"queue", {{"capacity", 64}, {"drop_policy", "block"}, {"push_timeout_ms", 2000}}},
        {"detector_config", {
            {"batch_size", 8},
            {"batch_inference", true}
        }}
    };

    infer->setName("infer_batch_single");
    ASSERT_TRUE(infer->configure("infer_batch_single", params));
    infer->setBatchWorkerForTest(fake);
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    // 连续快速 push，不逐帧等待。若本地 batch 没有被强制为 1，
    // 节点会把 8 帧合成一个请求，下面的断言必须失败。
    for (int i = 0; i < 8; ++i) {
        infer->pushData(makeFrame(i, 1000 + i * 40));
    }
    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 8; }));

    std::lock_guard<std::mutex> lock(mu);
    ASSERT_GE(submit_sizes.size(), 8u);
    for (size_t frames_per_submit : submit_sizes) {
        EXPECT_EQ(frames_per_submit, 1u);
    }

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, RegistersConfiguredInferenceRole) {
    auto fake = std::make_shared<SharedBatchWorker>("fake_role", 8, 1,
        [&](const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
            return echoInference(frames);
        });
    auto infer = std::make_shared<DetectionInferNode>();
    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 1},
            {"batch_inference", true},
            {"inference", {
                {"enabled", true},
                {"role", "analyze"},
                {"min_fps", 1}
            }}
        }}
    };
    infer->setName("infer_role");
    ASSERT_TRUE(infer->configure("infer_role", params));
    infer->setBatchWorkerForTest(fake);
    ASSERT_TRUE(infer->start());

    auto snap = core::InferenceScheduler::instance().snapshot();
    bool found = false;
    for (const auto& n : snap["nodes"]) {
        if (n.value("pipeline", "") == "" && n.value("node", "") == "infer_role") {
            EXPECT_EQ(n.value("role", ""), "analyze");
            found = true;
        }
    }
    EXPECT_TRUE(found);
    infer->stop();
}

TEST_F(DetectionSchedulerTest, SamplerDecisionOverridesSchedulerPerFrame) {
    std::mutex mu;
    std::vector<int64_t> submitted;
    auto fake = std::make_shared<SharedBatchWorker>("fake_sampler", 8, 1,
        [&](const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
            std::lock_guard<std::mutex> lock(mu);
            for (const auto& f : frames) submitted.push_back(f->frame_id);
            return echoInference(frames);
        });

    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 1},
            {"batch_inference", true},
            {"inference", {{"enabled", false}}}
        }}
    };
    infer->setName("infer_sampler");
    ASSERT_TRUE(infer->configure("infer_sampler", params));
    infer->setBatchWorkerForTest(fake);
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    for (int i = 0; i < 4; ++i) {
        auto frame = makeFrame(i, 1000 + i * 40);
        frame->ai_sample_decided = true;
        frame->ai_sample = (i >= 2);
        infer->pushData(frame);
    }
    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 4; }));
    infer->stop();
    collect->stop();

    {
        std::lock_guard<std::mutex> lock(mu);
        ASSERT_EQ(submitted.size(), 2u);
        EXPECT_EQ(submitted[0], 2);
        EXPECT_EQ(submitted[1], 3);
    }
    for (int i = 0; i < 2; ++i) {
        auto result = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(i));
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->inference_skipped);
    }
    for (int i = 2; i < 4; ++i) {
        auto result = std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(i));
        ASSERT_TRUE(result);
        EXPECT_FALSE(result->inference_skipped);
    }
}

TEST_F(DetectionSchedulerTest, BatchedWorkerLeaseSurvivesPipelineRestart) {
    int calls = 0;
    auto fake = std::make_shared<SharedBatchWorker>("fake_restart", 8, 1,
        [&](const std::vector<std::shared_ptr<core::VideoFramePacket>>& frames) {
            ++calls;
            return echoInference(frames);
        });

    auto infer = std::make_shared<DetectionInferNode>();
    auto collect = std::make_shared<CollectNode>();
    nlohmann::json params = {
        {"queue", {{"capacity", 64}}},
        {"detector_config", {
            {"batch_size", 1},
            {"batch_inference", true}
        }}
    };

    infer->setName("infer_batch_restart");
    ASSERT_TRUE(infer->configure("infer_batch_restart", params));
    infer->setBatchWorkerForTest(fake);
    infer->addDownstream(collect);
    ASSERT_TRUE(collect->start());
    ASSERT_TRUE(infer->start());

    infer->pushData(makeFrame(1, 1000));
    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 1; }));
    infer->stop();

    // stop/start 必须复用节点持有的 worker lease，而不是重新 acquire/加载。
    ASSERT_TRUE(infer->start());
    infer->pushData(makeFrame(2, 2000));
    ASSERT_TRUE(waitUntil([&] { return collect->size() >= 2; }));

    EXPECT_EQ(calls, 2);
    const auto second =
        std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(1));
    ASSERT_TRUE(second);
    ASSERT_TRUE(second->source_frame);
    EXPECT_EQ(second->source_frame->frame_id, 2);

    infer->stop();
    collect->stop();
}

TEST_F(DetectionSchedulerTest, BatchedMissingModelFailsStartupInsteadOfMock) {
    // batched 客户端 configure 阶段只记录路径；worker acquire 失败后的本地
    // 回退必须重新做文件检查，不能借 AUTO 后端把缺失模型静默降级为 mock。
    const std::string missing =
        testing::TempDir() + "/batched_missing_model_for_startup.engine";
    std::remove(missing.c_str());

    auto infer = std::make_shared<DetectionInferNode>();
    nlohmann::json params = {
        {"detector_config", {
            {"batch_size", 8},
            {"batch_inference", true},
            {"model_path", missing}
        }}
    };

    infer->setName("infer_batch_missing");
    ASSERT_TRUE(infer->configure("infer_batch_missing", params));
    EXPECT_FALSE(infer->start());
    EXPECT_FALSE(infer->isRunning());

    std::remove(missing.c_str());
}

TEST_F(DetectionSchedulerTest, BatchedExistingModelStillFallsBackToMockWhenUnsupported) {
    // 旧行为保留：文件存在但 AUTO 后端无法加载（如 CPU 构建）时允许 mock；
    // 这与“模型路径不存在必须启动失败”是两个不同分支。
    const std::string path =
        testing::TempDir() + "/batched_mock_fallback_model_" + std::to_string(getpid()) + ".engine";
    {
        std::ofstream out(path, std::ios::binary);
        out << "not a real engine";
    }

    auto infer = std::make_shared<DetectionInferNode>();
    nlohmann::json params = {
        {"detector_config", {
            {"batch_size", 8},
            {"batch_inference", true},
            {"model_path", path}
        }}
    };

    infer->setName("infer_batch_mock_fallback");
    ASSERT_TRUE(infer->configure("infer_batch_mock_fallback", params));
    EXPECT_TRUE(infer->start());
    EXPECT_TRUE(infer->isRunning());
    infer->stop();

    std::remove(path.c_str());
}

TEST_F(DetectionSchedulerTest, EmptyMockClassesReturnEmptyResults) {
    DetectionInferNode infer;
    ASSERT_TRUE(infer.configure("empty", {
        {"detector_config", {{"model_class_names", nlohmann::json::array()}}}
    }));
    auto out = infer.processBatchForShared({makeFrame(1, 40), makeFrame(2, 80)});
    ASSERT_EQ(out.size(), 2u);
    for (const auto& result : out) {
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->detections.empty());
    }
}

TEST_F(DetectionSchedulerTest, SkippedFrameOnlyReusesEarlierDetections) {
    DetectionInferNode infer;
    infer.setBatchInferenceEnabled(false);
    infer.setBatchSize(4);
    auto collect = std::make_shared<CollectNode>();
    infer.addDownstream(collect);
    for (int i = 0; i < 4; ++i) {
        auto frame = makeFrame(i, i * 40);
        frame->ai_sample_decided = true;
        frame->ai_sample = i == 1 || i == 3;
        infer.processPacket(frame);
    }
    ASSERT_EQ(collect->size(), 4u);
    auto result = [&](size_t i) {
        return std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(i));
    };
    EXPECT_TRUE(result(0)->inference_skipped);
    EXPECT_TRUE(result(0)->detections.empty());
    for (int i = 1; i < 4; ++i) ASSERT_FALSE(result(i)->detections.empty());
    EXPECT_NE(result(1)->detections.front().x, result(3)->detections.front().x);
    EXPECT_EQ(result(2)->detections.front().x, result(1)->detections.front().x);
    EXPECT_TRUE(result(2)->detections.front().stale);
    EXPECT_FALSE(result(1)->detections.front().stale);
}

TEST_F(DetectionSchedulerTest, InterleavedStreamsKeepIndependentDetectionHistory) {
    DetectionInferNode infer;
    infer.setBatchInferenceEnabled(false);
    infer.setBatchSize(2);
    auto collect = std::make_shared<CollectNode>();
    infer.addDownstream(collect);
    for (int i = 0; i < 4; ++i) {
        auto frame = makeFrame(i, i * 40);
        frame->stream_id = i % 2 + 1;
        frame->source_id = i % 2 == 0 ? "cam1" : "cam2";
        frame->ai_sample_decided = true;
        frame->ai_sample = i == 0 || i == 3;
        infer.processPacket(frame);
    }
    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    infer.processPacket(end);
    ASSERT_EQ(collect->size(), 5u);
    auto result = [&](size_t i) {
        return std::dynamic_pointer_cast<core::InferenceResultPacket>(collect->at(i));
    };
    EXPECT_TRUE(result(1)->detections.empty());
    ASSERT_FALSE(result(0)->detections.empty());
    ASSERT_FALSE(result(2)->detections.empty());
    EXPECT_EQ(result(2)->detections.front().x, result(0)->detections.front().x);
    EXPECT_TRUE(result(2)->inference_skipped);
}

TEST_F(DetectionSchedulerTest, PerFrameCostsPreserveUpstreamMetrics) {
    DetectionInferNode infer;
    infer.setBatchInferenceEnabled(false);
    infer.setBatchSize(2);
    auto collect = std::make_shared<CollectNode>();
    infer.addDownstream(collect);
    for (int i = 0; i < 2; ++i) {
        auto frame = makeFrame(i, i * 40);
        frame->cost_time_map["decode"] = 10 + i;
        infer.processPacket(frame);
        if (i == 0) std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    // 若测试进程被抢占超过合批窗口，交付剩余的帧。
    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    infer.processPacket(end);
    ASSERT_EQ(collect->size(), 3u);
    EXPECT_EQ(collect->at(0)->cost_time_map.at("decode"), 10u);
    EXPECT_EQ(collect->at(1)->cost_time_map.at("decode"), 11u);
    EXPECT_GT(collect->at(0)->cost_ms, collect->at(1)->cost_ms);
    EXPECT_EQ(collect->at(1)->cost_time_map.at(infer.getName()), collect->at(1)->cost_ms);
}

TEST_F(DetectionSchedulerTest, BatchDeadlineDoesNotRequireIdle) {
    DetectionInferNode infer;
    infer.setBatchInferenceEnabled(false);
    infer.setBatchSize(16);
    auto collect = std::make_shared<CollectNode>();
    infer.addDownstream(collect);
    // 模拟 worker 一直有数据可读，从不触发 onIdle。
    infer.processPacket(makeFrame(1, 40));
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    infer.processPacket(makeFrame(2, 80));
    ASSERT_EQ(collect->size(), 1u);
    EXPECT_EQ(collect->at(0)->frame_id, 1);
}

TEST_F(DetectionSchedulerTest, ExplicitQueueCapacitySurvivesSharedWorkerStartup) {
    std::promise<void> entered, release;
    auto gate = release.get_future().share();
    auto worker = std::make_shared<SharedBatchWorker>("capacity", 2, 0,
        [&](const auto& frames) {
            if (frames.front()->frame_id == 1) {
                entered.set_value();
                gate.wait_for(std::chrono::seconds(3));
            }
            return echoInference(frames);
        });
    auto infer = std::make_shared<DetectionInferNode>();
    infer->setName("capacity_test");
    ASSERT_TRUE(infer->configure("capacity_test", {
        {"queue", {{"capacity", 2}, {"drop_policy", "drop_newest"}}},
        {"detector_config", {{"batch_size", 8}, {"batch_inference", true}}}
    }));
    infer->setBatchWorkerForTest(worker);
    auto collect = std::make_shared<CollectNode>();
    infer->addDownstream(collect);
    ASSERT_TRUE(infer->start());
    infer->pushData(makeFrame(1, 40));
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    auto& metrics = core::MetricsCollector::instance();
    const auto before = metrics.getNodeMetrics("", "capacity_test").dropped_packets;
    for (int i = 2; i <= 5; ++i) infer->pushData(makeFrame(i, i * 40));
    EXPECT_EQ(metrics.getNodeMetrics("", "capacity_test").dropped_packets - before, 2u);
    release.set_value();
    EXPECT_TRUE(waitUntil([&] { return collect->size() >= 3; }));
    infer->stop();
    EXPECT_EQ(collect->size(), 3u);
}
