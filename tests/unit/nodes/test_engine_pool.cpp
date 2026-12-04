// tests/unit/nodes/test_engine_pool.cpp
// 共享检测引擎池：同一模型配置只加载一次，引用释放后回收。
#include <gtest/gtest.h>

#include "infer/detection_engine_pool.h"

#include <atomic>
#include <memory>
#include <string>

using namespace ai_stream;

namespace {

class FakeEngine : public hal::IDetectionInferenceEngine {
public:
    bool loadModel(const hal::DetectionInferenceConfig&) override { return load_ok; }
    bool setInputTensor(const std::string&, void*) override { return true; }
    bool setOutputTensor(const std::string&, void*) override { return true; }
    void* getOutputTensor(const std::string&) override { return nullptr; }
    size_t getOutputTensorSize(const std::string&) const override { return 0; }
    bool allocateOutputBuffers() override { return true; }
    bool infer() override { return true; }
    bool inferAsync(void*) override { return true; }
    bool synchronize(void*) override { return true; }
    std::vector<std::string> getInputNames() const override { return {}; }
    std::vector<std::string> getOutputNames() const override { return {}; }
    std::pair<int, int> getInputSize() const override { return {640, 640}; }
    int getMaxBatchSize() const override { return 1; }
    std::string getBackendName() const override { return "fake"; }
    bool isAvailable() const override { return true; }

    bool load_ok = true;
};

} // namespace

TEST(DetectionEnginePoolTest, SameKeyLoadsOnceAndSharesMutex) {
    auto& pool = nodes::DetectionEnginePool::instance();
    pool.reset();
    int created = 0;
    int loaded = 0;

    auto acquire = [&] {
        return pool.acquire(
            "modelA:1:640:fp16",
            [&] {
                created++;
                return std::make_shared<FakeEngine>();
            },
            [&](hal::IDetectionInferenceEngine&) {
                loaded++;
                return true;
            });
    };

    auto a = acquire();
    auto b = acquire();

    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    EXPECT_EQ(a->engine.get(), b->engine.get());
    EXPECT_EQ(a->mutex.get(), b->mutex.get());
    EXPECT_EQ(created, 1);
    EXPECT_EQ(loaded, 1);
}

TEST(DetectionEnginePoolTest, DifferentKeyCreatesSeparateEngine) {
    auto& pool = nodes::DetectionEnginePool::instance();
    pool.reset();
    int created = 0;
    auto create = [&] {
        created++;
        return std::make_shared<FakeEngine>();
    };
    auto load = [](hal::IDetectionInferenceEngine&) { return true; };

    auto a = pool.acquire("modelA", create, load);
    auto b = pool.acquire("modelB", create, load);

    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    EXPECT_NE(a->engine.get(), b->engine.get());
    EXPECT_EQ(created, 2);
}

TEST(DetectionEnginePoolTest, FailedLoadIsNotCached) {
    auto& pool = nodes::DetectionEnginePool::instance();
    pool.reset();
    int attempts = 0;

    auto acquire = [&] {
        return pool.acquire(
            "bad",
            [&] { attempts++; auto e = std::make_shared<FakeEngine>(); e->load_ok = false; return e; },
            [](hal::IDetectionInferenceEngine& e) { return e.loadModel({}); });
    };

    EXPECT_FALSE(acquire());
    EXPECT_FALSE(acquire());
    EXPECT_EQ(attempts, 2);
}

TEST(DetectionEnginePoolTest, ReleasesEntryWhenLastLeaseDies) {
    auto& pool = nodes::DetectionEnginePool::instance();
    pool.reset();
    int created = 0;
    auto create = [&] { created++; return std::make_shared<FakeEngine>(); };
    auto load = [](hal::IDetectionInferenceEngine&) { return true; };

    {
        auto lease = pool.acquire("reclaim", create, load);
        ASSERT_TRUE(lease);
    }
    auto again = pool.acquire("reclaim", create, load);
    ASSERT_TRUE(again);
    EXPECT_EQ(created, 2);
}
