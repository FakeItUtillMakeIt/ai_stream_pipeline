// tests/unit/core/test_bounded_queue.cpp
#include <gtest/gtest.h>
#include "ai_stream/core/bounded_queue.h"
#include <atomic>
#include <thread>
#include <vector>

using ai_stream::core::BoundedQueue;

TEST(BoundedQueueTest, BasicPushPop) {
    BoundedQueue<int> q(4);
    EXPECT_TRUE(q.push(1));
    EXPECT_TRUE(q.push(2));
    EXPECT_EQ(q.size(), 2u);

    int v = 0;
    EXPECT_TRUE(q.pop(v));
    EXPECT_EQ(v, 1);
    EXPECT_TRUE(q.pop(v));
    EXPECT_EQ(v, 2);
    EXPECT_TRUE(q.empty());
}

TEST(BoundedQueueTest, TryPushFailsWhenFull) {
    BoundedQueue<int> q(2);
    EXPECT_TRUE(q.tryPush(1));
    EXPECT_TRUE(q.tryPush(2));
    EXPECT_FALSE(q.tryPush(3));
    EXPECT_EQ(q.size(), 2u);
}

TEST(BoundedQueueTest, PushTimeoutWhenFull) {
    BoundedQueue<int> q(1);
    EXPECT_TRUE(q.push(1));
    auto start = std::chrono::steady_clock::now();
    EXPECT_FALSE(q.push(2, std::chrono::milliseconds(50)));
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - start).count();
    EXPECT_GE(elapsed, 40);
}

TEST(BoundedQueueTest, PopTimeoutWhenEmpty) {
    BoundedQueue<int> q(4);
    int v = 0;
    EXPECT_FALSE(q.pop(v, std::chrono::milliseconds(20)));
}

TEST(BoundedQueueTest, TryPopFailsWhenEmpty) {
    BoundedQueue<int> q(4);
    int v = 0;
    EXPECT_FALSE(q.tryPop(v));
}

TEST(BoundedQueueTest, StopUnblocksWaitingConsumer) {
    BoundedQueue<int> q(4);
    std::atomic<bool> consumer_returned{false};
    std::thread consumer([&] {
        int v = 0;
        q.pop(v, std::chrono::milliseconds(5000));
        consumer_returned = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    q.stop();
    consumer.join();
    EXPECT_TRUE(consumer_returned.load());

    int v = 0;
    EXPECT_FALSE(q.pop(v, std::chrono::milliseconds(10)));
    EXPECT_FALSE(q.tryPush(1));
}

TEST(BoundedQueueTest, ResetReenablesAfterStop) {
    BoundedQueue<int> q(4);
    EXPECT_TRUE(q.push(1));
    q.stop();
    q.reset();
    EXPECT_TRUE(q.empty());
    EXPECT_TRUE(q.push(2));
    int v = 0;
    EXPECT_TRUE(q.pop(v));
    EXPECT_EQ(v, 2);
}

TEST(BoundedQueueTest, ClearDropsPendingItems) {
    BoundedQueue<int> q(4);
    q.push(1);
    q.push(2);
    q.clear();
    EXPECT_TRUE(q.empty());
    int v = 0;
    EXPECT_FALSE(q.tryPop(v));
}

TEST(BoundedQueueTest, ProducerConsumerOrdering) {
    BoundedQueue<int> q(8);
    constexpr int kCount = 1000;
    std::vector<int> received;
    received.reserve(kCount);

    std::thread consumer([&] {
        for (int i = 0; i < kCount;) {
            int v = 0;
            if (q.pop(v, std::chrono::milliseconds(100))) {
                received.push_back(v);
                ++i;
            }
        }
    });
    for (int i = 0; i < kCount; ++i) {
        while (!q.tryPush(i)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    consumer.join();

    ASSERT_EQ(received.size(), static_cast<size_t>(kCount));
    for (int i = 0; i < kCount; ++i) {
        EXPECT_EQ(received[i], i);
    }
}

TEST(BoundedQueueTest, DropOldestOnlyEvictsAtCapacity) {
    using Result = BoundedQueue<int>::PushResult;
    BoundedQueue<int> q(2);
    EXPECT_EQ(q.pushDroppingOldest(1), Result::Pushed);
    EXPECT_EQ(q.pushDroppingOldest(2), Result::Pushed);
    EXPECT_EQ(q.pushDroppingOldest(3), Result::Replaced);
    int item = 0;
    ASSERT_TRUE(q.tryPop(item));
    EXPECT_EQ(item, 2);
    EXPECT_EQ(q.pushDroppingOldest(4), Result::Pushed);
    q.stop();
    EXPECT_EQ(q.pushDroppingOldest(5), Result::Rejected);
    ASSERT_TRUE(q.pop(item));
    EXPECT_EQ(item, 3);
    ASSERT_TRUE(q.pop(item));
    EXPECT_EQ(item, 4);
    EXPECT_TRUE(q.empty());
    q.reset();
    EXPECT_EQ(q.pushDroppingOldest(6), Result::Pushed);
}

TEST(BoundedQueueTest, ConcurrentDropOldestAccountsForEveryItem) {
    using Result = BoundedQueue<int>::PushResult;
    BoundedQueue<int> q(1);
    constexpr int count = 10000;
    int replaced = 0;
    std::vector<int> received;
    std::thread consumer([&] {
        int item;
        while (q.pop(item, std::chrono::seconds(5))) received.push_back(item);
    });
    for (int i = 0; i < count; ++i) {
        if (q.pushDroppingOldest(i) == Result::Replaced) ++replaced;
    }
    q.stop();
    consumer.join();
    ASSERT_FALSE(received.empty());
    EXPECT_EQ(received.back(), count - 1);
    EXPECT_EQ(received.size() + replaced, count);
}

TEST(BoundedQueueTest, FinalItemSealsAllProducerPathsUntilReset) {
    using Result = BoundedQueue<int>::PushResult;
    BoundedQueue<int> q(2);
    ASSERT_TRUE(q.push(1));
    ASSERT_TRUE(q.push(2));
    ASSERT_EQ(q.pushDroppingOldest(3, true), Result::Replaced);
    EXPECT_EQ(q.pushDroppingOldest(4), Result::Rejected);
    int item = 0;
    ASSERT_TRUE(q.pop(item));
    EXPECT_EQ(item, 2);
    EXPECT_FALSE(q.tryPush(5));
    EXPECT_FALSE(q.push(6));
    ASSERT_TRUE(q.pop(item));
    EXPECT_EQ(item, 3);
    EXPECT_FALSE(q.pop(item));
    q.reset();
    EXPECT_TRUE(q.tryPush(7));
}
