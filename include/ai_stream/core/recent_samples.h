#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>

namespace ai_stream::core {

// Fixed-size hot path. The caller synchronizes writes and snapshot reads.
class RecentSamples {
public:
    void add(double value) {
        values_[next_] = value;
        next_ = (next_ + 1) % values_.size();
        size_ = std::min(size_ + 1, values_.size());
    }

    void clear() { size_ = next_ = 0; }
    size_t size() const { return size_; }

    double mean() const {
        return size_ ? std::accumulate(values_.begin(), values_.begin() + size_, 0.0) / size_ : 0;
    }

    double p95() const {
        if (!size_) return 0;
        auto copy = values_;
        auto rank = copy.begin() + (95 * size_ + 99) / 100 - 1;
        std::nth_element(copy.begin(), rank, copy.begin() + size_);
        return *rank;
    }

private:
    std::array<double, 128> values_{};
    size_t next_ = 0;
    size_t size_ = 0;
};

} // namespace ai_stream::core
