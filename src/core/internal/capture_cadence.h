// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <cstdint>

namespace visiong::camera {

// A rolling rate measured at DQBUF, including intentional latest-frame
// discards. Gaps in the driver sequence are reported separately. No syscall,
// lock, heap allocation or per-frame floating point division on capture.
class CaptureCadence {
    static constexpr unsigned capacity = 17;
    std::array<uint64_t, capacity> times_{};
    uint32_t sequence_ = 0;
    unsigned next_ = 0, count_ = 0;
    uint64_t gaps_ = 0, dequeued_ = 0;
public:
    void record(uint32_t sequence, uint64_t timestamp) {
        const auto distance = uint32_t(sequence - sequence_);
        if (dequeued_ && distance > 1 && distance < (uint32_t(1) << 31))
            gaps_ += distance - 1;
        ++dequeued_;
        sequence_ = sequence;
        if (!timestamp || !distance || distance >= (uint32_t(1) << 31) ||
            (count_ && timestamp <= times_[(next_ + capacity - 1) % capacity]))
            count_ = 0;
        if (!timestamp) return;
        times_[next_] = timestamp;
        next_ = (next_ + 1) % capacity;
        if (count_ < capacity) ++count_;
    }

    uint64_t gaps() const { return gaps_; }
    uint64_t dequeued() const { return dequeued_; }
    double fps() const {
        if (count_ < 2) return 0;
        const uint64_t newest = times_[(next_ + capacity - 1) % capacity];
        const uint64_t oldest = times_[(next_ + capacity - count_) % capacity];
        return double(count_ - 1) * 1e6 / double(newest - oldest);
    }
};

}  // namespace visiong::camera
