#pragma once
#include <atomic>
#include <array>
#include <cstddef>

namespace rlaim {

// Cache-line aligned Lock-Free SPSC Ring Buffer (zero mutex, zero heap allocation)
template <typename T, std::size_t Capacity>
class SpscRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be a power of 2");

public:
    bool try_push(const T& item) noexcept {
        const std::size_t w = write_idx_.load(std::memory_order_relaxed);
        const std::size_t next = (w + 1) & kMask;
        if (next == read_idx_.load(std::memory_order_acquire)) {
            return false; // full
        }
        buf_[w] = item;
        write_idx_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t r = read_idx_.load(std::memory_order_relaxed);
        if (r == write_idx_.load(std::memory_order_acquire)) {
            return false; // empty
        }
        out = buf_[r];
        read_idx_.store((r + 1) & kMask, std::memory_order_release);
        return true;
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;
    alignas(64) std::atomic<std::size_t> write_idx_{0};
    alignas(64) std::atomic<std::size_t> read_idx_{0};
    std::array<T, Capacity> buf_{};
};

// Lock-Free Seqlock Latest-Value Slot (single writer, single/multi reader, always returns freshest telemetry)
template <typename T>
class LatestSlot {
public:
    void write(const T& val) noexcept {
        const uint64_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1, std::memory_order_release); // odd = writing
        data_ = val;
        seq_.store(s + 2, std::memory_order_release); // even = stable
    }

    T read() const noexcept {
        T copy{};
        while (true) {
            const uint64_t s1 = seq_.load(std::memory_order_acquire);
            if (s1 & 1U) {
                continue;
            }
            copy = data_;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = seq_.load(std::memory_order_relaxed);
            if (s1 == s2) {
                return copy;
            }
        }
    }

private:
    alignas(64) std::atomic<uint64_t> seq_{0};
    T data_{};
};

} // namespace rlaim
