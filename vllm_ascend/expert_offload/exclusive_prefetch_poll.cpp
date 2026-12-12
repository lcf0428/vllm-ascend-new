// SPDX-License-Identifier: Apache-2.0
// Coherent x86_64 pinned-memory mailboxes. No ACL or Python calls in the poll loop.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <immintrin.h>

namespace {
constexpr unsigned kSpinPasses = 32;
constexpr unsigned kIdleSleepUs = 20;
struct Channel {
  const uint64_t* sequence = nullptr;
  const uint64_t* epoch = nullptr;
  const void* ids = nullptr;
  const void* weights = nullptr;
  uint32_t elements = 0;
  uint64_t observed = 0;
};
struct Poller {
  explicit Poller(uint32_t n) : channels(new Channel[n]), capacity(n) {}
  std::unique_ptr<Channel[]> channels;
  const uint32_t capacity;
  std::atomic<uint32_t> count{0};
  std::atomic<bool> stopped{false};
  std::atomic<bool> reading{false};
  uint32_t cursor = 0;
  std::mutex snapshot_mutex;
};
uint64_t acquire(const uint64_t* address) {
  return __atomic_load_n(address, __ATOMIC_ACQUIRE);
}
struct Reading {
  std::atomic<bool>& value;
  ~Reading() { value.store(false, std::memory_order_release); }
};
}

extern "C" {
void* exclusive_poll_create(uint32_t capacity) {
  if (!capacity) return nullptr;
  try {
    return new Poller(capacity);
  } catch (...) {
    return nullptr;
  }
}
int exclusive_poll_register(void* handle, const uint64_t* sequence, const uint64_t* epoch,
                            const void* ids, const void* weights, uint32_t elements) {
  auto* p = static_cast<Poller*>(handle);
  if (!p || !sequence || !epoch || !ids || !weights || !elements ||
    reinterpret_cast<uintptr_t>(sequence) % alignof(uint64_t) ||
    reinterpret_cast<uintptr_t>(epoch) % alignof(uint64_t)) return -1;
  // A single registration producer publishes immutable metadata to the reader.
  uint32_t index = p->count.load(std::memory_order_relaxed);
  if (index >= p->capacity || p->stopped.load()) return -1;
  Channel& c = p->channels[index];
  c.sequence = sequence; c.epoch = epoch; c.ids = ids; c.weights = weights;
  c.elements = elements;
  p->count.store(index + 1, std::memory_order_release);
  return static_cast<int>(index);
}
int exclusive_poll_next(void* handle, void* output, uint32_t output_bytes,
                        uint32_t* index_out, uint64_t* epoch_out, uint64_t* sequence_out) {
  auto* p = static_cast<Poller*>(handle);
  if (!p || !output || !index_out || !epoch_out || !sequence_out) return -2;
  bool expected = false;
  if (!p->reading.compare_exchange_strong(expected, true)) return -2;
  Reading guard{p->reading};
  unsigned idle = 0;
  while (!p->stopped.load(std::memory_order_acquire)) {
    uint32_t count = p->count.load(std::memory_order_acquire);
    {
      std::lock_guard<std::mutex> snapshot_lock(p->snapshot_mutex);
      for (uint32_t offset = 0; offset < count; ++offset) {
        uint32_t index = (p->cursor + offset) % count;
        Channel& c = p->channels[index];
        uint64_t before = acquire(c.sequence);
        if (!before || (before & 1) || before == c.observed) continue;
        uint64_t bytes = static_cast<uint64_t>(c.elements) * sizeof(uint32_t);
        if (2 * bytes > output_bytes) return -2;
        uint64_t epoch = acquire(c.epoch);
        std::memcpy(output, c.ids, bytes);
        std::memcpy(static_cast<char*>(output) + bytes, c.weights, bytes);
        // A new DMA writer publishes odd BEFORE touching payload, and even
        // AFTER all payload copies. Both reads bracket the native snapshot.
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (acquire(c.sequence) != before) continue;
        c.observed = before;  // Gaps are allowed: speculation is latest-wins.
        p->cursor = (index + 1) % count;
        *index_out = index; *epoch_out = epoch; *sequence_out = before;
        return 0;
      }
    }
    _mm_pause();
    if (++idle == kSpinPasses) {
      idle = 0;
      std::this_thread::sleep_for(std::chrono::microseconds(kIdleSleepUs));
    }
  }
  return -1;
}
void exclusive_poll_discard(void* handle) {
  auto* p = static_cast<Poller*>(handle);
  if (!p) return;
  // Caller has retired device producers. Serialize with an in-flight read.
  std::lock_guard<std::mutex> snapshot_lock(p->snapshot_mutex);
  uint32_t count = p->count.load(std::memory_order_acquire);
  for (uint32_t index = 0; index < count; ++index)
    p->channels[index].observed = acquire(p->channels[index].sequence);
}
void exclusive_poll_stop(void* handle) {
  if (handle) static_cast<Poller*>(handle)->stopped.store(true, std::memory_order_release);
}
int exclusive_poll_destroy(void* handle) {
  auto* p = static_cast<Poller*>(handle);
  if (!p) return 0;
  if (p->reading.load(std::memory_order_acquire)) return -1;
  delete p;
  return 0;
}
}
