// SPDX-License-Identifier: Apache-2.0
// Canonical Host pages remain registered for the lifetime of this transport.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <unistd.h>

#ifndef EXPERT_STAGING_CPU_TEST
  #include <torch_npu/csrc/core/npu/NPUStream.h>
  #include <torch_npu/csrc/core/npu/NPUGuard.h>
  #include <acl/acl.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
// Internal registration granularity; no model-dependent tuning is needed.
constexpr int64_t kRegistrationChunkBytes = 1LL << 30;
int64_t ns(Clock::duration d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
struct Region {
  uintptr_t pointer;
  int64_t bytes;
};
struct TransferSpan {
  int64_t offset, bytes;
};
struct Source {
  uintptr_t pointer;
  int64_t bytes, numel;
  at::ScalarType dtype;
  std::vector<int64_t> shape, stride;
  std::vector<TransferSpan> spans;
};
struct Destination {
  at::Tensor tensor;  // Undefined for raw physical/NZ storage.
  uintptr_t pointer;
  int64_t bytes;
};
struct Copy {
  Source source;
  Destination destination;
  at::Tensor scratch;
};
#ifdef EXPERT_STAGING_CPU_TEST
struct Pending {
  std::thread thread;
  std::exception_ptr error;
};
#endif

class Transfer {
 public:
  Transfer(int device, int delay_us) : device_(device), delay_us_(delay_us) {
    TORCH_CHECK(device >= 0 && delay_us >= 0, "invalid device or DMA delay");
#ifndef EXPERT_STAGING_CPU_TEST
    TORCH_CHECK(delay_us == 0, "DMA delay is CPU-test-only");
#endif
  }
  ~Transfer() {
    // Normal close happens while the manager still owns a live NPU context.
    if (!closed_) {
      try {
        close_impl();
      } catch (...) {
        std::terminate();
      }
    }
  }

  void register_region(uintptr_t ptr, int64_t bytes) {
    auto lock = exclusive();
    TORCH_CHECK(!closed_ && !poisoned_, "pinned transport is closed or poisoned");
    auto page = sysconf(_SC_PAGESIZE);
    TORCH_CHECK(page > 0 && ptr && bytes > 0 && ptr % page == 0 && bytes % page == 0,
                "pinned region must contain whole aligned pages");
    TORCH_CHECK(bytes <= std::numeric_limits<uintptr_t>::max() - ptr, "region overflow");
    for (const auto& r : regions_)
      TORCH_CHECK(ptr + bytes <= r.pointer || r.pointer + r.bytes <= ptr, "overlapping pinned regions");
    registrations_.reserve(registrations_.size() + (bytes - 1) / kRegistrationChunkBytes + 1);
    regions_.reserve(regions_.size() + 1);
#ifndef EXPERT_STAGING_CPU_TEST
    c10_npu::NPUGuard guard(device_);
#endif
    for (int64_t offset = 0; offset < bytes;) {
      auto count = std::min(kRegistrationChunkBytes, bytes - offset);
      auto pointer = ptr + offset;
#ifndef EXPERT_STAGING_CPU_TEST
      auto code = aclrtHostRegisterV2(reinterpret_cast<void*>(pointer), count, ACL_HOST_REG_PINNED);
      TORCH_CHECK(code == ACL_SUCCESS, "aclrtHostRegisterV2(PINNED) failed: ", code, "; region_bytes=", bytes,
                  ", offset=", offset, ", chunk_bytes=", count,
                  ". Check CANN/driver support and this process's memlock/Host memory limits.");
#endif
      registrations_.push_back({pointer, count});
      registered_bytes_ += count;
      offset += count;
    }
    regions_.push_back({ptr, bytes});
  }

  int64_t add_source(uintptr_t ptr, int64_t bytes, at::Tensor prototype, std::vector<int64_t> shape,
                     std::vector<int64_t> stride) {
    auto lock = exclusive();
    TORCH_CHECK(!closed_ && !poisoned_ && ptr && bytes > 0, "invalid source or closed transport");
    int64_t region_offset = -1;
    for (const auto& r : regions_)
      if (ptr >= r.pointer && ptr - r.pointer < static_cast<uint64_t>(r.bytes) &&
          bytes <= r.bytes - static_cast<int64_t>(ptr - r.pointer))
        region_offset = static_cast<int64_t>(ptr - r.pointer);
    TORCH_CHECK(region_offset >= 0, "source exceeds registered canonical mapping");
    TORCH_CHECK(prototype.device().is_cpu() && bytes % prototype.element_size() == 0, "invalid source dtype/size");
    TORCH_CHECK(shape.size() == stride.size(), "invalid source shape/stride");
    int64_t span = 1, numel = 1, elements = bytes / prototype.element_size();
    for (size_t i = 0; i < shape.size(); ++i) {
      TORCH_CHECK(shape[i] > 0 && stride[i] >= 0, "invalid source dimensions");
      TORCH_CHECK(shape[i] == 1 || stride[i] <= (elements - span) / (shape[i] - 1), "source view exceeds field");
      span += (shape[i] - 1) * stride[i];
      TORCH_CHECK(shape[i] <= std::numeric_limits<int64_t>::max() / numel, "source numel overflow");
      numel *= shape[i];
    }
    // A pinned mapping can contain several independently registered DMA
    // segments. Ascend950 requires each H2D request to fit a single segment.
    // Precompute the cuts once, including for logical fields uploaded to scratch.
    std::vector<TransferSpan> spans;
    for (int64_t offset = 0; offset < bytes;) {
      auto available = kRegistrationChunkBytes - (region_offset + offset) % kRegistrationChunkBytes;
      auto count = std::min(bytes - offset, available);
      spans.push_back({offset, count});
      offset += count;
    }
    sources_.push_back(
        {ptr, bytes, numel, prototype.scalar_type(), std::move(shape), std::move(stride), std::move(spans)});
    return sources_.size() - 1;
  }

  int64_t add_destination(at::Tensor tensor, uintptr_t ptr, int64_t bytes) {
    auto lock = exclusive();
    if (ptr) tensor = at::Tensor();
    TORCH_CHECK(!closed_ && !poisoned_ && bytes > 0 && (tensor.defined() || ptr), "invalid destination");
#ifndef EXPERT_STAGING_CPU_TEST
    if (tensor.defined())
      TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 && tensor.device().index() == device_,
                  "logical destination must be on the pinned transport's NPU");
#endif
    destinations_.push_back({std::move(tensor), ptr, bytes});
    return destinations_.size() - 1;
  }

  void run(const std::vector<int64_t>& source_ids, const std::vector<int64_t>& destination_ids) {
    auto lock = exclusive();
    TORCH_CHECK(!closed_ && !poisoned_, "pinned transport is closed or poisoned");
    TORCH_CHECK(source_ids.size() == destination_ids.size(), "descriptor size mismatch");
    auto start = Clock::now();
    // Validate the entire batch before any DMA is submitted.
    for (size_t i = 0; i < source_ids.size(); ++i) {
      TORCH_CHECK(source_ids[i] >= 0 && source_ids[i] < static_cast<int64_t>(sources_.size()) &&
                      destination_ids[i] >= 0 && destination_ids[i] < static_cast<int64_t>(destinations_.size()),
                  "invalid descriptor ID");
      const auto& s = sources_[source_ids[i]];
      const auto& d = destinations_[destination_ids[i]];
      TORCH_CHECK(s.bytes == d.bytes, "source/destination physical byte mismatch");
      if (d.tensor.defined()) TORCH_CHECK(s.numel == d.tensor.numel(), "logical destination shape mismatch");
    }
    stats_.assign(6, 0);
    if (source_ids.empty()) return;
#ifndef EXPERT_STAGING_CPU_TEST
    c10_npu::NPUGuard guard(device_);
    auto options = at::TensorOptions().dtype(at::kByte).device(c10::Device(c10::DeviceType::PrivateUse1, device_));
#else
    auto options = at::TensorOptions().dtype(at::kByte);
#endif
    std::vector<Copy> copies;
    copies.reserve(source_ids.size());
    size_t slot = 0;
    for (size_t i = 0; i < source_ids.size(); ++i) {
      const auto& s = sources_[source_ids[i]];
      const auto& d = destinations_[destination_ids[i]];
      at::Tensor scratch;
      if (d.tensor.defined()) {
        // One scratch range per occurrence, so repeated destinations remain ordered.
        if (slot == scratch_.size()) scratch_.emplace_back();
        if (!scratch_[slot].defined() || scratch_[slot].numel() < s.bytes) {
          if (scratch_[slot].defined()) references_.push_back(scratch_[slot]);
          scratch_[slot] = at::empty({s.bytes}, options);
        }
        scratch = scratch_[slot++].narrow(0, 0, s.bytes);
      }
      copies.push_back({s, d, scratch});
      stats_[0] += s.bytes;
      stats_[5] += s.spans.size();
    }
    stats_[1] = copies.size();
    for (const auto& t : scratch_) stats_[2] += t.numel();
    try {
#ifndef EXPERT_STAGING_CPU_TEST
      stream_ = c10_npu::getCurrentNPUStream(device_);
      auto raw_stream = stream_->stream(true);  // Flush earlier queued tensor/derived-scale operations.
      auto submit = Clock::now();
      // No Host memcpy or per-expert waits. Enqueue all H2D before conversions.
      for (size_t i = 0; i < copies.size(); ++i) {
        const auto& copy = copies[i];
        const auto& s = copy.source;
        auto dst =
            copy.scratch.defined() ? reinterpret_cast<uintptr_t>(copy.scratch.data_ptr()) : copy.destination.pointer;
        for (const auto& span : s.spans) {
          auto code = aclrtMemcpyAsync(reinterpret_cast<void*>(dst + span.offset), s.bytes - span.offset,
                                       reinterpret_cast<const void*>(s.pointer + span.offset), span.bytes,
                                       ACL_MEMCPY_HOST_TO_DEVICE, raw_stream);
          TORCH_CHECK(code == ACL_SUCCESS, "pinned expert H2D: ", code, "; source_id=", source_ids[i],
                      " destination_id=", destination_ids[i], " source=", s.pointer + span.offset,
                      " destination=", dst + span.offset, " source_offset=", span.offset, " span_bytes=", span.bytes,
                      " field_bytes=", s.bytes);
        }
      }
      stats_[3] = ns(Clock::now() - submit);
      convert(copies);
      // A later raw submit or synchronize must observe the device conversions.
      stream_->stream(true);
#else
      auto pending = std::make_unique<Pending>();
      auto* status = pending.get();
      auto previous = last_dma_;
      auto done = std::make_shared<std::promise<void> >();
      auto future = done->get_future().share();
      pending_.reserve(pending_.size() + 1);
      status->thread = std::thread([this, status, copies = std::move(copies), previous, done] {
        try {
          if (previous.valid()) previous.wait();
          std::this_thread::sleep_for(std::chrono::microseconds(delay_us_));
          for (const auto& copy : copies) {
            auto dst = copy.scratch.defined() ? reinterpret_cast<uintptr_t>(copy.scratch.data_ptr())
                                              : copy.destination.pointer;
            for (const auto& span : copy.source.spans)
              std::memcpy(reinterpret_cast<void*>(dst + span.offset),
                          reinterpret_cast<const void*>(copy.source.pointer + span.offset), span.bytes);
          }
          convert(copies);
        } catch (...) {
          status->error = std::current_exception();
        }
        done->set_value();
      });
      pending_.push_back(std::move(pending));
      last_dma_ = future;
#endif
      stats_[4] = ns(Clock::now() - start);
    } catch (...) {
      poisoned_ = true;
      // Partial submission still owns every source and scratch until drained.
      synchronize_impl();
      throw;
    }
  }

  void synchronize() {
    auto lock = exclusive();
    synchronize_impl();
  }
  void close() {
    auto lock = exclusive();
    close_impl();
  }
  int64_t registered_bytes() {
    auto lock = exclusive();
    return registered_bytes_;
  }
  std::vector<int64_t> stats() {
    auto lock = exclusive();
    return stats_;
  }

 private:
  std::unique_lock<std::mutex> exclusive() {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    TORCH_CHECK(lock.owns_lock(), "overlapping pinned H2D calls");
    return lock;
  }
  void convert(const std::vector<Copy>& copies) {
    for (const auto& copy : copies) {
      if (!copy.scratch.defined()) continue;
      const auto& s = copy.source;
      auto view = copy.scratch.view(s.dtype).as_strided(s.shape, s.stride).reshape(copy.destination.tensor.sizes());
#ifndef EXPERT_STAGING_CPU_TEST
      references_.push_back(view);  // Retain reshape allocations through stream completion.
#endif
      copy.destination.tensor.copy_(view, true);
    }
  }
  void synchronize_impl() {
    if (closed_) return;
#ifndef EXPERT_STAGING_CPU_TEST
    c10_npu::NPUGuard guard(device_);
    if (stream_) check(aclrtSynchronizeStream(stream_->stream(true)), "drain pinned H2D stream");
#else
    std::exception_ptr error;
    for (auto& p : pending_) {
      if (p->thread.joinable()) p->thread.join();
      if (p->error && !error) error = p->error;
    }
    pending_.clear();
    if (error) {
      poisoned_ = true;
      std::rethrow_exception(error);
    }
#endif
    references_.clear();
  }
  void close_impl() {
    if (closed_) return;
    synchronize_impl();
#ifndef EXPERT_STAGING_CPU_TEST
    c10_npu::NPUGuard guard(device_);
#endif
    // Keep failed registrations and mappings alive if unregistration fails.
    while (!registrations_.empty()) {
      const auto& r = registrations_.back();
#ifndef EXPERT_STAGING_CPU_TEST
      check(aclrtHostUnregister(reinterpret_cast<void*>(r.pointer)), "unregister canonical Host pages");
#endif
      registered_bytes_ -= r.bytes;
      registrations_.pop_back();
    }
    regions_.clear();
    sources_.clear();
    destinations_.clear();
    scratch_.clear();
    closed_ = true;
  }
#ifndef EXPERT_STAGING_CPU_TEST
  static void check(aclError code, const char* what) { TORCH_CHECK(code == ACL_SUCCESS, what, ": ", code); }
  std::optional<c10_npu::NPUStream> stream_;
#else
  std::vector<std::unique_ptr<Pending> > pending_;
  std::shared_future<void> last_dma_;
#endif
  std::mutex mutex_;
  int device_, delay_us_;
  bool closed_ = false, poisoned_ = false;
  int64_t registered_bytes_ = 0;
  std::vector<Region> regions_, registrations_;
  std::vector<Source> sources_;
  std::vector<Destination> destinations_;
  std::vector<at::Tensor> scratch_, references_;
  std::vector<int64_t> stats_ = std::vector<int64_t>(6, 0);
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  py::class_<Transfer>(m, "Transfer", py::module_local())
      .def(py::init<int, int>())
      .def("register_region", &Transfer::register_region, py::call_guard<py::gil_scoped_release>())
      .def("add_source", &Transfer::add_source, py::call_guard<py::gil_scoped_release>())
      .def("add_destination", &Transfer::add_destination, py::call_guard<py::gil_scoped_release>())
      .def("run", &Transfer::run, py::call_guard<py::gil_scoped_release>())
      .def("synchronize", &Transfer::synchronize, py::call_guard<py::gil_scoped_release>())
      .def("close", &Transfer::close, py::call_guard<py::gil_scoped_release>())
      .def("registered_bytes", &Transfer::registered_bytes, py::call_guard<py::gil_scoped_release>())
      .def("stats", &Transfer::stats, py::call_guard<py::gil_scoped_release>());
}
