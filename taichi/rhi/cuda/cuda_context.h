// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <mutex>
#include <unordered_map>
#include <thread>

#include "taichi/program/kernel_profiler.h"
#include "taichi/rhi/cuda/cuda_driver.h"

namespace taichi::lang {

// Note:
// It would be ideal to create a CUDA context per Taichi program, yet CUDA
// context creation takes time. Therefore we use a shared context to accelerate
// cases such as unit testing where many Taichi programs are created/destroyed.

class CUDADriver;

class CUDAContext {
 private:
  void *device_;
  void *context_;
  int dev_count_;
  int compute_capability_;
  int emitted_compute_capability_;
  std::string mcpu_;
  std::mutex lock_;
  KernelProfilerBase *profiler_;
  CUDADriver &driver_;
  int max_shared_memory_bytes_;
  bool debug_;
  bool ptx_cache_enabled_;
  bool supports_mem_pool_;
  void *stream_;

 public:
  CUDAContext();

  std::size_t get_total_memory();
  std::size_t get_free_memory();
  std::string get_device_name();

  bool detected() const {
    return dev_count_ != 0;
  }

  void launch(void *func,
              const std::string &task_name,
              std::vector<void *> arg_pointers,
              std::vector<int> arg_sizes,
              unsigned grid_dim,
              unsigned block_dim,
              std::size_t dynamic_shared_mem_bytes);

  void set_profiler(KernelProfilerBase *profiler) {
    profiler_ = profiler;
  }

  void set_debug(bool debug) {
    debug_ = debug;
  }

  // The NVPTX target that code is emitted for, "sm_<emitted capability>".
  std::string get_mcpu() const {
    return mcpu_;
  }

  void *get_context() {
    return context_;
  }

  void make_current() {
    driver_.context_set_current(context_);
  }

  // The device's compute capability as the driver reports it (major * 10 +
  // minor), capped at 121, the highest target this build emits.
  int get_compute_capability() const {
    return compute_capability_;
  }

  // The compute capability that code is emitted for: the device's own, or a
  // lower target requested with TI_NW_CUDA_TARGET. Code generation decisions
  // use this value, so that the code stays valid for the emitted target.
  int get_emitted_compute_capability() const {
    return emitted_compute_capability_;
  }

  bool ptx_cache_enabled() const {
    return ptx_cache_enabled_;
  }

  bool supports_mem_pool() const {
    return supports_mem_pool_;
  }

  ~CUDAContext();

  class ContextGuard {
   private:
    void *old_ctx_;
    void *new_ctx_;

   public:
    explicit ContextGuard(CUDAContext *new_ctx)
        : old_ctx_(nullptr), new_ctx_(new_ctx->context_) {
      CUDADriver::get_instance().context_get_current(&old_ctx_);
      if (old_ctx_ != new_ctx_)
        new_ctx->make_current();
    }

    ~ContextGuard() {
      if (old_ctx_ != new_ctx_) {
        CUDADriver::get_instance().context_set_current(old_ctx_);
      }
    }
  };

  ContextGuard get_guard() {
    return ContextGuard(this);
  }

  std::unique_lock<std::mutex> get_lock_guard() {
    return std::unique_lock<std::mutex>(lock_);
  }

  static CUDAContext &get_instance();

  // The context if this process has created it, otherwise nullptr. Unlike
  // get_instance(), it never initializes CUDA.
  static CUDAContext *get_instance_if_created();

  // Kernel launches follow the selected handle. Argument and result copies,
  // pool operations and program synchronization still use the null stream, so
  // ordering with external work on a non-null stream is not guaranteed.
  void set_stream(void *stream) {
    stream_ = stream;
  }

  void *get_stream() const {
    return stream_;
  }
};

}  // namespace taichi::lang
