// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <deque>
#include <mutex>

#include "taichi/codegen/llvm/compiled_kernel_data.h"
#include "taichi/runtime/llvm/kernel_launcher.h"

namespace taichi::lang {
namespace cuda {

class KernelLauncher : public LLVM::KernelLauncher {
  using Base = LLVM::KernelLauncher;

  struct Context {
    JITModule *jit_module{nullptr};
    std::vector<std::pair<std::vector<int>, Callable::Parameter>> parameters;
    std::vector<OffloadedTask> offloaded_tasks;
    // Set after the first launch; selects the first-launch profiler scope.
    bool launched{false};
  };

 public:
  using Base::Base;
  ~KernelLauncher() override;

  void launch_llvm_kernel(Handle handle, LaunchContextBuilder &ctx) override;
  Handle register_llvm_kernel(
      const LLVM::CompiledKernelData &compiled) override;

 private:
  bool on_cuda_device(void *ptr);
  // Device memory of at least |size| bytes for the result and argument buffers
  // of one launch. The next call may return the same memory.
  char *get_launch_buffer(std::size_t size);

  // The launch buffer is kept from launch to launch and is not taken from the
  // CUDA memory pool. The pool also holds the fields and returns its unused
  // memory to the driver at every synchronization once it has more than its
  // release threshold. When the fields fill the pool, a small allocation per
  // launch would make the driver map and release a block each time, which takes
  // milliseconds.
  //
  // One buffer serves any number of launches in flight: the copy of the
  // arguments, the tasks and the copy of the results are queued in this order,
  // so the copy of the next launch runs after the tasks of this one.
  // |launch_mutex_| keeps the commands of two host threads apart.
  // The copies stay on the null stream, which waits for all blocking streams,
  // so the order also holds when CUDAContext::set_stream() changes the launch
  // stream between launches. It does not hold for a launch stream made with
  // CU_STREAM_NON_BLOCKING: its owner must wait for each launch before the
  // next one.
  std::mutex launch_mutex_;
  char *launch_buffer_{nullptr};
  std::size_t launch_buffer_size_{0};

  // A deque, because a launch holds a reference to its context and registering
  // another kernel must not move it.
  std::deque<Context> contexts_;
};

}  // namespace cuda
}  // namespace taichi::lang
