// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/runtime/cuda/kernel_launcher.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/jit_cuda.h"
#include "taichi/system/profiler.h"
#include "taichi/util/nw_jit_stats.h"

#include "llvm/Transforms/Utils/Cloning.h"

#include <algorithm>
#include <optional>

namespace taichi::lang {
namespace cuda {

bool KernelLauncher::on_cuda_device(void *ptr) {
  unsigned int attr_val = 0;
  uint32_t ret_code = CUDADriver::get_instance().mem_get_attribute.call(
      &attr_val, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (void *)ptr);

  return ret_code == CUDA_SUCCESS && attr_val == CU_MEMORYTYPE_DEVICE;
}

KernelLauncher::~KernelLauncher() {
  if (launch_buffer_ == nullptr) {
    return;
  }
  // The driver may already be shut down at process exit. A destructor must not
  // throw, so every call here returns its error code.
  auto *context = CUDAContext::get_instance_if_created();
  if (context == nullptr) {
    return;
  }
  auto &driver = CUDADriver::get_instance_without_context();
  void *caller_context = nullptr;
  if (driver.context_get_current.call(&caller_context) != CUDA_SUCCESS ||
      driver.context_set_current.call(context->get_context()) !=
          CUDA_SUCCESS) {
    return;
  }
  // The whole context, because the owner of the launch stream may already have
  // destroyed it.
  driver.context_synchronize.call();
  driver.mem_free.call(launch_buffer_);
  driver.context_set_current.call(caller_context);
}

char *KernelLauncher::get_launch_buffer(std::size_t size) {
  if (size > launch_buffer_size_) {
    auto &driver = CUDADriver::get_instance();
    if (launch_buffer_ != nullptr) {
      // Tasks in flight on any stream may still read the old buffer.
      driver.context_synchronize();
      driver.mem_free(launch_buffer_);
      launch_buffer_ = nullptr;
    }
    const std::size_t new_size =
        std::max({size, 2 * launch_buffer_size_, std::size_t(4096)});
    launch_buffer_size_ = 0;
    driver.malloc((void **)&launch_buffer_, new_size);
    launch_buffer_size_ = new_size;
  }
  return launch_buffer_;
}

void KernelLauncher::launch_llvm_kernel(Handle handle,
                                        LaunchContextBuilder &ctx) {
  std::lock_guard<std::mutex> launch_guard(launch_mutex_);
  TI_ASSERT(handle.get_launch_id() < contexts_.size());
  auto &launcher_ctx = contexts_[handle.get_launch_id()];
  auto *executor = get_runtime_executor();
  auto *cuda_module = launcher_ctx.jit_module;
  const auto &parameters = launcher_ctx.parameters;
  const auto &offloaded_tasks = launcher_ctx.offloaded_tasks;

  CUDAContext::get_instance().make_current();

  // |transfers| is only used for external arrays whose data is originally on
  // host. They are first transferred onto device and that device pointer is
  // stored in |device_ptrs| below. |transfers| saves its original pointer so
  // that we can copy the data back once kernel finishes. as well as the
  // temporary device allocations, which can be freed after kernel finishes. Key
  // is [arg_id, ptr_pos], where ptr_pos is TypeFactory::DATA_PTR_POS_IN_NDARRAY
  // for data_ptr and TypeFactory::GRAD_PTR_POS_IN_NDARRAY for grad_ptr. Value
  // is [host_ptr, temporary_device_alloc]. Invariant: temp_devallocs.size() !=
  // 0 <==> transfer happened.
  std::unordered_map<std::vector<int>, std::pair<void *, DeviceAllocation>,
                     hashing::Hasher<std::vector<int>>>
      transfers;

  // |device_ptrs| stores pointers on device for all arrays args, including
  // external arrays and ndarrays, no matter whether the data is originally on
  // device or host.
  // This is the source of truth for us to look for device pointers used in CUDA
  // kernels.
  std::unordered_map<std::vector<int>, void *,
                     hashing::Hasher<std::vector<int>>>
      device_ptrs;

  // The results come first, then the arguments at a multiple of 256 bytes.
  const std::size_t arg_buffer_offset =
      (std::max(ctx.result_buffer_size, sizeof(uint64)) + 255) / 256 * 256;
  char *device_result_buffer =
      get_launch_buffer(arg_buffer_offset + ctx.arg_buffer_size);
  ctx.get_context().runtime = executor->get_llvm_runtime();

  for (int i = 0; i < (int)parameters.size(); i++) {
    const auto &kv = parameters[i];
    const auto &key = kv.first;
    const auto &parameter = kv.second;
    if (parameter.is_array) {
      const auto arr_sz = ctx.array_runtime_sizes[key];
      // Note: both numpy and PyTorch support arrays/tensors with zeros
      // in shapes, e.g., shape=(0) or shape=(100, 0, 200). This makes
      // `arr_sz` zero.
      if (arr_sz == 0) {
        continue;
      }

      std::vector<int> data_ptr_idx = key;
      data_ptr_idx.push_back(TypeFactory::DATA_PTR_POS_IN_NDARRAY);
      auto data_ptr = ctx.array_ptrs[data_ptr_idx];
      std::vector<int> grad_ptr_idx = key;
      grad_ptr_idx.push_back(TypeFactory::GRAD_PTR_POS_IN_NDARRAY);

      auto grad_ptr = ctx.array_ptrs[grad_ptr_idx];
      if (ctx.device_allocation_type[key] ==
          LaunchContextBuilder::DevAllocType::kNone) {
        // External array
        // Note: assuming both data & grad are on the same device
        if (on_cuda_device(data_ptr)) {
          // data_ptr is a raw ptr on CUDA device
          device_ptrs[data_ptr_idx] = data_ptr;
          device_ptrs[grad_ptr_idx] = grad_ptr;
        } else {
          DeviceAllocation devalloc = executor->allocate_memory_on_device(
              arr_sz, (uint64 *)device_result_buffer);
          device_ptrs[data_ptr_idx] =
              executor->get_device_alloc_info_ptr(devalloc);
          transfers[data_ptr_idx] = {data_ptr, devalloc};

          CUDADriver::get_instance().memcpy_host_to_device(
              (void *)device_ptrs[data_ptr_idx], data_ptr, arr_sz);
          if (grad_ptr != nullptr) {
            DeviceAllocation grad_devalloc =
                executor->allocate_memory_on_device(
                    arr_sz, (uint64 *)device_result_buffer);
            device_ptrs[grad_ptr_idx] =
                executor->get_device_alloc_info_ptr(grad_devalloc);
            transfers[grad_ptr_idx] = {grad_ptr, grad_devalloc};

            CUDADriver::get_instance().memcpy_host_to_device(
                (void *)device_ptrs[grad_ptr_idx], grad_ptr, arr_sz);
          } else {
            device_ptrs[grad_ptr_idx] = nullptr;
          }
        }

        ctx.set_ndarray_ptrs(key, (uint64)device_ptrs[data_ptr_idx],
                             (uint64)device_ptrs[grad_ptr_idx]);
      } else if (arr_sz > 0) {
        // Ndarray
        DeviceAllocation *ptr = static_cast<DeviceAllocation *>(data_ptr);
        // Unwrapped raw ptr on device
        device_ptrs[data_ptr_idx] = executor->get_device_alloc_info_ptr(*ptr);

        if (grad_ptr != nullptr) {
          ptr = static_cast<DeviceAllocation *>(grad_ptr);
          device_ptrs[grad_ptr_idx] = executor->get_device_alloc_info_ptr(*ptr);
        } else {
          device_ptrs[grad_ptr_idx] = nullptr;
        }

        ctx.set_ndarray_ptrs(key, (uint64)device_ptrs[data_ptr_idx],
                             (uint64)device_ptrs[grad_ptr_idx]);
      }
    } else if (parameter.is_argpack) {
      std::vector<int> data_ptr_idx = key;
      data_ptr_idx.push_back(TypeFactory::DATA_PTR_POS_IN_ARGPACK);
      auto *argpack = ctx.argpack_ptrs[key];
      auto argpack_ptr = argpack->get_device_allocation();
      device_ptrs[data_ptr_idx] =
          executor->get_device_alloc_info_ptr(argpack_ptr);
      if (key.size() == 1) {
        ctx.set_argpack_ptr(key, (uint64)device_ptrs[data_ptr_idx]);
      } else {
        auto key_parent = key;
        key_parent.pop_back();
        auto *argpack_parent = ctx.argpack_ptrs[key_parent];
        argpack_parent->set_arg_nested_argpack_ptr(
            key.back(), (uint64)device_ptrs[data_ptr_idx]);
      }
    }
  }
  if (transfers.size() > 0) {
    CUDADriver::get_instance().stream_synchronize(nullptr);
  }
  char *host_result_buffer = (char *)ctx.get_context().result_buffer;
  if (ctx.result_buffer_size > 0) {
    ctx.get_context().result_buffer = (uint64 *)device_result_buffer;
  }
  // The grid of each task. Bounds are read from the host's argument buffer, so
  // this must come before the context is pointed at the device's copy below.
  std::vector<int> grid_dims;
  grid_dims.reserve(offloaded_tasks.size());
  for (const auto &task : offloaded_tasks) {
    int grid_dim = task.grid_dim;
    if (task.grid_from_args) {
      const int32 begin = task.range_begin_arg.empty()
                              ? task.range_begin
                              : ctx.get_struct_arg<int32>(task.range_begin_arg);
      const int32 end = task.range_end_arg.empty()
                            ? task.range_end
                            : ctx.get_struct_arg<int32>(task.range_end_arg);
      grid_dim = OffloadedTask::get_range_for_grid_dim(
          task.grid_dim, task.block_dim, begin, end);
    }
    grid_dims.push_back(grid_dim);
  }
  char *host_arg_buffer = ctx.get_context().arg_buffer;
  if (ctx.arg_buffer_size > 0) {
    char *device_arg_buffer = device_result_buffer + arg_buffer_offset;
    CUDADriver::get_instance().memcpy_host_to_device_async(
        device_arg_buffer, ctx.get_context().arg_buffer, ctx.arg_buffer_size,
        nullptr);
    ctx.get_context().arg_buffer = device_arg_buffer;
  }

  {
    // The task launches of the first launch of this kernel in this program.
    // Inside it, cuda_module_get_function is the lookups of the functions
    // that registering the kernel did not look up; the rest is the launch
    // calls (asynchronous: no GPU execution time).
    std::optional<taichi::ScopedProfiler> first_launch_profiler;
    if (!launcher_ctx.launched) {
      first_launch_profiler.emplace("cuda_first_launch_tasks");
    }
    for (std::size_t i = 0; i < offloaded_tasks.size(); i++) {
      const auto &task = offloaded_tasks[i];
      TI_TRACE("Launching kernel {}<<<{}, {}>>>", task.name, grid_dims[i],
               task.block_dim);
      cuda_module->launch(task.name, grid_dims[i], task.block_dim, 0,
                          {&ctx.get_context()}, {});
    }
  }
  launcher_ctx.launched = true;
  // Each launch took its own copy of the context. The next launch uses the
  // device buffers, so |ctx| goes back to the host's, which it owns.
  ctx.get_context().arg_buffer = host_arg_buffer;
  ctx.get_context().result_buffer = (uint64 *)host_result_buffer;
  if (ctx.result_buffer_size > 0) {
    CUDADriver::get_instance().memcpy_device_to_host_async(
        host_result_buffer, device_result_buffer, ctx.result_buffer_size,
        nullptr);
  }
  // copy data back to host
  if (transfers.size() > 0) {
    CUDADriver::get_instance().stream_synchronize(nullptr);
    for (auto itr = transfers.begin(); itr != transfers.end(); itr++) {
      auto &idx = itr->first;
      auto arg_id = idx;
      arg_id.pop_back();
      CUDADriver::get_instance().memcpy_device_to_host(
          itr->second.first, (void *)device_ptrs[idx],
          ctx.array_runtime_sizes[arg_id]);
      executor->deallocate_memory_on_device(itr->second.second);
    }
  }
}

KernelLauncher::Handle KernelLauncher::register_llvm_kernel(
    const LLVM::CompiledKernelData &compiled) {
  TI_ASSERT(compiled.arch() == Arch::cuda);

  if (!compiled.get_handle()) {
    TI_PROFILER("cuda_register_llvm_kernel");
    auto handle = make_handle();
    auto index = handle.get_launch_id();
    if (index >= (int)contexts_.size()) {
      contexts_.resize(index + 1);
    }

    auto &ctx = contexts_[index];
    auto *executor = get_runtime_executor();

    const auto &data = compiled.get_internal_data().compiled_data;
    auto &session = executor->cuda_jit_session();
    auto &stats = nw_jit_stats::counters();
    nw_jit_stats::add(stats.kernel_modules);
    std::string stamp;
    const bool eligible = compiled.ptx_eligible;
    if (eligible) {
      stamp = session.ptx_stamp();
      if (!compiled.ptx.empty()) {
        if (compiled.ptx_stamp == stamp) {
          TI_PROFILER("cuda_add_kernel_module");
          ctx.jit_module = session.load_ptx(compiled.ptx, 0, &data.tasks);
        }
        if (ctx.jit_module) {
          nw_jit_stats::add(stats.ptx_cache_hits);
        } else {
          compiled.ptx.clear();
          nw_jit_stats::add(stats.ptx_cache_rejected);
        }
      }
    } else {
      nw_jit_stats::add(stats.ptx_cache_bypassed);
    }
    if (!ctx.jit_module) {
      taichi::ScopedProfiler clone_profiler("cuda_register_clone_module");
      auto module = llvm::CloneModule(*data.module);
      clone_profiler.stop();
      TI_PROFILER("cuda_add_kernel_module");
      std::string emitted;
      ctx.jit_module = session.compile_and_load(std::move(module), 0,
                                                eligible ? &emitted : nullptr);
      if (eligible) {
        for (const auto &task : data.tasks)
          ctx.jit_module->lookup_function(task.name);
        compiled.ptx_stamp = std::move(stamp);
        compiled.ptx = std::move(emitted);
        if (compiled.queue_ptx_rewrite)
          compiled.queue_ptx_rewrite();
      }
    }
    ctx.parameters = compiled.get_internal_data().args;
    ctx.offloaded_tasks = data.tasks;

    compiled.set_handle(handle);
  }
  return *compiled.get_handle();
}

}  // namespace cuda
}  // namespace taichi::lang
