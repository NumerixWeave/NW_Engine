// Modified for NW Engine by Shmuel Osovski, 2026; the LLVM 22 changes draw on
// Quadrants pull request 394 by Hugh Perkins. See PROVENANCE.md.

#define TI_RUNTIME_HOST
#include "cuda_context.h"

#include <atomic>
#include <cstdlib>
#include <string_view>
#include <unordered_map>
#include <mutex>

#include "taichi/system/threading.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/cuda/cuda_profiler.h"
#include "taichi/util/offline_cache.h"

namespace taichi::lang {

namespace {

// Digits-only NVPTX targets known to LLVM 22 that an override may name. For a
// target it does not know, LLVM only prints a warning and emits code for a
// generic processor, so such a request is refused here instead. Targets below
// sm_70 are left out: the runtime would take its pre-Volta paths while the
// Python warp intrinsics, which check the device's capability, would still
// emit sm_70 instructions into the same module.
constexpr int kNvptxTargets[] = {70, 72,  75,  80,  86,  87,  88, 89,
                                 90, 100, 101, 103, 110, 120, 121};

std::atomic<CUDAContext *> created_instance{nullptr};

// Returns the compute capability that CUDA code is emitted for. That is the
// device's own (`device_cc`) unless the diagnostic environment variable
// TI_NW_CUDA_TARGET names another target, such as "sm_86". A malformed value,
// a target above the device or one LLVM does not know is an error: ignoring
// it would make a measurement report a target that was not used.
int read_emitted_compute_capability(int device_cc, int cc_major, int cc_minor) {
  const char *env = std::getenv("TI_NW_CUDA_TARGET");
  if (env == nullptr || env[0] == '\0') {
    return device_cc;
  }
  const std::string value(env);
  const std::string digits = value.size() > 3 ? value.substr(3) : "";
  const bool well_formed =
      value.rfind("sm_", 0) == 0 &&
      (digits.size() == 2 || digits.size() == 3) && digits[0] != '0' &&
      digits.find_first_not_of("0123456789") == std::string::npos;
  if (!well_formed) {
    TI_ERROR(
        "TI_NW_CUDA_TARGET='{}' is not a CUDA target name: expected sm_ "
        "followed by two or three digits, such as sm_86. Leave it unset or "
        "empty to emit for the device's own capability.",
        value);
  }
  const int requested = std::stoi(digits);
  if (requested > device_cc) {
    TI_ERROR(
        "TI_NW_CUDA_TARGET='{}' is above what this device can run: its "
        "compute capability is {}.{}, so the highest target is sm_{}.",
        value, cc_major, cc_minor, device_cc);
  }
  for (int cc : kNvptxTargets) {
    if (cc == requested) {
      TI_INFO(
          "TI_NW_CUDA_TARGET: emitting CUDA code for {} on a device of "
          "compute capability {}.{}",
          value, cc_major, cc_minor);
      return requested;
    }
  }
  TI_ERROR(
      "TI_NW_CUDA_TARGET='{}' is not an accepted target: it must be an LLVM "
      "22 NVPTX target from sm_70 up, such as sm_80, sm_86, sm_89, sm_90 or "
      "sm_120. Targets below sm_70 are not accepted because the warp "
      "intrinsics are checked against the device, not the emitted target.",
      value);
}

// Returns the value of a diagnostic on/off switch of the CUDA optimisation
// pipeline: `fallback` when the variable is unset or empty, otherwise "0" or
// "1". Any other value is an error, for the same reason as a bad target: a
// measurement must not report a setting that was not used.
bool read_pipeline_switch(const char *name, bool fallback) {
  const char *env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') {
    return fallback;
  }
  const std::string value(env);
  if (value != "0" && value != "1") {
    TI_ERROR(
        "{}='{}' is not accepted: expected 0 or 1. Leave it unset or empty "
        "for the default ({}).",
        name, value, fallback ? 1 : 0);
  }
  const bool on = value == "1";
  TI_INFO("{}: CUDA optimisation pipeline option set to {}", name,
          on ? 1 : 0);
  return on;
}

}  // namespace

CUDAContext::CUDAContext()
    : profiler_(nullptr),
      driver_(CUDADriver::get_instance_without_context()),
      stream_(nullptr) {
  // The pipeline switches are read before any CUDA call, so that an invalid
  // value raises without having initialized the driver or retained the
  // primary context. Loop unrolling is on by default: Taichi lowers a
  // non-static `for i in range(n)` over a local vector or matrix to a loop
  // that indexes a local array with the loop variable, and on CUDA such an
  // array can only be promoted to registers once the loop is fully unrolled;
  // rolled, it stays in per-thread local memory. SLP vectorisation keeps its
  // default (on).
  loop_unroll_ = read_pipeline_switch("TI_NW_CUDA_LOOP_UNROLL", true);
  slp_vectorize_ = read_pipeline_switch("TI_NW_CUDA_SLP", true);

  // CUDA initialization
  dev_count_ = 0;
  driver_.init(0);
  driver_.device_get_count(&dev_count_);
  driver_.device_get(&device_, 0);

  char name[128];
  driver_.device_get_name(name, 128, device_);

  TI_TRACE("Using CUDA device [id=0]: {}", name);

  int cc_major, cc_minor;
  driver_.device_get_attribute(
      &cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_);
  driver_.device_get_attribute(
      &cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_);

  int device_supports_mem_pool = 0;
  if (driver_.get_version_major() > 11 ||
      (driver_.get_version_major() == 11 && driver_.get_version_minor() >= 2)) {
    driver_.device_get_attribute(&device_supports_mem_pool,
                                 CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
                                 device_);
  } else {
    TI_WARN(
        "Please consider upgrade your nvidia driver for better device memory "
        "pool"
        "support. Current driver supports CUDA {}.{}, we recommend driver "
        "version"
        "above 470 (CUDA 11.2).",
        driver_.get_version_major(), driver_.get_version_minor());
    device_supports_mem_pool = 0;
  }

  if (device_supports_mem_pool) {
    supports_mem_pool_ = true;
    void *default_mem_pool;
    driver_.device_get_default_mem_pool(&default_mem_pool, device_);
    // Let the memory pool have 128MB
    // TODO: make this configurable after we let the memory pool replace the
    // preallocated memory
    constexpr uint64 kMemPoolReleaseThreshold = 1048576 * 128;
    driver_.mem_pool_set_attribute(default_mem_pool,
                                   CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                                   (void *)&kMemPoolReleaseThreshold);
  }

  TI_TRACE("CUDA Device Compute Capability: {}.{}", cc_major, cc_minor);
  driver_.primary_context_retain(&context_, 0);
  driver_.context_set_current(context_);

  const auto GB = std::pow(1024.0, 3.0);
  TI_TRACE("Total memory {:.2f} GB; free memory {:.2f} GB",
           get_total_memory() / GB, get_free_memory() / GB);

  compute_capability_ = cc_major * 10 + cc_minor;

  if (compute_capability_ > 121) {
    compute_capability_ = 121;
  }

  driver_.device_get_attribute(
      &max_shared_memory_bytes_,
      CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device_);

  const char *ptx_cache = std::getenv("TI_NW_CUDA_PTX_CACHE");
  ptx_cache_enabled_ = !ptx_cache || std::string_view(ptx_cache) != "0";
  emitted_compute_capability_ =
      read_emitted_compute_capability(compute_capability_, cc_major, cc_minor);
  mcpu_ = fmt::format("sm_{}", emitted_compute_capability_);

  TI_TRACE("Emitting CUDA code for {}", mcpu_);
}

std::size_t CUDAContext::get_total_memory() {
  std::size_t ret, _;
  driver_.mem_get_info(&_, &ret);
  return ret;
}

std::size_t CUDAContext::get_free_memory() {
  std::size_t ret, _;
  driver_.mem_get_info(&ret, &_);
  return ret;
}

std::string CUDAContext::get_device_name() {
  constexpr uint32_t kMaxNameStringLength = 128;
  char name[kMaxNameStringLength];
  driver_.device_get_name(name, kMaxNameStringLength /*=128*/, device_);
  std::string str(name);
  return str;
}

void CUDAContext::launch(void *func,
                         const std::string &task_name,
                         std::vector<void *> arg_pointers,
                         std::vector<int> arg_sizes,
                         unsigned grid_dim,
                         unsigned block_dim,
                         std::size_t dynamic_shared_mem_bytes) {
  // It is important to keep a handle since in async mode (deleted)
  // a constant folding kernel may happen during a kernel launch
  // then profiler->start and profiler->stop mismatch.
  // TODO: should we keep the handle?

  KernelProfilerBase::TaskHandle task_handle;
  // Kernel launch
  if (profiler_) {
    KernelProfilerCUDA *profiler_cuda =
        dynamic_cast<KernelProfilerCUDA *>(profiler_);
    std::string primal_task_name, key;
    bool valid =
        offline_cache::try_demangle_name(task_name, primal_task_name, key);
    profiler_cuda->trace(task_handle, valid ? primal_task_name : task_name,
                         func, grid_dim, block_dim, 0);
  }

  auto context_guard = CUDAContext::get_instance().get_guard();

  // TODO: remove usages of get_current_program here.
  // Make sure there are not too many threads for the device.
  // Note that the CUDA random number generator does not allow more than
  // [saturating_grid_dim * max_block_dim] threads.

  // These asserts are currently remove so that when GGUI calls CUDA kernels,
  // the grid and block dim won't be limited by the limits set by Program. With
  // these limits, GGUI would have to use kernels with grid strided loops, which
  // is harmful to performance. A simple example of rendering a bunny can drop
  // from 2000FPS to 1000FPS because of this. TI_ASSERT(grid_dim <=
  // get_current_program().config.saturating_grid_dim); TI_ASSERT(block_dim <=
  // get_current_program().config.max_block_dim);

  if (grid_dim > 0) {
    std::lock_guard<std::mutex> _(lock_);
    if (dynamic_shared_mem_bytes > 0) {
      if (dynamic_shared_mem_bytes > max_shared_memory_bytes_) {
        TI_ERROR(
            "Requested dynamic shared memory size of {} bytes, but the device "
            "supports max capacity of {} bytes.",
            dynamic_shared_mem_bytes, max_shared_memory_bytes_);
      }
      driver_.kernel_set_attribute(
          func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          dynamic_shared_mem_bytes);
    }
    driver_.launch_kernel(func, grid_dim, 1, 1, block_dim, 1, 1,
                          dynamic_shared_mem_bytes, stream_,
                          arg_pointers.data(), nullptr);
  }
  if (profiler_)
    profiler_->stop(task_handle);

  if (debug_) {
    driver_.stream_synchronize(stream_);
  }
}

CUDAContext::~CUDAContext() {
  // TODO: restore these?
  /*
  CUDADriver::get_instance().cuMemFree(context_buffer);
  for (auto cudaModule: cudaModules)
      CUDADriver::get_instance().cuModuleUnload(cudaModule);
  CUDADriver::get_instance().cuCtxDestroy(context);
  */
}

CUDAContext &CUDAContext::get_instance() {
  static auto context = [] {
    auto *created = new CUDAContext();
    created_instance.store(created, std::memory_order_release);
    return created;
  }();
  return *context;
}

CUDAContext *CUDAContext::get_instance_if_created() {
  return created_instance.load(std::memory_order_acquire);
}

}  // namespace taichi::lang
