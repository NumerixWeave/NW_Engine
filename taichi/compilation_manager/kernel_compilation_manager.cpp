// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/compilation_manager/kernel_compilation_manager.h"

#include <algorithm>
#include <system_error>

#if defined(TI_WITH_CUDA)
#include "taichi/codegen/llvm/compiled_kernel_data.h"
#include "taichi/rhi/cuda/cuda_context.h"
#endif

#include "taichi/analysis/offline_cache_util.h"
#include "taichi/codegen/compiled_kernel_data.h"
#include "taichi/system/profiler.h"
#include "taichi/util/nw_jit_stats.h"
#include "taichi/util/offline_cache.h"

namespace taichi::lang {

namespace offline_cache {

template <>
struct CacheCleanerUtils<CacheData> {
  using MetadataType = CacheData;
  using KernelMetaData = typename MetadataType::KernelMetadata;

  static bool save_debugging_metadata(const CacheCleanerConfig &config,
                                      const std::string &lock_path,
                                      const MetadataType &data) {
    return true;
  }

  // To get cache files name
  static std::vector<std::string> get_cache_files(
      const CacheCleanerConfig &config,
      const KernelMetaData &kernel_meta) {
    auto fn = fmt::format(KernelCompilationManager::kCacheFilenameFormat,
                          kernel_meta.kernel_key);
    return {fn};
  }

  // To remove other files except cache files and offline cache metadta files
  static void remove_other_files(const CacheCleanerConfig &config) {
    // Do nothing
  }

  // To check if a file is cache file
  static bool is_valid_cache_file(const CacheCleanerConfig &config,
                                  const std::string &name) {
    std::string ext = filename_extension(name);
    return ext == kTiCacheFilenameExt;
  }
};

}  // namespace offline_cache

KernelCompilationManager::KernelCompilationManager(Config config)
    : config_(std::move(config)) {
  TI_DEBUG("Create KernelCompilationManager with offline_cache_file_path = {}",
           config_.offline_cache_path);
  auto filepath = join_path(config_.offline_cache_path, kMetadataFilename);
  // POSIX rename preserves open readers. Windows needs the reader to close.
#if defined(TI_PLATFORM_WINDOWS)
  if (!path_exists(filepath)) {
    TI_DEBUG("Offline cache metadata file {} not found", filepath);
    return;
  }
  auto lock_path = join_path(config_.offline_cache_path, kMetadataLockName);
  CacheFileLock lock(lock_path, kCacheSkipTimeout);
  if (!lock) {
    TI_WARN("Could not lock {}: {}. Skipping kernel cache metadata load.",
            lock_path, lock.failure_message());
    return;
  }
#endif
  offline_cache::load_metadata_with_checking(cached_data_, filepath);
}

const CompiledKernelData &KernelCompilationManager::load_or_compile(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def,
    bool allow_ptx) {
  taichi::ScopedProfiler key_profiler("kcm_make_kernel_key");
  const auto kernel_key = make_kernel_key(compile_config, caps, kernel_def);
  key_profiler.stop();
  const auto cache_mode = get_cache_mode(compile_config, kernel_def);
  taichi::ScopedProfiler lookup_profiler("kcm_try_load_cached_kernel");
  bool ptx_eligible = false;
#if defined(TI_WITH_CUDA)
  ptx_eligible = compile_config.arch == Arch::cuda && allow_ptx &&
                 cache_mode == CacheData::MemAndDiskCache &&
                 kernel_def.cuda_ptx_safe &&
                 compile_config.quant_opt_store_fusion &&
                 compile_config.quant_opt_atomic_demotion &&
                 !compile_config.print_kernel_llvm_ir &&
                 !compile_config.print_kernel_llvm_ir_optimized &&
                 CUDAContext::get_instance().ptx_cache_enabled();
#endif
  auto cached_kernel = try_load_cached_kernel(
      kernel_def, kernel_key, compile_config.arch, cache_mode, ptx_eligible);
  lookup_profiler.stop();
  if (cached_kernel) {
    return *cached_kernel;
  }
  nw_jit_stats::add(nw_jit_stats::counters().cache_misses);
  TI_PROFILER("kcm_compile_and_cache_kernel");
  auto &compiled =
      compile_and_cache_kernel(kernel_key, compile_config, caps, kernel_def);
  compiled.ptx_eligible = ptx_eligible;
  return compiled;
}

void KernelCompilationManager::dump() {
  TI_PROFILER("kcm_dump");
  const auto count = std::count_if(
      caching_kernels_.begin(), caching_kernels_.end(), [](const auto &entry) {
        return entry.second.cache_mode == CacheData::MemAndDiskCache;
      });
  if (count == 0 && ptx_rewrites_.empty()) {
    // Release memory-only entries here as well: they own backend objects
    // that must not outlive the program this manager belongs to.
    caching_kernels_.clear();
    return;
  }

  // The cache is optional: a failure to use it must not reach the caller, which
  // is finalizing the program. The entries are released all the same.
  auto discard = [&] {
    ptx_rewrites_.clear();
    caching_kernels_.clear();
  };
  const auto pending = count + ptx_rewrites_.size();
  std::error_code ec;
  std::filesystem::create_directories(config_.offline_cache_path, ec);
  if (ec) {
    TI_WARN("Could not create {}: {}. {} compiled kernels were not written.",
            config_.offline_cache_path, ec.message(), pending);
    discard();
    return;
  }
  auto filepath = join_path(config_.offline_cache_path, kMetadataFilename);
  auto lock_path = join_path(config_.offline_cache_path, kMetadataLockName);

  taichi::ScopedProfiler lock_profiler("kcm_dump_lock_wait");
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  lock_profiler.stop();
  if (!lock) {
    TI_WARN("Could not lock {}: {}. {} compiled kernels were not written.",
            lock_path, lock.failure_message(), pending);
    discard();
    return;
  }

  {
    TI_PROFILER("kcm_dump_remove_stale_files");
    offline_cache::remove_stale_cache_files(lock_path);
  }
  CacheData data;
  offline_cache::stamp_metadata(data);
  auto &kernels = data.kernels;
  // Load old cached data. Metadata of another version or build is not loaded,
  // so the file written below lists only kernels compiled by this build.
  {
    TI_PROFILER("kcm_dump_load_metadata");
    // An index that exists but cannot be read may list entries of other
    // processes. Replacing it would drop them.
    if (offline_cache::load_metadata_with_checking(data, filepath) ==
        offline_cache::LoadMetadataError::kUnavailable) {
      TI_WARN("Could not read {}. {} compiled kernels were not written.",
              filepath, pending);
      discard();
      return;
    }
  }
  // Update the cached data
  for (const auto *e : updated_data_) {
    auto iter = kernels.find(e->kernel_key);
    if (iter != kernels.end()) {
      iter->second.last_used_at = e->last_used_at;
    }
  }
  auto publish = [&](KernelCacheData &kernel) {
    const auto &key = kernel.kernel_key;
    const auto filename = make_filename(key);
    // Serialising the kernel (tic_file_hash_and_write and the llvm_ckd_*
    // scopes inside it), the temporary file and its rename.
    taichi::ScopedProfiler write_profiler("kcm_dump_write_cache_file");
    const bool saved = offline_cache::write_cache_file(
        filename, lock_path, [&](std::ostream &out) {
          auto err =
              kernel.compiled_kernel_data->dump(out, key + data.build_id);
          if (err != CompiledKernelData::Err::kNoError) {
            TI_DEBUG("Dump cached CompiledKernelData(kernel_key={}) failed: {}",
                     key, CompiledKernelData::get_err_msg(err));
            return false;
          }
          const auto size = out.tellp();
          if (size < 0)
            return false;
          kernel.size = size;
          return true;
        });
    write_profiler.stop();
    if (saved) {
      nw_jit_stats::add(nw_jit_stats::counters().cache_files_written);
      nw_jit_stats::add(nw_jit_stats::counters().cache_write_bytes,
                        kernel.size);
      failed_keys_.erase(key);
      auto &slot = kernels[key];
      data.size -= slot.size;
      data.size += kernel.size;
      slot.kernel_key = key;
      slot.size = kernel.size;
      slot.created_at = kernel.created_at;
      slot.last_used_at = kernel.last_used_at;
#if defined(TI_WITH_CUDA)
      if (kernel.compiled_kernel_data->ptx_eligible) {
        const auto &compiled = static_cast<const LLVM::CompiledKernelData &>(
            *kernel.compiled_kernel_data);
        if (!compiled.ptx.empty())
          nw_jit_stats::add(nw_jit_stats::counters().ptx_cache_saved);
      }
#endif
    } else {
      TI_WARN("Could not write {}", filename);
    }
  };
  for (auto &[key, kernel] : caching_kernels_) {
    if (kernel.cache_mode == CacheData::MemAndDiskCache &&
        (!kernels.count(key) || failed_keys_.count(key)))
      publish(kernel);
  }
#if defined(TI_WITH_CUDA)
  for (auto *kernel : ptx_rewrites_) {
    if (!kernels.count(kernel->kernel_key) ||
        cached_data_.build_id != data.build_id)
      continue;
    // The cleaner or another writer may have replaced the payload since load.
    const auto &compiled = static_cast<const LLVM::CompiledKernelData &>(
        *kernel->compiled_kernel_data);
    std::ifstream in(make_filename(kernel->kernel_key), std::ios::binary);
    std::string digest(CompiledKernelDataFile::kHashSize, '\0');
    in.seekg(-static_cast<std::streamoff>(digest.size()), std::ios::end);
    if (!in.read(digest.data(), digest.size()) ||
        digest != compiled.disk_digest)
      continue;
    in.close();
    publish(*kernel);
  }
#endif
  discard();
  {
    TI_PROFILER("kcm_dump_write_metadata");
    if (!kernels.empty() &&
        !offline_cache::write_cache_metadata(data, filepath, lock_path)) {
      TI_WARN("Could not write {}", filepath);
    }
  }
}

void KernelCompilationManager::clean_offline_cache(
    offline_cache::CleanCachePolicy policy,
    int max_bytes,
    double cleaning_factor) const {
  TI_PROFILER("kcm_clean_offline_cache");
  using CacheCleaner = offline_cache::CacheCleaner<CacheData>;
  offline_cache::CacheCleanerConfig config;
  config.path = config_.offline_cache_path;
  config.policy = policy;
  config.cleaning_factor = cleaning_factor;
  config.max_size = max_bytes;
  config.metadata_filename = kMetadataFilename;
  config.debugging_metadata_filename = "";
  config.metadata_lock_name = kMetadataLockName;
  CacheCleaner::run(config);
}

std::string KernelCompilationManager::make_filename(
    const std::string &kernel_key) const {
  return join_path(config_.offline_cache_path,
                   fmt::format(kCacheFilenameFormat, kernel_key));
}

std::unique_ptr<CompiledKernelData> KernelCompilationManager::compile_kernel(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def) const {
  auto &compiler = *config_.kernel_compiler;
  auto ir = compiler.compile(compile_config, kernel_def);
  auto ckd = compiler.compile(compile_config, caps, kernel_def, *ir);
  TI_ASSERT(ckd->check() == CompiledKernelData::Err::kNoError);
  return ckd;
}

std::string KernelCompilationManager::make_kernel_key(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def) const {
  auto kernel_key = kernel_def.get_cached_kernel_key();
  if (kernel_key.empty()) {
    if (!kernel_def.ir_is_ast()) {
      kernel_key = kernel_def.get_name();
    } else {  // The kernel key is generated from AST
      kernel_key = get_hashed_offline_cache_key(compile_config, caps,
                                                (Kernel *)&kernel_def);
    }

    kernel_def.set_kernel_key_for_cache(kernel_key);
  }
  return kernel_key;
}

const CompiledKernelData *KernelCompilationManager::try_load_cached_kernel(
    const Kernel &kernel_def,
    const std::string &kernel_key,
    Arch arch,
    CacheData::CacheMode cache_mode,
    bool ptx_eligible) {
  {  // Find in memory-cache (caching_kernels_)
    const auto &kernels = caching_kernels_;
    auto iter = kernels.find(kernel_key);
    if (iter != kernels.end()) {
      TI_DEBUG("Create kernel '{}' from in-memory cache (key='{}')",
               kernel_def.get_name(), kernel_key);
      nw_jit_stats::add(nw_jit_stats::counters().cache_memory_hits);
      return iter->second.compiled_kernel_data.get();
    }
  }
  // Find in disk-cache (cached_data_)
  if (cache_mode == CacheData::MemAndDiskCache) {
    auto &kernels = cached_data_.kernels;
    auto iter = kernels.find(kernel_key);
    if (iter != kernels.end()) {
      auto &k = iter->second;
      if (k.compiled_kernel_data) {
        TI_DEBUG("Create kernel '{}' from cache (key='{}')",
                 kernel_def.get_name(), kernel_key);
        nw_jit_stats::add(nw_jit_stats::counters().cache_memory_hits);
        return k.compiled_kernel_data.get();
      } else if (auto loaded = load_ckd(kernel_key, arch, ptx_eligible)) {
        TI_DEBUG("Create kernel '{}' from cache (key='{}')",
                 kernel_def.get_name(), kernel_key);
        nw_jit_stats::add(nw_jit_stats::counters().cache_disk_hits);
        k.last_used_at = std::time(nullptr);
        k.compiled_kernel_data = std::move(loaded);
        updated_data_.push_back(&k);
#if defined(TI_WITH_CUDA)
        if (ptx_eligible) {
          auto &compiled =
              static_cast<LLVM::CompiledKernelData &>(*k.compiled_kernel_data);
          compiled.queue_ptx_rewrite = [this, &k] {
            ptx_rewrites_.push_back(&k);
          };
        }
#endif
        return k.compiled_kernel_data.get();
      } else {
        nw_jit_stats::add(nw_jit_stats::counters().cache_disk_failures);
        failed_keys_.insert(kernel_key);
      }
    }
  }
  return nullptr;
}

CompiledKernelData &KernelCompilationManager::compile_and_cache_kernel(
    const std::string &kernel_key,
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def) {
  auto cache_mode = get_cache_mode(compile_config, kernel_def);
  TI_DEBUG_IF(cache_mode == CacheData::MemAndDiskCache,
              "Cache kernel '{}' (key='{}')", kernel_def.get_name(),
              kernel_key);
  TI_ASSERT(caching_kernels_.find(kernel_key) == caching_kernels_.end());
  KernelCacheData k;
  k.kernel_key = kernel_key;
  k.created_at = k.last_used_at = std::time(nullptr);
  k.compiled_kernel_data = compile_kernel(compile_config, caps, kernel_def);
  k.size = 0;  // Populate `size` within the KernelCompilationManager::dump()
  k.cache_mode = cache_mode;
  const auto &kernel_data = (caching_kernels_[kernel_key] = std::move(k));
  return *kernel_data.compiled_kernel_data;
}

std::unique_ptr<CompiledKernelData> KernelCompilationManager::load_ckd(
    const std::string &kernel_key,
    Arch arch,
    bool ptx_eligible) {
  TI_PROFILER("kcm_load_ckd");
  const auto filename = make_filename(kernel_key);
  if (std::ifstream ifs(filename, std::ios::in | std::ios::binary);
      ifs.is_open()) {
    CompiledKernelData::Err err;
    auto ckd = CompiledKernelData::load(
        ifs, &err, arch, kernel_key + cached_data_.build_id, ptx_eligible);
    nw_jit_stats::add(nw_jit_stats::counters().cache_files_read);
    if (const auto end = ifs.tellg(); end > 0) {
      nw_jit_stats::add(nw_jit_stats::counters().cache_read_bytes,
                        static_cast<std::uint64_t>(end));
    }
    if (err != CompiledKernelData::Err::kNoError) {
      TI_DEBUG("Load cache file {} failed: {}", filename,
               CompiledKernelData::get_err_msg(err));
      return nullptr;
    }
    if (auto err = ckd->check(); err != CompiledKernelData::Err::kNoError) {
      TI_DEBUG("Check CompiledKernelData loaded from {} failed: {}", filename,
               CompiledKernelData::get_err_msg(err));
      return nullptr;
    }
    return ckd;
  }
  TI_DEBUG("Load cache file {} failed: could not open file", filename);
  return nullptr;
}

CacheData::CacheMode KernelCompilationManager::get_cache_mode(
    const CompileConfig &compile_config,
    const Kernel &kernel_def) {
  return compile_config.offline_cache && kernel_def.ir_is_ast() &&
                 !kernel_def.calls_shared_object
             ? CacheData::MemAndDiskCache
             : CacheData::MemCache;
}

}  // namespace taichi::lang
