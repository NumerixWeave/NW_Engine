// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <ctime>
#include <string>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#include "taichi/util/offline_cache.h"
#include "taichi/codegen/kernel_compiler.h"
#include "taichi/codegen/compiled_kernel_data.h"

namespace taichi::lang {

struct CacheData {
  enum CacheMode {
    MemCache,        // Cache the kernel in memory
    MemAndDiskCache  // Cache the kernel in memory and disk
  };
  using Version = std::uint16_t[3];

  struct KernelData {
    std::string kernel_key;
    std::size_t size{0};          // byte
    std::time_t created_at{0};    // sec
    std::time_t last_used_at{0};  // sec

    // Dump the kernel to disk if `cache_mode` == `MemAndDiskCache`
    CacheMode cache_mode{MemCache};

    std::unique_ptr<lang::CompiledKernelData> compiled_kernel_data;

    TI_IO_DEF(kernel_key, size, created_at, last_used_at);
  };

  using KernelMetadata = KernelData;  // Required by CacheCleaner

  Version version{};
  std::string build_id;
  std::size_t size{0};
  std::unordered_map<std::string, KernelData> kernels;

  // NOTE: "version" and "build_id" must be the first fields to be serialized
  // (see offline_cache::MetadataHeader)
  TI_IO_DEF(version, build_id, size, kernels);
};

class KernelCompilationManager final {
 public:
  static constexpr char kMetadataFilename[] = "ticache.tcb";
  static constexpr char kCacheFilenameFormat[] = "{}.tic";
  static constexpr char kMetadataLockName[] = "ticache.lock";

  using KernelCacheData = CacheData::KernelData;
  using CachingKernels = std::unordered_map<std::string, KernelCacheData>;

  struct Config {
    std::string offline_cache_path;
    std::unique_ptr<KernelCompiler> kernel_compiler;
  };

  explicit KernelCompilationManager(Config init_params);

  // Load from memory || Load from disk || (Compile && Cache in memory)
  const CompiledKernelData &load_or_compile(const CompileConfig &compile_config,
                                            const DeviceCapabilityConfig &caps,
                                            const Kernel &kernel_def,
                                            bool allow_ptx = true);

  // Dump the cached data in memory to disk
  void dump();

  // Run offline cache cleaning
  void clean_offline_cache(offline_cache::CleanCachePolicy policy,
                           int max_bytes,
                           double cleaning_factor) const;

 private:
  std::string make_filename(const std::string &kernel_key) const;

  std::unique_ptr<CompiledKernelData> compile_kernel(
      const CompileConfig &compile_config,
      const DeviceCapabilityConfig &caps,
      const Kernel &kernel_def) const;

  std::string make_kernel_key(const CompileConfig &compile_config,
                              const DeviceCapabilityConfig &caps,
                              const Kernel &kernel_def) const;

  const CompiledKernelData *try_load_cached_kernel(
      const Kernel &kernel_def,
      const std::string &kernel_key,
      Arch arch,
      CacheData::CacheMode cache_mode,
      bool ptx_eligible);

  CompiledKernelData &compile_and_cache_kernel(
      const std::string &kernel_key,
      const CompileConfig &compile_config,
      const DeviceCapabilityConfig &caps,
      const Kernel &kernel_def);

  std::unique_ptr<CompiledKernelData> load_ckd(const std::string &kernel_key,
                                               Arch arch,
                                               bool ptx_eligible);

  // Valid once the key of |kernel_def| was made, which sets
  // Kernel::calls_shared_object.
  static CacheData::CacheMode get_cache_mode(
      const CompileConfig &compile_config,
      const Kernel &kernel_def);

  Config config_;
  CachingKernels caching_kernels_;
  CacheData cached_data_;
  std::unordered_set<std::string> failed_keys_;
  std::vector<KernelCacheData *> updated_data_;
  std::vector<KernelCacheData *> ptx_rewrites_;
};

}  // namespace taichi::lang
