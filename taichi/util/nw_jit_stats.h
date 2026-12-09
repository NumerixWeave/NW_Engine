// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace taichi::lang::nw_jit_stats {

// Process-wide counters of the JIT and offline-cache path, a diagnostic.
// They are always counted (relaxed atomic additions, any thread) and printed
// only when TI_NW_CUDA_JIT_STATS is set: one line on stderr at the end of
// every Program::finalize, with the totals of the process so far. The
// variable is read once per process; unset, empty or "0" prints nothing.
struct Counters {
  // Programs finalized, including the one that prints the line.
  std::atomic<std::uint64_t> programs{0};
  // CUDA modules registered: the runtime module of each
  // CUDA program, and each kernel module at its first launch in a program.
  std::atomic<std::uint64_t> runtime_modules{0};
  std::atomic<std::uint64_t> kernel_modules{0};
  // PTX text produced by compile_module_to_ptx (without the terminating
  // NUL), and calls of cuModuleLoadDataEx.
  std::atomic<std::uint64_t> ptx_bytes{0};
  std::atomic<std::uint64_t> driver_loads{0};
  std::atomic<std::uint64_t> ptx_cache_hits{0};
  std::atomic<std::uint64_t> ptx_cache_saved{0};
  std::atomic<std::uint64_t> ptx_cache_rejected{0};
  std::atomic<std::uint64_t> ptx_cache_bypassed{0};
  // KernelCompilationManager lookups. A memory hit finds compiled data the
  // manager already holds (compiled or loaded earlier in this program); a
  // disk hit loads a .tic file; a miss compiles. A disk failure is a .tic
  // file listed in the metadata that could not be loaded; it is also a miss.
  std::atomic<std::uint64_t> cache_memory_hits{0};
  std::atomic<std::uint64_t> cache_disk_hits{0};
  std::atomic<std::uint64_t> cache_misses{0};
  std::atomic<std::uint64_t> cache_disk_failures{0};
  // .tic files opened for reading and their sizes; .tic files published
  // at finalize and their sizes.
  std::atomic<std::uint64_t> cache_files_read{0};
  std::atomic<std::uint64_t> cache_read_bytes{0};
  std::atomic<std::uint64_t> cache_files_written{0};
  std::atomic<std::uint64_t> cache_write_bytes{0};
};

inline Counters &counters() {
  static Counters c;
  return c;
}

inline void add(std::atomic<std::uint64_t> &counter, std::uint64_t n = 1) {
  counter.fetch_add(n, std::memory_order_relaxed);
}

inline bool enabled() {
  static const bool on = [] {
    const char *env = std::getenv("TI_NW_CUDA_JIT_STATS");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
  }();
  return on;
}

inline void print_if_enabled() {
  if (!enabled()) {
    return;
  }
  auto &c = counters();
  auto v = [](const std::atomic<std::uint64_t> &x) {
    return static_cast<unsigned long long>(x.load(std::memory_order_relaxed));
  };
  std::fprintf(
      stderr,
      "[TI_NW_CUDA_JIT_STATS] programs=%llu runtime_modules=%llu "
      "kernel_modules=%llu ptx_bytes=%llu driver_loads=%llu "
      "cache_memory_hits=%llu cache_disk_hits=%llu cache_misses=%llu "
      "cache_disk_failures=%llu cache_files_read=%llu "
      "cache_read_bytes=%llu cache_files_written=%llu "
      "cache_write_bytes=%llu ptx_cache_hits=%llu ptx_cache_saved=%llu "
      "ptx_cache_rejected=%llu ptx_cache_bypassed=%llu\n",
      v(c.programs), v(c.runtime_modules), v(c.kernel_modules), v(c.ptx_bytes),
      v(c.driver_loads), v(c.cache_memory_hits), v(c.cache_disk_hits),
      v(c.cache_misses), v(c.cache_disk_failures), v(c.cache_files_read),
      v(c.cache_read_bytes), v(c.cache_files_written), v(c.cache_write_bytes),
      v(c.ptx_cache_hits), v(c.ptx_cache_saved), v(c.ptx_cache_rejected),
      v(c.ptx_cache_bypassed));
  std::fflush(stderr);
}

}  // namespace taichi::lang::nw_jit_stats
