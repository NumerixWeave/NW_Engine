// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <string>

#include "taichi/rhi/arch.h"

namespace taichi::lang {

struct CompileConfig;
struct DeviceCapabilityConfig;
class Program;
class IRNode;
class SNode;
class Kernel;

std::string get_hashed_offline_cache_key_of_snode(const SNode *snode);
std::string get_hashed_offline_cache_key(const CompileConfig &config,
                                         const DeviceCapabilityConfig &caps,
                                         Kernel *kernel);
// Whether the messages of the run-time checks in code compiled under |config|
// quote the kernel name and the source traces. The offline-cache key holds them
// in that case only, so that otherwise kernels that differ in name and position
// alone share one entry. LLVM task names hold the kernel name in every mode;
// that alone does not put it in the key, so the profiler can show the name of
// another kernel with the same entry.
bool compiled_code_quotes_source(const CompileConfig &config);
// Serializes the AST of a kernel or real function, compiled under |config|, for
// its offline-cache key. Returns whether its dependencies are supported by the
// CUDA PTX cache.
bool gen_offline_cache_key(IRNode *ast,
                           std::ostream *os,
                           const CompileConfig &config);

}  // namespace taichi::lang
