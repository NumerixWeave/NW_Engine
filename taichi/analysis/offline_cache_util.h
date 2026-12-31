// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "taichi/rhi/arch.h"

namespace taichi::lang {

struct CompileConfig;
struct DeviceCapabilityConfig;
struct FunctionAstData;
class CallableBase;
class Function;
class Program;
class IRNode;
class SNode;
class Kernel;

std::string get_hashed_offline_cache_key_of_snode(const SNode *snode);
// The parameters and return types of |callable|.
std::vector<std::uint8_t> get_offline_cache_key_of_signature(
    const CallableBase &callable);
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

// What the caches may do with a kernel, given its AST and those of the real
// functions it reaches.
struct AstCacheTraits {
  // The dependencies are supported by the CUDA PTX cache.
  bool cuda_ptx_safe{true};
  // The compiled code holds the address of a function in a shared library. It
  // is valid in this process only and must not be written to or read from disk.
  bool calls_shared_object{false};
};

// Serializes the AST of a kernel, compiled under |config|, for its cache key,
// followed by every real function that it reaches. Fails if the body of one of
// them was not built from an AST: the key could not tell it from others.
AstCacheTraits gen_offline_cache_key(IRNode *ast,
                                     std::ostream *os,
                                     const CompileConfig &config);
// Serializes the signature and the AST of a real function, compiled under
// |config|. Its callees are listed and not serialized, because a recursive
// callee may still be under construction.
FunctionAstData serialize_function(const Function &func,
                                   const CompileConfig &config);

}  // namespace taichi::lang
