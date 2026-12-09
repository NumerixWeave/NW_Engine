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
// Serializes the AST of a kernel or real function for its offline-cache key;
// |arch| is the backend it is compiled for. Returns whether its dependencies
// are supported by the CUDA PTX cache.
bool gen_offline_cache_key(IRNode *ast, std::ostream *os, Arch arch);

}  // namespace taichi::lang
