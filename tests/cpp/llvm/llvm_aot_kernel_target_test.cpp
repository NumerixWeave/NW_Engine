// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include "gtest/gtest.h"

#ifdef TI_WITH_LLVM

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"

#include "taichi/rhi/arch.h"
#include "taichi/runtime/llvm/llvm_aot_module_loader.h"

namespace taichi::lang {
namespace {

// An AOT kernel is accepted only by the architecture its module names.
TEST(LlvmAotKernelTarget, RejectsAnotherArchitecture) {
  const std::pair<const char *, Arch> targets[] = {
      {"x86_64-unknown-linux-gnu", Arch::x64},
      {"aarch64-unknown-linux-gnu", Arch::arm64},
      {"arm64-apple-darwin", Arch::arm64},
      {"nvptx64-nvidia-cuda", Arch::cuda},
      {"amdgcn-amd-amdhsa", Arch::amdgpu},
  };
  llvm::LLVMContext context;
  for (const auto &[triple, producer] : targets) {
    llvm::Module module("kernel", context);
    module.setTargetTriple(llvm::Triple(triple));
    for (Arch arch : {Arch::x64, Arch::arm64, Arch::cuda, Arch::amdgpu}) {
      SCOPED_TRACE(std::string(triple) + " on " + arch_name(arch));
      if (arch == producer) {
        EXPECT_NO_THROW(LLVM::check_aot_kernel_target(module, arch, "k"));
      } else {
        EXPECT_ANY_THROW(LLVM::check_aot_kernel_target(module, arch, "k"));
      }
    }
  }
}

TEST(LlvmAotKernelTarget, AcceptsAModuleWithoutTarget) {
  llvm::LLVMContext context;
  llvm::Module module("kernel", context);
  EXPECT_NO_THROW(LLVM::check_aot_kernel_target(module, Arch::cuda, "k"));
  EXPECT_NO_THROW(LLVM::check_aot_kernel_target(module, host_arch(), "k"));
}

}  // namespace
}  // namespace taichi::lang

#endif  // TI_WITH_LLVM
