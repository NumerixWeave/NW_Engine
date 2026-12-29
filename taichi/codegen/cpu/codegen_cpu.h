// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

// x86 backend implementation

#pragma once

#include <memory>

#include "taichi/codegen/codegen.h"
#include "taichi/codegen/llvm/codegen_llvm.h"

#ifdef TI_WITH_LLVM
namespace llvm {
class TargetMachine;
}  // namespace llvm
#endif  // TI_WITH_LLVM

namespace taichi::lang {

#ifdef TI_WITH_LLVM
// Sets the target triple and data layout of `target_machine` on `module` and
// runs the pipeline with SLP vectorization. When verifyModule rejects the
// result, `module` is replaced by the input, read back from bitcode written
// before the pipeline, and optimised without SLP vectorization. Returns the
// number of attempts (1 or 2). Raises an error, with the module printed, when
// the second result is broken too.
int optimize_cpu_module(std::unique_ptr<llvm::Module> &module,
                        llvm::TargetMachine &target_machine);
#endif  // TI_WITH_LLVM

class KernelCodeGenCPU : public KernelCodeGen {
 public:
  explicit KernelCodeGenCPU(const CompileConfig &compile_config,
                            const Kernel *kernel,
                            IRNode *ir,
                            TaichiLLVMContext &tlctx)
      : KernelCodeGen(compile_config, kernel, ir, tlctx) {
  }

  // TODO: Stop defining this macro guards in the headers
#ifdef TI_WITH_LLVM
  LLVMCompiledTask compile_task(
      int task_codegen_id,
      const CompileConfig &config,
      std::unique_ptr<llvm::Module> &&module = nullptr,
      IRNode *block = nullptr) override;

 protected:
  void optimize_module(std::unique_ptr<llvm::Module> &module) override;
#endif  // TI_WITH_LLVM
};

}  // namespace taichi::lang
