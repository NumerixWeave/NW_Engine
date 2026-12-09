// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/codegen/llvm/compiled_kernel_data.h"
#include "taichi/system/profiler.h"
#include "taichi/codegen/llvm/ptx_cache.h"
#include "taichi/util/nw_jit_stats.h"

#include "llvm/IR/Verifier.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/Support/SourceMgr.h"

namespace taichi::lang {

static std::unique_ptr<CompiledKernelData> new_llvm_compiled_kernel_data() {
  return std::make_unique<LLVM::CompiledKernelData>();
}

CompiledKernelData::Creator *const CompiledKernelData::llvm_creator =
    new_llvm_compiled_kernel_data;

namespace LLVM {

CompiledKernelData::CompiledKernelData(Arch arch, InternalData data)
    : arch_(arch), data_(std::move(data)) {
}

Arch CompiledKernelData::arch() const {
  return arch_;
}

std::unique_ptr<lang::CompiledKernelData> CompiledKernelData::clone() const {
  return std::make_unique<CompiledKernelData>(arch_, data_);
}

CompiledKernelData::Err CompiledKernelData::check() const {
  TI_PROFILER("llvm_ckd_verify_module");
  const auto &compiled_data = data_.compiled_data;
  const auto &tasks = compiled_data.tasks;
  if (llvm::verifyModule(*compiled_data.module, &llvm::errs())) {
    return Err::kCompiledKernelDataBroken;
  }
  for (const auto &t : tasks) {
    if (compiled_data.module->getFunction(t.name) == nullptr) {
      return Err::kCompiledKernelDataBroken;
    }
  }
  return Err::kNoError;
}

CompiledKernelData::Err CompiledKernelData::load_impl(
    const CompiledKernelDataFile &file) {
  arch_ = file.arch();
  if (!arch_uses_llvm(arch_)) {
    return Err::kArchNotMatched;
  }
  try {
    TI_PROFILER("llvm_ckd_parse_metadata");
    liong::json::deserialize(liong::json::parse(file.metadata()), data_, true);
  } catch (const liong::json::JsonException &) {
    return Err::kParseMetadataFailed;
  }
  llvm::SMDiagnostic err;
  taichi::ScopedProfiler parse_profiler("llvm_ckd_parse_ir");
  const std::string *ir = &file.src_code();
  std::string extracted_ir;
  if (arch_ == Arch::cuda) {
    ptx_cache::Parts parts;
    if (!ptx_cache::decode(*ir, parts)) {
      if (ptx_eligible)
        nw_jit_stats::add(nw_jit_stats::counters().ptx_cache_rejected);
      return Err::kParseSrcCodeFailed;
    }
    if (ptx_eligible)
      disk_digest = file.digest();
    if (!parts.ptx.empty()) {
      extracted_ir.assign(parts.ir);
      ir = &extracted_ir;
      if (ptx_eligible) {
        ptx.assign(parts.ptx);
        ptx_stamp.assign(parts.stamp);
      }
    }
  }
  auto ret = llvm::parseAssemblyString(*ir, err, llvm_ctx_);
  parse_profiler.stop();
  if (!ret) {  // File not found or Parse failed
    TI_DEBUG("Fail to parse llvm::Module from string: {}",
             err.getMessage().str());
    return Err::kParseSrcCodeFailed;
  }
  data_.compiled_data.module = std::move(ret);
  return Err::kNoError;
}

CompiledKernelData::Err CompiledKernelData::dump_impl(
    CompiledKernelDataFile &file) const {
  file.set_arch(arch_);
  try {
    TI_PROFILER("llvm_ckd_serialize_metadata");
    file.set_metadata(liong::json::print(liong::json::serialize(data_)));
  } catch (const liong::json::JsonException &) {
    return Err::kSerMetadataFailed;
  }
  TI_PROFILER("llvm_ckd_print_ir");
  std::string str;
  llvm::raw_string_ostream oss(str);
  data_.compiled_data.module->print(oss, /*AAW=*/nullptr);
  if (arch_ == Arch::cuda && ptx_eligible && !ptx.empty())
    str = ptx_cache::encode({str, ptx_stamp, ptx});
  file.set_src_code(std::move(str));
  return Err::kNoError;
}

}  // namespace LLVM
}  // namespace taichi::lang
