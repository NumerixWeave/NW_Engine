// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include "taichi/ir/external_bitcode.h"

#include <utility>

#include "picosha2.h"

#include "taichi/common/exceptions.h"

#ifdef TI_WITH_LLVM
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#endif

namespace taichi::lang {

namespace {

std::string sha256_hex(const std::string &bytes) {
  picosha2::hash256_one_by_one hasher;
  hasher.process(bytes.begin(), bytes.end());
  hasher.finish();
  return picosha2::get_hash_hex_string(hasher);
}

#ifdef TI_WITH_LLVM

#if defined(__APPLE__)
constexpr bool kHostIsDarwin = true;
#else
constexpr bool kHostIsDarwin = false;
#endif

// Why the module of |exports| cannot be linked into kernels for |arch|.
// Vendor, operating system and environment may differ: the engine compiles the
// body for its own target. What Clang has already fixed for the target must
// then agree. On ARM64 the size of a pointer and va_list do not always.
std::string find_target_error(const ExternalBitcode::Exports &exports,
                              Arch arch) {
  const auto &triple_name = exports.triple;
  if (triple_name.empty()) {
    return "";
  }
  const llvm::Triple triple{llvm::Twine(triple_name)};
  bool fits = false;
  if (arch == Arch::x64) {
    fits = triple.getArch() == llvm::Triple::x86_64 && !triple.isX32();
  } else if (arch == Arch::arm64) {
    // Not the variants with signed or with 32-bit pointers.
    fits = triple.getArch() == llvm::Triple::aarch64 && !triple.isArm64e() &&
           triple.getEnvironment() != llvm::Triple::GNUILP32;
  } else if (arch == Arch::cuda) {
    fits = triple.getArch() == llvm::Triple::nvptx64;
  } else if (arch == Arch::amdgpu) {
    fits = triple.getArch() == llvm::Triple::amdgcn;
  }
  if (!fits) {
    return fmt::format("it is compiled for the target {}, and the arch is {}",
                       triple_name, arch_name(arch));
  }
  // va_list is one pointer on macOS and a structure of 32 bytes on Linux. Clang
  // allocates and reads it for the target of the body, and the engine fills it
  // for the host. A mere call of a variadic function has no such conflict.
  if (arch == Arch::arm64 && host_arch() == arch &&
      triple.isOSDarwin() != kHostIsDarwin) {
    for (const auto &name : exports.undefined) {
      if (name.rfind("llvm.va_start", 0) == 0) {
        return fmt::format(
            "it defines a variadic function and is compiled for the target {}. "
            "The layout of va_list differs between macOS and Linux on ARM64: "
            "compile it for this system",
            triple_name);
      }
    }
  }
  return "";
}

// Moves the stack slots of unoptimized code into registers, so that the uses
// of a parameter become uses of the argument itself.
void promote_stack_slots(llvm::Function &function) {
  llvm::DominatorTree tree(function);
  while (true) {
    llvm::SmallVector<llvm::AllocaInst *, 16> slots;
    for (auto &inst : function.getEntryBlock()) {
      if (auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst);
          slot && llvm::isAllocaPromotable(slot)) {
        slots.push_back(slot);
      }
    }
    if (slots.empty()) {
      return;
    }
    llvm::PromoteMemToReg(slots, tree);
  }
}

// The name of the accessed C++ type in a TBAA tag {base, access, offset, ...},
// or an empty string.
std::string accessed_type_name(const llvm::MDNode *tag) {
  if (tag->getNumOperands() < 3) {
    return "";
  }
  auto *type = llvm::dyn_cast_or_null<llvm::MDNode>(tag->getOperand(1).get());
  if (!type || type->getNumOperands() == 0) {
    return "";
  }
  auto *name =
      llvm::dyn_cast_or_null<llvm::MDString>(type->getOperand(0).get());
  return name ? name->getString().str() : "";
}

// The numbers that a load or store of |type| shows, or nothing if that is in
// doubt. The type of the instruction is the type in the source only in
// unoptimized code. The optimizer copies floating-point numbers as integers
// and joins neighbours to a wider access, and turns a memcpy into a load, so
// in optimized code the TBAA tag decides, which Clang writes for typed
// accesses.
std::optional<ExternalElement> shown_element(const llvm::Instruction &access,
                                             llvm::Type *type,
                                             llvm::Align alignment) {
  auto *scalar = type->getScalarType();
  if (!scalar->isIntegerTy() && !scalar->isHalfTy() && !scalar->isFloatTy() &&
      !scalar->isDoubleTy()) {
    return std::nullopt;
  }
  const int bits = (int)scalar->getScalarSizeInBits();
  // A number that is not aligned to its size may stand for several smaller
  // ones: Clang loads a structure of two i32 that it passes by value as i64.
  if (bits < 16 || alignment.value() * 8 < (uint64_t)bits) {
    return std::nullopt;
  }
  if (auto *tag = access.getMetadata(llvm::LLVMContext::MD_tbaa)) {
    const auto name = accessed_type_name(tag);
    ExternalElement element;
    if (name == "float") {
      element = {true, 32};
    } else if (name == "double") {
      element = {true, 64};
    } else if (name == "short") {
      element = {false, 16};
    } else if (name == "int") {
      element = {false, 32};
    } else if (name == "long long") {
      element = {false, 64};
    } else if (name == "long") {
      // 32 bits on Windows.
      element = {false, bits};
    }
    if (element.bits != bits) {
      return std::nullopt;
    }
    return element;
  }
  if (!access.getFunction()->hasOptNone()) {
    return std::nullopt;
  }
  // The elements of an integer vector are those of the vector type, not of the
  // memory: __m128i is a vector of i64 for all integers.
  if (type->isVectorTy() && scalar->isIntegerTy()) {
    return std::nullopt;
  }
  return ExternalElement{!scalar->isIntegerTy(), bits};
}

// The numbers behind the pointer |argument|: those of all loads and stores
// that it reaches through address arithmetic, casts, selections and loops.
// Integers and floating-point numbers of one width count as integers, which
// tell only the width. Nothing if there are no accesses, if their widths
// differ, or if the pointer has any other use, such as a call or a memcpy.
std::optional<ExternalElement> find_element(const llvm::Argument &argument) {
  std::optional<ExternalElement> found;
  llvm::SmallPtrSet<const llvm::Value *, 16> seen;
  llvm::SmallVector<const llvm::Value *, 16> pointers{&argument};
  while (!pointers.empty()) {
    const auto *pointer = pointers.pop_back_val();
    if (!seen.insert(pointer).second) {
      continue;
    }
    for (const auto *user : pointer->users()) {
      std::optional<ExternalElement> element;
      if (auto *load = llvm::dyn_cast<llvm::LoadInst>(user)) {
        if (!load->isAtomic()) {
          element = shown_element(*load, load->getType(), load->getAlign());
        }
      } else if (auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
        if (!store->isAtomic() && store->getValueOperand() != pointer) {
          element = shown_element(*store, store->getValueOperand()->getType(),
                                  store->getAlign());
        }
      } else if (llvm::isa<llvm::GetElementPtrInst>(user) ||
                 llvm::isa<llvm::BitCastInst>(user) ||
                 llvm::isa<llvm::AddrSpaceCastInst>(user) ||
                 llvm::isa<llvm::PHINode>(user) ||
                 llvm::isa<llvm::SelectInst>(user)) {
        pointers.push_back(user);
        continue;
      } else if (llvm::isa<llvm::ICmpInst>(user) ||
                 llvm::isa<llvm::AssumeInst>(user)) {
        continue;
      }
      if (!element || (found && found->bits != element->bits)) {
        return std::nullopt;
      }
      if (found) {
        element->is_real &= found->is_real;
      }
      found = element;
    }
  }
  return found;
}

ExternalFunction describe_function(llvm::Function &function) {
  ExternalFunction result;
  result.is_variadic = function.isVarArg();
  result.is_inline = function.hasLinkOnceLinkage();
  if (function.hasLocalLinkage()) {
    result.obstacle = "it is static there";
  } else if (function.getCallingConv() == llvm::CallingConv::PTX_Kernel ||
             function.getCallingConv() == llvm::CallingConv::AMDGPU_KERNEL) {
    result.obstacle =
        "it is a GPU kernel there (__global__), and only device functions can "
        "be called";
  }
  if (result.obstacle.empty()) {
    promote_stack_slots(function);
  }
  for (const auto &argument : function.args()) {
    ExternalParameter parameter;
    {
      llvm::raw_string_ostream stream(parameter.type);
      argument.getType()->print(stream);
    }
    parameter.is_address = argument.getType()->isPointerTy() &&
                           !argument.hasPassPointeeByValueCopyAttr();
    if (parameter.is_address && result.obstacle.empty()) {
      parameter.element = find_element(argument);
    }
    result.parameters.push_back(std::move(parameter));
  }
  return result;
}

// Whether |module| has functions that a loader runs before the first call, for
// example to initialise a C++ global variable.
bool has_constructors(const llvm::Module &module) {
  const auto *list = module.getNamedGlobal("llvm.global_ctors");
  if (!list || !list->hasInitializer()) {
    return false;
  }
  const auto *entries =
      llvm::dyn_cast<llvm::ConstantArray>(list->getInitializer());
  return entries && entries->getNumOperands() > 0;
}

// Records what |module| defines, what it needs from elsewhere and which
// constructs it contains.
void describe_module(const llvm::Module &module,
                     ExternalBitcode::Exports *exports) {
  for (const auto &symbol : module.global_values()) {
    const auto name = symbol.getName().str();
    const auto *variable = llvm::dyn_cast<llvm::GlobalVariable>(&symbol);
    // Lists for the linker, such as llvm.used.
    if (variable && symbol.getName().starts_with("llvm.")) {
      continue;
    }
    if (symbol.isDeclarationForLinker()) {
      if (!symbol.use_empty()) {
        exports->undefined.push_back(name);
      }
      continue;
    }
    // The others get a name of their own when the body is linked.
    if (!symbol.isDiscardableIfUnused() && !symbol.hasWeakLinkage()) {
      exports->symbols.push_back(name);
    }
    if (variable && (!variable->isConstant() || variable->isThreadLocal() ||
                     variable->isExternallyInitialized())) {
      exports->mutable_globals.push_back(name);
    }
  }
  if (!module.getModuleInlineAsm().empty()) {
    exports->inline_assembly.push_back("the file scope");
  }
  for (const auto &function : module) {
    bool has_assembly = false;
    bool has_indirect_call = false;
    bool has_atomic = false;
    for (const auto &block : function) {
      for (const auto &inst : block) {
        // A fence, or an atomic load, store, exchange or update.
        has_atomic |= inst.isAtomic();
        const auto *call = llvm::dyn_cast<llvm::CallBase>(&inst);
        if (!call) {
          continue;
        }
        if (call->isInlineAsm()) {
          has_assembly = true;
        } else if (!llvm::isa<llvm::Function>(
                       call->getCalledOperand()->stripPointerCasts())) {
          has_indirect_call = true;
        }
      }
    }
    if (has_assembly) {
      exports->inline_assembly.push_back(function.getName().str());
    }
    if (has_indirect_call) {
      exports->indirect_calls.push_back(function.getName().str());
    }
    if (has_atomic) {
      exports->atomics.push_back(function.getName().str());
    }
  }
}

// Parses |bytes|. Returns nothing and sets |error| if that fails.
std::optional<ExternalBitcode::Exports> read_exports(
    const std::string &bytes,
    std::string *error) {
  llvm::LLVMContext context;
  // Without a handler, an error reported to the context ends the process.
  context.setDiagnosticHandlerCallBack(
      [](const llvm::DiagnosticInfo *, void *) {});
  auto parsed = llvm::parseBitcodeFile(
      llvm::MemoryBufferRef(bytes, "external_bitcode"), context);
  if (!parsed) {
    *error = llvm::toString(parsed.takeError());
    return std::nullopt;
  }
  auto module = std::move(*parsed);
  {
    std::string message;
    llvm::raw_string_ostream stream(message);
    if (llvm::verifyModule(*module, &stream)) {
      *error = stream.str();
      return std::nullopt;
    }
  }
  ExternalBitcode::Exports exports;
  exports.triple = module->getTargetTriple().str();
  if (has_constructors(*module)) {
    exports.obstacle =
        "it has a global variable that is initialised by code at program start "
        "(llvm.global_ctors), and kernels do not run that code. Give the "
        "variable a constant initialiser or make it a local variable";
  }
  describe_module(*module, &exports);
  for (auto &function : *module) {
    if (!function.isDeclarationForLinker()) {
      exports.functions.emplace(function.getName().str(),
                                describe_function(function));
    }
  }
  return exports;
}

#endif  // TI_WITH_LLVM

}  // namespace

std::string ExternalElement::name() const {
  return is_real ? fmt::format("f{}", bits)
                 : fmt::format("i{}/u{}", bits, bits);
}

ExternalBitcode::ExternalBitcode(std::string bytes,
                                 std::string name,
                                 std::optional<Exports> exports)
    : bytes(std::move(bytes)),
      hash(sha256_hex(this->bytes)),
      name(std::move(name)),
      exports(std::move(exports)) {
}

std::shared_ptr<ExternalBitcode> ExternalBitcode::load(std::string bytes,
                                                       std::string name,
                                                       Arch arch) {
#ifdef TI_WITH_LLVM
  std::string error;
  auto exports = read_exports(bytes, &error);
  if (!exports) {
    throw TaichiSyntaxError(
        fmt::format("{} is not valid LLVM bitcode: {}", name, error));
  }
  auto bitcode = std::make_shared<ExternalBitcode>(
      std::move(bytes), std::move(name), std::move(exports));
  error = bitcode->target_error(arch);
  if (error.empty()) {
    error = bitcode->exports->obstacle;
  }
  if (!error.empty()) {
    throw TaichiSyntaxError(
        fmt::format("{} cannot be used: {}", bitcode->name, error));
  }
  return bitcode;
#else
  throw TaichiSyntaxError(
      fmt::format("{} cannot be used: this build has no LLVM", name));
#endif
}

std::string ExternalBitcode::target_error(Arch arch) const {
#ifdef TI_WITH_LLVM
  if (exports) {
    return find_target_error(*exports, arch);
  }
#endif
  return "";
}

std::optional<ExternalBitcode::CallError> ExternalBitcode::call_error(
    const std::string &owner,
    const std::string &function,
    const std::vector<ExternalArgument> &arguments) const {
  if (!exports) {
    return std::nullopt;
  }
  const auto &functions = exports->functions;
  const auto it = functions.find(function);
  if (it == functions.end()) {
    constexpr int max_names = 20;
    std::string names;
    int num_names = 0;
    bool has_mangled_name = false;
    for (const auto &[name, candidate] : functions) {
      if (candidate.is_inline || !candidate.obstacle.empty()) {
        continue;
      }
      has_mangled_name |= name.rfind("_Z", 0) == 0;
      if (num_names++ < max_names) {
        names += (names.empty() ? "" : ", ") + name;
      }
    }
    if (num_names > max_names) {
      names += fmt::format(" and {} more", num_names - max_names);
    }
    return CallError{
        false,
        fmt::format("{} does not define the function {}. It defines: {}{}",
                    owner, function, names.empty() ? "no function" : names,
                    has_mangled_name
                        ? ". A C++ function has its plain name only if it is "
                          "declared extern \"C\""
                        : "")};
  }
  const auto &description = it->second;
  if (!description.obstacle.empty()) {
    return CallError{false, fmt::format("Cannot call {} of {}: {}", function,
                                        owner, description.obstacle)};
  }
  const auto &parameters = description.parameters;
  if (arguments.size() < parameters.size() ||
      (arguments.size() > parameters.size() && !description.is_variadic)) {
    return CallError{
        true, fmt::format("{} of {} expects {} arguments, {} given", function,
                          owner, parameters.size(), arguments.size())};
  }
  for (std::size_t i = 0; i < parameters.size(); i++) {
    const auto &parameter = parameters[i];
    if (!parameter.is_address) {
      return CallError{
          true,
          fmt::format("Parameter {} of {} of {} is passed by value ({}). A "
                      "kernel passes addresses: declare it as a pointer",
                      i + 1, function, owner, parameter.type)};
    }
    const auto &given = arguments[i];
    if (parameter.element && given.element &&
        !parameter.element->accepts(*given.element)) {
      return CallError{
          true, fmt::format("Argument {} of {} of {} has the wrong type: the "
                            "function reads or writes {} there, {} given",
                            i + 1, function, owner, parameter.element->name(),
                            given.type)};
    }
  }
  return std::nullopt;
}

std::string ExternalBitcode::label() const {
  return name + "#" + hash.substr(0, 8);
}

}  // namespace taichi::lang
