// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include "gtest/gtest.h"

#ifdef TI_WITH_LLVM

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/raw_ostream.h"

#include "taichi/common/exceptions.h"
#include "taichi/ir/external_bitcode.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/runtime/llvm/llvm_context.h"

namespace taichi::lang {
namespace {

constexpr char kLinux[] = "x86_64-unknown-linux-gnu";
constexpr char kCuda[] = "nvptx64-nvidia-cuda";
constexpr char kArmLinux[] = "aarch64-unknown-linux-gnu";
constexpr char kArmMac[] = "arm64-apple-macosx14.0.0";

// A module under construction, in a context of its own.
struct Body {
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module;
  llvm::IRBuilder<> ir{context};

  explicit Body(const std::string &triple = kLinux)
      : module(std::make_unique<llvm::Module>("body", context)) {
    module->setTargetTriple(llvm::Triple(triple));
    module->setDataLayout("e-m:e-i64:64-i128:128-f80:128-n8:16:32:64-S128");
  }

  // Starts a function that takes |num_pointers| pointers.
  llvm::Function *begin(const std::string &name,
                        int num_pointers,
                        bool is_optimized = false) {
    std::vector<llvm::Type *> params(num_pointers, ir.getPtrTy());
    auto *function = llvm::Function::Create(
        llvm::FunctionType::get(ir.getVoidTy(), params, false),
        llvm::Function::ExternalLinkage, name, module.get());
    if (!is_optimized) {
      function->addFnAttr(llvm::Attribute::NoInline);
      function->addFnAttr(llvm::Attribute::OptimizeNone);
    }
    ir.SetInsertPoint(llvm::BasicBlock::Create(context, "entry", function));
    return function;
  }

  // An aligned load with the TBAA tag of |cpp_type|, if that is not empty.
  llvm::Value *load(llvm::Type *type,
                    llvm::Value *pointer,
                    const std::string &cpp_type = "") {
    auto *access = ir.CreateAlignedLoad(
        type, pointer, llvm::Align(type->getScalarSizeInBits() / 8));
    if (!cpp_type.empty()) {
      llvm::MDBuilder md(context);
      auto *base = md.createTBAAScalarTypeNode(
          "omnipotent char", md.createTBAARoot("Simple C++ TBAA"));
      auto *scalar = cpp_type == "omnipotent char"
                         ? base
                         : md.createTBAAScalarTypeNode(cpp_type, base);
      access->setMetadata(llvm::LLVMContext::MD_tbaa,
                          md.createTBAAStructTagNode(scalar, scalar, 0));
    }
    return access;
  }

  std::string bytes() {
    std::string result;
    llvm::raw_string_ostream stream(result);
    llvm::WriteBitcodeToFile(*module, stream);
    stream.flush();
    return result;
  }
};

std::string message_of(const std::function<void()> &action) {
  try {
    action();
  } catch (const TaichiExceptionImpl &e) {
    return e.what();
  }
  return "";
}

void expect_words(const std::string &message,
                  const std::vector<std::string> &words) {
  for (const auto &word : words) {
    EXPECT_NE(message.find(word), std::string::npos)
        << "\"" << word << "\" is not in \"" << message << "\"";
  }
}

std::string empty_function(const std::string &triple) {
  Body body(triple);
  body.begin("f", 0);
  body.ir.CreateRetVoid();
  return body.bytes();
}

TEST(ExternalBitcode, RefusesBytesThatAreNotBitcode) {
  const auto valid = empty_function(kLinux);
  for (const auto &bytes :
       {std::string(), std::string("no bitcode"),
        valid.substr(0, valid.size() / 2)}) {
    EXPECT_THROW(ExternalBitcode::load(bytes, "bad.bc", Arch::x64),
                 TaichiSyntaxError);
    expect_words(
        message_of([&] { ExternalBitcode::load(bytes, "bad.bc", Arch::x64); }),
        {"bad.bc", "not valid LLVM bitcode"});
  }
}

TEST(ExternalBitcode, ChecksTheTarget) {
  auto message = [](const std::string &triple, Arch arch) {
    return message_of([&] {
      ExternalBitcode::load(empty_function(triple), "body.bc", arch);
    });
  };
  EXPECT_EQ(message(kLinux, Arch::x64), "");
  EXPECT_EQ(message("x86_64-pc-linux-gnu", Arch::x64), "");
  EXPECT_EQ(message("x86_64-redhat-linux", Arch::x64), "");
  EXPECT_EQ(message("x86_64-unknown-linux-musl", Arch::x64), "");
  EXPECT_EQ(message("", Arch::x64), "");
  EXPECT_EQ(message(kCuda, Arch::cuda), "");
  EXPECT_EQ(message("", Arch::cuda), "");
  expect_words(message(kCuda, Arch::x64), {"body.bc", kCuda, "x64"});
  expect_words(message(kLinux, Arch::cuda), {"body.bc", kLinux, "cuda"});
  EXPECT_NE(message("nvptx-nvidia-cuda", Arch::cuda), "");
  EXPECT_NE(message("x86_64-unknown-linux-gnux32", Arch::x64), "");
  // Both systems, on either of them.
  EXPECT_EQ(message(kArmLinux, Arch::arm64), "");
  EXPECT_EQ(message(kArmMac, Arch::arm64), "");
  EXPECT_EQ(message("", Arch::arm64), "");
  expect_words(message(kLinux, Arch::arm64), {"body.bc", kLinux, "arm64"});
  expect_words(message(kArmLinux, Arch::x64), {"body.bc", kArmLinux, "x64"});
  EXPECT_NE(message("arm64e-apple-macosx14.0.0", Arch::arm64), "");
  EXPECT_NE(message("aarch64_be-unknown-linux-gnu", Arch::arm64), "");
  EXPECT_NE(message("aarch64-unknown-linux-gnu_ilp32", Arch::arm64), "");
}

TEST(ExternalBitcode, RefusesVaListOfAnotherSystemOnArm64) {
  auto message = [](const std::string &triple, Arch arch) {
    Body body(triple);
    auto *function = llvm::Function::Create(
        llvm::FunctionType::get(body.ir.getVoidTy(), /*isVarArg=*/true),
        llvm::Function::InternalLinkage, "sum", body.module.get());
    body.ir.SetInsertPoint(
        llvm::BasicBlock::Create(body.context, "entry", function));
    auto *list = body.ir.CreateAlloca(
        llvm::ArrayType::get(body.ir.getInt64Ty(), 4));
    const std::vector<llvm::Type *> types{list->getType()};
    const std::vector<llvm::Value *> args{list};
    body.ir.CreateIntrinsic(llvm::Intrinsic::vastart, types, args);
    body.ir.CreateRetVoid();
    return message_of(
        [&] { ExternalBitcode::load(body.bytes(), "body.bc", arch); });
  };
#if defined(__APPLE__)
  const std::string own = kArmMac, other = kArmLinux;
#else
  const std::string own = kArmLinux, other = kArmMac;
#endif
  EXPECT_EQ(message(own, Arch::arm64), "");
  EXPECT_EQ(message(kLinux, Arch::x64), "");
  if (host_arch() == Arch::arm64) {
    expect_words(message(other, Arch::arm64), {"body.bc", "variadic", other});
  } else {
    // No kernel for ARM64 runs here.
    EXPECT_EQ(message(other, Arch::arm64), "");
  }
}

// A module with |num_constructors| functions to run at program start.
std::string module_with_constructors(int num_constructors) {
  Body body;
  auto *function = body.begin("f", 0);
  body.ir.CreateRetVoid();
  auto *entry_type = llvm::StructType::get(
      body.context,
      {body.ir.getInt32Ty(), body.ir.getPtrTy(), body.ir.getPtrTy()});
  std::vector<llvm::Constant *> entries(
      num_constructors,
      llvm::ConstantStruct::get(
          entry_type, {body.ir.getInt32(65535), function,
                       llvm::ConstantPointerNull::get(body.ir.getPtrTy())}));
  auto *list_type = llvm::ArrayType::get(entry_type, num_constructors);
  new llvm::GlobalVariable(
      *body.module, list_type, false, llvm::GlobalValue::AppendingLinkage,
      llvm::ConstantArray::get(list_type, entries), "llvm.global_ctors");
  return body.bytes();
}

TEST(ExternalBitcode, RefusesConstructors) {
  auto message = [](int num_constructors) {
    return message_of([&] {
      ExternalBitcode::load(module_with_constructors(num_constructors),
                            "body.bc", Arch::x64);
    });
  };
  EXPECT_EQ(message(0), "");
  expect_words(message(1),
               {"body.bc cannot be used", "global variable", "program start"});
}

// The type that is found for the parameter of f(ptr) with the code |build|.
std::optional<ExternalElement> element_of(
    bool is_optimized,
    const std::function<void(Body &, llvm::Value *)> &build) {
  Body body;
  auto *function = body.begin("f", 1, is_optimized);
  build(body, function->getArg(0));
  body.ir.CreateRetVoid();
  const auto bitcode =
      ExternalBitcode::load(body.bytes(), "body.bc", Arch::x64);
  return bitcode->exports->functions.at("f").parameters.at(0).element;
}

std::string name_of(const std::optional<ExternalElement> &element) {
  return element ? element->name() : "";
}

TEST(ExternalBitcodeElement, IsFoundInUnoptimizedCode) {
  EXPECT_EQ(name_of(element_of(false,
                               [](Body &b, llvm::Value *x) {
                                 b.load(b.ir.getDoubleTy(), x);
                               })),
            "f64");
  // Through a stack slot and with a variable index.
  EXPECT_EQ(name_of(element_of(
                false,
                [](Body &b, llvm::Value *x) {
                  auto *slot = b.ir.CreateAlloca(b.ir.getPtrTy());
                  b.ir.CreateStore(x, slot);
                  auto *pointer = b.ir.CreateLoad(b.ir.getPtrTy(), slot);
                  auto *index = b.load(b.ir.getInt32Ty(), pointer);
                  auto *entry =
                      b.ir.CreateGEP(b.ir.getInt32Ty(), pointer, index);
                  b.ir.CreateAlignedStore(b.ir.getInt32(1), entry,
                                          llvm::Align(4));
                })),
            "i32/u32");
}

TEST(ExternalBitcodeElement, GoesByTheTagInOptimizedCode) {
  auto tagged = [](const std::function<llvm::Type *(Body &)> &type,
                   const std::string &cpp_type) {
    return name_of(element_of(true, [&](Body &b, llvm::Value *x) {
      b.load(type(b), x, cpp_type);
    }));
  };
  auto i32 = [](Body &b) -> llvm::Type * { return b.ir.getInt32Ty(); };
  auto i64 = [](Body &b) -> llvm::Type * { return b.ir.getInt64Ty(); };
  auto f64 = [](Body &b) -> llvm::Type * { return b.ir.getDoubleTy(); };
  EXPECT_EQ(tagged(f64, "double"), "f64");
  EXPECT_EQ(tagged(i32, "int"), "i32/u32");
  EXPECT_EQ(tagged(i64, "long"), "i64/u64");
  EXPECT_EQ(tagged(i64, "long long"), "i64/u64");
  // A float copied as an integer.
  EXPECT_EQ(tagged(i32, "float"), "f32");
  // Two numbers joined to one access.
  EXPECT_EQ(tagged(i64, "int"), "");
  // A memcpy or a union.
  EXPECT_EQ(tagged(i64, "omnipotent char"), "");
  EXPECT_EQ(tagged(f64, ""), "");
}

// A union, or a cast to read the sign bit.
TEST(ExternalBitcodeElement, IsAnIntegerIfBothKindsOfOneWidthAreUsed) {
  EXPECT_EQ(name_of(element_of(false,
                               [](Body &b, llvm::Value *x) {
                                 b.load(b.ir.getDoubleTy(), x);
                                 b.load(b.ir.getInt64Ty(), x);
                                 b.load(b.ir.getDoubleTy(), x);
                               })),
            "i64/u64");
}

TEST(ExternalBitcodeElement, AnIntegerTellsOnlyTheWidth) {
  const ExternalElement i32{false, 32}, i64{false, 64}, f32{true, 32},
      f64{true, 64};
  EXPECT_TRUE(f64.accepts(f64));
  EXPECT_FALSE(f64.accepts(i64));
  EXPECT_FALSE(f64.accepts(f32));
  EXPECT_FALSE(f64.accepts(i32));
  EXPECT_TRUE(i64.accepts(i64));
  EXPECT_TRUE(i64.accepts(f64));
  EXPECT_FALSE(i64.accepts(f32));
  EXPECT_FALSE(i32.accepts(i64));
}

TEST(ExternalBitcodeElement, IsEmptyInDoubt) {
  EXPECT_EQ(name_of(element_of(false, [](Body &, llvm::Value *) {})), "");
  EXPECT_EQ(name_of(element_of(false,
                               [](Body &b, llvm::Value *x) {
                                 b.load(b.ir.getDoubleTy(), x);
                                 b.load(b.ir.getInt32Ty(), x);
                               })),
            "");
  // __m128i.
  EXPECT_EQ(name_of(element_of(false,
                               [](Body &b, llvm::Value *x) {
                                 b.load(llvm::FixedVectorType::get(
                                            b.ir.getInt64Ty(), 2),
                                        x);
                               })),
            "");
  EXPECT_EQ(name_of(element_of(false,
                               [](Body &b, llvm::Value *x) {
                                 b.load(b.ir.getInt8Ty(), x);
                               })),
            "");
  EXPECT_EQ(name_of(element_of(false,
                               [](Body &b, llvm::Value *x) {
                                 b.ir.CreateAlignedLoad(b.ir.getInt64Ty(), x,
                                                        llvm::Align(4));
                               })),
            "");
  EXPECT_EQ(name_of(element_of(
                false,
                [](Body &b, llvm::Value *x) {
                  b.load(b.ir.getDoubleTy(), x);
                  auto *copy = b.ir.CreateAlloca(b.ir.getInt64Ty());
                  b.ir.CreateMemCpy(copy, llvm::MaybeAlign(8), x,
                                    llvm::MaybeAlign(8), 8);
                })),
            "");
  EXPECT_EQ(name_of(element_of(
                false,
                [](Body &b, llvm::Value *x) {
                  b.load(b.ir.getDoubleTy(), x);
                  auto callee = b.module->getOrInsertFunction(
                      "other", b.ir.getVoidTy(), b.ir.getPtrTy());
                  b.ir.CreateCall(callee, {x});
                })),
            "");
}

using Names = std::vector<std::string>;

TEST(ExternalBitcodeContents, ListsSymbolsAndGlobals) {
  Body body;
  auto *i32 = body.ir.getInt32Ty();
  auto global = [&](const std::string &name, bool is_constant,
                    llvm::GlobalValue::LinkageTypes linkage,
                    bool is_defined = true) {
    return new llvm::GlobalVariable(
        *body.module, i32, is_constant, linkage,
        is_defined ? body.ir.getInt32(1) : nullptr, name);
  };
  global("table", true, llvm::GlobalValue::ExternalLinkage);
  global("counter", false, llvm::GlobalValue::InternalLinkage);
  global("per_thread", true, llvm::GlobalValue::InternalLinkage)
      ->setThreadLocal(true);
  auto *elsewhere =
      global("elsewhere", false, llvm::GlobalValue::ExternalLinkage, false);
  for (const auto &[name, linkage] :
       {std::pair{"f", llvm::Function::ExternalLinkage},
        std::pair{"hidden", llvm::Function::InternalLinkage},
        std::pair{"inlined", llvm::Function::LinkOnceODRLinkage},
        std::pair{"weak", llvm::Function::WeakAnyLinkage}}) {
    body.begin(name, 0)->setLinkage(linkage);
    body.ir.CreateLoad(i32, elsewhere);
    body.ir.CreateRetVoid();
  }
  const auto exports =
      ExternalBitcode::load(body.bytes(), "body.bc", Arch::x64)->exports;
  EXPECT_EQ(exports->symbols, (Names{"f", "table"}));
  EXPECT_EQ(exports->undefined, (Names{"elsewhere"}));
  EXPECT_EQ(exports->mutable_globals, (Names{"counter", "per_thread"}));
  EXPECT_TRUE(exports->inline_assembly.empty());
  EXPECT_TRUE(exports->indirect_calls.empty());
}

TEST(ExternalBitcodeContents, ListsCalls) {
  Body body;
  auto *type = llvm::FunctionType::get(body.ir.getVoidTy(), false);
  body.begin("direct", 0);
  body.ir.CreateCall(body.module->getOrInsertFunction("other", type));
  body.ir.CreateRetVoid();
  auto *indirect = body.begin("indirect", 1);
  body.ir.CreateCall(type, indirect->getArg(0));
  body.ir.CreateRetVoid();
  body.begin("assembly", 0);
  body.ir.CreateCall(type, llvm::InlineAsm::get(type, "", "", true));
  body.ir.CreateRetVoid();
  // A declaration that nothing uses.
  body.module->getOrInsertFunction("unused", type);
  const auto exports =
      ExternalBitcode::load(body.bytes(), "body.bc", Arch::x64)->exports;
  EXPECT_EQ(exports->undefined, (Names{"other"}));
  EXPECT_EQ(exports->indirect_calls, (Names{"indirect"}));
  EXPECT_EQ(exports->inline_assembly, (Names{"assembly"}));
  EXPECT_TRUE(exports->atomics.empty());
}

TEST(ExternalBitcodeContents, ListsFencesAndAtomics) {
  Body body;
  body.begin("fence", 0);
  body.ir.CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
  body.ir.CreateRetVoid();
  auto *load = body.begin("load", 1);
  body.ir
      .CreateAlignedLoad(body.ir.getInt32Ty(), load->getArg(0), llvm::Align(4))
      ->setAtomic(llvm::AtomicOrdering::Monotonic);
  body.ir.CreateRetVoid();
  auto *plain = body.begin("plain", 1);
  body.load(body.ir.getInt32Ty(), plain->getArg(0));
  body.ir.CreateRetVoid();
  const auto exports =
      ExternalBitcode::load(body.bytes(), "body.bc", Arch::x64)->exports;
  EXPECT_EQ(exports->atomics, (Names{"fence", "load"}));
}

class ExternalBitcodeCall : public ::testing::Test {
 protected:
  void SetUp() override {
    Body body;
    auto *function = body.begin("f", 2);
    body.load(body.ir.getDoubleTy(), function->getArg(0));
    body.ir.CreateRetVoid();
    body.begin("hidden", 0)->setLinkage(llvm::Function::InternalLinkage);
    body.ir.CreateRetVoid();
    auto *by_value = llvm::Function::Create(
        llvm::FunctionType::get(body.ir.getVoidTy(), {body.ir.getDoubleTy()},
                                false),
        llvm::Function::ExternalLinkage, "by_value", body.module.get());
    body.ir.SetInsertPoint(
        llvm::BasicBlock::Create(body.context, "entry", by_value));
    body.ir.CreateRetVoid();
    bitcode_ = ExternalBitcode::load(body.bytes(), "body.bc", Arch::x64);
  }

  template <typename T>
  static Expr variable(ASTBuilder &builder, T value) {
    return builder.make_var(Expr::make<ConstExpression>(value));
  }

  std::string call(const std::string &name,
                   const std::function<std::vector<Expr>(ASTBuilder &)> &args,
                   Arch arch = Arch::x64) {
    return message_of([&] {
      FrontendContext context(arch, /*is_kernel=*/true);
      ExprGroup group;
      group.exprs = args(context.builder());
      context.builder().insert_external_func_call(0, "", bitcode_, name, group,
                                                  ExprGroup());
    });
  }

  std::shared_ptr<ExternalBitcode> bitcode_;
};

TEST_F(ExternalBitcodeCall, IsCheckedAgainstTheFunction) {
  auto good = [](ASTBuilder &b) -> std::vector<Expr> {
    return {variable(b, float64(1)), variable(b, float64(1))};
  };
  auto one = [](ASTBuilder &b) -> std::vector<Expr> {
    return {variable(b, float64(1))};
  };
  auto three = [](ASTBuilder &b) -> std::vector<Expr> {
    return {variable(b, float64(1)), variable(b, float64(1)),
            variable(b, float64(1))};
  };
  EXPECT_EQ(call("f", good), "");
  expect_words(call("f", one), {"f of body.bc", "expects 2", "1 given"});
  expect_words(call("f", three), {"f of body.bc", "expects 2", "3 given"});
  expect_words(call("g", good), {"body.bc", "function g", "defines: ", "f"});
  expect_words(call("hidden", good), {"hidden", "static"});
  expect_words(call("by_value", one), {"by_value", "by value", "double"});
  expect_words(call("f", good, Arch::cuda), {"body.bc", kLinux, "cuda"});
}

TEST_F(ExternalBitcodeCall, CanBeCheckedWithoutAKernel) {
  const ExternalArgument f64{ExternalElement{true, 64}, "f64"};
  const ExternalArgument f32{ExternalElement{true, 32}, "f32"};
  EXPECT_FALSE(bitcode_->call_error("it", "f", {f64, f32}).has_value());
  auto expect_error = [&](const std::string &function,
                          const std::vector<ExternalArgument> &arguments,
                          bool is_type_error,
                          const std::vector<std::string> &words) {
    const auto error = bitcode_->call_error("the owner", function, arguments);
    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(error->is_type_error, is_type_error);
    expect_words(error->message, {"the owner"});
    expect_words(error->message, words);
  };
  expect_error("f", {f64}, true, {"expects 2", "1 given"});
  expect_error("f", {f32, f64}, true, {"Argument 1", "f64", "f32 given"});
  expect_error("g", {}, false, {"does not define", "g"});
  expect_error("hidden", {}, false, {"hidden", "static"});
  expect_error("by_value", {f64}, true, {"by_value", "by value", "double"});
}

TEST_F(ExternalBitcodeCall, ChecksKindAndWidthOfAnArgument) {
  auto with_first = [](auto value) {
    return [value](ASTBuilder &b) -> std::vector<Expr> {
      return {variable(b, value), variable(b, int32(1))};
    };
  };
  EXPECT_EQ(call("f", with_first(float64(1))), "");
  expect_words(call("f", with_first(int32(1))),
               {"Argument 1", "body.bc", "f64", "i32 given"});
  expect_words(call("f", with_first(float32(1))), {"f64", "f32 given"});
  expect_words(call("f", with_first(int64(1))), {"f64", "i64 given"});
  // A constant has no address.
  expect_words(call("f",
                    [](ASTBuilder &b) -> std::vector<Expr> {
                      return {Expr::make<ConstExpression>(float64(1)),
                              variable(b, float64(1))};
                    }),
               {"Argument 1", "local variable"});
}

TEST(ExternalModule, LosesWhatWouldActOnTheKernelModule) {
  Body body(kCuda);
  auto *function = body.begin("f", 0);
  body.ir.CreateRetVoid();
  auto &module = *body.module;
  module.addModuleFlag(llvm::Module::Override, "nvvm-reflect-ftz",
                       std::uint32_t{0});
  module.addModuleFlag(llvm::Module::Error, "wchar_size", 4);
  module.addModuleFlag(llvm::Module::Warning, "Debug Info Version", 3);
  for (const char *name : {"nvvm.annotations", "llvm.ident"}) {
    module.getOrInsertNamedMetadata(name)->addOperand(llvm::MDNode::get(
        body.context, llvm::MDString::get(body.context, "text")));
  }
  auto *list_type = llvm::ArrayType::get(body.ir.getPtrTy(), 1);
  new llvm::GlobalVariable(
      module, list_type, false, llvm::GlobalValue::AppendingLinkage,
      llvm::ConstantArray::get(list_type, {function}), "llvm.used");
  strip_module_properties(&module);
  EXPECT_EQ(module.getModuleFlag("nvvm-reflect-ftz"), nullptr);
  EXPECT_EQ(module.getModuleFlag("wchar_size"), nullptr);
  EXPECT_NE(module.getModuleFlag("Debug Info Version"), nullptr);
  EXPECT_EQ(module.getNamedMetadata("nvvm.annotations"), nullptr);
  EXPECT_EQ(module.getNamedMetadata("llvm.ident"), nullptr);
  EXPECT_EQ(module.getNamedGlobal("llvm.used"), nullptr);
}

// Without a handler this error ends the process.
TEST(ExternalModule, ALinkerErrorIsReturned) {
  Body body;
  body.begin("f", 0);
  body.ir.CreateRetVoid();
  auto other = std::make_unique<llvm::Module>("other", body.context);
  other->setTargetTriple(body.module->getTargetTriple());
  other->setDataLayout(body.module->getDataLayout());
  auto *function = llvm::Function::Create(
      llvm::FunctionType::get(body.ir.getVoidTy(), false),
      llvm::Function::ExternalLinkage, "f", other.get());
  body.ir.SetInsertPoint(
      llvm::BasicBlock::Create(body.context, "entry", function));
  body.ir.CreateRetVoid();
  llvm::Linker linker(*body.module);
  expect_words(link_into(body.context, linker, std::move(other),
                         llvm::Linker::None),
               {"multiply defined"});
}

}  // namespace
}  // namespace taichi::lang

#endif  // TI_WITH_LLVM
