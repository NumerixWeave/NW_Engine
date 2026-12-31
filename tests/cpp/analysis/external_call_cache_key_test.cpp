// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "taichi/analysis/offline_cache_util.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/external_bitcode.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/compile_config.h"
#include "taichi/program/function.h"
#include "taichi/program/program.h"

namespace taichi::lang {
namespace {

using Build = std::function<void(ASTBuilder &)>;

std::shared_ptr<const ExternalBitcode> bitcode(const std::string &bytes,
                                               const std::string &name) {
  return std::make_shared<ExternalBitcode>(bytes, name);
}

void call_bitcode(ASTBuilder &builder,
                  const std::string &bytes,
                  const std::string &name = "body.bc",
                  const std::string &function = "f") {
  builder.insert_external_func_call(0, "", bitcode(bytes, name), function,
                                    ExprGroup(), ExprGroup());
}

void call_address(ASTBuilder &builder, std::size_t address) {
  builder.insert_external_func_call(address, "", nullptr, "", ExprGroup(),
                                    ExprGroup());
}

struct Key {
  std::string data;
  AstCacheTraits traits;
};

// The key data of a kernel with the body that |build| inserts.
Key key_of(const Build &build) {
  FrontendContext context(Arch::x64, /*is_kernel=*/true);
  build(context.builder());
  auto root = context.get_root();
  std::ostringstream os;
  CompileConfig config;
  const auto traits = gen_offline_cache_key(root.get(), &os, config);
  return {os.str(), traits};
}

Key key_of_bitcode(const std::string &bytes,
                   const std::string &name,
                   const std::string &function) {
  return key_of(
      [&](ASTBuilder &b) { call_bitcode(b, bytes, name, function); });
}

TEST(ExternalCallCacheKey, BitcodeCountsByContentAndFunction) {
  const auto key = key_of_bitcode("one", "a.bc", "f");
  EXPECT_EQ(key.data, key_of_bitcode("one", "b.bc", "f").data);
  EXPECT_NE(key.data, key_of_bitcode("two", "a.bc", "f").data);
  EXPECT_NE(key.data, key_of_bitcode("one", "a.bc", "g").data);
  EXPECT_FALSE(key.traits.cuda_ptx_safe);
  EXPECT_FALSE(key.traits.calls_shared_object);
}

TEST(ExternalCallCacheKey, SharedObjectCountsByAddress) {
  auto key = [](std::size_t address) {
    return key_of([&](ASTBuilder &b) { call_address(b, address); });
  };
  EXPECT_EQ(key(0x1000).data, key(0x1000).data);
  EXPECT_NE(key(0x1000).data, key(0x2000).data);
  EXPECT_TRUE(key(0x1000).traits.calls_shared_object);
}

TEST(ExternalCallCacheKey, HashIsTheSha256OfTheBytes) {
  EXPECT_EQ(bitcode("abc", "x")->hash,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

class RealFunctionCacheKey : public ::testing::Test {
 protected:
  void SetUp() override {
    // The bodies are in the key without the offline cache too.
    ASSERT_FALSE(program_.compile_config().offline_cache);
    program_.materialize_runtime();
  }

  Function *declare() {
    return program_.create_function(
        FunctionKey("f", next_id_++, /*instance_id=*/0));
  }

  void define(Function *func, const Build &build) {
    func->set_function_body([&] { build(func->context->builder()); });
  }

  Function *make(const Build &build) {
    auto *func = declare();
    define(func, build);
    return func;
  }

  // The key data of a kernel that calls |funcs| in this order.
  static Key key_of_calls(const std::vector<Function *> &funcs) {
    return key_of([&](ASTBuilder &b) {
      for (auto *func : funcs) {
        b.insert_func_call(func, ExprGroup());
      }
    });
  }

  Program program_;
  int next_id_{0};
};

TEST_F(RealFunctionCacheKey, HoldsTheExternalCallOfTheBody) {
  auto *one = make([](ASTBuilder &b) { call_bitcode(b, "one", "a.bc"); });
  auto *same = make([](ASTBuilder &b) { call_bitcode(b, "one", "b.bc"); });
  auto *two = make([](ASTBuilder &b) { call_bitcode(b, "two", "a.bc"); });
  EXPECT_EQ(key_of_calls({one}).data, key_of_calls({same}).data);
  EXPECT_NE(key_of_calls({one}).data, key_of_calls({two}).data);
  EXPECT_FALSE(key_of_calls({one}).traits.calls_shared_object);

  auto *low = make([](ASTBuilder &b) { call_address(b, 0x1000); });
  auto *high = make([](ASTBuilder &b) { call_address(b, 0x2000); });
  EXPECT_NE(key_of_calls({low}).data, key_of_calls({high}).data);
  EXPECT_TRUE(key_of_calls({low}).traits.calls_shared_object);
}

TEST_F(RealFunctionCacheKey, HoldsTheOrderOfTheCalls) {
  auto *one = make([](ASTBuilder &b) { call_bitcode(b, "one"); });
  auto *two = make([](ASTBuilder &b) { call_bitcode(b, "two"); });
  EXPECT_NE(key_of_calls({one, two}).data, key_of_calls({two, one}).data);
  EXPECT_NE(key_of_calls({one, two}).data, key_of_calls({one, one}).data);
}

// The kernel calls |inner|, which was built while the body of |outer| was not
// finished. |inner| calls |outer|, and |outer| makes the external call.
TEST_F(RealFunctionCacheKey, ReachesAFunctionThroughRecursion) {
  auto inner_of = [&](const Build &external_call) {
    auto *outer = declare();
    auto *inner = declare();
    define(outer, [&](ASTBuilder &b) {
      define(inner, [&](ASTBuilder &inner_builder) {
        inner_builder.insert_func_call(outer, ExprGroup());
      });
      b.insert_func_call(inner, ExprGroup());
      external_call(b);
    });
    return inner;
  };
  auto *one = inner_of([](ASTBuilder &b) { call_bitcode(b, "one"); });
  auto *same = inner_of([](ASTBuilder &b) { call_bitcode(b, "one"); });
  auto *two = inner_of([](ASTBuilder &b) { call_bitcode(b, "two"); });
  auto *shared = inner_of([](ASTBuilder &b) { call_address(b, 0x1000); });
  EXPECT_EQ(key_of_calls({one}).data, key_of_calls({same}).data);
  EXPECT_NE(key_of_calls({one}).data, key_of_calls({two}).data);
  EXPECT_FALSE(key_of_calls({one}).traits.calls_shared_object);
  EXPECT_TRUE(key_of_calls({shared}).traits.calls_shared_object);
}

TEST_F(RealFunctionCacheKey, HoldsTheSignature) {
  auto with_param = [&](const DataType &type) {
    auto *func = declare();
    func->insert_scalar_param(type);
    define(func, [](ASTBuilder &) {});
    return func;
  };
  auto with_ret = [&](const DataType &type) {
    auto *func = declare();
    func->insert_ret(type);
    define(func, [](ASTBuilder &) {});
    return func;
  };
  for (const std::function<Function *(const DataType &)> &make_with :
       {std::function<Function *(const DataType &)>(with_param),
        std::function<Function *(const DataType &)>(with_ret)}) {
    const auto key = key_of_calls({make_with(PrimitiveType::i32)}).data;
    EXPECT_EQ(key, key_of_calls({make_with(PrimitiveType::i32)}).data);
    EXPECT_NE(key, key_of_calls({make_with(PrimitiveType::f32)}).data);
  }
}

// Two such functions could not be told apart, also behind another function.
TEST_F(RealFunctionCacheKey, RejectsAFunctionWithoutAnAst) {
  auto *lowered = declare();
  lowered->set_function_body(std::make_unique<Block>());
  auto *caller = make(
      [&](ASTBuilder &b) { b.insert_func_call(lowered, ExprGroup()); });
  for (auto *func : {lowered, caller}) {
    std::string message;
    try {
      key_of_calls({func});
    } catch (const std::string &e) {
      message = e;
    }
    EXPECT_NE(message.find(lowered->get_name()), std::string::npos) << message;
  }
}

TEST_F(RealFunctionCacheKey, ANewBodyDropsTheOldData) {
  const Build body = [](ASTBuilder &b) { call_bitcode(b, "one"); };
  auto *func = make(body);
  ASSERT_TRUE(func->try_get_ast_serialization_data().has_value());
  EXPECT_THROW(
      define(func, [](ASTBuilder &) { throw std::runtime_error("body"); }),
      std::runtime_error);
  EXPECT_FALSE(func->try_get_ast_serialization_data().has_value());

  define(func, body);
  ASSERT_TRUE(func->try_get_ast_serialization_data().has_value());
  func->set_function_body(std::make_unique<Block>());
  EXPECT_FALSE(func->try_get_ast_serialization_data().has_value());
}

Stmt *lowered_call(Block *block,
                   const std::string &bytes,
                   const std::string &name) {
  return block->push_back<ExternalFuncCallStmt>(
      ExternalFuncCallStmt::BITCODE, nullptr, "", bitcode(bytes, name), "f",
      std::vector<Stmt *>{}, std::vector<Stmt *>{});
}

TEST(ExternalFuncCallStmt, EqualityGoesByContent) {
  Block block;
  auto *one = lowered_call(&block, "one", "a.bc");
  auto *same = lowered_call(&block, "one", "b.bc");
  auto *two = lowered_call(&block, "two", "a.bc");
  EXPECT_TRUE(irpass::analysis::same_statements(one, same));
  EXPECT_FALSE(irpass::analysis::same_statements(one, two));
  EXPECT_TRUE(irpass::analysis::same_statements(one, one->clone().get()));
}

TEST(ExternalFuncCallStmt, PrintsNameAndShortHash) {
  Block block;
  lowered_call(&block, "abc", "a.bc");
  std::string printed;
  irpass::print(&block, &printed);
  EXPECT_NE(printed.find("bc a.bc#ba7816bf:f "), std::string::npos) << printed;
  EXPECT_EQ(printed.find("abc"), std::string::npos) << printed;
}

}  // namespace
}  // namespace taichi::lang
