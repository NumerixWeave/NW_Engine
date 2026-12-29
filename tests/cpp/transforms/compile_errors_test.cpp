// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Errors that leave a pass before it has finished.

#include <stdexcept>
#include <string>

#include "gtest/gtest.h"

#include "taichi/ir/ir_builder.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/function.h"
#include "taichi/program/program.h"

namespace taichi::lang {
namespace {

// Adds a floor division, which demote_operations replaces, and then a shift of
// a real number, which it rejects while the replacement is pending.
Stmt *add_unsupported_shift(IRBuilder &builder) {
  auto *quotient =
      builder.create_floordiv(builder.get_int32(7), builder.get_int32(2));
  quotient->ret_type = PrimitiveType::i32;
  auto *shift = builder.create_shr(builder.get_float32(1.0f), quotient);
  shift->ret_type = PrimitiveType::f32;
  return shift;
}

// Throws in the type check of its block, and not when it is printed.
class FailingStmt : public Stmt {
 public:
  FailingStmt() {
    mark_fields_registered();
  }

  void accept(IRVisitor *visitor) override {
    // The first visitor of irpass::type_check checks the registered fields.
    if (++num_visits_ == 2)
      throw std::runtime_error("inner error");
  }

 private:
  int num_visits_{0};
};

TEST(CompileErrors, PassWithPendingModifications) {
  IRBuilder builder;
  add_unsupported_shift(builder);
  auto block = builder.extract_ir();
  EXPECT_THROW(irpass::demote_operations(block.get(), CompileConfig()),
               std::string);
}

TEST(CompileErrors, TypeCheckKeepsTheMessageOfAnInnerBlock) {
  Block block;
  auto *cond = block.push_back<ConstStmt>(TypedConstant(1));
  auto *branch = block.push_back<IfStmt>(cond)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  branch->true_statements->insert(std::make_unique<FailingStmt>());
  std::string message;
  try {
    irpass::type_check(&block, CompileConfig());
  } catch (const std::exception &e) {
    message = e.what();
  }
  EXPECT_EQ(message, "inner error");
}

TEST(CompileErrors, FailedFunctionFailsAgain) {
  Program prog;
  prog.materialize_runtime();
  const auto &config = prog.compile_config();
  IRBuilder builder;

  auto *inner = prog.create_function(FunctionKey("inner", 0, 0));
  builder.create_return(add_unsupported_shift(builder));
  inner->insert_ret(PrimitiveType::f32);
  inner->set_function_body(builder.extract_ir());
  inner->finalize_params();
  inner->finalize_rets();

  auto *outer = prog.create_function(FunctionKey("outer", 1, 0));
  builder.create_func_call(inner, {});
  outer->set_function_body(builder.extract_ir());
  outer->finalize_params();
  outer->finalize_rets();

  for (auto *func : {outer, outer, inner}) {
    builder.create_func_call(func, {});
    auto caller = builder.extract_ir();
    EXPECT_THROW(irpass::compile_taichi_functions(
                     caller.get(), config, Function::IRStage::OptimizedIR),
                 std::string);
    EXPECT_THROW(func->rethrow_compile_error(), std::string);
  }
}

}  // namespace
}  // namespace taichi::lang
