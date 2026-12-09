// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "gtest/gtest.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/nw_tensor_ops.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/compile_config.h"

// Needs the definition of Expr from frontend_ir.h.
#include "taichi/ir/expression_ops.h"

namespace taichi::lang {
namespace {

std::vector<Block *> child_blocks(Stmt *stmt) {
  std::vector<Block *> blocks;
  auto add = [&](const std::unique_ptr<Block> &block) {
    if (block) {
      blocks.push_back(block.get());
    }
  };
  if (auto *s = stmt->cast<IfStmt>()) {
    add(s->true_statements);
    add(s->false_statements);
  } else if (auto *s = stmt->cast<WhileStmt>()) {
    add(s->body);
  } else if (auto *s = stmt->cast<RangeForStmt>()) {
    add(s->body);
  } else if (auto *s = stmt->cast<StructForStmt>()) {
    add(s->body);
  } else if (auto *s = stmt->cast<MeshForStmt>()) {
    add(s->body);
  }
  return blocks;
}

bool encloses(const Block *outer, const Block *inner) {
  for (const Block *b = inner; b != nullptr; b = b->parent_block()) {
    if (b == outer) {
      return true;
    }
  }
  return false;
}

// Checks what holds for every lowered tree: no frontend statement is left,
// and each operand is a statement that comes earlier in program order, in
// the same block or in an enclosing one. An operand that still referred to
// a replaced frontend statement would fail the second check, because the
// replaced statement is no longer in the tree.
void check_lowered_block(Block *block, std::unordered_set<Stmt *> *seen) {
  for (auto &owned : block->statements) {
    Stmt *stmt = owned.get();
    EXPECT_EQ(stmt->parent, block) << stmt->type();
    EXPECT_NE(stmt->type().rfind("Frontend", 0), 0u) << stmt->type();
    for (Stmt *op : stmt->get_operands()) {
      if (op == nullptr) {
        continue;
      }
      EXPECT_TRUE(seen->count(op) != 0)
          << stmt->type() << " uses a statement not placed before it";
      EXPECT_TRUE(encloses(op->parent, block))
          << stmt->type() << " uses a statement of a block that does not "
          << "enclose it";
    }
    seen->insert(stmt);
    for (Block *child : child_blocks(stmt)) {
      check_lowered_block(child, seen);
    }
  }
}

class LowerAstTest : public ::testing::Test {
 protected:
  LowerAstTest() : context_(Arch::cuda, /*is_kernel=*/true) {
  }

  ASTBuilder &builder() {
    return context_.builder();
  }

  Expr checked(Expr expr) {
    expr->type_check(&config_);
    return expr;
  }

  Expr i32(int32 v) {
    return checked(value<int32>(v));
  }

  Expr f32(float32 v) {
    return checked(value<float32>(v));
  }

  // Runs the frontend type check and the lowering on the built body, checks
  // the lowered tree and returns its printed form with statement ids
  // numbered in program order.
  std::string lower() {
    root_ = context_.get_root();
    irpass::frontend_type_check(root_.get());
    irpass::lower_ast(root_.get());
    std::unordered_set<Stmt *> seen;
    check_lowered_block(root_.get(), &seen);
    irpass::re_id(root_.get());
    std::string printed;
    irpass::print(root_.get(), &printed);
    return printed;
  }

  CompileConfig config_;
  FrontendContext context_;
  std::unique_ptr<Block> root_;
};

// Assignments, and lowered statements used by later statements: the loads
// of `a` and `b` use the allocas lowered from their frontend allocas.
TEST_F(LowerAstTest, Assignments) {
  auto a = builder().make_var(i32(1));
  auto b = builder().make_var(checked(a + i32(2)));
  builder().insert_assignment(a, checked(b * i32(3)));
  EXPECT_EQ(lower(), R"(kernel {
  <*i32> $0 = alloca
  <i32> $1 = const 1
  $2 : local store [$0 <- $1]
  <*i32> $3 = alloca
  <i32> $4 = local load [$0]
  <i32> $5 = const 2
  <i32> $6 = add $4 $5
  $7 : local store [$3 <- $6]
  <i32> $8 = local load [$3]
  <i32> $9 = const 3
  <i32> $10 = mul $8 $9
  $11 : local store [$0 <- $10]
}
)");
}

TEST_F(LowerAstTest, IfElse) {
  auto a = builder().make_var(i32(0));
  builder().begin_frontend_if(checked(a < i32(5)));
  builder().begin_frontend_if_true();
  builder().insert_assignment(a, i32(1));
  builder().pop_scope();
  builder().begin_frontend_if_false();
  builder().insert_assignment(a, i32(2));
  builder().pop_scope();
  builder().make_var(checked(a + i32(1)));
  EXPECT_EQ(lower(), R"(kernel {
  <*i32> $0 = alloca
  <i32> $1 = const 0
  $2 : local store [$0 <- $1]
  <i32> $3 = local load [$0]
  <i32> $4 = const 5
  <u1> $5 = cmp_lt $3 $4
  $6 : if $5 {
    <i32> $7 = const 1
    $8 : local store [$0 <- $7]
  } else {
    <i32> $9 = const 2
    $10 : local store [$0 <- $9]
  }
  <*i32> $11 = alloca
  <i32> $12 = local load [$0]
  <i32> $13 = const 1
  <i32> $14 = add $12 $13
  $15 : local store [$11 <- $14]
}
)");
}

TEST_F(LowerAstTest, WhileWithBreak) {
  auto a = builder().make_var(i32(0));
  builder().begin_frontend_while(checked(a < i32(10)));
  builder().insert_assignment(a, checked(a + i32(1)));
  builder().begin_frontend_if(checked(a == i32(7)));
  builder().begin_frontend_if_true();
  builder().insert_break_stmt();
  builder().pop_scope();
  builder().pop_scope();
  builder().make_var(checked(a * i32(2)));
  EXPECT_EQ(lower(), R"(kernel {
  <*i32> $0 = alloca
  <i32> $1 = const 0
  $2 : local store [$0 <- $1]
  <*i32> $3 = alloca
  <i32> $4 = const -1
  $5 : local store [$3 <- $4]
  $6 : while true {
    <i32> $7 = local load [$0]
    <i32> $8 = const 10
    <u1> $9 = cmp_lt $7 $8
    $10 : while control $3, $9
    <i32> $11 = local load [$0]
    <i32> $12 = const 1
    <i32> $13 = add $11 $12
    $14 : local store [$0 <- $13]
    <i32> $15 = local load [$0]
    <i32> $16 = const 7
    <u1> $17 = cmp_eq $15 $16
    $18 : if $17 {
      <i32> $19 = const 0
      $20 : while control $3, $19
    }
  }
  <*i32> $21 = alloca
  <i32> $22 = local load [$0]
  <i32> $23 = const 2
  <i32> $24 = mul $22 $23
  $25 : local store [$21 <- $24]
}
)");
}

TEST_F(LowerAstTest, RangeFor) {
  auto i = builder().make_id_expr("");
  builder().begin_frontend_range_for(i, i32(0), i32(8));
  auto a = builder().make_var(checked(i * i32(2)));
  builder().insert_assignment(a, checked(a + i));
  builder().pop_scope();
  EXPECT_EQ(lower(), R"(kernel {
  <i32> $0 = const 0
  <i32> $1 = const 8
  $2 : for in range($0, $1) block_dim=adaptive {
    <*i32> $3 = loop $2 index 0
    <*i32> $4 = alloca
    <i32> $5 = const 2
    <i32> $6 = mul $3 $5
    $7 : local store [$4 <- $6]
    <i32> $8 = local load [$4]
    <i32> $9 = add $8 $3
    $10 : local store [$4 <- $9]
  }
}
)");
}

// The inner loop has a break, so it becomes a while loop over a local
// counter; the continue becomes a ContinueStmt.
TEST_F(LowerAstTest, RangeForWithBreakAndContinue) {
  auto j = builder().make_id_expr("");
  builder().begin_frontend_range_for(j, i32(0), i32(4));
  auto i = builder().make_id_expr("");
  builder().begin_frontend_range_for(i, i32(0), checked(j + i32(2)));
  builder().begin_frontend_if(checked(i == i32(3)));
  builder().begin_frontend_if_true();
  builder().insert_break_stmt();
  builder().pop_scope();
  builder().begin_frontend_if_false();
  builder().insert_continue_stmt();
  builder().pop_scope();
  builder().pop_scope();
  builder().make_var(checked(j + i32(1)));
  builder().pop_scope();
  EXPECT_EQ(lower(), R"(kernel {
  <i32> $0 = const 0
  <i32> $1 = const 4
  $2 : for in range($0, $1) block_dim=adaptive {
    <*i32> $3 = loop $2 index 0
    <*i32> $4 = alloca
    <*i32> $5 = alloca
    <i32> $6 = const -1
    $7 : local store [$5 <- $6]
    <i32> $8 = const 0
    <i32> $9 = const 2
    <i32> $10 = add $3 $9
    <*i32> $11 = alloca
    <i32> $12 = const 1
    $13 = sub $8 $12
    $14 : local store [$11 <- $13]
    $15 : while true {
      $16 = local load [$11]
      $17 = add $16 $12
      $18 = cmp_lt $17 $10
      $19 : while control $5, $18
      $20 : local store [$11 <- $17]
      <i32> $21 = local load [$11]
      <i32> $22 = const 3
      <u1> $23 = cmp_eq $21 $22
      $24 : if $23 {
        <i32> $25 = const 0
        $26 : while control $5, $25
      } else {
        $27 continue
      }
    }
    <*i32> $28 = alloca
    <i32> $29 = const 1
    <i32> $30 = add $3 $29
    $31 : local store [$28 <- $30]
  }
}
)");
}

TEST_F(LowerAstTest, StructFor) {
  auto root = std::make_unique<SNode>(/*depth=*/0, SNodeType::root);
  auto &dense = root->dense({Axis{0}}, /*size=*/8);
  auto &place = dense.insert_children(SNodeType::place);
  place.dt = PrimitiveType::f32;

  auto i = builder().make_id_expr("");
  builder().begin_frontend_struct_for_on_snode(ExprGroup(i), &place);
  builder().make_var(checked(i + i32(1)));
  builder().pop_scope();
  lower();

  // A loop over a place iterates over its parent. The printed form names
  // the SNode by a global id, so the structure is checked instead.
  ASSERT_EQ(root_->statements.size(), 1u);
  auto *loop = root_->statements[0]->cast<StructForStmt>();
  ASSERT_NE(loop, nullptr);
  EXPECT_EQ(loop->snode, &dense);
  auto &body = loop->body->statements;
  ASSERT_EQ(body.size(), 5u);
  auto *index = body[0]->cast<LoopIndexStmt>();
  ASSERT_NE(index, nullptr);
  EXPECT_EQ(index->loop, loop);
  EXPECT_TRUE(body[1]->is<AllocaStmt>());
  EXPECT_TRUE(body[2]->is<ConstStmt>());
  auto *add = body[3]->cast<BinaryOpStmt>();
  ASSERT_NE(add, nullptr);
  EXPECT_EQ(add->lhs, index);
  EXPECT_EQ(add->rhs, body[2].get());
  auto *store = body[4]->cast<LocalStoreStmt>();
  ASSERT_NE(store, nullptr);
  EXPECT_EQ(store->dest, body[1].get());
  EXPECT_EQ(store->val, add);
}

// A native tensor operation: its outputs are allocas lowered from frontend
// allocas, used by the operation and by the assignment after it.
TEST_F(LowerAstTest, NwTensorOp) {
  auto s = builder().make_var(f32(1.0f));
  auto c = builder().make_var(f32(0.0f));
  auto t = builder().make_var(f32(0.5f));
  ExprGroup inputs;
  inputs.exprs = {s, c, t};
  auto outputs = builder().insert_nw_tensor_op(
      "compensated_kahan_step", inputs,
      static_cast<int>(nw::InlinePolicy::kDefault));
  ASSERT_EQ(outputs.size(), 2u);
  builder().insert_assignment(s, outputs[0]);
  builder().insert_assignment(c, outputs[1]);
  EXPECT_EQ(lower(), R"(kernel {
  <*f32> $0 = alloca
  <f32> $1 = const 1
  $2 : local store [$0 <- $1]
  <*f32> $3 = alloca
  <f32> $4 = const 0
  $5 : local store [$3 <- $4]
  <*f32> $6 = alloca
  <f32> $7 = const 0.5
  $8 : local store [$6 <- $7]
  <*f32> $9 = alloca
  <*f32> $10 = alloca
  <f32> $11 = local load [$0]
  <*f32> $12 = alloca
  $13 : local store [$12 <- $11]
  <f32> $14 = local load [$3]
  <*f32> $15 = alloca
  $16 : local store [$15 <- $14]
  <f32> $17 = local load [$6]
  <*f32> $18 = alloca
  $19 : local store [$18 <- $17]
  $20 : nw.compensated_kahan_step<f32> outputs=[$9, $10] inputs=[$12, $15, $18] inline=0
  <f32> $21 = local load [$9]
  $22 : local store [$0 <- $21]
  <f32> $23 = local load [$10]
  $24 : local store [$3 <- $23]
}
)");
}

// Blocks nested three deep, with uses of statements of the outer blocks.
TEST_F(LowerAstTest, NestedBlocks) {
  auto a = builder().make_var(i32(0));
  auto i = builder().make_id_expr("");
  builder().begin_frontend_range_for(i, i32(0), i32(8));
  builder().begin_frontend_if(checked(i < i32(4)));
  builder().begin_frontend_if_true();
  builder().begin_frontend_while(checked(a < i));
  builder().insert_assignment(a, checked(a + i32(1)));
  builder().pop_scope();
  builder().pop_scope();
  builder().insert_assignment(a, checked(a * i));
  builder().pop_scope();
  builder().make_var(checked(a + i32(5)));
  EXPECT_EQ(lower(), R"(kernel {
  <*i32> $0 = alloca
  <i32> $1 = const 0
  $2 : local store [$0 <- $1]
  <i32> $3 = const 0
  <i32> $4 = const 8
  $5 : for in range($3, $4) block_dim=adaptive {
    <*i32> $6 = loop $5 index 0
    <i32> $7 = const 4
    <u1> $8 = cmp_lt $6 $7
    $9 : if $8 {
      <*i32> $10 = alloca
      <i32> $11 = const -1
      $12 : local store [$10 <- $11]
      $13 : while true {
        <i32> $14 = local load [$0]
        <u1> $15 = cmp_lt $14 $6
        $16 : while control $10, $15
        <i32> $17 = local load [$0]
        <i32> $18 = const 1
        <i32> $19 = add $17 $18
        $20 : local store [$0 <- $19]
      }
    }
    <i32> $21 = local load [$0]
    <i32> $22 = mul $21 $6
    $23 : local store [$0 <- $22]
  }
  <*i32> $24 = alloca
  <i32> $25 = local load [$0]
  <i32> $26 = const 5
  <i32> $27 = add $25 $26
  $28 : local store [$24 <- $27]
}
)");
}

}  // namespace
}  // namespace taichi::lang
