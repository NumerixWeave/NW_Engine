// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "gtest/gtest.h"

#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "tests/cpp/program/test_program.h"

namespace taichi::lang {

// Basic tests within a basic block

TEST(Simplify, SimplifyLinearizedWithTrivialInputs) {
  TestProgram test_prog;
  test_prog.setup();

  auto block = std::make_unique<Block>();

  auto func = []() {};
  auto kernel =
      std::make_unique<Kernel>(*test_prog.prog(), func, "fake_kernel");

  auto get_root = block->push_back<GetRootStmt>();
  auto linearized_empty = block->push_back<LinearizeStmt>(std::vector<Stmt *>(),
                                                          std::vector<int>());
  SNode root(0, SNodeType::root);
  root.insert_children(SNodeType::dense);
  auto lookup = block->push_back<SNodeLookupStmt>(&root, get_root,
                                                  linearized_empty, false);
  auto get_child = block->push_back<GetChStmt>(lookup, 0);
  auto zero = block->push_back<ConstStmt>(TypedConstant(0));
  auto linearized_zero = block->push_back<LinearizeStmt>(
      std::vector<Stmt *>(2, zero), std::vector<int>({8, 4}));
  [[maybe_unused]] auto lookup2 = block->push_back<SNodeLookupStmt>(
      root.ch[0].get(), get_child, linearized_zero, true);

  irpass::type_check(block.get(), test_prog.prog()->compile_config());
  EXPECT_EQ(block->size(), 7);

  irpass::simplify(
      block.get(),
      test_prog.prog()->compile_config());  // should lower linearized
  // EXPECT_EQ(block->size(), 11);  // not required to check size here

  irpass::constant_fold(block.get());
  irpass::alg_simp(block.get(), test_prog.prog()->compile_config());
  irpass::die(block.get());  // should eliminate consts
  irpass::simplify(block.get(), test_prog.prog()->compile_config());
  irpass::whole_kernel_cse(block.get());
  if (test_prog.prog()->compile_config().advanced_optimization) {
    // get root, const 0, lookup, get child, lookup
    EXPECT_EQ(block->size(), 5);
  }
}

TEST(WholeKernelCSE, ReplacesRepeatedOperandsAndKeepsDifferentKinds) {
  Block block;
  auto *one = block.push_back<ConstStmt>(TypedConstant(1));
  auto *copy = block.push_back<ConstStmt>(TypedConstant(1));
  auto *neg = block.push_back<UnaryOpStmt>(UnaryOpType::neg, copy);
  auto *offset = block.push_back<IntegerOffsetStmt>(copy, 1);
  auto *sum = block.push_back<BinaryOpStmt>(BinaryOpType::add, copy, copy);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  ASSERT_EQ(block.size(), 4);
  EXPECT_EQ(neg->operand(0), one);
  EXPECT_EQ(offset->operand(0), one);
  EXPECT_EQ(sum->operand(0), one);
  EXPECT_EQ(sum->operand(1), one);
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

TEST(WholeKernelCSE, ReplacesVisibleDefinitionInNestedAndLaterBlocks) {
  Block block;
  auto *one = block.push_back<ConstStmt>(TypedConstant(1));
  auto *branch = block.push_back<IfStmt>(one)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  auto &body = *branch->true_statements;
  auto *copy = body.push_back<ConstStmt>(TypedConstant(1));
  auto *nested = body.push_back<IfStmt>(copy)->as<IfStmt>();
  nested->set_true_statements(std::make_unique<Block>());
  auto *neg =
      nested->true_statements->push_back<UnaryOpStmt>(UnaryOpType::neg, copy);
  auto *later = body.push_back<WhileStmt>(std::make_unique<Block>());
  auto *offset = later->as<WhileStmt>()->body->push_back<IntegerOffsetStmt>(
      copy, 2);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(body.size(), 2);
  EXPECT_EQ(nested->cond, one);
  EXPECT_EQ(neg->operand(0), one);
  EXPECT_EQ(offset->operand(0), one);
}

TEST(WholeKernelCSE, KeepsDefinitionsPrivateToSiblingBlocks) {
  Block block;
  auto *cond = block.push_back<ConstStmt>(TypedConstant(1));
  for (int i = 0; i < 2; ++i) {
    auto *branch = block.push_back<IfStmt>(cond)->as<IfStmt>();
    branch->set_true_statements(std::make_unique<Block>());
    branch->true_statements->push_back<ConstStmt>(TypedConstant(2));
  }

  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(block.statements[1]->as<IfStmt>()->true_statements->size(), 1);
  EXPECT_EQ(block.statements[2]->as<IfStmt>()->true_statements->size(), 1);
}

TEST(WholeKernelCSE, PrefersActivatingPointerInSameScope) {
  SNode field(0, SNodeType::place);
  field.dt = PrimitiveType::i32;
  Block block;
  std::vector<Stmt *> indices;
  block.push_back<GlobalPtrStmt>(&field, indices, false);
  auto *strong = block.push_back<GlobalPtrStmt>(&field, indices, true);
  auto *copy = block.push_back<GlobalPtrStmt>(&field, indices, false);
  auto *use = block.push_back<GlobalLoadStmt>(copy);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(block.size(), 3);
  EXPECT_EQ(use->operand(0), strong);
}

TEST(WholeKernelCSE, PrefersEarliestWeakPointerWhenIndicesBecomeEqual) {
  SNode field(0, SNodeType::place);
  field.dt = PrimitiveType::i32;
  Block block;
  auto *cond = block.push_back<ConstStmt>(TypedConstant(1));
  auto *index = block.push_back<UnaryOpStmt>(UnaryOpType::neg, cond);
  std::vector<Stmt *> indices{index};
  auto *branch = block.push_back<IfStmt>(cond)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  branch->set_false_statements(std::make_unique<Block>());
  auto &body = *branch->true_statements;
  auto *copy = body.push_back<UnaryOpStmt>(UnaryOpType::neg, cond);
  branch->false_statements->push_back<UnaryOpStmt>(UnaryOpType::neg, cond);

  // Both hoists take effect after this walk. When the hoisted index merges,
  // the hoisted pointer and the following weak pointer both match the load's
  // pointer in the same block.
  auto *nested = body.push_back<IfStmt>(cond)->as<IfStmt>();
  nested->set_true_statements(std::make_unique<Block>());
  nested->set_false_statements(std::make_unique<Block>());
  auto *first =
      nested->true_statements->push_back<GlobalPtrStmt>(&field, indices, false);
  nested->false_statements->push_back<GlobalPtrStmt>(&field, indices, false);
  body.push_back<GlobalPtrStmt>(&field, indices, false);
  auto *last = body.push_back<GlobalPtrStmt>(
      &field, std::vector<Stmt *>{copy}, false);
  auto *use = body.push_back<GlobalLoadStmt>(last);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(use->operand(0), first);
}

TEST(WholeKernelCSE, PrefersOuterWeakPointerOverInnerActivatingPointer) {
  SNode field(0, SNodeType::place);
  field.dt = PrimitiveType::i32;
  Block block;
  std::vector<Stmt *> indices;
  auto *outer = block.push_back<GlobalPtrStmt>(&field, indices, false);
  auto *cond = block.push_back<ConstStmt>(TypedConstant(1));
  auto *branch = block.push_back<IfStmt>(cond)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  auto &body = *branch->true_statements;
  body.push_back<GlobalPtrStmt>(&field, indices, true);
  auto *copy = body.push_back<GlobalPtrStmt>(&field, indices, false);
  auto *use = body.push_back<GlobalLoadStmt>(copy);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(body.size(), 2);
  EXPECT_EQ(use->operand(0), outer);
}

TEST(WholeKernelCSE, ReplacesPrologueValueInLaterOffloadBlock) {
  OffloadedStmt task(OffloadedTaskType::range_for, Arch::x64, nullptr);
  task.tls_prologue = std::make_unique<Block>();
  task.tls_prologue->set_parent_stmt(&task);
  auto *one = task.tls_prologue->push_back<ConstStmt>(TypedConstant(1));
  auto *copy = task.tls_prologue->push_back<ConstStmt>(TypedConstant(1));
  auto *use = task.body->push_back<UnaryOpStmt>(UnaryOpType::neg, copy);

  EXPECT_TRUE(irpass::whole_kernel_cse(&task));
  EXPECT_EQ(task.tls_prologue->size(), 1);
  EXPECT_EQ(use->operand(0), one);
}

TEST(WholeKernelCSE, RevisitsUsersWhenHoistedOperandIsEliminated) {
  Block block;
  auto *one = block.push_back<ConstStmt>(TypedConstant(1));
  auto *neg = block.push_back<UnaryOpStmt>(UnaryOpType::neg, one);
  auto *branch = block.push_back<IfStmt>(one)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  branch->set_false_statements(std::make_unique<Block>());

  // Hoisting queues the common constant for insertion after this traversal.
  auto &body = *branch->true_statements;
  auto *copy = body.push_back<ConstStmt>(TypedConstant(1));
  branch->false_statements->push_back<ConstStmt>(TypedConstant(1));
  auto *other_neg = body.push_back<UnaryOpStmt>(UnaryOpType::neg, copy);
  auto *use = body.push_back<IntegerOffsetStmt>(other_neg, 1);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(block.size(), 3);
  EXPECT_EQ(body.size(), 1);
  EXPECT_EQ(use->operand(0), neg);
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

TEST(WholeKernelCSE, ReplacesUsesMovedByHoistInLaterRound) {
  Block block;
  auto *one = block.push_back<ConstStmt>(TypedConstant(1));
  // Eliminated before the if, so the use index exists before the hoist.
  block.push_back<ConstStmt>(TypedConstant(1));
  block.push_back<UnaryOpStmt>(UnaryOpType::neg, one);
  auto *branch = block.push_back<IfStmt>(one)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  branch->set_false_statements(std::make_unique<Block>());
  auto *kept = branch->true_statements->push_back<ConstStmt>(TypedConstant(1));
  branch->true_statements->push_back<UnaryOpStmt>(UnaryOpType::neg, kept);
  auto *copy = branch->false_statements->push_back<ConstStmt>(TypedConstant(1));
  auto *moved = branch->false_statements->push_back<IntegerOffsetStmt>(copy, 1);

  // The hoist moves the use of the false copy to the kept copy after the
  // index was built. The next round eliminates the hoisted copy, and the
  // moved use must follow.
  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(block.size(), 3);
  EXPECT_EQ(branch->true_statements.get(), nullptr);
  ASSERT_EQ(branch->false_statements->size(), 1);
  EXPECT_EQ(branch->false_statements->statements[0].get(), moved);
  EXPECT_EQ(moved->operand(0), one);
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

TEST(WholeKernelCSE, EliminatesSharedUserInSameRound) {
  Block block;
  auto *a = block.push_back<ConstStmt>(TypedConstant(1));
  auto *b = block.push_back<ConstStmt>(TypedConstant(2));
  auto *a_copy = block.push_back<ConstStmt>(TypedConstant(1));
  auto *b_copy = block.push_back<ConstStmt>(TypedConstant(2));
  auto *sum = block.push_back<BinaryOpStmt>(BinaryOpType::add, a, b);
  // A user of two eliminated statements, eliminated itself once both are
  // replaced, while it is still listed as a user of a and b.
  auto *sum_copy =
      block.push_back<BinaryOpStmt>(BinaryOpType::add, a_copy, b_copy);
  auto *use = block.push_back<UnaryOpStmt>(UnaryOpType::neg, sum_copy);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  ASSERT_EQ(block.size(), 4);
  EXPECT_EQ(block.statements[2].get(), sum);
  EXPECT_EQ(use->operand(0), sum);
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

TEST(WholeKernelCSE, EliminatesAfterHoistInSameRound) {
  Block block;
  auto *three = block.push_back<ConstStmt>(TypedConstant(3));
  auto *branch = block.push_back<IfStmt>(three)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  branch->set_false_statements(std::make_unique<Block>());
  auto &yes = *branch->true_statements;
  auto &no = *branch->false_statements;
  // No elimination comes before the hoist, so the hoist builds the index.
  auto *kept = yes.push_back<UnaryOpStmt>(UnaryOpType::neg, three);
  yes.push_back<IntegerOffsetStmt>(kept, 1);
  auto *copy = no.push_back<UnaryOpStmt>(UnaryOpType::neg, three);
  auto *first = no.push_back<IntegerOffsetStmt>(copy, 2);
  auto *second = no.push_back<IntegerOffsetStmt>(copy, 2);
  auto *sum = no.push_back<BinaryOpStmt>(BinaryOpType::add, second, second);
  auto *inverse = block.push_back<UnaryOpStmt>(UnaryOpType::bit_not, three);
  auto *inverse_copy =
      block.push_back<UnaryOpStmt>(UnaryOpType::bit_not, three);
  auto *total =
      block.push_back<BinaryOpStmt>(BinaryOpType::add, inverse_copy, inverse);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  ASSERT_EQ(block.size(), 5);
  EXPECT_EQ(block.statements[1].get(), kept);
  EXPECT_EQ(kept->parent, &block);
  ASSERT_EQ(no.size(), 2);
  EXPECT_EQ(first->operand(0), kept);
  EXPECT_EQ(sum->operand(0), first);
  EXPECT_EQ(sum->operand(1), first);
  EXPECT_EQ(total->operand(0), inverse);
  EXPECT_EQ(total->operand(1), inverse);
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

TEST(WholeKernelCSE, ManyEliminationsShareUsers) {
  Block block;
  constexpr int kConstants = 50;
  constexpr int kValues = 5;
  std::vector<Stmt *> values;
  for (int i = 0; i < kConstants; ++i) {
    values.push_back(block.push_back<ConstStmt>(TypedConstant(i % kValues)));
  }
  // The last constant is used twice by the same statement.
  values.push_back(values.back());
  auto *forward = block.push_back<MatrixInitStmt>(values);
  auto *backward = block.push_back<MatrixInitStmt>(
      std::vector<Stmt *>(values.rbegin(), values.rend()));

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  ASSERT_EQ(block.size(), kValues + 2);
  int n = (int)values.size();
  for (int i = 0; i < n; ++i) {
    int value = std::min(i, kConstants - 1) % kValues;
    EXPECT_EQ(forward->operand(i), block.statements[value].get());
    EXPECT_EQ(backward->operand(n - 1 - i), block.statements[value].get());
  }
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

TEST(WholeKernelCSE, EliminatesEarlierReplacement) {
  Block block;
  auto *seven = block.push_back<ConstStmt>(TypedConstant(7));
  auto *kept = block.push_back<UnaryOpStmt>(UnaryOpType::neg, seven);
  auto *copy = block.push_back<UnaryOpStmt>(UnaryOpType::neg, seven);
  auto *use = block.push_back<IntegerOffsetStmt>(copy, 1);

  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  EXPECT_EQ(use->operand(0), kept);

  // Another pass puts an equal statement in front of the replacement.
  auto *earlier =
      block.insert(Stmt::make<UnaryOpStmt>(UnaryOpType::neg, seven), 1);
  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  ASSERT_EQ(block.size(), 3);
  EXPECT_EQ(block.statements[1].get(), earlier);
  EXPECT_EQ(use->operand(0), earlier);
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

TEST(WholeKernelCSE, KeepsUsersInsideHoistedLoop) {
  Block block;
  auto *zero = block.push_back<ConstStmt>(TypedConstant(0));
  // Eliminated before the if, so the use index exists before the hoist.
  block.push_back<ConstStmt>(TypedConstant(0));
  auto *n = block.push_back<ConstStmt>(TypedConstant(8));
  auto *branch = block.push_back<IfStmt>(n)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  branch->set_false_statements(std::make_unique<Block>());
  RangeForStmt *kept = nullptr;
  for (auto *clause :
       {branch->true_statements.get(), branch->false_statements.get()}) {
    auto *loop = clause
                     ->push_back<RangeForStmt>(
                         zero, n, std::make_unique<Block>(), false, 0, 0, false)
                     ->as<RangeForStmt>();
    if (!kept)
      kept = loop;
    auto &body = *loop->body;
    auto *index = body.push_back<LoopIndexStmt>(loop, 0);
    auto *one = body.push_back<ConstStmt>(TypedConstant(1));
    auto *one_copy = body.push_back<ConstStmt>(TypedConstant(1));
    auto *two = body.push_back<BinaryOpStmt>(BinaryOpType::add, one, one_copy);
    body.push_back<BinaryOpStmt>(BinaryOpType::add, index, two);
  }
  auto *two = block.push_back<ConstStmt>(TypedConstant(2));
  auto *two_copy = block.push_back<ConstStmt>(TypedConstant(2));
  auto *four = block.push_back<BinaryOpStmt>(BinaryOpType::add, two, two_copy);

  // The whole loop is hoisted; its body is checked in the next round.
  EXPECT_TRUE(irpass::whole_kernel_cse(&block));
  ASSERT_EQ(block.size(), 6);
  EXPECT_EQ(block.statements[2].get(), kept);
  EXPECT_EQ(kept->parent, &block);
  EXPECT_EQ(branch->true_statements.get(), nullptr);
  EXPECT_EQ(branch->false_statements.get(), nullptr);
  auto &body = *kept->body;
  ASSERT_EQ(body.size(), 4);
  EXPECT_EQ(body.statements[0]->as<LoopIndexStmt>()->loop, kept);
  EXPECT_EQ(body.statements[2]->operand(0), body.statements[1].get());
  EXPECT_EQ(body.statements[2]->operand(1), body.statements[1].get());
  EXPECT_EQ(four->operand(1), two);
  EXPECT_FALSE(irpass::whole_kernel_cse(&block));
}

}  // namespace taichi::lang
