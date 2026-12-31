// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "taichi/ir/analysis.h"
#include "taichi/ir/nw_tensor_ops.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/function.h"
#include "tests/cpp/program/test_program.h"

namespace taichi::lang {
namespace {

// Builds small programs with a local matrix |a| and a copy |b| of it. A
// removed statement stays in the trash bin of its block, so it can still be
// asked whether it was erased.
class LocalMatrixCopies : public ::testing::Test {
 protected:
  Block root;
  Type *type = TypeFactory::get_instance().get_tensor_type(
      {3},
      TypeFactory::get_instance().get_primitive_type(PrimitiveTypeID::f32));

  Stmt *variable(Block *block) {
    return block->push_back<AllocaStmt>(DataType(type));
  }

  Stmt *integer(Block *block, int value) {
    return block->push_back<ConstStmt>(TypedConstant(value));
  }

  // Stores a value that is not a copy.
  Stmt *assign(Block *block, Stmt *var) {
    auto *x = block->push_back<ConstStmt>(TypedConstant(1.0f));
    auto *value =
        block->push_back<MatrixInitStmt>(std::vector<Stmt *>{x, x, x});
    value->ret_type = var->ret_type.ptr_removed();
    return block->push_back<LocalStoreStmt>(var, value);
  }

  Stmt *load(Block *block, Stmt *ptr) {
    auto *value = block->push_back<LocalLoadStmt>(ptr);
    value->ret_type = ptr->ret_type.ptr_removed();
    return value;
  }

  // Returns the store.
  LocalStoreStmt *copy(Block *block, Stmt *from, Stmt *to) {
    auto *value = load(block, from);
    return block->push_back<LocalStoreStmt>(to, value)->as<LocalStoreStmt>();
  }

  MatrixPtrStmt *component(Block *block, Stmt *var, int i = 1) {
    auto *offset = integer(block, i);
    return block->push_back<MatrixPtrStmt>(var, offset)->as<MatrixPtrStmt>();
  }

  // Loads one component and returns its address.
  MatrixPtrStmt *read(Block *block, Stmt *var) {
    auto *ptr = component(block, var);
    load(block, ptr);
    return ptr;
  }

  void write_component(Block *block, Stmt *var) {
    auto *ptr = component(block, var);
    auto *x = block->push_back<ConstStmt>(TypedConstant(2.0f));
    block->push_back<LocalStoreStmt>(ptr, x);
  }

  // The address of the element at an index known at run time only.
  MatrixPtrStmt *runtime_component(Block *block, Stmt *var) {
    auto *index = load(block, block->push_back<AllocaStmt>(PrimitiveType::i32));
    return block->push_back<MatrixPtrStmt>(var, index)->as<MatrixPtrStmt>();
  }

  MatrixPtrStmt *read_at_runtime_index(Block *block, Stmt *var) {
    auto *ptr = runtime_component(block, var);
    load(block, ptr);
    return ptr;
  }

  void write_at_runtime_index(Block *block, Stmt *var) {
    auto *ptr = runtime_component(block, var);
    auto *x = block->push_back<ConstStmt>(TypedConstant(2.0f));
    block->push_back<LocalStoreStmt>(ptr, x);
  }

  // Returns the body of the new loop.
  Block *loop(Block *block, bool serialized = false) {
    auto *begin = integer(block, 0);
    auto *end = integer(block, 4);
    return block
        ->push_back<RangeForStmt>(begin, end, std::make_unique<Block>(),
                                  /*is_bit_vectorized=*/false,
                                  /*num_cpu_threads=*/1, /*block_dim=*/0,
                                  serialized)
        ->as<RangeForStmt>()
        ->body.get();
  }

  IfStmt *branch(Block *block) {
    auto *cond = integer(block, 1);
    auto *stmt = block->push_back<IfStmt>(cond)->as<IfStmt>();
    stmt->set_true_statements(std::make_unique<Block>());
    stmt->set_false_statements(std::make_unique<Block>());
    return stmt;
  }

  void run() {
    irpass::eliminate_local_matrix_copies(&root);
    irpass::analysis::verify(&root);
  }
};

TEST_F(LocalMatrixCopies, ReadsGoToTheOriginal) {
  auto *a = variable(&root);
  assign(&root, a);
  auto *b = variable(&root);
  auto *store = copy(&root, a, b);
  auto *copied = store->val;
  auto *ptr = read(&root, b);
  auto *whole = load(&root, b)->as<LocalLoadStmt>();
  const auto size = root.size();
  run();
  EXPECT_TRUE(b->erased);
  EXPECT_TRUE(store->erased);
  EXPECT_TRUE(copied->erased);
  EXPECT_EQ(root.size(), size - 3);
  EXPECT_FALSE(a->erased);
  EXPECT_EQ(ptr->origin, a);
  EXPECT_EQ(whole->src, a);
}

TEST_F(LocalMatrixCopies, ReadsInNestedBlocks) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *stmt = branch(&root);
  auto *in_branch = read(stmt->true_statements.get(), b);
  auto *in_loop = read(loop(stmt->false_statements.get()), b);
  auto *body = root.push_back<WhileStmt>(std::make_unique<Block>())
                   ->as<WhileStmt>()
                   ->body.get();
  auto *in_while = read(body, b);
  run();
  EXPECT_TRUE(b->erased);
  EXPECT_EQ(in_branch->origin, a);
  EXPECT_EQ(in_loop->origin, a);
  EXPECT_EQ(in_while->origin, a);
}

TEST_F(LocalMatrixCopies, UnreadCopy) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  write_component(&root, a);
  run();
  EXPECT_TRUE(b->erased);
}

TEST_F(LocalMatrixCopies, LoadWithAnotherUseStays) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  auto *store = copy(&root, a, b);
  auto *copied = store->val;
  auto *sum = root.push_back<BinaryOpStmt>(BinaryOpType::add, copied, copied);
  sum->ret_type = copied->ret_type;
  read(&root, b);
  run();
  EXPECT_TRUE(b->erased);
  EXPECT_FALSE(copied->erased);
}

// Statements that write a variable or take its address, given the block to
// put them in. external_call can keep the address.
void store_whole(Block *block, Stmt *var) {
  auto *x = block->push_back<ConstStmt>(TypedConstant(3.0f));
  auto *value = block->push_back<MatrixInitStmt>(std::vector<Stmt *>{x, x, x});
  value->ret_type = var->ret_type.ptr_removed();
  block->push_back<LocalStoreStmt>(var, value);
}

Stmt *component_of(Block *block, Stmt *var) {
  auto *offset = block->push_back<ConstStmt>(TypedConstant(1));
  return block->push_back<MatrixPtrStmt>(var, offset);
}

void store_component(Block *block, Stmt *var) {
  auto *ptr = component_of(block, var);
  auto *x = block->push_back<ConstStmt>(TypedConstant(3.0f));
  block->push_back<LocalStoreStmt>(ptr, x);
}

void add_to_component(Block *block, Stmt *var) {
  auto *ptr = component_of(block, var);
  auto *x = block->push_back<ConstStmt>(TypedConstant(3.0f));
  block->push_back<AtomicOpStmt>(AtomicOpType::add, ptr, x);
}

void store_swizzle(Block *block, Stmt *var) {
  std::vector<Stmt *> ptrs{component_of(block, var), component_of(block, var)};
  auto type = TypeFactory::create_tensor_type({2}, PrimitiveType::f32);
  auto *swizzle = block->push_back<MatrixOfMatrixPtrStmt>(ptrs, type);
  auto *x = block->push_back<ConstStmt>(TypedConstant(3.0f));
  auto *value = block->push_back<MatrixInitStmt>(std::vector<Stmt *>{x, x});
  value->ret_type = type;
  block->push_back<LocalStoreStmt>(swizzle, value);
}

void pass_by_reference(Block *block, Stmt *var) {
  auto *ref = block->push_back<ReferenceStmt>(var);
  block->push_back<FuncCallStmt>(nullptr, std::vector<Stmt *>{ref});
}

void native_output(Block *block, Stmt *var) {
  block->push_back<NwTensorOpStmt>(
      static_cast<nw::TensorOp>(0), PrimitiveType::f32,
      std::vector<Stmt *>{var}, std::vector<Stmt *>{},
      nw::InlinePolicy::kDefault);
}

void external_call(Block *block, Stmt *var) {
  block->push_back<ExternalFuncCallStmt>(
      ExternalFuncCallStmt::BITCODE, nullptr, "", nullptr, "",
      std::vector<Stmt *>{var}, std::vector<Stmt *>{});
}

using Write = void (*)(Block *, Stmt *);
const std::vector<Write> kWrites{store_whole,       store_component,
                                 add_to_component,  store_swizzle,
                                 pass_by_reference, native_output};

class LocalMatrixCopiesWrite : public LocalMatrixCopies,
                               public ::testing::WithParamInterface<Write> {};

TEST_P(LocalMatrixCopiesWrite, OfTheCopyKeepsIt) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *ptr = read(&root, b);
  GetParam()(&root, b);
  run();
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(ptr->origin, b);
}

TEST_P(LocalMatrixCopiesWrite, OfTheOriginalBeforeTheLastReadKeepsTheCopy) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  read(&root, b);
  GetParam()(&root, a);
  auto *ptr = read(&root, b);
  run();
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(ptr->origin, b);
}

TEST_P(LocalMatrixCopiesWrite, OfTheOriginalBetweenLoadAndStoreKeepsTheCopy) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  auto *value = load(&root, a);
  GetParam()(&root, a);
  root.push_back<LocalStoreStmt>(b, value);
  read(&root, b);
  run();
  EXPECT_FALSE(b->erased);
}

TEST_P(LocalMatrixCopiesWrite, OfTheOriginalInABranchKeepsTheCopy) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  GetParam()(branch(&root)->true_statements.get(), a);
  read(&root, b);
  run();
  EXPECT_FALSE(b->erased);
}

TEST_P(LocalMatrixCopiesWrite, OfTheOriginalOutsideTheReadsIsNoObstacle) {
  auto *a = variable(&root);
  GetParam()(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *ptr = read(&root, b);
  GetParam()(&root, a);
  run();
  // A native operation keeps a whole, while b, read by a constant index, can
  // be split into scalars.
  const bool kept = GetParam() == native_output;
  EXPECT_EQ(b->erased, !kept);
  EXPECT_EQ(ptr->origin, kept ? b : a);
}

INSTANTIATE_TEST_SUITE_P(Kinds,
                         LocalMatrixCopiesWrite,
                         ::testing::ValuesIn(kWrites));

TEST_F(LocalMatrixCopies, StatementOfUnknownEffectKeepsTheCopy) {
  for (bool on_original : {true, false}) {
    auto *a = variable(&root);
    if (on_original) {
      external_call(&root, a);
    }
    auto *b = variable(&root);
    copy(&root, a, b);
    read(&root, b);
    if (!on_original) {
      external_call(&root, b);
    }
    run();
    EXPECT_FALSE(b->erased);
  }
}

TEST_F(LocalMatrixCopies, AddressIntoTwoVariablesKeepsTheCopy) {
  for (bool original_first : {true, false}) {
    auto *a = variable(&root);
    auto *b = variable(&root);
    auto *c = variable(&root);
    std::vector<Stmt *> ptrs{component_of(&root, original_first ? a : c),
                             component_of(&root, original_first ? c : a)};
    auto type = TypeFactory::create_tensor_type({2}, PrimitiveType::f32);
    auto *both = root.push_back<MatrixOfMatrixPtrStmt>(ptrs, type);
    copy(&root, a, b);
    auto *x = root.push_back<ConstStmt>(TypedConstant(3.0f));
    auto *value = root.push_back<MatrixInitStmt>(std::vector<Stmt *>{x, x});
    value->ret_type = type;
    root.push_back<LocalStoreStmt>(both, value);
    auto *ptr = read(&root, b);
    run();
    EXPECT_FALSE(b->erased);
    EXPECT_EQ(ptr->origin, b);
  }
}

TEST_F(LocalMatrixCopies, LoopWritesTheOriginalAfterTheRead) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *body = loop(branch(&root)->true_statements.get());
  read(body, b);
  // The next iteration reads b again.
  write_component(body, a);
  run();
  EXPECT_FALSE(b->erased);
}

TEST_F(LocalMatrixCopies, EachIterationCopiesAgain) {
  auto *body = loop(&root);
  auto *a = variable(body);
  auto *inner = loop(body);
  auto *b = variable(inner);
  copy(inner, a, b);
  auto *ptr = read(inner, b);
  write_component(inner, a);
  run();
  EXPECT_TRUE(b->erased);
  EXPECT_EQ(ptr->origin, a);
}

TEST_F(LocalMatrixCopies, ReadBeforeTheStoreInALoop) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  auto *body = loop(branch(&root)->true_statements.get());
  // The value of the iteration before.
  read(body, b);
  copy(body, a, b);
  run();
  EXPECT_FALSE(b->erased);
}

TEST_F(LocalMatrixCopies, ReadOutsideTheBlockOfTheStore) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  // b is zero if the branch is not taken.
  copy(branch(&root)->true_statements.get(), a, b);
  read(&root, b);
  run();
  EXPECT_FALSE(b->erased);
}

TEST_F(LocalMatrixCopies, LoadOutsideTheBlockOfTheStore) {
  auto *a = variable(&root);
  auto *value = load(&root, a);
  auto *body = loop(branch(&root)->true_statements.get());
  auto *b = variable(body);
  body->push_back<LocalStoreStmt>(b, value);
  read(body, b);
  // Seen by the reads of the next iteration if they went to a.
  write_component(body, a);
  run();
  EXPECT_FALSE(b->erased);
}

// A variable outside a parallel loop is shared by the threads.
TEST_F(LocalMatrixCopies, CopyInsideAParallelLoop) {
  for (int kind = 0; kind < 4; kind++) {
    auto *a = variable(&root);
    Block *body = nullptr;
    if (kind == 0) {
      body = loop(&root);
    } else if (kind == 1) {
      body = loop(&root, /*serialized=*/true);
    } else if (kind == 2) {
      body = root.push_back<MeshForStmt>(nullptr, mesh::MeshElementType::Vertex,
                                         std::make_unique<Block>(), false, 1, 0)
                 ->as<MeshForStmt>()
                 ->body.get();
    } else {
      // Not at the top level, so it runs in one thread.
      body = loop(branch(&root)->true_statements.get());
    }
    auto *b = variable(body);
    copy(body, a, b);
    read(body, b);
    // Only the reads of another thread can see this.
    write_component(body, a);
    run();
    EXPECT_EQ(b->erased, kind == 1 || kind == 3) << kind;
  }
}

TEST_F(LocalMatrixCopies, ParallelLoopReadsACopyMadeBefore) {
  for (bool written : {false, true}) {
    auto *a = variable(&root);
    auto *b = variable(&root);
    copy(&root, a, b);
    auto *body = loop(&root);
    read(body, b);
    if (written) {
      write_component(body, a);
    }
    run();
    EXPECT_EQ(b->erased, !written);
  }
}

TEST_F(LocalMatrixCopies, LoopOfAFunctionIsNotParallel) {
  TestProgram test_prog;
  test_prog.setup();
  Function func(test_prog.prog(), FunctionKey("func", 0, 0));
  root.set_parent_callable(&func);
  auto *a = variable(&root);
  auto *body = loop(&root);
  auto *b = variable(body);
  copy(body, a, b);
  read(body, b);
  run();
  EXPECT_TRUE(b->erased);
}

TEST_F(LocalMatrixCopies, CopyOfACopy) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *c = variable(&root);
  copy(&root, b, c);
  auto *d = variable(&root);
  copy(&root, c, d);
  auto *ptr_b = read(&root, b);
  auto *ptr_d = read(&root, d);
  run();
  EXPECT_TRUE(b->erased && c->erased && d->erased);
  EXPECT_EQ(ptr_b->origin, a);
  EXPECT_EQ(ptr_d->origin, a);
}

TEST_F(LocalMatrixCopies, ReadsOfACopyOfACopyCount) {
  auto *a = variable(&root);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *c = variable(&root);
  copy(&root, b, c);
  // After the last read of b itself, before that of c.
  write_component(&root, a);
  auto *ptr = read(&root, c);
  run();
  EXPECT_FALSE(b->erased);
  EXPECT_TRUE(c->erased);
  EXPECT_EQ(ptr->origin, b);
}

TEST_F(LocalMatrixCopies, OtherVariablesStay) {
  auto *a = variable(&root);
  // Another element type.
  auto *b = root.push_back<AllocaStmt>(
      TypeFactory::create_tensor_type({3}, PrimitiveType::i32));
  copy(&root, a, b);
  read(&root, b);
  // A shared array, as the copy and as the original.
  auto *shared = root.push_back<AllocaStmt>(std::vector<int>{3},
                                            PrimitiveType::f32, true);
  copy(&root, a, shared);
  read(&root, shared);
  auto *c = variable(&root);
  copy(&root, shared, c);
  read(&root, c);
  // Scalars.
  auto *x = root.push_back<AllocaStmt>(PrimitiveType::f32);
  auto *y = root.push_back<AllocaStmt>(PrimitiveType::f32);
  copy(&root, x, y);
  load(&root, y);
  const auto size = root.size();
  run();
  EXPECT_EQ(root.size(), size);
}

// Scalarization splits a local matrix into scalars only if every index is a
// constant. A copy stays where only one of the two variables would be split
// and that one is read by constant indices.

TEST_F(LocalMatrixCopies, ReadByConstantIndexOfAnOriginalIndexedAtRunTime) {
  for (bool written : {false, true}) {
    auto *a = variable(&root);
    if (written) {
      // As a matrix filled in a loop that is not static.
      write_at_runtime_index(&root, a);
    } else {
      assign(&root, a);
      read_at_runtime_index(&root, a);
    }
    auto *b = variable(&root);
    copy(&root, a, b);
    auto *ptr = read(&root, b);
    run();
    EXPECT_FALSE(b->erased) << written;
    EXPECT_EQ(ptr->origin, b) << written;
  }
}

TEST_F(LocalMatrixCopies, ReadAtRunTimeIndexOfAnOriginalReadByConstantIndex) {
  auto *a = variable(&root);
  assign(&root, a);
  read(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *ptr = read_at_runtime_index(&root, b);
  run();
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(ptr->origin, b);
}

TEST_F(LocalMatrixCopies, WholeReadCountsAsReadByConstantIndices) {
  auto *a = variable(&root);
  write_at_runtime_index(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *value = load(&root, b);
  auto *sum = root.push_back<BinaryOpStmt>(BinaryOpType::add, value, value);
  sum->ret_type = value->ret_type;
  run();
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(value->as<LocalLoadStmt>()->src, b);
}

TEST_F(LocalMatrixCopies, IndexedAtRunTimeOnBothSides) {
  auto *a = variable(&root);
  write_at_runtime_index(&root, a);
  read(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *ptr = read_at_runtime_index(&root, b);
  run();
  EXPECT_TRUE(b->erased);
  EXPECT_EQ(ptr->origin, a);
}

TEST_F(LocalMatrixCopies, NoReadByConstantIndexOnTheSideThatWouldBeSplit) {
  // a is only stored and copied.
  auto *a = variable(&root);
  assign(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *in_b = read_at_runtime_index(&root, b);
  // c is only read at run-time indices; the store into d is a copy, not a
  // read.
  auto *c = variable(&root);
  write_at_runtime_index(&root, c);
  auto *d = variable(&root);
  copy(&root, c, d);
  auto *e = variable(&root);
  copy(&root, d, e);
  auto *in_e = read_at_runtime_index(&root, e);
  run();
  EXPECT_TRUE(b->erased);
  EXPECT_EQ(in_b->origin, a);
  EXPECT_TRUE(d->erased && e->erased);
  EXPECT_EQ(in_e->origin, c);
}

TEST_F(LocalMatrixCopies, ReplacedCopyPassesOnItsIndices) {
  auto *a = variable(&root);
  assign(&root, a);
  read(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *c = variable(&root);
  copy(&root, b, c);
  // c goes to b, which is then indexed at run time while a is read by a
  // constant index.
  auto *ptr = read_at_runtime_index(&root, c);
  run();
  EXPECT_TRUE(c->erased);
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(ptr->origin, b);
}

TEST_F(LocalMatrixCopies, ReplacedCopyPassesOnItsConstantReads) {
  auto *a = variable(&root);
  write_at_runtime_index(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *c = variable(&root);
  copy(&root, b, c);
  // The only read by a constant index. It goes to b, which then stays.
  auto *ptr = read(&root, c);
  run();
  EXPECT_TRUE(c->erased);
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(ptr->origin, b);
}

void add_to_whole(Block *block, Stmt *var) {
  auto *x = block->push_back<ConstStmt>(TypedConstant(3.0f));
  auto *value = block->push_back<MatrixInitStmt>(std::vector<Stmt *>{x, x, x});
  value->ret_type = var->ret_type.ptr_removed();
  block->push_back<AtomicOpStmt>(AtomicOpType::add, var, value);
}

void add_to_swizzle(Block *block, Stmt *var) {
  std::vector<Stmt *> ptrs{component_of(block, var), component_of(block, var)};
  auto type = TypeFactory::create_tensor_type({2}, PrimitiveType::f32);
  auto *swizzle = block->push_back<MatrixOfMatrixPtrStmt>(ptrs, type);
  auto *x = block->push_back<ConstStmt>(TypedConstant(3.0f));
  auto *value = block->push_back<MatrixInitStmt>(std::vector<Stmt *>{x, x});
  value->ret_type = type;
  block->push_back<AtomicOpStmt>(AtomicOpType::add, swizzle, value);
}

// An atomic operation reads the entries that it changes; a store does not.
TEST_F(LocalMatrixCopies, AccumulatorCountsAsReadByConstantIndices) {
  const std::vector<std::pair<Write, bool>> updates{
      {add_to_component, true}, {add_to_whole, true}, {add_to_swizzle, true},
      {store_component, false}, {store_whole, false}, {store_swizzle, false}};
  for (std::size_t i = 0; i < updates.size(); i++) {
    const auto [update, reads] = updates[i];
    auto *a = variable(&root);
    assign(&root, a);
    update(loop(&root, /*serialized=*/true), a);
    auto *b = variable(&root);
    copy(&root, a, b);
    auto *ptr = read_at_runtime_index(&root, b);
    run();
    EXPECT_EQ(b->erased, !reads) << i;
    EXPECT_EQ(ptr->origin, reads ? b : a) << i;
  }
}

TEST_F(LocalMatrixCopies, SwizzleReadCountsAsReadByConstantIndices) {
  auto *a = variable(&root);
  assign(&root, a);
  std::vector<Stmt *> ptrs{component(&root, a, 0), component(&root, a, 1)};
  auto type = TypeFactory::create_tensor_type({2}, PrimitiveType::f32);
  auto *swizzle = root.push_back<MatrixOfMatrixPtrStmt>(ptrs, type);
  auto *value = root.push_back<LocalLoadStmt>(swizzle);
  value->ret_type = type;
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *ptr = read_at_runtime_index(&root, b);
  run();
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(ptr->origin, b);
}

TEST_F(LocalMatrixCopies, NativeOperandIsKeptWhole) {
  auto *a = variable(&root);
  native_output(&root, a);
  auto *b = variable(&root);
  copy(&root, a, b);
  auto *in_b = read(&root, b);
  auto *c = variable(&root);
  copy(&root, a, c);
  auto *in_c = read_at_runtime_index(&root, c);
  run();
  EXPECT_FALSE(b->erased);
  EXPECT_EQ(in_b->origin, b);
  EXPECT_TRUE(c->erased);
  EXPECT_EQ(in_c->origin, a);
}

}  // namespace
}  // namespace taichi::lang
