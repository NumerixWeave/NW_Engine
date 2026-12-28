// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Which reductions of a 0-D matrix field move to thread-local storage.

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/type_factory.h"
#include "taichi/program/compile_config.h"

namespace taichi::lang {

class MakeThreadLocalTest : public ::testing::Test {
 protected:
  MakeThreadLocalTest()
      : cell(0, SNodeType::dense),
        cells(0, SNodeType::dense),
        offload(OffloadedStmt::TaskType::range_for, Arch::x64, nullptr) {
    cells.num_active_indices = 1;
    for (int i = 0; i < 2; i++) {
      cell.insert_children(SNodeType::place).dt = PrimitiveType::f32;
      cells.insert_children(SNodeType::place).dt = PrimitiveType::f32;
    }
    body = offload.body.get();
    index = body->push_back<LoopIndexStmt>(&offload, 0);
    value = body->push_back<ConstStmt>(TypedConstant(1.0f));
  }

  // A whole vector of the 0-D field, or of the 1-D field for one index.
  Stmt *whole(const std::vector<Stmt *> &indices) {
    auto &parent = indices.empty() ? cell : cells;
    auto *ptr = body->push_back<GlobalPtrStmt>(parent.ch[0].get(), indices);
    ptr->ret_type = TypeFactory::create_tensor_type({2}, PrimitiveType::f32);
    ptr->ret_type.set_is_pointer(true);
    return ptr;
  }

  AtomicOpStmt *add_to_component(Stmt *origin, Stmt *offset) {
    auto *component = body->push_back<MatrixPtrStmt>(origin, offset);
    return body->push_back<AtomicOpStmt>(AtomicOpType::add, component, value)
        ->as<AtomicOpStmt>();
  }

  AtomicOpStmt *add_to_whole(Stmt *origin) {
    auto *vector =
        body->push_back<MatrixInitStmt>(std::vector<Stmt *>{value, value});
    vector->ret_type = origin->ret_type.ptr_removed();
    return body->push_back<AtomicOpStmt>(AtomicOpType::add, origin, vector)
        ->as<AtomicOpStmt>();
  }

  Stmt *constant(int i) {
    return body->push_back<ConstStmt>(TypedConstant(i));
  }

  void run() {
    irpass::make_thread_local(&offload, CompileConfig());
  }

  SNode cell, cells;
  OffloadedStmt offload;
  Block *body;
  Stmt *index, *value;
};

TEST_F(MakeThreadLocalTest, ComponentAlone) {
  auto *atomic = add_to_component(whole({}), constant(1));
  run();
  EXPECT_NE(offload.tls_prologue, nullptr);
  EXPECT_NE(offload.tls_epilogue, nullptr);
  EXPECT_TRUE(atomic->dest->is<ThreadLocalPtrStmt>());
}

TEST_F(MakeThreadLocalTest, WholeAlone) {
  auto *atomic = add_to_whole(whole({}));
  run();
  EXPECT_TRUE(atomic->dest->is<ThreadLocalPtrStmt>());
}

TEST_F(MakeThreadLocalTest, WholeAndComponent) {
  auto *origin = whole({});
  auto *whole_atomic = add_to_whole(origin);
  auto *component_atomic = add_to_component(origin, constant(1));
  run();
  EXPECT_EQ(offload.tls_prologue, nullptr);
  EXPECT_EQ(whole_atomic->dest, origin);
  EXPECT_TRUE(component_atomic->dest->is<MatrixPtrStmt>());
}

TEST_F(MakeThreadLocalTest, CellOrComponentOfTheIteration) {
  add_to_component(whole({index}), constant(1));
  add_to_component(whole({}), index);
  run();
  EXPECT_EQ(offload.tls_prologue, nullptr);
}

}  // namespace taichi::lang
