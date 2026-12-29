// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Store-to-load forwarding and identical store elimination in
// cfg_optimization, for global fields indexed by kernel arguments. Two
// argument indices may be equal at run time, so a store through one may
// write the address loaded through the other.

#include <cstdlib>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "taichi/ir/analysis.h"
#include "taichi/ir/cfg_use_index.h"
#include "taichi/ir/ir_builder.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/compile_config.h"
#include "taichi/program/function.h"
#include "taichi/program/program.h"

namespace taichi::lang {

class CfgForwardingTest : public ::testing::Test {
 protected:
  CfgForwardingTest()
      : cells(0, SNodeType::dense),
        x(1, SNodeType::place),
        y(1, SNodeType::place),
        z(1, SNodeType::place) {
    // One index, as for ti.field(ti.i32, n).
    cells.num_active_indices = 1;
    for (SNode *field : {&x, &y, &z}) {
      field->dt = PrimitiveType::i32;
      field->parent = &cells;
      field->num_active_indices = 1;
    }
  }

  Stmt *arg(int index) {
    return builder.create_arg_load({index}, PrimitiveType::i32, false, 0);
  }

  void store(SNode *field, Stmt *index, Stmt *value) {
    builder.create_global_store(builder.create_global_ptr(field, {index}),
                                value);
  }

  Stmt *load(SNode *field, Stmt *index) {
    return builder.create_global_load(
        builder.create_global_ptr(field, {index}));
  }

  // if (c) { z[0] = 1 }: ends the current CFG node.
  void node_boundary(Stmt *c) {
    auto *branch = builder.create_if(c);
    auto guard = builder.get_if_guard(branch, true);
    store(&z, builder.get_int32(0), builder.get_int32(1));
  }

  void optimize() {
    ir = builder.extract_ir();
    ASSERT_TRUE(ir->is<Block>());
    irpass::type_check(ir.get(), CompileConfig());
    irpass::cfg_optimization(ir.get(), /*after_lower_access=*/false,
                             /*autodiff_enabled=*/false,
                             /*real_matrix_enabled=*/false);
  }

  // The global stores to |field| anywhere in the IR, in program order.
  std::vector<GlobalStoreStmt *> stores_to(SNode *field) {
    std::vector<GlobalStoreStmt *> result;
    collect_stores(ir->as<Block>(), field, result);
    return result;
  }

  static void collect_stores(Block *block,
                             SNode *field,
                             std::vector<GlobalStoreStmt *> &result) {
    for (auto &stmt : block->statements) {
      if (auto *global_store = stmt->cast<GlobalStoreStmt>()) {
        auto *ptr = global_store->dest->cast<GlobalPtrStmt>();
        if (ptr != nullptr && ptr->snode == field) {
          result.push_back(global_store);
        }
      } else if (auto *branch = stmt->cast<IfStmt>()) {
        if (branch->true_statements) {
          collect_stores(branch->true_statements.get(), field, result);
        }
        if (branch->false_statements) {
          collect_stores(branch->false_statements.get(), field, result);
        }
      } else if (auto *loop = stmt->cast<RangeForStmt>()) {
        collect_stores(loop->body.get(), field, result);
      }
    }
  }

  static bool is_const(Stmt *stmt, int value) {
    return stmt->is<ConstStmt>() &&
           stmt->as<ConstStmt>()->val.equal_value(value);
  }

  // The value stored to y[0], which must be a load of x when forwarding is
  // not allowed.
  Stmt *value_stored_to_y() {
    auto y_stores = stores_to(&y);
    EXPECT_EQ(y_stores.size(), 1);
    return y_stores.empty() ? nullptr : y_stores[0]->val;
  }

  SNode cells, x, y, z;
  IRBuilder builder;
  std::unique_ptr<IRNode> ir;
};

#if GTEST_HAS_DEATH_TEST
static void configure_use_index(const char *enabled) {
#ifdef _WIN32
  _putenv_s("TI_NW_CFG_USE_INDEX", enabled);
  _putenv_s("TI_NW_CFG_VERIFY_USE_INDEX", "1");
#else
  setenv("TI_NW_CFG_USE_INDEX", enabled, 1);
  setenv("TI_NW_CFG_VERIFY_USE_INDEX", "1", 1);
#endif
}

TEST_F(CfgForwardingTest, VerifiesChainedForwardingIntoNestedBlocks) {
  // A fresh executable reads the verification setting before its first CFG.
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  ASSERT_EXIT(
      {
        configure_use_index("1");
        auto *cond = arg(0);
        auto *source = builder.create_global_ptr(&x, {arg(1)});
        auto *earliest = builder.create_global_load(source);
        builder.create_global_load(source);
        auto *value = builder.create_global_load(source);
        auto *local = builder.create_local_var(PrimitiveType::i32);
        builder.create_local_store(local, value);
        auto *first = builder.create_local_load(local);
        auto *outer = builder.create_if(cond);
        {
          auto outer_guard = builder.get_if_guard(outer, true);
          auto *copy = builder.create_local_var(PrimitiveType::i32);
          builder.create_local_store(copy, first);
          auto *second = builder.create_local_load(copy);
          auto *inner = builder.create_if(cond);
          {
            auto inner_guard = builder.get_if_guard(inner, true);
            auto *last = builder.create_local_var(PrimitiveType::i32);
            builder.create_local_store(last, second);
            store(&y, builder.get_int32(0), builder.create_local_load(last));
          }
        }
        optimize();
        auto *stored = value_stored_to_y();
        std::_Exit(!HasFailure() && stored == earliest ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "verified=[1-9][0-9]* fallbacks=0");
}

TEST_F(CfgForwardingTest, OffSwitchUsesVisitorForForwarding) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  ASSERT_EXIT(
      {
        configure_use_index("0");
        auto *value = arg(0);
        auto *local = builder.create_local_var(PrimitiveType::i32);
        builder.create_local_store(local, value);
        store(&y, builder.get_int32(0), builder.create_local_load(local));
        optimize();
        auto *stored = value_stored_to_y();
        std::_Exit(!HasFailure() && stored == value ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "CFG use index: off");
}

TEST_F(CfgForwardingTest, ContainerInsertionFallsBackMidway) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  ASSERT_EXIT(
      {
        configure_use_index("1");
        auto *a = arg(0);
        auto *b = arg(1);
        auto *c = arg(2);
        auto *local = builder.create_local_var(PrimitiveType::i32);
        builder.create_local_store(local, a);
        LocalStoreStmt *nested = nullptr;
        auto *root_store = a->parent->back()->as<LocalStoreStmt>();
        {
          CFGUseIndex index;
          index.replace(a, b);
          auto *branch = builder.create_if(b);
          index.inserted(branch);
          {
            auto guard = builder.get_if_guard(branch, true);
            builder.create_local_store(local, b);
            nested = branch->true_statements->back()->as<LocalStoreStmt>();
          }
          index.replace(b, c);
          if (root_store->val != c || branch->cond != c || nested->val != c)
            std::_Exit(1);
          index.replace(c, a);
          auto *indexed_root = root_store->val;
          auto *indexed_cond = branch->cond;
          auto *indexed_nested = nested->val;
          // Replay the same rewrites with the branch appearing after the first.
          root_store->val = a;
          branch->cond = b;
          nested->val = b;
          a->replace_usages_with(b);
          b->replace_usages_with(c);
          c->replace_usages_with(a);
          if (root_store->val != indexed_root || branch->cond != indexed_cond ||
              nested->val != indexed_nested)
            std::_Exit(1);
        }
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "verified=1 fallbacks=2");
}
#endif

// x[k] = 3; if c: z[0] = 1; x[i] = 4; x[j] = 3; y[0] = x[k]; x[i] = 5
// With i == k and j != k, y[0] must be 4. The store x[i] = 4 is overwritten
// after the load, so it does not reach the end of its node, but it is the
// last write to x[k] when the load runs.
TEST_F(CfgForwardingTest, StoreOverwrittenAfterTheLoadKeepsTheLoad) {
  auto *i = arg(0);
  auto *j = arg(1);
  auto *k = arg(2);
  auto *c = arg(3);
  store(&x, k, builder.get_int32(3));
  node_boundary(c);
  store(&x, i, builder.get_int32(4));
  store(&x, j, builder.get_int32(3));
  auto *loaded = load(&x, k);
  store(&y, builder.get_int32(0), loaded);
  store(&x, i, builder.get_int32(5));

  optimize();

  Stmt *value = value_stored_to_y();
  ASSERT_NE(value, nullptr);
  EXPECT_TRUE(value->is<GlobalLoadStmt>());
  // x[i] = 4 is read by the load, so it is not a dead store either.
  int stores_of_4 = 0;
  for (auto *s : stores_to(&x)) {
    stores_of_4 += is_const(s->val, 4);
  }
  EXPECT_EQ(stores_of_4, 1);
}

// As above with x[j1] = 3 also before x[i] = 4: two stores that reach the end
// of the node may alias the load. The result must not depend on which of
// them the analysis visits last.
TEST_F(CfgForwardingTest, SeveralSurvivingStoresKeepTheLoad) {
  auto *i = arg(0);
  auto *j1 = arg(1);
  auto *j2 = arg(2);
  auto *k = arg(3);
  auto *c = arg(4);
  store(&x, k, builder.get_int32(3));
  node_boundary(c);
  store(&x, j1, builder.get_int32(3));
  store(&x, i, builder.get_int32(4));
  store(&x, j2, builder.get_int32(3));
  auto *loaded = load(&x, k);
  store(&y, builder.get_int32(0), loaded);
  store(&x, i, builder.get_int32(5));

  optimize();

  Stmt *value = value_stored_to_y();
  ASSERT_NE(value, nullptr);
  EXPECT_TRUE(value->is<GlobalLoadStmt>());
}

// x[k] = 3; if c: z[0] = 1; x[i] = 4; x[j] = 3; x[k] = 3; x[i] = 5
// The second x[k] = 3 restores x[k] when i == k and must not be removed as
// identical to the value already stored.
TEST_F(CfgForwardingTest, StoreOverwrittenLaterKeepsARestoringStore) {
  auto *i = arg(0);
  auto *j = arg(1);
  auto *k = arg(2);
  auto *c = arg(3);
  store(&x, k, builder.get_int32(3));
  node_boundary(c);
  store(&x, i, builder.get_int32(4));
  store(&x, j, builder.get_int32(3));
  store(&x, k, builder.get_int32(3));
  builder.create_atomic_add(builder.create_global_ptr(&x, {k}),
                            builder.get_int32(1));
  store(&x, i, builder.get_int32(5));

  optimize();

  // The first x[k] = 3 may go as a dead store; the one after x[j] = 3 must
  // stay.
  bool seen_store_through_j = false;
  bool restoring_store_kept = false;
  for (auto *s : stores_to(&x)) {
    Stmt *index = s->dest->as<GlobalPtrStmt>()->indices[0];
    if (index == j) {
      seen_store_through_j = true;
    } else if (index == k && seen_store_through_j && is_const(s->val, 3)) {
      restoring_store_kept = true;
    }
  }
  EXPECT_TRUE(seen_store_through_j);
  EXPECT_TRUE(restoring_store_kept);
}

// The same kernel inside a loop: x[k] = 3 before it, and in the body
// x[i] = 4; x[j] = 3; y[t] = x[k]; x[i] = 3. The store that reaches the load
// through the back edge stores 3, but x[i] = 4 is the last write before the
// load when i == k.
TEST_F(CfgForwardingTest, StoreOverwrittenAfterTheLoadInALoopKeepsTheLoad) {
  auto *i = arg(0);
  auto *j = arg(1);
  auto *k = arg(2);
  store(&x, k, builder.get_int32(3));
  auto *loop =
      builder.create_range_for(builder.get_int32(0), builder.get_int32(2));
  {
    auto guard = builder.get_loop_guard(loop);
    store(&x, i, builder.get_int32(4));
    store(&x, j, builder.get_int32(3));
    auto *loaded = load(&x, k);
    store(&y, builder.get_int32(0), loaded);
    store(&x, i, builder.get_int32(3));
  }

  optimize();

  Stmt *value = value_stored_to_y();
  ASSERT_NE(value, nullptr);
  EXPECT_TRUE(value->is<GlobalLoadStmt>());
}

// x[k] = 3; if c: z[0] = 1; x[j] = 3; y[0] = x[k]: every store that may
// write x[k] stores 3, so the load is still replaced by 3.
TEST_F(CfgForwardingTest, ForwardsWhenEveryAliasingStoreHasTheValue) {
  auto *j = arg(0);
  auto *k = arg(1);
  auto *c = arg(2);
  auto *three = builder.get_int32(3);
  store(&x, k, three);
  node_boundary(c);
  store(&x, j, three);
  auto *loaded = load(&x, k);
  store(&y, builder.get_int32(0), loaded);

  optimize();

  Stmt *value = value_stored_to_y();
  ASSERT_NE(value, nullptr);
  EXPECT_TRUE(is_const(value, 3));
}

// x[k] = 3; x[i] = 4; y[0] = x[k] in one node: the definition of x[k] is
// in the node, and the store after it may write the same address.
TEST_F(CfgForwardingTest, IntraNodeDefinitionChecksStoresAfterIt) {
  auto *i = arg(0);
  auto *k = arg(1);
  store(&x, k, builder.get_int32(3));
  store(&x, i, builder.get_int32(4));
  auto *loaded = load(&x, k);
  store(&y, builder.get_int32(0), loaded);

  optimize();

  Stmt *value = value_stored_to_y();
  ASSERT_NE(value, nullptr);
  EXPECT_TRUE(value->is<GlobalLoadStmt>());
}

// Accesses to other components of a matrix do not block an optimisation.
class CfgMatrixTest : public CfgForwardingTest {
 protected:
  // x as a field of vectors with two components.
  Stmt *whole(Stmt *index) {
    auto *ptr = builder.create_global_ptr(&x, {index});
    ptr->ret_type = TypeFactory::create_tensor_type({2}, PrimitiveType::i32);
    ptr->ret_type.set_is_pointer(true);
    return ptr;
  }

  Stmt *component(Stmt *origin, int i) {
    return builder.insert(
        std::make_unique<MatrixPtrStmt>(origin, builder.get_int32(i)));
  }

  // The builder makes accesses only to a GlobalPtrStmt or an ExternalPtrStmt.
  void store_through(Stmt *ptr, Stmt *value) {
    builder.insert(std::make_unique<GlobalStoreStmt>(ptr, value));
  }

  Stmt *load_through(Stmt *ptr) {
    return builder.insert(std::make_unique<GlobalLoadStmt>(ptr));
  }
};

TEST_F(CfgMatrixTest, ForwardsAcrossStoreToOtherComponent) {
  auto *value = arg(1);
  auto *origin = whole(arg(0));
  auto *first = component(origin, 0);
  auto *second = component(origin, 1);
  store_through(first, value);
  store_through(second, arg(2));
  store(&y, builder.get_int32(0), load_through(first));
  optimize();
  EXPECT_EQ(value_stored_to_y(), value);
}

TEST_F(CfgMatrixTest, KeepsLoadAfterStoreToSameComponentOfOtherElement) {
  auto *value = arg(1);
  auto *first = component(whole(arg(0)), 0);
  auto *other = component(whole(arg(3)), 0);
  store_through(first, value);
  store_through(other, arg(2));
  store(&y, builder.get_int32(0), load_through(first));
  optimize();
  EXPECT_TRUE(value_stored_to_y()->is<GlobalLoadStmt>());
}

TEST_F(CfgMatrixTest, RemovesComponentStoreBeforeWholeStore) {
  auto *origin = whole(arg(0));
  store_through(component(origin, 0), arg(1));
  auto *vector = builder.create_matrix_init({arg(2), arg(3)});
  vector->ret_type = origin->ret_type.ptr_removed();
  store_through(origin, vector);
  optimize();
  int stores = 0;
  for (auto &stmt : ir->as<Block>()->statements) {
    stores += stmt->is<GlobalStoreStmt>();
  }
  EXPECT_EQ(stores, 1);
}

// a = [arg, arg]; if (c) { z[0] = 1 }; a = a + a; y[0] = a[0], where the
// address of a[0] is formed before the branch.
TEST_F(CfgMatrixTest, KeepsStoreOfALocalMatrixReadThroughAnEarlierAddress) {
  auto type = TypeFactory::create_tensor_type({2}, PrimitiveType::i32);
  auto *a = builder.insert(std::make_unique<AllocaStmt>(type));
  auto *element = component(a, 0);
  auto *vector = builder.create_matrix_init({arg(1), arg(2)});
  vector->ret_type = type;
  builder.insert(std::make_unique<LocalStoreStmt>(a, vector));
  node_boundary(arg(3));
  auto *before = builder.insert(std::make_unique<LocalLoadStmt>(a));
  auto *sum = builder.create_add(before, before);
  builder.insert(std::make_unique<LocalStoreStmt>(a, sum));
  store(&y, builder.get_int32(0),
        builder.insert(std::make_unique<LocalLoadStmt>(element)));
  optimize();
  int stores_of_the_sum = 0;
  for (auto &stmt : ir->as<Block>()->statements) {
    auto *local_store = stmt->cast<LocalStoreStmt>();
    stores_of_the_sum += local_store && local_store->val->is<BinaryOpStmt>();
  }
  EXPECT_EQ(stores_of_the_sum, 1);
}

// x[0] = 1; y[0] = f(); if (c) { z[0] = 1 }; x[0] = 2, where f returns x[0]
// or, for the other function, nothing that depends on x.
TEST_F(CfgForwardingTest, FunctionReadsStoreOverwrittenInLaterNode) {
  Program program;
  program.materialize_runtime();
  for (bool reads_x : {true, false}) {
    auto *func = program.create_function(
        FunctionKey("read", /*func_id=*/0, /*instance_id=*/reads_x));
    builder.create_return(load(reads_x ? &x : &z, builder.get_int32(0)));
    func->insert_ret(PrimitiveType::i32);
    func->set_function_body(builder.extract_ir());
    func->finalize_params();
    func->finalize_rets();

    store(&x, builder.get_int32(0), builder.get_int32(1));
    builder.create_func_call(func, {});
    node_boundary(arg(0));
    store(&x, builder.get_int32(0), builder.get_int32(2));
    ir = builder.extract_ir();
    irpass::analysis::gather_func_store_dests(ir.get());
    irpass::type_check(ir.get(), CompileConfig());
    irpass::cfg_optimization(ir.get(), /*after_lower_access=*/false,
                             /*autodiff_enabled=*/false,
                             /*real_matrix_enabled=*/false);
    EXPECT_EQ(stores_to(&x).size(), reads_x ? 2 : 1);
  }
}

// A local vector is stored, passed to a function by reference as a whole or by
// one component, and overwritten in a later node. The function may read it.
TEST_F(CfgForwardingTest, FunctionReadsArgumentByReference) {
  Program program;
  program.materialize_runtime();
  for (bool whole : {true, false}) {
    auto *func = program.create_function(
        FunctionKey("read", /*func_id=*/0, /*instance_id=*/whole));
    builder.create_return(builder.get_int32(0));
    func->insert_ret(PrimitiveType::i32);
    func->set_function_body(builder.extract_ir());
    func->finalize_params();
    func->finalize_rets();

    auto type = TypeFactory::create_tensor_type({2}, PrimitiveType::i32);
    auto vector = [&](int i, int j) {
      auto *init =
          builder.create_matrix_init({builder.get_int32(i), arg(j)});
      init->ret_type = type;
      return init;
    };
    auto *variable = builder.create_local_var(type);
    builder.create_local_store(variable, vector(1, 1));
    Stmt *passed = variable;
    if (!whole) {
      passed = builder.insert(
          std::make_unique<MatrixPtrStmt>(variable, builder.get_int32(1)));
    }
    auto *reference = builder.insert(std::make_unique<ReferenceStmt>(passed));
    builder.create_func_call(func, {reference});
    node_boundary(arg(0));
    builder.create_local_store(variable, vector(2, 2));
    ir = builder.extract_ir();
    irpass::analysis::gather_func_store_dests(ir.get());
    irpass::type_check(ir.get(), CompileConfig());
    irpass::cfg_optimization(ir.get(), /*after_lower_access=*/false,
                             /*autodiff_enabled=*/false,
                             /*real_matrix_enabled=*/false);
    int stores = 0;
    for (auto &stmt : ir->as<Block>()->statements) {
      stores += stmt->is<LocalStoreStmt>();
    }
    // The second store has no reader.
    EXPECT_EQ(stores, 1);
  }
}

}  // namespace taichi::lang
