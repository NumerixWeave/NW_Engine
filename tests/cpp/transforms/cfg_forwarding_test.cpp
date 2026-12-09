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

#include "taichi/ir/cfg_use_index.h"
#include "taichi/ir/ir_builder.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/compile_config.h"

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

}  // namespace taichi::lang
