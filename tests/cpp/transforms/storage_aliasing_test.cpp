// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Stores and loads whose memory is shared in ways the addresses do not show:
// two array arguments that are one array, a quantised place that holds a
// stored value converted, and a sparse cell that a deactivation sets to zero
// or an activation moves from the ambient element to memory of its own.

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "taichi/ir/analysis.h"
#include "taichi/ir/ir_builder.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/type_factory.h"
#include "taichi/program/compile_config.h"
#include "taichi/program/function.h"
#include "taichi/program/kernel.h"
#include "taichi/program/program.h"
#include "tests/cpp/program/test_program.h"

namespace taichi::lang {

class StorageAliasingTest : public ::testing::Test {
 protected:
  StorageAliasingTest()
      : cells(0, SNodeType::dense),
        y(1, SNodeType::place),
        z(1, SNodeType::place),
        q(1, SNodeType::place),
        pointer(0, SNodeType::pointer),
        block_of_two(1, SNodeType::dense),
        sparse(2, SNodeType::place),
        other_cells(0, SNodeType::dense),
        dense(1, SNodeType::place) {
    // y, z and the quantised q in one dense SNode; sparse under a pointer
    // SNode, as in ti.root.pointer(ti.i, 4).dense(ti.i, 2).place(sparse); and
    // dense under a dense SNode of its own.
    for (SNode *snode :
         {&cells, &pointer, &block_of_two, &other_cells, &y, &z, &q, &sparse,
          &dense}) {
      snode->num_active_indices = 1;
    }
    for (SNode *field : {&y, &z, &q}) {
      field->parent = &cells;
      field->dt = PrimitiveType::i32;
    }
    auto &types = TypeFactory::get_instance();
    q.dt = types.get_quant_int_type(/*num_bits=*/4, /*is_signed=*/true,
                                    types.get_primitive_int_type(32, true));
    block_of_two.parent = &pointer;
    sparse.parent = &block_of_two;
    sparse.dt = PrimitiveType::i32;
    dense.parent = &other_cells;
    dense.dt = PrimitiveType::i32;
  }

  Stmt *arg(int index) {
    return builder.create_arg_load({index}, PrimitiveType::i32, false, 0);
  }

  // An ndarray argument of i32 with one dimension.
  ArgLoadStmt *array(int index) {
    return builder.create_ndarray_arg_load({index}, PrimitiveType::i32,
                                           /*total_dim=*/1, 0);
  }

  Stmt *element(ArgLoadStmt *array, Stmt *index) {
    return builder.create_external_ptr(array, {index});
  }

  Stmt *place(SNode *field, Stmt *index) {
    return builder.create_global_ptr(field, {index});
  }

  // The builder's own accessors take only a typed GlobalPtrStmt or
  // ExternalPtrStmt.
  void store(Stmt *ptr, Stmt *value) {
    builder.insert(std::make_unique<GlobalStoreStmt>(ptr, value));
  }

  Stmt *load(Stmt *ptr) {
    return builder.insert(std::make_unique<GlobalLoadStmt>(ptr));
  }

  // ti.deactivate(pointer, [index])
  void deactivate(Stmt *index) {
    auto *cell = builder.insert(std::make_unique<GlobalPtrStmt>(
        &pointer, std::vector<Stmt *>{index}, /*activate=*/false,
        /*is_cell_access=*/true));
    builder.insert(std::make_unique<SNodeOpStmt>(SNodeOpType::deactivate,
                                                 &pointer, cell));
  }

  // if (c) { z[0] = 1 }: ends the current CFG node.
  void node_boundary(Stmt *c) {
    auto *branch = builder.create_if(c);
    auto guard = builder.get_if_guard(branch, true);
    store(place(&z, builder.get_int32(0)), builder.get_int32(1));
  }

  void optimize() {
    ir = builder.extract_ir();
    ASSERT_TRUE(ir->is<Block>());
    irpass::type_check(ir.get(), CompileConfig());
    irpass::cfg_optimization(ir.get(), /*after_lower_access=*/false,
                             /*autodiff_enabled=*/false,
                             /*real_matrix_enabled=*/false);
  }

  // The global stores at the top level of the kernel whose destination
  // satisfies |test|, in program order.
  template <typename Test>
  std::vector<GlobalStoreStmt *> top_level_stores(Test test) {
    std::vector<GlobalStoreStmt *> result;
    for (auto &stmt : ir->as<Block>()->statements) {
      auto *global_store = stmt->cast<GlobalStoreStmt>();
      if (global_store && test(global_store->dest)) {
        result.push_back(global_store);
      }
    }
    return result;
  }

  std::vector<GlobalStoreStmt *> stores_to(SNode *field) {
    return top_level_stores([field](Stmt *dest) {
      auto *ptr = dest->cast<GlobalPtrStmt>();
      return ptr && ptr->snode == field;
    });
  }

  std::vector<GlobalStoreStmt *> stores_to_array(int index) {
    return top_level_stores([index](Stmt *dest) {
      auto *ptr = dest->cast<ExternalPtrStmt>();
      return ptr && ptr->base_ptr->as<ArgLoadStmt>()->arg_id ==
                        std::vector<int>{index};
    });
  }

  // The value stored to y[0], which must be a load when nothing may be
  // forwarded.
  Stmt *value_stored_to_y() {
    auto y_stores = stores_to(&y);
    EXPECT_EQ(y_stores.size(), 1);
    return y_stores.empty() ? nullptr : y_stores[0]->val;
  }

  // The lookups of |snode| in |block|, counted separately by whether they
  // activate.
  static std::pair<int, int> count_lookups(Block &block, SNode *snode) {
    int activating = 0;
    int other = 0;
    for (auto &stmt : block.statements) {
      if (auto *lookup = stmt->cast<SNodeLookupStmt>();
          lookup && lookup->snode == snode) {
        (lookup->activate ? activating : other)++;
      }
    }
    return {activating, other};
  }

  SNode cells, y, z, q, pointer, block_of_two, sparse, other_cells, dense;
  IRBuilder builder;
  std::unique_ptr<IRNode> ir;
};

// a[0] = 3; b[0] = 4; y[0] = a[0], with a and b the same array.
TEST_F(StorageAliasingTest, StoreToAnotherArrayArgumentKeepsTheLoad) {
  for (bool branch : {false, true}) {
    auto *a = array(0);
    auto *b = array(1);
    auto *zero = builder.get_int32(0);
    store(element(a, zero), builder.get_int32(3));
    store(element(b, zero), builder.get_int32(4));
    if (branch) {
      node_boundary(arg(2));
    }
    store(place(&y, zero), load(element(a, zero)));
    optimize();
    Stmt *value = value_stored_to_y();
    ASSERT_NE(value, nullptr);
    EXPECT_TRUE(value->is<GlobalLoadStmt>()) << "branch=" << branch;
  }
}

// a[0] = 3; y[0] = b[0]; a[0] = 5: the first store is read through b.
TEST_F(StorageAliasingTest, LoadFromAnotherArrayArgumentKeepsTheStore) {
  auto *a = array(0);
  auto *b = array(1);
  auto *zero = builder.get_int32(0);
  store(element(a, zero), builder.get_int32(3));
  store(place(&y, zero), load(element(b, zero)));
  store(element(a, zero), builder.get_int32(5));
  optimize();
  EXPECT_EQ(stores_to_array(0).size(), 2);
}

// a[i] = 3; a[i] = 4 on one argument: the first store is still dead.
TEST_F(StorageAliasingTest, OneArrayArgumentKeepsDeadStoreElimination) {
  auto *a = array(0);
  auto *i = arg(1);
  store(element(a, i), builder.get_int32(3));
  store(element(a, i), builder.get_int32(4));
  optimize();
  EXPECT_EQ(stores_to_array(0).size(), 1);
}

// q[0] = 233333; if (c) { z[0] = 1 }; y[0] = q[0], with q a 4-bit integer.
// The place holds 5, not the stored data.
TEST_F(StorageAliasingTest, QuantisedStoreIsNotForwardedAcrossNodes) {
  auto *zero = builder.get_int32(0);
  store(place(&q, zero), builder.get_int32(233333));
  node_boundary(arg(0));
  store(place(&y, zero), load(place(&q, zero)));
  optimize();
  Stmt *value = value_stored_to_y();
  ASSERT_NE(value, nullptr);
  EXPECT_TRUE(value->is<GlobalLoadStmt>());
}

// sparse[k] = 3; deactivate(pointer, [j]); y[0] = sparse[k], in one node and
// across nodes. With j == k // 2 the load reads 0.
TEST_F(StorageAliasingTest, LoadAfterADeactivationIsKept) {
  for (bool branch : {false, true}) {
    auto *k = arg(0);
    store(place(&sparse, k), builder.get_int32(3));
    deactivate(arg(1));
    if (branch) {
      node_boundary(arg(2));
    }
    store(place(&y, builder.get_int32(0)), load(place(&sparse, k)));
    optimize();
    Stmt *value = value_stored_to_y();
    ASSERT_NE(value, nullptr);
    EXPECT_TRUE(value->is<GlobalLoadStmt>()) << "branch=" << branch;
    // The store before the deactivation is read when j != k // 2.
    EXPECT_EQ(stores_to(&sparse).size(), 1) << "branch=" << branch;
  }
}

// sparse[k] = 3; if (c) { z[0] = 1 }; deactivate(pointer, [j]);
// if (c) { z[0] = 1 }; sparse[k] = 3: the second store activates the cell
// again and is not identical to the first. The first one may go as dead.
TEST_F(StorageAliasingTest, StoreAfterADeactivationIsKept) {
  auto *k = arg(0);
  auto *c = arg(2);
  store(place(&sparse, k), builder.get_int32(3));
  node_boundary(c);
  deactivate(arg(1));
  node_boundary(c);
  store(place(&sparse, k), builder.get_int32(3));
  optimize();
  bool deactivated = false;
  bool stored_after = false;
  for (auto &stmt : ir->as<Block>()->statements) {
    if (auto *op = stmt->cast<SNodeOpStmt>()) {
      deactivated |= op->op_type == SNodeOpType::deactivate;
    } else if (auto *global_store = stmt->cast<GlobalStoreStmt>()) {
      auto *ptr = global_store->dest->cast<GlobalPtrStmt>();
      stored_after |= deactivated && ptr && ptr->snode == &sparse;
    }
  }
  EXPECT_TRUE(deactivated);
  EXPECT_TRUE(stored_after);
}

// t = sparse[k]; deactivate(pointer, [j]); y[0] = t + sparse[k], with one
// address statement for both loads: the second load is not a repetition of
// the first.
TEST_F(StorageAliasingTest, RepeatedLoadAcrossADeactivationIsKept) {
  auto *ptr = place(&sparse, arg(0));
  auto *first = load(ptr);
  deactivate(arg(1));
  auto *second = load(ptr);
  store(place(&y, builder.get_int32(0)), builder.create_add(first, second));
  optimize();
  int loads = 0;
  for (auto &stmt : ir->as<Block>()->statements) {
    loads += stmt->is<GlobalLoadStmt>();
  }
  EXPECT_EQ(loads, 2);
}

// A field outside the deactivated SNode keeps its forwarding.
TEST_F(StorageAliasingTest, DeactivationOfAnotherSNodeKeepsForwarding) {
  auto *k = arg(0);
  auto *value = arg(2);
  store(place(&dense, k), value);
  deactivate(arg(1));
  node_boundary(arg(3));
  store(place(&y, builder.get_int32(0)), load(place(&dense, k)));
  optimize();
  EXPECT_EQ(value_stored_to_y(), value);
}

// The repeated-load rule of simplify, with one address statement for both
// loads.
TEST_F(StorageAliasingTest, SimplifyKeepsRepeatedLoadAcrossADeactivation) {
  TestProgram test_prog;
  test_prog.setup();
  auto *ptr = place(&sparse, arg(0));
  auto *first = load(ptr);
  deactivate(arg(1));
  auto *second = load(ptr);
  store(place(&y, builder.get_int32(0)), builder.create_add(first, second));
  ir = builder.extract_ir();
  irpass::type_check(ir.get(), test_prog.prog()->compile_config());
  irpass::simplify(ir.get(), test_prog.prog()->compile_config());
  int loads = 0;
  for (auto &stmt : ir->as<Block>()->statements) {
    loads += stmt->is<GlobalLoadStmt>();
  }
  EXPECT_EQ(loads, 2);
}

// Without advanced optimisation, the rule looks only at the statements of the
// block between the loads.
TEST_F(StorageAliasingTest, BasicSimplifyKeepsRepeatedLoadAcrossAnAtomic) {
  TestProgram test_prog;
  test_prog.setup();
  CompileConfig config = test_prog.prog()->compile_config();
  config.advanced_optimization = false;
  auto *ptr = place(&y, arg(0));
  auto *first = load(ptr);
  builder.create_atomic_add(ptr, builder.get_int32(1));
  auto *second = load(ptr);
  store(place(&z, builder.get_int32(0)), builder.create_add(first, second));
  ir = builder.extract_ir();
  irpass::type_check(ir.get(), config);
  irpass::simplify(ir.get(), config);
  int loads = 0;
  for (auto &stmt : ir->as<Block>()->statements) {
    loads += stmt->is<GlobalLoadStmt>();
  }
  EXPECT_EQ(loads, 2);
}

// After lower_access: lookups of one cell in the pointer SNode, with and
// without a deactivation of it in the kernel.
TEST_F(StorageAliasingTest, WholeKernelCSEKeepsLookupsInADeactivatedSNode) {
  for (bool deactivates : {false, true}) {
    Block block;
    auto *root = block.push_back<GetRootStmt>();
    auto *index = block.push_back<ConstStmt>(TypedConstant(1));
    block.push_back<SNodeLookupStmt>(&pointer, root, index, false);
    if (deactivates) {
      block.push_back<SNodeOpStmt>(SNodeOpType::deactivate, &pointer, root,
                                   index);
    }
    block.push_back<SNodeLookupStmt>(&pointer, root, index, false);
    irpass::whole_kernel_cse(&block);
    int lookups = 0;
    for (auto &stmt : block.statements) {
      lookups += stmt->is<SNodeLookupStmt>();
    }
    EXPECT_EQ(lookups, deactivates ? 2 : 1);
  }
}

// Before lower_access: two components x[k][0] of a matrix field, with one
// pointer to the whole matrix. lower_access looks up the cell where a
// MatrixPtrStmt stands, so the component after a deactivation is not the one
// before it. Every GlobalPtrStmt activates until flag_access, so the
// components under the pointer SNode are kept apart even without the
// deactivation; those under a dense SNode are merged.
TEST_F(StorageAliasingTest, WholeKernelCSEKeepsComponentsAcrossADeactivation) {
  TestProgram test_prog;
  test_prog.setup();
  for (SNode *field : {&dense, &sparse}) {
    for (bool deactivates : {false, true}) {
      auto *zero = builder.get_int32(0);
      auto *whole = builder.insert(std::make_unique<GlobalPtrStmt>(
          field, std::vector<Stmt *>{arg(0)}, /*activate=*/true));
      whole->ret_type =
          TypeFactory::create_tensor_type({2}, PrimitiveType::i32);
      whole->ret_type.set_is_pointer(true);
      store(builder.insert(std::make_unique<MatrixPtrStmt>(whole, zero)),
            builder.get_int32(3));
      if (deactivates) {
        deactivate(arg(1));
      }
      store(place(&y, zero),
            load(builder.insert(std::make_unique<MatrixPtrStmt>(whole, zero))));
      auto kernel = std::make_unique<Kernel>(
          *test_prog.prog(), builder.extract_ir(), "components");
      irpass::whole_kernel_cse(kernel->ir.get());
      int components = 0;
      for (auto &stmt : kernel->ir->as<Block>()->statements) {
        components += stmt->is<MatrixPtrStmt>();
      }
      bool kept = field == &sparse;
      EXPECT_EQ(components, kept ? 2 : 1)
          << "sparse=" << (field == &sparse) << " deactivates=" << deactivates;
    }
  }
}

// Before lower_access and flag_access: y[0] = x[k][0]; x[j][0] = 3;
// z[0] = x[k][0] for a matrix field x under the pointer SNode, with j == k
// at run time and the cell inactive before. Both pointers to x[k] still have
// the activate flag that flag_access clears later, so the first load reads
// the ambient element and the second the cell that the store activated. The
// two components of x[k] are not merged.
TEST_F(StorageAliasingTest, WholeKernelCSEKeepsComponentsAcrossAnActivation) {
  TestProgram test_prog;
  test_prog.setup();
  auto *zero = builder.get_int32(0);
  auto *k = arg(0);
  auto *j = arg(1);
  auto matrix_ptr = [&](Stmt *index) {
    auto *whole = builder.insert(std::make_unique<GlobalPtrStmt>(
        &sparse, std::vector<Stmt *>{index}, /*activate=*/true));
    whole->ret_type = TypeFactory::create_tensor_type({2}, PrimitiveType::i32);
    whole->ret_type.set_is_pointer(true);
    return whole;
  };
  auto *at_k = matrix_ptr(k);
  store(place(&y, zero),
        load(builder.insert(std::make_unique<MatrixPtrStmt>(at_k, zero))));
  store(builder.insert(std::make_unique<MatrixPtrStmt>(matrix_ptr(j), zero)),
        builder.get_int32(3));
  store(place(&z, zero),
        load(builder.insert(std::make_unique<MatrixPtrStmt>(at_k, zero))));
  auto kernel = std::make_unique<Kernel>(*test_prog.prog(),
                                         builder.extract_ir(), "activation");
  irpass::whole_kernel_cse(kernel->ir.get());
  int components_of_k = 0;
  for (auto &stmt : kernel->ir->as<Block>()->statements) {
    auto *component = stmt->cast<MatrixPtrStmt>();
    components_of_k += component != nullptr && component->origin == at_k;
  }
  EXPECT_EQ(components_of_k, 2);
}

// After lower_access: a lookup that does not activate, an activation of the
// same cell, and a second lookup that does not activate. Before the
// activation the first gives the ambient element of a pointer or dynamic
// SNode; a bitmasked SNode keeps the memory of inactive cells.
TEST_F(StorageAliasingTest, WholeKernelCSEKeepsLookupsAcrossAnActivation) {
  for (auto type :
       {SNodeType::pointer, SNodeType::dynamic, SNodeType::bitmasked}) {
    for (bool by_operation : {false, true}) {
      SNode container(0, type);
      container.num_active_indices = 1;
      Block block;
      auto *root = block.push_back<GetRootStmt>();
      auto *index = block.push_back<ConstStmt>(TypedConstant(1));
      block.push_back<SNodeLookupStmt>(&container, root, index, false);
      if (by_operation) {
        block.push_back<SNodeOpStmt>(type == SNodeType::dynamic
                                         ? SNodeOpType::append
                                         : SNodeOpType::activate,
                                     &container, root, index);
      } else {
        block.push_back<SNodeLookupStmt>(&container, root, index, true);
      }
      block.push_back<SNodeLookupStmt>(&container, root, index, false);
      irpass::whole_kernel_cse(&block);
      EXPECT_EQ(count_lookups(block, &container).second,
                type == SNodeType::bitmasked ? 1 : 2)
          << snode_type_name(type) << " by_operation=" << by_operation;
    }
  }
}

// grid_v[I] += a; grid_m[I] += b: activating lookups of one cell are merged
// when nothing deactivates.
TEST_F(StorageAliasingTest, WholeKernelCSEMergesActivatingLookups) {
  Block block;
  auto *root = block.push_back<GetRootStmt>();
  auto *index = block.push_back<ConstStmt>(TypedConstant(1));
  block.push_back<SNodeLookupStmt>(&pointer, root, index, true);
  block.push_back<SNodeLookupStmt>(&pointer, root, index, true);
  irpass::whole_kernel_cse(&block);
  EXPECT_EQ(count_lookups(block, &pointer), std::make_pair(1, 0));
}

// Lookups on both sides of a call of a real function that deactivates or
// activates cells of the pointer SNode.
TEST_F(StorageAliasingTest, WholeKernelCSELooksIntoCalledFunctions) {
  Program program;
  program.materialize_runtime();
  for (bool deactivates : {false, true}) {
    auto *func = program.create_function(
        FunctionKey("sparse", /*func_id=*/0, /*instance_id=*/deactivates));
    func->set_function_body(std::make_unique<Block>());
    func->finalize_params();
    func->finalize_rets();
    (deactivates ? func->deactivated_snodes : func->activated_snodes)
        .insert(&pointer);
    Block block;
    auto *root = block.push_back<GetRootStmt>();
    auto *index = block.push_back<ConstStmt>(TypedConstant(1));
    // Activating lookups for a deactivation, others for an activation.
    block.push_back<SNodeLookupStmt>(&pointer, root, index, deactivates);
    block.push_back<FuncCallStmt>(func, std::vector<Stmt *>{});
    block.push_back<SNodeLookupStmt>(&pointer, root, index, deactivates);
    irpass::whole_kernel_cse(&block);
    auto [activating, other] = count_lookups(block, &pointer);
    EXPECT_EQ(activating + other, 2) << "deactivates=" << deactivates;
  }
}

// leaf[k] = 3; f(); y[0] = leaf[k], where f deactivates the pointer cell
// above leaf. The function records the deactivation and the places below it,
// and the load is kept.
TEST_F(StorageAliasingTest, DeactivationInAFunctionEndsForwarding) {
  SNode tree(0, SNodeType::root);
  auto &cell = tree.insert_children(SNodeType::pointer);
  auto &block = cell.insert_children(SNodeType::dense);
  auto &leaf = block.insert_children(SNodeType::place);
  leaf.dt = PrimitiveType::i32;
  for (SNode *snode : {&tree, &cell, &block, &leaf}) {
    snode->num_active_indices = 1;
  }
  Program program;
  program.materialize_runtime();
  auto *func = program.create_function(FunctionKey("deactivate", 0, 0));
  auto *index = builder.get_int32(1);
  builder.insert(std::make_unique<SNodeOpStmt>(
      SNodeOpType::deactivate, &cell,
      builder.insert(std::make_unique<GlobalPtrStmt>(
          &cell, std::vector<Stmt *>{index}, /*activate=*/false,
          /*is_cell_access=*/true))));
  func->set_function_body(builder.extract_ir());
  func->finalize_params();
  func->finalize_rets();

  auto *k = arg(0);
  store(place(&leaf, k), builder.get_int32(3));
  builder.create_func_call(func, {});
  store(place(&y, builder.get_int32(0)), load(place(&leaf, k)));
  ir = builder.extract_ir();
  irpass::analysis::gather_func_store_dests(ir.get());
  EXPECT_EQ(func->deactivated_snodes.count(&cell), 1);
  EXPECT_EQ(func->stored_places.places().count(&leaf), 1);
  EXPECT_EQ(func->activated_snodes.count(&cell), 0);
  irpass::type_check(ir.get(), CompileConfig());
  irpass::cfg_optimization(ir.get(), /*after_lower_access=*/false,
                           /*autodiff_enabled=*/false,
                           /*real_matrix_enabled=*/false);
  Stmt *value = value_stored_to_y();
  ASSERT_NE(value, nullptr);
  EXPECT_TRUE(value->is<GlobalLoadStmt>());
}

// A real function that stores to a place under the pointer SNode activates
// the pointer cell.
TEST_F(StorageAliasingTest, FunctionRecordsItsActivations) {
  Program program;
  program.materialize_runtime();
  auto *func = program.create_function(FunctionKey("activate", 0, 0));
  store(place(&sparse, builder.get_int32(1)), builder.get_int32(3));
  func->set_function_body(builder.extract_ir());
  func->finalize_params();
  func->finalize_rets();
  builder.create_func_call(func, {});
  ir = builder.extract_ir();
  irpass::analysis::gather_func_store_dests(ir.get());
  EXPECT_EQ(func->activated_snodes.count(&pointer), 1);
  EXPECT_EQ(func->activated_snodes.count(&block_of_two), 0);
  EXPECT_TRUE(func->deactivated_snodes.empty());
  EXPECT_EQ(irpass::analysis::gather_activations(ir.get()).count(&pointer), 1);
}

// for i in sparse: deactivate(pointer, [i]); sparse[i] = 5. The store
// activates the cell again instead of writing the ambient element.
TEST_F(StorageAliasingTest, StructForKeepsActivationAfterADeactivation) {
  for (bool deactivates : {false, true}) {
    OffloadedStmt offload(OffloadedStmt::TaskType::struct_for, Arch::x64,
                          nullptr);
    offload.snode = &sparse;
    auto *body = offload.body.get();
    auto *i = body->push_back<LoopIndexStmt>(&offload, 0);
    if (deactivates) {
      auto *cell = body->push_back<GlobalPtrStmt>(
          &pointer, std::vector<Stmt *>{i}, /*activate=*/false,
          /*is_cell_access=*/true);
      body->push_back<SNodeOpStmt>(SNodeOpType::deactivate, &pointer, cell);
    }
    auto *ptr = body->push_back<GlobalPtrStmt>(&sparse, std::vector<Stmt *>{i})
                    ->as<GlobalPtrStmt>();
    body->push_back<GlobalStoreStmt>(
        ptr, body->push_back<ConstStmt>(TypedConstant(5)));
    irpass::flag_access(&offload);
    EXPECT_EQ(ptr->activate, deactivates);
  }
}

TEST_F(StorageAliasingTest, MayDeactivate) {
  auto *k = arg(0);
  auto *deactivation = builder.insert(std::make_unique<SNodeOpStmt>(
      SNodeOpType::deactivate, &pointer,
      builder.insert(std::make_unique<GlobalPtrStmt>(
          &pointer, std::vector<Stmt *>{k}, false, true))));
  auto *is_active = builder.insert(std::make_unique<SNodeOpStmt>(
      SNodeOpType::is_active, &pointer, deactivation->as<SNodeOpStmt>()->ptr));
  EXPECT_TRUE(irpass::analysis::may_deactivate(deactivation,
                                               place(&sparse, k)));
  EXPECT_FALSE(irpass::analysis::may_deactivate(deactivation,
                                                place(&dense, k)));
  EXPECT_FALSE(irpass::analysis::may_deactivate(is_active, place(&sparse, k)));
  EXPECT_FALSE(
      irpass::analysis::may_deactivate(deactivation, element(array(2), k)));
}

static void call_external(Block *block, Stmt *variable) {
  block->push_back<ExternalFuncCallStmt>(
      ExternalFuncCallStmt::BITCODE, nullptr, "", nullptr, "",
      std::vector<Stmt *>{variable}, std::vector<Stmt *>{});
}

static Stmt *global_variable(Block *block, std::size_t offset) {
  DataType type = PrimitiveType::i32;
  type.set_is_pointer(true);
  return block->push_back<GlobalTemporaryStmt>(offset, type);
}

// A local variable that several tasks use is a GlobalTemporaryStmt.
TEST(ExternalCallAliasing, SimplifyKeepsALoadAfterTheCall) {
  for (bool advanced : {false, true}) {
    CompileConfig config;
    config.advanced_optimization = advanced;
    Block block;
    auto *variable = global_variable(&block, 0);
    auto *result = global_variable(&block, 8);
    auto *first = block.push_back<GlobalLoadStmt>(variable);
    call_external(&block, variable);
    auto *second = block.push_back<GlobalLoadStmt>(variable);
    auto *sum =
        block.push_back<BinaryOpStmt>(BinaryOpType::add, first, second);
    block.push_back<GlobalStoreStmt>(result, sum);
    irpass::type_check(&block, config);
    irpass::simplify(&block, config);
    int loads = 0;
    for (auto &stmt : block.statements) {
      loads += stmt->is<GlobalLoadStmt>();
    }
    EXPECT_EQ(loads, 2);
  }
}

TEST(ExternalCallAliasing, AVariableOfTheCallIsNotCachedInALoop) {
  for (bool is_passed : {false, true}) {
    CompileConfig config;
    OffloadedStmt offload(OffloadedStmt::TaskType::serial, Arch::x64, nullptr);
    auto *body = offload.body.get();
    auto *variable = global_variable(body, 0);
    auto *other = global_variable(body, 8);
    auto *begin = body->push_back<ConstStmt>(TypedConstant(0));
    auto *end = body->push_back<ConstStmt>(TypedConstant(4));
    auto add_loop = [&](Block *block) {
      return block
          ->push_back<RangeForStmt>(begin, end, std::make_unique<Block>(),
                                    /*is_bit_vectorized=*/false,
                                    /*num_cpu_threads=*/1, /*block_dim=*/0,
                                    /*strictly_serialized=*/true)
          ->as<RangeForStmt>()
          ->body.get();
    };
    auto *loop = add_loop(add_loop(body));
    auto *value = loop->push_back<GlobalLoadStmt>(variable);
    auto *sum = loop->push_back<BinaryOpStmt>(BinaryOpType::add, value, end);
    loop->push_back<GlobalStoreStmt>(variable, sum);
    call_external(loop, is_passed ? variable : other);
    irpass::type_check(&offload, config);
    EXPECT_EQ(irpass::cache_loop_invariant_global_vars(&offload, config),
              !is_passed);
  }
}

}  // namespace taichi::lang
