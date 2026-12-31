// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include <algorithm>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/ir_builder.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/type_factory.h"
#include "taichi/program/callable.h"

namespace taichi::lang {
namespace irpass {
namespace analysis {
namespace {

std::vector<Stmt *> make_const_indices(const std::vector<int> indices,
                                       IRBuilder *builder) {
  std::vector<Stmt *> result;
  result.reserve(indices.size());
  std::for_each(indices.begin(), indices.end(), [builder, &result](int i) {
    result.push_back(builder->get_int32(i));
  });
  return result;
}

}  // namespace

TEST(AliasAnalysis, Alloca) {
  IRBuilder builder;

  auto *alloca1 = builder.create_local_var(PrimitiveType::f32);
  auto *alloca2 = builder.create_local_var(PrimitiveType::f32);

  auto aa = alias_analysis(alloca1, alloca1);
  EXPECT_EQ(aa, AliasResult::same);
  aa = alias_analysis(alloca1, alloca2);
  EXPECT_EQ(aa, AliasResult::different);
}

TEST(AliasAnalysis, GlobalPtr_Same) {
  auto snode = std::make_unique<SNode>(/*depth=*/1, /*t=*/SNodeType::place);

  IRBuilder builder;
  const auto indices = make_const_indices({1, 2, 3}, &builder);
  auto *gptr1 = builder.create_global_ptr(snode.get(), indices);
  auto *gptr2 = builder.create_global_ptr(snode.get(), indices);

  const auto aa = alias_analysis(gptr1, gptr2);
  EXPECT_EQ(aa, AliasResult::same);
}

TEST(AliasAnalysis, GlobalPtr_DiffIndices) {
  auto snode = std::make_unique<SNode>(/*depth=*/1, /*t=*/SNodeType::place);

  IRBuilder builder;
  const auto indices1 = make_const_indices({1, 2, 3}, &builder);
  const auto indices2 = make_const_indices({1, 3, 2}, &builder);
  auto *gptr1 = builder.create_global_ptr(snode.get(), indices1);
  auto *gptr2 = builder.create_global_ptr(snode.get(), indices2);

  const auto aa = alias_analysis(gptr1, gptr2);
  EXPECT_EQ(aa, AliasResult::different);
}

TEST(AliasAnalysis, GlobalPtr_Uncertain) {
  auto snode = std::make_unique<SNode>(/*depth=*/1, /*t=*/SNodeType::place);

  IRBuilder builder;
  auto alloca = builder.create_local_var(PrimitiveType::i32);
  // Create two load statements to confuse the value_diff_ptr_index() pass.
  // This is probably a test of implementation, though...
  auto load1 = builder.create_local_load(alloca);
  auto load2 = builder.create_local_load(alloca);
  auto *gptr1 = builder.create_global_ptr(snode.get(), /*indices=*/{load1});
  auto *gptr2 = builder.create_global_ptr(snode.get(), /*indices=*/{load2});

  const auto aa = alias_analysis(gptr1, gptr2);
  EXPECT_EQ(aa, AliasResult::uncertain);
}

TEST(AliasAnalysis, GlobalPtr_DiffSNodes) {
  auto snode1 = std::make_unique<SNode>(/*depth=*/1, /*t=*/SNodeType::place);
  auto snode2 = std::make_unique<SNode>(/*depth=*/1, /*t=*/SNodeType::place);

  IRBuilder builder;
  const auto indices = make_const_indices({1, 2, 3}, &builder);
  auto *gptr1 = builder.create_global_ptr(snode1.get(), indices);
  auto *gptr2 = builder.create_global_ptr(snode2.get(), indices);

  const auto aa = alias_analysis(gptr1, gptr2);
  EXPECT_EQ(aa, AliasResult::different);
}

// TODO(#2193): Add tests for other edge cases and other kinds of statements.

TEST(AliasAnalysis, ExternalPtr_Same) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg2 = builder.create_arg_load({2}, PrimitiveType::i32, false, 0);
  const auto indices = std::vector<Stmt *>{arg2, arg2};
  auto *eptr1 = builder.create_external_ptr(arg1, indices);
  auto *eptr2 = builder.create_external_ptr(arg1, indices);

  const auto aa = alias_analysis(eptr1, eptr2);
  EXPECT_EQ(aa, AliasResult::same);
}

TEST(AliasAnalysis, ExternalPtr_Different) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg2 = builder.create_arg_load({2}, PrimitiveType::i32, false, 0);
  const auto indices1 = std::vector<Stmt *>{arg2, builder.get_int32(1)};
  const auto indices2 = std::vector<Stmt *>{arg2, builder.get_int32(2)};
  auto *eptr1 = builder.create_external_ptr(arg1, indices1);
  auto *eptr2 = builder.create_external_ptr(arg1, indices2);

  const auto aa = alias_analysis(eptr1, eptr2);
  EXPECT_EQ(aa, AliasResult::different);
}

TEST(AliasAnalysis, ExternalPtr_Uncertain) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg2 = builder.create_arg_load({2}, PrimitiveType::i32, false, 0);
  auto *arg3 = builder.create_arg_load({3}, PrimitiveType::i32, false, 0);
  const auto indices1 = std::vector<Stmt *>{arg2, arg2};
  const auto indices2 = std::vector<Stmt *>{arg2, arg3};
  auto *eptr1 = builder.create_external_ptr(arg1, indices1);
  auto *eptr2 = builder.create_external_ptr(arg1, indices2);

  const auto aa = alias_analysis(eptr1, eptr2);
  EXPECT_EQ(aa, AliasResult::uncertain);
}

// Two array arguments can be one array passed twice, or overlapping views of
// one buffer with other shapes, so neither equal nor different indices tell.
TEST(AliasAnalysis, ExternalPtr_DiffPtr) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg2 = builder.create_arg_load({2}, PrimitiveType::i32, true, 0);
  auto *arg3 = builder.create_arg_load({3}, PrimitiveType::i32, false, 0);
  const auto indices = std::vector<Stmt *>{arg3, arg3};
  auto *eptr1 = builder.create_external_ptr(arg1, indices);
  auto *eptr2 = builder.create_external_ptr(arg2, indices);
  EXPECT_EQ(alias_analysis(eptr1, eptr2), AliasResult::uncertain);

  auto *other = builder.create_external_ptr(
      arg2, {builder.get_int32(0), builder.get_int32(1)});
  auto *first =
      builder.create_external_ptr(arg1, make_const_indices({0, 0}, &builder));
  EXPECT_EQ(alias_analysis(first, other), AliasResult::uncertain);
  EXPECT_FALSE(same_array_argument(eptr1, eptr2));
  EXPECT_TRUE(same_array_argument(eptr1, first));
}

// The gradient of one argument can be passed as another argument.
TEST(AliasAnalysis, ExternalPtr_GradOfAnotherArgument) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg2 = builder.create_arg_load({2}, PrimitiveType::i32, true, 0);
  auto *index = builder.create_arg_load({3}, PrimitiveType::i32, false, 0);
  auto *primal = builder.create_external_ptr(arg1, {index});
  auto *grad = builder.create_external_ptr(arg2, {index}, /*is_grad=*/true);
  EXPECT_EQ(alias_analysis(primal, grad), AliasResult::uncertain);
}

// The base of an array, as passed to a real function, against elements and
// bases of the same and of other arguments.
TEST(AliasAnalysis, ExternalTensorBasePtr) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *index = builder.create_arg_load({3}, PrimitiveType::i32, false, 0);
  auto base = [&](int arg, bool is_grad) {
    return builder.insert(
        std::make_unique<ExternalTensorBasePtrStmt>(std::vector<int>{arg},
                                                    is_grad));
  };
  auto *element = builder.create_external_ptr(arg1, {index});
  EXPECT_EQ(alias_analysis(base(1, false), element), AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(base(2, false), element), AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(base(1, true), element), AliasResult::different);
  EXPECT_EQ(alias_analysis(base(2, true), element), AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(base(1, false), base(2, false)),
            AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(base(1, false), base(1, true)),
            AliasResult::different);
}

TEST(AliasAnalysis, ExternalPtr_GradSame) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg2 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg3 = builder.create_arg_load({2}, PrimitiveType::i32, false, 0);
  const auto indices = std::vector<Stmt *>{arg3, arg3};
  auto *eptr1 = builder.create_external_ptr(arg1, indices);
  auto *eptr2 = builder.create_external_ptr(arg2, indices);

  const auto aa = alias_analysis(eptr1, eptr2);
  EXPECT_EQ(aa, AliasResult::same);
}

TEST(AliasAnalysis, ExternalPtr_GradDiff) {
  IRBuilder builder;
  auto *arg1 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg2 = builder.create_arg_load({1}, PrimitiveType::i32, true, 0);
  auto *arg3 = builder.create_arg_load({2}, PrimitiveType::i32, false, 0);
  const auto indices = std::vector<Stmt *>{arg3, arg3};
  auto *eptr1 = builder.create_external_ptr(arg1, indices, /*is_grad=*/false);
  auto *eptr2 = builder.create_external_ptr(arg2, indices, /*is_grad=*/true);

  const auto aa = alias_analysis(eptr1, eptr2);
  EXPECT_EQ(aa, AliasResult::different);
}

namespace {

// The first component of a 2x3 matrix field in AOS layout and its siblings,
// with a scalar field placed behind them in the same cell.
struct MatrixPlaces {
  MatrixPlaces() : cells(0, SNodeType::dense) {
    cells.num_active_indices = 1;
    for (int i = 0; i < 7; i++) {
      auto &place = cells.insert_children(SNodeType::place);
      place.dt = PrimitiveType::f32;
      place.parent = &cells;
    }
  }

  SNode *operator[](int i) {
    return cells.ch[i].get();
  }

  // The whole matrix at |index|.
  Stmt *whole(IRBuilder &builder, Stmt *index) {
    auto *ptr = builder.create_global_ptr(cells.ch[0].get(), {index});
    ptr->ret_type =
        TypeFactory::create_tensor_type({2, 3}, PrimitiveType::f32);
    ptr->ret_type.set_is_pointer(true);
    return ptr;
  }

  SNode cells;
};

}  // namespace

TEST(AliasAnalysis, GlobalPtr_MatrixAndComponents) {
  MatrixPlaces places;
  IRBuilder builder;
  auto *index = builder.create_arg_load({0}, PrimitiveType::i32, false, 0);
  auto *next = builder.create_add(index, builder.get_int32(1));
  auto *after_next = builder.create_add(index, builder.get_int32(2));
  auto *whole = places.whole(builder, index);
  auto *next_whole = places.whole(builder, next);
  auto *constant_whole = places.whole(builder, builder.get_int32(3));

  EXPECT_EQ(alias_analysis(whole, places.whole(builder, index)),
            AliasResult::same);
  for (int i = 0; i < 6; i++) {
    auto *component = builder.create_global_ptr(places[i], {index});
    EXPECT_EQ(alias_analysis(whole, component), AliasResult::uncertain);
    EXPECT_EQ(alias_analysis(component, whole), AliasResult::uncertain);
    // Two cells differ for certain when both indices are constants or both
    // are a constant away from one value.
    auto *other_cell = builder.create_global_ptr(places[i], {after_next});
    EXPECT_EQ(alias_analysis(next_whole, other_cell), AliasResult::different);
    auto *constant_cell =
        builder.create_global_ptr(places[i], {builder.get_int32(4)});
    EXPECT_EQ(alias_analysis(constant_whole, constant_cell),
              AliasResult::different);
    // The value itself is not compared with an index that adds to it.
    EXPECT_EQ(alias_analysis(whole, other_cell), AliasResult::uncertain);
  }
  auto *behind = builder.create_global_ptr(places[6], {index});
  EXPECT_EQ(alias_analysis(whole, behind), AliasResult::different);
}

TEST(AliasAnalysis, GlobalPtr_ComponentsOfTwoElements) {
  MatrixPlaces places;
  IRBuilder builder;
  auto *i = builder.create_arg_load({0}, PrimitiveType::i32, false, 0);
  auto *j = builder.create_arg_load({1}, PrimitiveType::i32, false, 0);
  auto component = [&](Stmt *origin, int index) {
    return builder.insert(
        std::make_unique<MatrixPtrStmt>(origin, builder.get_int32(index)));
  };
  auto *first = component(places.whole(builder, i), 0);
  EXPECT_EQ(alias_analysis(first, component(places.whole(builder, j), 1)),
            AliasResult::different);
  EXPECT_EQ(alias_analysis(first, component(places.whole(builder, j), 0)),
            AliasResult::uncertain);
  // From a single place the offset is a number of bytes.
  auto *place = builder.create_global_ptr(places[0], {i});
  EXPECT_EQ(alias_analysis(first, component(place, 4)), AliasResult::uncertain);
}

TEST(ReachedPlaces, MatrixAndComponents) {
  MatrixPlaces places;
  IRBuilder builder;
  auto *i = builder.create_arg_load({0}, PrimitiveType::i32, false, 0);
  auto *whole = places.whole(builder, i);
  EXPECT_EQ(get_reached_places(whole).size(), 6);

  auto *component = builder.insert(
      std::make_unique<MatrixPtrStmt>(whole, builder.get_int32(4)));
  EXPECT_EQ(get_reached_places(component), std::vector<SNode *>{places[4]});

  auto *place = builder.create_global_ptr(places[0], {i});
  EXPECT_EQ(get_reached_places(place), std::vector<SNode *>{places[0]});
  auto *run_time = builder.insert(std::make_unique<MatrixPtrStmt>(place, i));
  run_time->component_snodes = {places[0], places[2]};
  EXPECT_EQ(get_reached_places(run_time), run_time->component_snodes);
  EXPECT_TRUE(get_reached_places(i).empty());

  // The store marks every place that it may write, the load the one it reads.
  builder.insert(
      std::make_unique<GlobalStoreStmt>(run_time, builder.get_float32(1)));
  builder.insert(std::make_unique<GlobalLoadStmt>(component));
  auto ir = builder.extract_ir();
  auto [read, written] = gather_snode_read_writes(ir.get());
  EXPECT_EQ(read, std::unordered_set<SNode *>{places[4]});
  EXPECT_EQ(written, (std::unordered_set<SNode *>{places[0], places[2]}));
}

TEST(AliasAnalysis, ExternalPtr_MatrixAndComponents) {
  IRBuilder builder;
  auto *array = builder.create_arg_load({1}, PrimitiveType::f32, true, 0);
  auto *i = builder.create_arg_load({2}, PrimitiveType::i32, false, 0);
  auto *j = builder.create_arg_load({3}, PrimitiveType::i32, false, 0);
  auto element = [&](Stmt *index) {
    auto *ptr = builder.create_external_ptr(array, {index});
    ptr->ret_type = TypeFactory::create_tensor_type({3}, PrimitiveType::f32);
    ptr->ret_type.set_is_pointer(true);
    return ptr;
  };
  auto component = [&](Stmt *index, Stmt *offset) {
    return builder.insert(
        std::make_unique<MatrixPtrStmt>(element(index), offset));
  };
  auto *zero = builder.get_int32(0);
  auto *one = builder.get_int32(1);

  EXPECT_EQ(alias_analysis(element(i), component(i, zero)),
            AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(component(j, one), element(i)),
            AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(component(i, zero), component(i, zero)),
            AliasResult::same);
  EXPECT_EQ(alias_analysis(component(i, zero), component(i, one)),
            AliasResult::different);
  // The elements at i and j may be the same one.
  EXPECT_EQ(alias_analysis(component(i, zero), component(j, zero)),
            AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(component(i, zero), component(j, one)),
            AliasResult::different);
  EXPECT_EQ(alias_analysis(component(i, i), component(i, j)),
            AliasResult::uncertain);

  // An element of another argument can start at any component of this one.
  auto *other_array = builder.create_arg_load({4}, PrimitiveType::f32, true, 0);
  auto *other_element = builder.create_external_ptr(other_array, {i});
  other_element->ret_type =
      TypeFactory::create_tensor_type({3}, PrimitiveType::f32);
  other_element->ret_type.set_is_pointer(true);
  auto *other_component = builder.insert(
      std::make_unique<MatrixPtrStmt>(other_element, one));
  EXPECT_EQ(alias_analysis(component(i, zero), other_component),
            AliasResult::uncertain);
  EXPECT_EQ(alias_analysis(component(j, zero), other_component),
            AliasResult::uncertain);
}

TEST(AliasAnalysis, GlobalTemporary_MatrixAndComponents) {
  IRBuilder builder;
  auto tensor_type =
      TypeFactory::create_tensor_type({2, 2}, PrimitiveType::f32);
  auto temporary = [&](std::size_t offset, DataType type) {
    auto *ptr =
        builder.insert(std::make_unique<GlobalTemporaryStmt>(offset, type));
    ptr->ret_type.set_is_pointer(true);
    return ptr;
  };
  auto *index = builder.create_arg_load({0}, PrimitiveType::i32, false, 0);
  auto *whole = temporary(16, tensor_type);
  auto *component =
      builder.insert(std::make_unique<MatrixPtrStmt>(whole, index));

  EXPECT_EQ(alias_analysis(whole, temporary(16, tensor_type)),
            AliasResult::same);
  EXPECT_EQ(alias_analysis(whole, component), AliasResult::uncertain);
  for (std::size_t offset = 16; offset < 32; offset += 4) {
    auto *scalar = temporary(offset, PrimitiveType::f32);
    EXPECT_EQ(alias_analysis(whole, scalar), AliasResult::uncertain);
    EXPECT_EQ(alias_analysis(scalar, component), AliasResult::uncertain);
  }
  for (std::size_t offset : {12, 32}) {
    auto *scalar = temporary(offset, PrimitiveType::f32);
    EXPECT_EQ(alias_analysis(whole, scalar), AliasResult::different);
    EXPECT_EQ(alias_analysis(scalar, component), AliasResult::different);
  }
}

// An iteration that updates component 4 of cell i alone is not unique when
// the loop also accesses the whole matrix of another cell.
TEST(UniquelyAccessedPointers, MatrixAndComponents) {
  for (bool same_cell : {true, false}) {
    MatrixPlaces places;
    OffloadedStmt offload(OffloadedStmt::TaskType::range_for, Arch::x64,
                          nullptr);
    auto *body = offload.body.get();
    auto *index = body->push_back<LoopIndexStmt>(&offload, 0);
    auto *one = body->push_back<ConstStmt>(TypedConstant(1));
    auto *next = body->push_back<BinaryOpStmt>(BinaryOpType::add, index, one);
    body->push_back<GlobalPtrStmt>(places[4], std::vector<Stmt *>{index});
    body->push_back<GlobalPtrStmt>(places[6], std::vector<Stmt *>{index});
    auto *whole = body->push_back<GlobalPtrStmt>(
        places[0], std::vector<Stmt *>{same_cell ? index : next});
    whole->ret_type =
        TypeFactory::create_tensor_type({2, 3}, PrimitiveType::f32);
    whole->ret_type.set_is_pointer(true);

    auto pointers = std::get<0>(gather_uniquely_accessed_pointers(&offload));
    EXPECT_EQ(pointers[places[0]] != nullptr, same_cell);
    EXPECT_EQ(pointers[places[4]] != nullptr, same_cell);
    EXPECT_NE(pointers[places[6]], nullptr);
  }
}


// A kernel that only declares array parameters.
class ArraySignature : public Callable {
 public:
  std::string get_name() const override {
    return "array_signature";
  }
};

// a[i] += 1 in a range-for, with another array argument b written in the same
// task. a stays unique to the iteration when b has another scalar type, or is
// declared with another number of dimensions, element dimensions included:
// then the two are separate arrays. Otherwise b must be written at the same
// loop index, in an array of the same element type and shape. This assumes the arguments are
// the same array or disjoint arrays. Each case runs with the parameters
// declared by the kernel and without a kernel.
TEST(UniquelyAccessedPointers, OtherArrayArguments) {
  enum class Other {
    same_index,
    next_index,
    other_scalar_type,
    component_same_vector,
    component_other_vector,
    unknown_element,
    scalar_beside_vector,
  };
  for (auto other :
       {Other::same_index, Other::next_index, Other::other_scalar_type,
        Other::component_same_vector, Other::component_other_vector,
        Other::unknown_element, Other::scalar_beside_vector}) {
    for (bool declared : {false, true}) {
      const bool a_vector = other == Other::component_same_vector ||
                            other == Other::component_other_vector ||
                            other == Other::scalar_beside_vector;
      DataType vec2 = TypeFactory::create_tensor_type({2}, PrimitiveType::f32);
      DataType vec3 = TypeFactory::create_tensor_type({3}, PrimitiveType::f32);
      DataType a_type = a_vector ? vec2 : DataType(PrimitiveType::f32);
      DataType b_type = PrimitiveType::f32;
      if (other == Other::other_scalar_type) {
        b_type = PrimitiveType::f64;
      } else if (other == Other::component_same_vector) {
        b_type = vec2;
      } else if (other == Other::component_other_vector) {
        b_type = vec3;
      }

      ArraySignature signature;
      if (declared) {
        signature.insert_ndarray_param(a_type, /*ndim=*/1, "a");
        signature.insert_ndarray_param(b_type, /*ndim=*/1, "b");
      }
      Block root(declared ? &signature : nullptr);
      auto *offload = root.push_back<OffloadedStmt>(
                              OffloadedStmt::TaskType::range_for, Arch::x64,
                              nullptr)
                          ->as<OffloadedStmt>();
      auto *body = offload->body.get();
      auto *i = body->push_back<LoopIndexStmt>(offload, 0);
      auto *one = body->push_back<ConstStmt>(TypedConstant(1));
      auto array = [&](int arg_id, DataType type) {
        return body
            ->push_back<ArgLoadStmt>(
                std::vector<int>{arg_id},
                TypeFactory::get_instance().get_ndarray_struct_type(
                    type.get_element_type(), 1),
                /*is_ptr=*/true, /*create_load=*/false, /*arg_depth=*/0)
            ->as<ArgLoadStmt>();
      };
      auto element = [&](ArgLoadStmt *base, Stmt *index, DataType type) {
        auto *ptr = body->push_back<ExternalPtrStmt>(
                            base, std::vector<Stmt *>{index})
                        ->as<ExternalPtrStmt>();
        ptr->ret_type = type;
        ptr->ret_type.set_is_pointer(true);
        return ptr;
      };
      auto *a = element(array(0, a_type), i, a_type);
      Stmt *a_dest = a;
      if (a_vector) {
        a_dest = body->push_back<MatrixPtrStmt>(a, one);
      }
      auto *value = body->push_back<ConstStmt>(TypedConstant(1.0f));
      body->push_back<AtomicOpStmt>(AtomicOpType::add, a_dest, value);

      auto *b_array = array(1, b_type);
      Stmt *b_dest = nullptr;
      switch (other) {
        case Other::same_index:
        case Other::other_scalar_type:
        case Other::scalar_beside_vector:
          b_dest = element(b_array, i, b_type);
          break;
        case Other::next_index:
          b_dest = element(
              b_array,
              body->push_back<BinaryOpStmt>(BinaryOpType::add, i, one),
              b_type);
          break;
        case Other::component_same_vector:
        case Other::component_other_vector:
          b_dest = body->push_back<MatrixPtrStmt>(
              element(b_array, i, b_type),
              body->push_back<ConstStmt>(TypedConstant(0)));
          break;
        case Other::unknown_element:
          b_dest = body->push_back<ExternalTensorBasePtrStmt>(
              std::vector<int>{1}, /*is_grad=*/false);
          break;
      }
      body->push_back<GlobalStoreStmt>(b_dest, value);

      auto arrays = std::get<1>(gather_uniquely_accessed_pointers(offload));
      const bool expect_unique =
          other == Other::same_index || other == Other::other_scalar_type ||
          other == Other::component_same_vector ||
          (other == Other::scalar_beside_vector && declared);
      EXPECT_EQ(arrays[{0}] != nullptr, expect_unique)
          << "case " << static_cast<int>(other) << " declared=" << declared;
    }
  }
}

}  // namespace analysis
}  // namespace irpass
}  // namespace taichi::lang
