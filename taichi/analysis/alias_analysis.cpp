// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/ir/ir.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/type_utils.h"

namespace taichi::lang {

namespace irpass::analysis {

namespace {

// The number of scalars behind a pointer.
int num_pointee_elements(Stmt *ptr) {
  auto type = ptr->ret_type.ptr_removed();
  if (auto *tensor_type = type->cast<TensorType>()) {
    return tensor_type->get_num_elements();
  }
  return 1;
}

// For two pointers to one address: whether they also cover the same memory
// and hold a value of the same shape. A pointer to a whole matrix and a
// pointer to its first component have the same address and no common value.
bool same_pointee(Stmt *ptr1, Stmt *ptr2) {
  auto type1 = ptr1->ret_type.ptr_removed();
  auto type2 = ptr2->ret_type.ptr_removed();
  if (!type1->is<TensorType>() && !type2->is<TensorType>()) {
    return true;
  }
  return type1 == type2;
}

// Compares two pointers into one buffer, given by their byte offsets.
AliasResult compare_buffer_offsets(Stmt *ptr1,
                                   std::size_t offset1,
                                   Stmt *ptr2,
                                   std::size_t offset2) {
  if (offset1 == offset2) {
    return same_pointee(ptr1, ptr2) ? AliasResult::same
                                    : AliasResult::uncertain;
  }
  if (offset1 > offset2) {
    std::swap(ptr1, ptr2);
    std::swap(offset1, offset2);
  }
  // Scalars at different offsets do not overlap, but a tensor may reach the
  // later pointer.
  auto first_type = ptr1->ret_type.ptr_removed();
  if (first_type->is<TensorType>() &&
      offset1 + data_type_size(first_type) > offset2) {
    return AliasResult::uncertain;
  }
  return AliasResult::different;
}

// Whether two SNode pointers can reach a common place in one cell. A pointer
// to a whole matrix covers consecutive children of the parent SNode,
// starting at the place of the first component.
bool snodes_overlap(SNode *snode1,
                    int num_elements1,
                    SNode *snode2,
                    int num_elements2) {
  if (snode1->id == snode2->id) {
    return true;
  }
  if (num_elements1 == 1 && num_elements2 == 1) {
    return false;
  }
  if (snode1->parent == nullptr || snode1->parent != snode2->parent) {
    return false;
  }
  int first1 = snode1->parent->child_id(snode1);
  int first2 = snode2->parent->child_id(snode2);
  return first1 < first2 + num_elements2 && first2 < first1 + num_elements1;
}

// How the memory of two array arguments, each its primal or its gradient,
// relates. Different arguments can be one array passed twice, or overlapping
// views of one buffer with other shapes, strides, offsets or element types,
// so nothing about their storage is certain. The primal and the gradient of
// one argument are separate buffers.
enum class ArrayRelation { same, overlapping, disjoint };

ArrayRelation relate_arrays(const std::vector<int> &arg_id1,
                            bool is_grad1,
                            const std::vector<int> &arg_id2,
                            bool is_grad2) {
  if (arg_id1 != arg_id2) {
    return ArrayRelation::overlapping;
  }
  return is_grad1 == is_grad2 ? ArrayRelation::same : ArrayRelation::disjoint;
}

const std::vector<int> &array_arg_id(ExternalPtrStmt *ptr) {
  return ptr->base_ptr->as<ArgLoadStmt>()->arg_id;
}

}  // namespace

bool same_array_argument(Stmt *ptr1, Stmt *ptr2) {
  auto *array1 = ptr1->cast<ExternalPtrStmt>();
  auto *array2 = ptr2->cast<ExternalPtrStmt>();
  return array1 && array2 &&
         relate_arrays(array_arg_id(array1), array1->is_grad,
                       array_arg_id(array2),
                       array2->is_grad) == ArrayRelation::same;
}

bool may_deactivate(Stmt *stmt, Stmt *ptr) {
  auto *op = stmt->cast<SNodeOpStmt>();
  if (!op || op->op_type != SNodeOpType::deactivate) {
    return false;
  }
  for (SNode *place : get_reached_places(ptr)) {
    for (SNode *snode = place; snode != nullptr; snode = snode->parent) {
      if (snode == op->snode) {
        return true;
      }
    }
  }
  return false;
}

AliasResult alias_analysis(Stmt *var1, Stmt *var2) {
  // If both stmts are allocas, they have the same address iff var1 == var2.
  // If only one of them is an alloca, they can never share the same address.
  if (var1 == var2)
    return AliasResult::same;
  if (!var1 || !var2)
    return AliasResult::different;

  if (var1->is<ExternalTensorBasePtrStmt>() ||
      var2->is<ExternalTensorBasePtrStmt>()) {
    auto *base = var1->cast<ExternalTensorBasePtrStmt>();
    Stmt *other = var2;
    if (!base) {
      base = var2->cast<ExternalTensorBasePtrStmt>();
      other = var1;
    }
    // The base of an array covers all of it.
    if (auto *other_base = other->cast<ExternalTensorBasePtrStmt>()) {
      return relate_arrays(base->arg_id, base->is_grad, other_base->arg_id,
                           other_base->is_grad) == ArrayRelation::disjoint
                 ? AliasResult::different
                 : AliasResult::uncertain;
    }
    auto *external_ptr = other->cast<ExternalPtrStmt>();
    if (!external_ptr) {
      if (auto *matrix_ptr = other->cast<MatrixPtrStmt>()) {
        external_ptr = matrix_ptr->origin->cast<ExternalPtrStmt>();
      }
      if (!external_ptr)
        return AliasResult::different;
    }
    return relate_arrays(base->arg_id, base->is_grad,
                         array_arg_id(external_ptr),
                         external_ptr->is_grad) == ArrayRelation::disjoint
               ? AliasResult::different
               : AliasResult::uncertain;
  }

  // A matrix element addressed by its index. It lies inside its origin, so it
  // can only alias what the origin aliases.
  auto as_indexed_element = [](Stmt *var) -> MatrixPtrStmt * {
    auto *matrix_ptr = var->cast<MatrixPtrStmt>();
    return matrix_ptr && matrix_ptr->offset_used_as_index() ? matrix_ptr
                                                            : nullptr;
  };
  auto *element1 = as_indexed_element(var1);
  auto *element2 = as_indexed_element(var2);
  if (element1 || element2) {
    Stmt *origin1 = element1 ? element1->origin : var1;
    Stmt *origin2 = element2 ? element2->origin : var2;
    auto origins = alias_analysis(origin1, origin2);
    if (origins == AliasResult::different) {
      return AliasResult::different;
    }
    // Two elements of one ndarray are the same matrix or disjoint ones, so
    // different components never overlap, whichever elements they belong to.
    // Other origins that may overlap can start at different components, and
    // so can elements of two array arguments that are views of one buffer.
    if (element1 && element2 &&
        (origins == AliasResult::same ||
         same_array_argument(origin1, origin2))) {
      auto diff = value_diff_ptr_index(element1->offset, element2->offset);
      if (diff.is_diff_certain) {
        return diff.diff_range == 0 ? origins : AliasResult::different;
      }
    }
    return AliasResult::uncertain;
  }

  if (var1->is<AllocaStmt>() || var2->is<AllocaStmt>())
    return AliasResult::different;

  if (var1->is<AdStackAllocaStmt>() || var2->is<AdStackAllocaStmt>())
    return AliasResult::different;

  // TODO(xumingkuan): Put GlobalTemporaryStmt, ThreadLocalPtrStmt and
  //  BlockLocalPtrStmt into GlobalPtrStmt.
  // If both statements are global temps, their offsets and sizes decide. If
  // only one of them is a global temp, they can never share the same address.
  if (var1->is<GlobalTemporaryStmt>() || var2->is<GlobalTemporaryStmt>()) {
    if (!var1->is<GlobalTemporaryStmt>() || !var2->is<GlobalTemporaryStmt>())
      return AliasResult::different;
    return compare_buffer_offsets(
        var1, var1->as<GlobalTemporaryStmt>()->offset, var2,
        var2->as<GlobalTemporaryStmt>()->offset);
  }

  // A component of a tensor in thread-local storage counts as its tensor.
  auto thread_local_base = [](Stmt *var) {
    auto *matrix_ptr = var->cast<MatrixPtrStmt>();
    return (matrix_ptr ? matrix_ptr->origin : var)->cast<ThreadLocalPtrStmt>();
  };
  if (var1->is<ThreadLocalPtrStmt>() || var2->is<ThreadLocalPtrStmt>()) {
    auto *base1 = thread_local_base(var1);
    auto *base2 = thread_local_base(var2);
    if (!base1 || !base2)
      return AliasResult::different;
    auto bases =
        compare_buffer_offsets(base1, base1->offset, base2, base2->offset);
    if (bases == AliasResult::same && (base1 != var1 || base2 != var2))
      return AliasResult::uncertain;
    return bases;
  }

  if (var1->is<BlockLocalPtrStmt>() || var2->is<BlockLocalPtrStmt>()) {
    if (!var1->is<BlockLocalPtrStmt>() || !var2->is<BlockLocalPtrStmt>())
      return AliasResult::different;
    return irpass::analysis::same_statements(
               var1->as<BlockLocalPtrStmt>()->offset,
               var2->as<BlockLocalPtrStmt>()->offset)
               ? AliasResult::same
               : AliasResult::uncertain;
  }

  if (var1->is<ExternalPtrStmt>() || var2->is<ExternalPtrStmt>()) {
    if (!var1->is<ExternalPtrStmt>() || !var2->is<ExternalPtrStmt>())
      return AliasResult::different;
    auto ptr1 = var1->as<ExternalPtrStmt>();
    auto ptr2 = var2->as<ExternalPtrStmt>();
    switch (relate_arrays(array_arg_id(ptr1), ptr1->is_grad,
                          array_arg_id(ptr2), ptr2->is_grad)) {
      case ArrayRelation::disjoint:
        return AliasResult::different;
      case ArrayRelation::overlapping:
        // Equal indices need not be one address and different indices need
        // not be different ones.
        return AliasResult::uncertain;
      case ArrayRelation::same:
        break;
    }
    TI_ASSERT(ptr1->indices.size() == ptr2->indices.size());
    bool uncertain = false;
    for (int i = 0; i < (int)ptr1->indices.size(); i++) {
      auto diff = value_diff_ptr_index(ptr1->indices[i], ptr2->indices[i]);
      if (!diff.is_diff_certain) {
        uncertain = true;
      } else if (diff.diff_range != 0) {
        return AliasResult::different;
      }
    }
    return uncertain || !same_pointee(ptr1, ptr2) ? AliasResult::uncertain
                                                  : AliasResult::same;
  }

  // If both statements are GlobalPtrStmts or GetChStmts, we can check by
  // SNode.
  auto get_snode = [](Stmt *s) -> SNode * {
    if (auto ptr = s->cast<GlobalPtrStmt>()) {
      return ptr->snode;
    } else if (auto get_child = s->cast<GetChStmt>()) {
      return get_child->output_snode;
    }
    return nullptr;
  };
  SNode *snode1 = get_snode(var1);
  SNode *snode2 = get_snode(var2);
  if (snode1 != nullptr && snode2 != nullptr &&
      !snodes_overlap(snode1, num_pointee_elements(var1), snode2,
                      num_pointee_elements(var2))) {
    return AliasResult::different;
  }

  // GlobalPtrStmts with guaranteed different indices cannot share the same
  // address.
  if (var1->is<GlobalPtrStmt>() && var2->is<GlobalPtrStmt>()) {
    auto ptr1 = var1->as<GlobalPtrStmt>();
    auto ptr2 = var2->as<GlobalPtrStmt>();
    TI_ASSERT(ptr1->indices.size() == ptr2->indices.size());
    bool uncertain = false;
    for (int i = 0; i < (int)ptr1->indices.size(); i++) {
      auto diff = value_diff_ptr_index(ptr1->indices[i], ptr2->indices[i]);
      if (!diff.is_diff_certain || (diff.diff_range != 0)) {
        uncertain = true;
      }
      if (std::abs(diff.diff_range) >= 1) {
        return AliasResult::different;
      }
    }
    return uncertain || snode1->id != snode2->id || !same_pointee(ptr1, ptr2)
               ? AliasResult::uncertain
               : AliasResult::same;
  }

  // Two components of one matrix field, each with a constant index. A tensor
  // origin means that the offset is an index, so different components are
  // different places in whichever cells they are.
  auto *component1 = var1->cast<MatrixPtrStmt>();
  auto *component2 = var2->cast<MatrixPtrStmt>();
  if (component1 && component2 && component1->offset->is<ConstStmt>() &&
      component2->offset->is<ConstStmt>()) {
    auto type = component1->origin->ret_type.ptr_removed();
    SNode *first1 = get_snode(component1->origin);
    SNode *first2 = get_snode(component2->origin);
    if (first1 && first1 == first2 && type->is<TensorType>() &&
        type == component2->origin->ret_type.ptr_removed()) {
      auto diff = value_diff_ptr_index(component1->offset, component2->offset);
      if (diff.is_diff_certain && diff.diff_range != 0) {
        return AliasResult::different;
      }
    }
  }

  // In other cases (probably after lower_access), we don't know if the two
  // statements share the same address.
  return AliasResult::uncertain;
}

bool definitely_same_address(Stmt *var1, Stmt *var2) {
  return alias_analysis(var1, var2) == AliasResult::same;
}

bool maybe_same_address(Stmt *var1, Stmt *var2) {
  return alias_analysis(var1, var2) != AliasResult::different;
}

}  // namespace irpass::analysis

}  // namespace taichi::lang
