// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/analysis/gather_uniquely_accessed_pointers.h"
#include "taichi/ir/ir.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/visitors.h"
#include "taichi/program/callable.h"
#include <algorithm>
#include <map>
#include <optional>

namespace taichi::lang {

class LoopUniqueStmtSearcher : public BasicStmtVisitor {
 private:
  // Constant values that don't change in the loop.
  std::unordered_set<Stmt *> loop_invariant_;

  // If loop_unique_[stmt] is -1, the value of stmt is unique among the
  // top-level loop.
  // If loop_unique_[stmt] is x >= 0, the value of stmt is unique to
  // the x-th loop index.
  std::unordered_map<Stmt *, int> loop_unique_;

 public:
  // The number of loop indices of the top-level loop.
  // -1 means uninitialized.
  int num_different_loop_indices{-1};
  using BasicStmtVisitor::visit;

  LoopUniqueStmtSearcher() {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(LoopIndexStmt *stmt) override {
    if (stmt->loop->is<OffloadedStmt>())
      loop_unique_[stmt] = stmt->index;
  }

  void visit(LoopUniqueStmt *stmt) override {
    loop_unique_[stmt] = -1;
  }

  void visit(ConstStmt *stmt) override {
    loop_invariant_.insert(stmt);
  }

  void visit(ExternalTensorShapeAlongAxisStmt *stmt) override {
    loop_invariant_.insert(stmt);
  }

  void visit(UnaryOpStmt *stmt) override {
    if (loop_invariant_.count(stmt->operand) > 0) {
      loop_invariant_.insert(stmt);
    }

    // op loop-unique -> loop-unique
    if (loop_unique_.count(stmt->operand) > 0 &&
        (stmt->op_type == UnaryOpType::neg)) {
      // TODO: Other injective unary operations
      loop_unique_[stmt] = loop_unique_[stmt->operand];
    }
  }

  void visit(DecorationStmt *stmt) override {
    if (stmt->decoration.size() == 2 &&
        stmt->decoration[0] ==
            uint32_t(DecorationStmt::Decoration::kLoopUnique)) {
      if (loop_unique_.find(stmt->operand) == loop_unique_.end()) {
        // This decoration exists IFF we are looping over NDArray (or any other
        // cases where the array index is linearized by the codegen) In that
        // case the original loop dimensions have been reduced to 1D.
        loop_unique_[stmt->operand] = stmt->decoration[1];
        num_different_loop_indices = std::max(loop_unique_[stmt->operand] + 1,
                                              num_different_loop_indices);
      }
    }
  }

  void visit(BinaryOpStmt *stmt) override {
    if (loop_invariant_.count(stmt->lhs) > 0 &&
        loop_invariant_.count(stmt->rhs) > 0) {
      loop_invariant_.insert(stmt);
    }

    // loop-unique op loop-invariant -> loop-unique
    if ((loop_unique_.count(stmt->lhs) > 0 &&
         loop_invariant_.count(stmt->rhs) > 0) &&
        (stmt->op_type == BinaryOpType::add ||
         stmt->op_type == BinaryOpType::sub ||
         stmt->op_type == BinaryOpType::bit_xor)) {
      // TODO: Other operations
      loop_unique_[stmt] = loop_unique_[stmt->lhs];
    }

    // loop-invariant op loop-unique -> loop-unique
    if ((loop_invariant_.count(stmt->lhs) > 0 &&
         loop_unique_.count(stmt->rhs) > 0) &&
        (stmt->op_type == BinaryOpType::add ||
         stmt->op_type == BinaryOpType::sub ||
         stmt->op_type == BinaryOpType::bit_xor)) {
      loop_unique_[stmt] = loop_unique_[stmt->rhs];
    }
  }

  bool is_partially_loop_unique(Stmt *stmt) const {
    return loop_unique_.find(stmt) != loop_unique_.end();
  }

  bool is_matrix_ptr_indices_loop_unique(MatrixPtrStmt *stmt) const {
    bool ret = true;
    if (stmt->origin->is<GlobalPtrStmt>()) {
      ret &= is_ptr_indices_loop_unique(stmt->origin->as<GlobalPtrStmt>());
    } else if (stmt->origin->is<ExternalPtrStmt>()) {
      ret &= is_ptr_indices_loop_unique(stmt->origin->as<ExternalPtrStmt>());
    } else {
      return true;
    }

    if (loop_invariant_.find(stmt->offset) != loop_invariant_.end()) {
      ret &= true;
    } else if (loop_unique_.find(stmt->offset) != loop_unique_.end()) {
      ret &= (loop_unique_.find(stmt->offset)->second == -1);
    } else {
      return false;
    }

    return ret;
  }

  bool is_ptr_indices_loop_unique(GlobalPtrStmt *stmt) const {
    // Check if the address is loop-unique, i.e., stmt contains
    // either a loop-unique index or all top-level loop indices.
    TI_ASSERT(num_different_loop_indices != -1);
    std::vector<int> loop_indices;
    loop_indices.reserve(stmt->indices.size());
    for (auto &index : stmt->indices) {
      auto loop_unique_index = loop_unique_.find(index);
      if (loop_unique_index != loop_unique_.end()) {
        if (loop_unique_index->second == -1) {
          // LoopUniqueStmt
          return true;
        } else {
          // LoopIndexStmt
          loop_indices.push_back(loop_unique_index->second);
        }
      }
    }
    std::sort(loop_indices.begin(), loop_indices.end());
    auto current_num_different_loop_indices =
        std::unique(loop_indices.begin(), loop_indices.end()) -
        loop_indices.begin();
    // for i, j in x:
    //     a[j, i] is loop-unique
    //     b[i, i] is not loop-unique (because there's no j)
    return current_num_different_loop_indices == num_different_loop_indices;
  }

  bool is_ptr_indices_loop_unique(ExternalPtrStmt *stmt) const {
    // Check if the address is loop-unique, i.e., stmt contains
    // either a loop-unique index or all top-level loop indices.
    TI_ASSERT(num_different_loop_indices != -1);
    std::vector<int> loop_indices;
    loop_indices.reserve(stmt->indices.size());
    for (auto &index : stmt->indices) {
      auto loop_unique_index = loop_unique_.find(index);
      if (loop_unique_index != loop_unique_.end()) {
        if (loop_unique_index->second == -1) {
          // LoopUniqueStmt
          return true;
        } else {
          // LoopIndexStmt
          loop_indices.push_back(loop_unique_index->second);
        }
      }
    }
    std::sort(loop_indices.begin(), loop_indices.end());
    auto current_num_different_loop_indices =
        std::unique(loop_indices.begin(), loop_indices.end()) -
        loop_indices.begin();

    // for i, j in x:
    //     a[j, i] is loop-unique
    //     b[i, i] is not loop-unique (because there's no j)
    //     c[j, i, 1] is loop-unique
    return current_num_different_loop_indices == num_different_loop_indices;
  }
};

class UniquelyAccessedSNodeSearcher : public BasicStmtVisitor {
 private:
  LoopUniqueStmtSearcher loop_unique_stmt_searcher_;

  // Search SNodes that are uniquely accessed, i.e., accessed by
  // one GlobalPtrStmt (or by definitely-same-address GlobalPtrStmts),
  // and that GlobalPtrStmt's address is loop-unique.
  std::unordered_map<const SNode *, GlobalPtrStmt *> accessed_pointer_;
  std::unordered_map<const SNode *, GlobalPtrStmt *> rel_access_pointer_;

  // Search any_arrs that are uniquely accessed. Maps: ArgID -> ExternalPtrStmt
  std::unordered_map<std::vector<int>,
                     ExternalPtrStmt *,
                     hashing::Hasher<std::vector<int>>>
      accessed_arr_pointer_;

  // Search for MatrixPtrstmt that are uniquely accessed.
  std::unordered_set<MatrixPtrStmt *> accessed_matrix_pointer_;

  // Pointers that reach more places than the one of their SNode: a pointer to
  // a whole matrix and a component with a run-time index. Maps the SNode of
  // the first component to the SNodes of the others.
  std::unordered_map<const SNode *, std::unordered_set<const SNode *>>
      also_reached_;

  // Places and ndarrays that a called function may store to. The function can
  // reach any cell of them.
  std::unordered_set<const SNode *> stored_places_in_calls_;
  std::vector<std::vector<int>> arrays_in_calls_;

  // The kernel whose parameters declare the array arguments, if the task is
  // in one.
  const Callable *callable_{nullptr};

  static const Callable *enclosing_callable(Stmt *stmt) {
    Block *block = stmt->parent;
    while (block != nullptr) {
      if (auto *callable = block->parent_callable()) {
        return callable;
      }
      Stmt *owner = block->parent_stmt();
      block = owner == nullptr ? nullptr : owner->parent;
    }
    return nullptr;
  }

  void check_calls() {
    for (auto *place : stored_places_in_calls_) {
      accessed_pointer_[place] = nullptr;
    }
    for (auto &arg_id : arrays_in_calls_) {
      accessed_arr_pointer_[arg_id] = nullptr;
    }
  }

  // The number of dimensions that the array argument of |ptr| is declared
  // with, its ndim and the dimensions of its element together, or nothing
  // when the task is not in a callable that declares it. scalarize flattens
  // the element shape of an ExternalPtrStmt to one dimension, so the pointer
  // itself does not tell.
  std::optional<std::size_t> declared_total_dim(ExternalPtrStmt *ptr) const {
    if (callable_ == nullptr) {
      return std::nullopt;
    }
    auto parameter = callable_->nested_parameters.find(
        ptr->base_ptr->as<ArgLoadStmt>()->arg_id);
    if (parameter == callable_->nested_parameters.end() ||
        !parameter->second.is_array) {
      return std::nullopt;
    }
    return parameter->second.total_dim;
  }

  // Whether no other iteration can reach the element |ptr1| of one array
  // argument through the element |ptr2| of another. One array has one scalar
  // type and one number of dimensions, element dimensions included, so
  // arguments that differ in either are separate arrays. Otherwise the two
  // must be at the same loop-unique indices in arrays of the same layout:
  // the same ndim, element shape and element type. In one array, or in
  // arrays that do not overlap, two iterations then reach different
  // elements through them.
  bool separate_from_other_iterations(ExternalPtrStmt *ptr1,
                                      ExternalPtrStmt *ptr2) const {
    DataType type1 = ptr1->ret_type.ptr_removed();
    DataType type2 = ptr2->ret_type.ptr_removed();
    if (type1.get_element_type() != type2.get_element_type()) {
      return true;
    }
    auto total_dim1 = declared_total_dim(ptr1);
    auto total_dim2 = declared_total_dim(ptr2);
    if (total_dim1 && total_dim2 && *total_dim1 != *total_dim2) {
      return true;
    }
    if (ptr1->ndim != ptr2->ndim ||
        ptr1->element_shape != ptr2->element_shape ||
        ptr1->indices.size() != ptr2->indices.size() || type1 != type2) {
      return false;
    }
    for (int axis = 0; axis < (int)ptr1->indices.size(); axis++) {
      Stmt *index1 = ptr1->indices[axis];
      Stmt *index2 = ptr2->indices[axis];
      if ((loop_unique_stmt_searcher_.is_partially_loop_unique(index1) ||
           loop_unique_stmt_searcher_.is_partially_loop_unique(index2)) &&
          !irpass::analysis::same_value(index1, index2)) {
        return false;
      }
    }
    return true;
  }

  // Two array arguments can be one array, or views of one buffer. An element
  // that only this iteration accesses through one argument could be written
  // by another iteration through another argument. An array keeps its unique
  // access when every other array argument that the task writes is a
  // separate array by its scalar type or number of dimensions, or is written
  // only at the same loop-unique element in an array of the same layout.
  // This holds when the arguments are the same array or arrays that do not
  // overlap; for different views of one buffer, such as x and x.reshape(m, n)
  // or x[:-1] and x[1:], iterations may still reach one element through two
  // arguments. Within an iteration, the alias analysis takes any two array
  // arguments as possibly one memory.
  void check_shared_storage(IRNode *root) {
    // The elements written through each argument; nullptr for a write to an
    // unknown element of it.
    std::map<std::vector<int>, std::vector<ExternalPtrStmt *>> written;
    irpass::analysis::gather_statements(root, [&](Stmt *stmt) {
      for (auto *dest : irpass::analysis::get_store_destination(stmt)) {
        Stmt *ptr = dest;
        while (auto *component = ptr->cast<MatrixPtrStmt>()) {
          ptr = component->origin;
        }
        if (auto *element = ptr->cast<ExternalPtrStmt>()) {
          auto *loop_unique = loop_unique_stmt_searcher_
                                      .is_ptr_indices_loop_unique(element)
                                  ? element
                                  : nullptr;
          written[element->base_ptr->as<ArgLoadStmt>()->arg_id].push_back(
              loop_unique);
        } else if (auto *array = ptr->cast<ExternalTensorBasePtrStmt>()) {
          written[array->arg_id].push_back(nullptr);
        }
      }
      return false;
    });
    for (auto &[arg_id, accessed] : accessed_arr_pointer_) {
      if (accessed == nullptr) {
        continue;
      }
      for (auto &[other, elements] : written) {
        if (other == arg_id) {
          continue;
        }
        for (auto *element : elements) {
          if (element == nullptr ||
              !separate_from_other_iterations(accessed, element)) {
            accessed = nullptr;
            break;
          }
        }
        if (accessed == nullptr) {
          break;
        }
      }
    }
  }

  // Whether both pointers access the same cell. Unlike
  // definitely_same_address(), a whole matrix and one of its components
  // count as the same: the address is as unique to the iteration for both.
  static bool same_cell(GlobalPtrStmt *ptr1, GlobalPtrStmt *ptr2) {
    if (!ptr1 || !ptr2 || ptr1->indices.size() != ptr2->indices.size())
      return false;
    for (int i = 0; i < (int)ptr1->indices.size(); i++) {
      auto diff = irpass::analysis::value_diff_ptr_index(ptr1->indices[i],
                                                         ptr2->indices[i]);
      if (!diff.is_diff_certain || diff.diff_range != 0)
        return false;
    }
    return true;
  }

  // The accesses above are recorded per SNode. Where a pointer to a matrix
  // reaches a place that is also accessed on its own, both must access the
  // same cell to be unique.
  void check_reached_places() {
    std::vector<const SNode *> not_unique;
    for (auto &[first, others] : also_reached_) {
      auto first_ptr = accessed_pointer_.find(first);
      if (first_ptr == accessed_pointer_.end())
        continue;
      for (auto *other : others) {
        auto other_ptr = accessed_pointer_.find(other);
        if (other_ptr != accessed_pointer_.end() &&
            !same_cell(first_ptr->second, other_ptr->second)) {
          not_unique.push_back(first);
          not_unique.push_back(other);
        }
      }
    }
    for (auto *snode : not_unique) {
      accessed_pointer_[snode] = nullptr;
    }
  }

 public:
  using BasicStmtVisitor::visit;

  UniquelyAccessedSNodeSearcher() {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(FuncCallStmt *stmt) override {
    for (auto *dest : stmt->get_store_destination()) {
      if (auto *array = dest->cast<ExternalTensorBasePtrStmt>()) {
        arrays_in_calls_.push_back(array->arg_id);
      }
      for (auto *place : irpass::analysis::get_reached_places(dest)) {
        stored_places_in_calls_.insert(place);
      }
    }
  }

  void visit(MatrixPtrStmt *stmt) override {
    bool accessed = true;
    if (stmt->origin->is<GlobalPtrStmt>()) {
      auto snode = stmt->origin->as<GlobalPtrStmt>()->snode;
      accessed &= (accessed_pointer_.find(snode) != accessed_pointer_.end());
      for (auto *component : stmt->component_snodes) {
        if (component != snode)
          also_reached_[snode].insert(component);
      }
    } else if (stmt->origin->is<ExternalPtrStmt>()) {
      auto arg_id = stmt->origin->as<ExternalPtrStmt>()
                        ->base_ptr->as<ArgLoadStmt>()
                        ->arg_id;
      accessed &=
          (accessed_arr_pointer_.find(arg_id) != accessed_arr_pointer_.end());
    } else {
      return;
    }

    accessed &=
        loop_unique_stmt_searcher_.is_matrix_ptr_indices_loop_unique(stmt);

    if (accessed) {
      accessed_matrix_pointer_.insert(stmt);
    }
  }

  void visit(GlobalPtrStmt *stmt) override {
    auto snode = stmt->snode;
    if (auto *tensor_type = stmt->ret_type.ptr_removed()->cast<TensorType>();
        tensor_type && snode->parent && also_reached_.count(snode) == 0) {
      // The components are consecutive children of one SNode.
      auto &siblings = snode->parent->ch;
      int first = snode->parent->child_id(snode);
      int end = std::min(first + tensor_type->get_num_elements(),
                         (int)siblings.size());
      for (int i = first + 1; i < end; i++) {
        also_reached_[snode].insert(siblings[i].get());
      }
    }
    // mesh-for loop unique
    if (stmt->indices.size() == 1 &&
        stmt->indices[0]->is<MeshIndexConversionStmt>()) {
      auto idx = stmt->indices[0]->as<MeshIndexConversionStmt>()->idx;
      while (idx->is<MeshIndexConversionStmt>()) {  // special case: l2g +
                                                    // g2r
        idx = idx->as<MeshIndexConversionStmt>()->idx;
      }
      if (idx->is<LoopIndexStmt>() &&
          idx->as<LoopIndexStmt>()->is_mesh_index()) {  // from-end access
        if (rel_access_pointer_.find(snode) ==
            rel_access_pointer_.end()) {  // not accessed by neibhours yet
          accessed_pointer_[snode] = stmt;
        } else {  // accessed by neibhours, so it's not unique
          accessed_pointer_[snode] = nullptr;
        }
      } else {  // to-end access
        rel_access_pointer_[snode] = stmt;
        accessed_pointer_[snode] =
            nullptr;  // from-end access should not be unique
      }
    }
    // Range-for / struct-for
    auto accessed_ptr = accessed_pointer_.find(snode);
    if (accessed_ptr == accessed_pointer_.end()) {
      if (loop_unique_stmt_searcher_.is_ptr_indices_loop_unique(stmt)) {
        accessed_pointer_[snode] = stmt;
      } else {
        accessed_pointer_[snode] = nullptr;  // not loop-unique
      }
    } else {
      if (!same_cell(accessed_ptr->second, stmt)) {
        accessed_ptr->second = nullptr;  // not uniquely accessed
      }
    }
  }

  void visit(ExternalPtrStmt *stmt) override {
    // A memory location of an ExternalPtrStmt depends on the indices
    // If the accessed indices are loop unique,
    // the accessed memory location is loop unique
    ArgLoadStmt *arg_load_stmt = stmt->base_ptr->as<ArgLoadStmt>();
    std::vector<int> arg_id = arg_load_stmt->arg_id;

    auto accessed_ptr = accessed_arr_pointer_.find(arg_id);

    bool stmt_loop_unique =
        loop_unique_stmt_searcher_.is_ptr_indices_loop_unique(stmt);

    if (!stmt_loop_unique) {
      accessed_arr_pointer_[arg_id] = nullptr;  // not loop-unique
    } else {
      if (accessed_ptr == accessed_arr_pointer_.end()) {
        // First time using arr @ arg_id
        accessed_arr_pointer_[arg_id] = stmt;
      } else {
        /**
         * We know stmt->base_ptr and the previously recorded pointers
         * are loop-unique. We need to figure out whether their loop-unique
         * indices are the same while ignoring the others.
         * e.g. a[i, j, 1] and a[i, j, 2] are both uniquely accessed
         *      a[i, j, 1] and a[j, i, 2] are not uniquely accessed
         *      a[i, j + 1, 1] and a[i, j, 2] are not uniquely accessed
         * This is a bit stricter than needed.
         * e.g. a[i, j, i] and a[i, j, 0] are uniquely accessed
         * However this is probably not common and improvements can be made
         * in a future patch.
         */
        if (accessed_ptr->second) {
          ExternalPtrStmt *other_ptr = accessed_ptr->second;
          TI_ASSERT(stmt->indices.size() == other_ptr->indices.size());
          for (int axis = 0; axis < stmt->indices.size(); axis++) {
            Stmt *this_index = stmt->indices[axis];
            Stmt *other_index = other_ptr->indices[axis];
            // We only compare unique indices here.
            // Since both pointers are loop-unique, all the unique indices
            // need to be the same for both to be uniquely accessed
            if (loop_unique_stmt_searcher_.is_partially_loop_unique(
                    this_index)) {
              if (!irpass::analysis::same_value(this_index, other_index)) {
                // Not equal -> not uniquely accessed
                accessed_arr_pointer_[arg_id] = nullptr;
                break;
              }
            }
          }
        }
      }
    }
  }

  static std::tuple<std::unordered_map<const SNode *, GlobalPtrStmt *>,
                    std::unordered_map<std::vector<int>,
                                       ExternalPtrStmt *,
                                       hashing::Hasher<std::vector<int>>>,
                    std::unordered_set<MatrixPtrStmt *>>
  run(IRNode *root) {
    TI_ASSERT(root->is<OffloadedStmt>());
    auto offload = root->as<OffloadedStmt>();
    UniquelyAccessedSNodeSearcher searcher;
    searcher.callable_ = enclosing_callable(offload);
    if (offload->task_type == OffloadedTaskType::range_for ||
        offload->task_type == OffloadedTaskType::mesh_for) {
      searcher.loop_unique_stmt_searcher_.num_different_loop_indices = 1;
    } else if (offload->task_type == OffloadedTaskType::struct_for) {
      searcher.loop_unique_stmt_searcher_.num_different_loop_indices =
          offload->snode->num_active_indices;
    } else {
      // serial
      searcher.loop_unique_stmt_searcher_.num_different_loop_indices = 0;
    }
    root->accept(&searcher.loop_unique_stmt_searcher_);
    root->accept(&searcher);
    searcher.check_calls();
    searcher.check_reached_places();
    searcher.check_shared_storage(root);

    return std::make_tuple(searcher.accessed_pointer_,
                           searcher.accessed_arr_pointer_,
                           searcher.accessed_matrix_pointer_);
  }
};

class UniquelyAccessedBitStructGatherer : public BasicStmtVisitor {
 private:
  std::unordered_map<OffloadedStmt *,
                     std::unordered_map<const SNode *, GlobalPtrStmt *>>
      result_;

 public:
  using BasicStmtVisitor::visit;

  UniquelyAccessedBitStructGatherer() {
    allow_undefined_visitor = true;
    invoke_default_visitor = false;
  }

  void visit(OffloadedStmt *stmt) override {
    if (stmt->task_type == OffloadedTaskType::range_for ||
        stmt->task_type == OffloadedTaskType::mesh_for ||
        stmt->task_type == OffloadedTaskType::struct_for) {
      auto &loop_unique_bit_struct = result_[stmt];
      auto loop_unique_ptr = std::get<0>(
          irpass::analysis::gather_uniquely_accessed_pointers(stmt));
      for (auto &it : loop_unique_ptr) {
        auto *snode = it.first;
        auto *ptr1 = it.second;
        if (ptr1 != nullptr && ptr1->indices.size() > 0 &&
            ptr1->indices[0]->is<MeshIndexConversionStmt>()) {
          continue;
        }
        if (snode->is_bit_level) {
          // Find the nearest non-bit-level ancestor
          while (snode->is_bit_level) {
            snode = snode->parent;
          }
          // Check whether uniquely accessed
          auto accessed_ptr = loop_unique_bit_struct.find(snode);
          if (accessed_ptr == loop_unique_bit_struct.end()) {
            loop_unique_bit_struct[snode] = ptr1;
          } else {
            if (ptr1 == nullptr) {
              accessed_ptr->second = nullptr;
              continue;
            }
            auto *ptr2 = accessed_ptr->second;
            if (ptr2 == nullptr) {
              // Another member of the bit struct is not uniquely accessed.
              continue;
            }
            TI_ASSERT(ptr1->indices.size() == ptr2->indices.size());
            for (int id = 0; id < (int)ptr1->indices.size(); id++) {
              if (!irpass::analysis::same_value(ptr1->indices[id],
                                                ptr2->indices[id])) {
                accessed_ptr->second = nullptr;  // not uniquely accessed
              }
            }
          }
        }
      }
    }
    // Do not dive into OffloadedStmt
  }

  static std::unordered_map<OffloadedStmt *,
                            std::unordered_map<const SNode *, GlobalPtrStmt *>>
  run(IRNode *root) {
    UniquelyAccessedBitStructGatherer gatherer;
    root->accept(&gatherer);
    return gatherer.result_;
  }
};

const std::string GatherUniquelyAccessedBitStructsPass::id =
    "GatherUniquelyAccessedBitStructsPass";

namespace irpass::analysis {
std::tuple<std::unordered_map<const SNode *, GlobalPtrStmt *>,
           std::unordered_map<std::vector<int>,
                              ExternalPtrStmt *,
                              hashing::Hasher<std::vector<int>>>,
           std::unordered_set<MatrixPtrStmt *>>
gather_uniquely_accessed_pointers(IRNode *root) {
  // TODO: What about SNodeOpStmts?
  return UniquelyAccessedSNodeSearcher::run(root);
}

void gather_uniquely_accessed_bit_structs(IRNode *root, AnalysisManager *amgr) {
  amgr->put_pass_result<GatherUniquelyAccessedBitStructsPass>(
      {UniquelyAccessedBitStructGatherer::run(root)});
}
}  // namespace irpass::analysis

}  // namespace taichi::lang
