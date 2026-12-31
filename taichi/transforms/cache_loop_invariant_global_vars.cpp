// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/transforms/loop_invariant_detector.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/type_utils.h"

#include <algorithm>
#include <map>
#include <optional>

namespace taichi::lang {

class CacheLoopInvariantGlobalVars : public LoopInvariantDetector {
 public:
  using LoopInvariantDetector::visit;

  enum class CacheStatus {
    None = 0,
    Read = 1,
    Write = 2,
    ReadWrite = 3,
  };

  typedef std::unordered_map<Stmt *, std::pair<CacheStatus, AllocaStmt *>>
      CacheMap;
  std::vector<CacheMap> cached_maps;

  DelayedIRModifier modifier;
  std::unordered_map<const SNode *, GlobalPtrStmt *> loop_unique_ptr_;
  std::unordered_map<std::vector<int>,
                     ExternalPtrStmt *,
                     hashing::Hasher<std::vector<int>>>
      loop_unique_arr_ptr_;
  std::unordered_set<MatrixPtrStmt *> loop_unique_matrix_ptr_;

  std::unordered_set<Stmt *> dynamic_indexed_ptrs_;

  OffloadedStmt *current_offloaded;

  // The global pointers accessed in a loop body, nested blocks included. The
  // value tells whether one of the accesses writes.
  std::unordered_map<Block *, std::unordered_map<Stmt *, bool>> loop_accesses_;
  // The deactivations in a loop body, nested blocks included.
  std::unordered_map<Block *, std::vector<Stmt *>> loop_deactivations_;
  // The variables given to external functions in a loop body, nested blocks
  // included. A function can read and write them, and a call keeps using the
  // global variable when loads and stores move to a local copy.
  std::unordered_map<Block *, std::vector<Stmt *>> loop_external_operands_;
  std::map<std::pair<Stmt *, Block *>, bool> has_overlapping_access_;

  explicit CacheLoopInvariantGlobalVars(const CompileConfig &config)
      : LoopInvariantDetector(config) {
  }

  void visit(OffloadedStmt *stmt) override {
    if (stmt->task_type == OffloadedTaskType::range_for ||
        stmt->task_type == OffloadedTaskType::mesh_for ||
        stmt->task_type == OffloadedTaskType::struct_for) {
      auto uniquely_accessed_pointers =
          irpass::analysis::gather_uniquely_accessed_pointers(stmt);
      loop_unique_ptr_ = std::move(std::get<0>(uniquely_accessed_pointers));
      loop_unique_arr_ptr_ = std::move(std::get<1>(uniquely_accessed_pointers));
      loop_unique_matrix_ptr_ =
          std::move(std::get<2>(uniquely_accessed_pointers));
    }
    current_offloaded = stmt;
    dynamic_indexed_ptrs_ =
        irpass::analysis::gather_dynamically_indexed_pointers(stmt);

    // We don't need to visit TLS/BLS prologues/epilogues.
    if (stmt->body) {
      if (stmt->task_type == OffloadedStmt::TaskType::range_for ||
          stmt->task_type == OffloadedTaskType::mesh_for ||
          stmt->task_type == OffloadedStmt::TaskType::struct_for)
        visit_loop(stmt->body.get());
      else
        stmt->body->accept(this);
    }
    current_offloaded = nullptr;
  }

  bool is_dynamically_indexed(Stmt *stmt) {
    // Handle GlobalPtrStmt
    Stmt *ptr_stmt = nullptr;
    if (stmt->is<GlobalPtrStmt>()) {
      ptr_stmt = stmt->as<GlobalPtrStmt>();
    } else if (stmt->is<MatrixPtrStmt>() &&
               stmt->as<MatrixPtrStmt>()->origin->is<GlobalPtrStmt>()) {
      ptr_stmt = stmt->as<MatrixPtrStmt>()->origin->as<GlobalPtrStmt>();
    } else if (stmt->is<ExternalPtrStmt>()) {
      ptr_stmt = stmt->as<ExternalPtrStmt>();
    } else if (stmt->is<MatrixPtrStmt>() &&
               stmt->as<MatrixPtrStmt>()->origin->is<ExternalPtrStmt>()) {
      ptr_stmt = stmt->as<MatrixPtrStmt>()->origin->as<ExternalPtrStmt>();
    }

    if (ptr_stmt && dynamic_indexed_ptrs_.count(ptr_stmt)) {
      return true;
    }

    return false;
  }

  bool is_offload_unique(Stmt *stmt) {
    if (current_offloaded->task_type == OffloadedTaskType::serial) {
      return true;
    }

    // Handle GlobalPtrStmt
    bool is_global_ptr_stmt = false;
    GlobalPtrStmt *global_ptr = nullptr;
    if (stmt->is<GlobalPtrStmt>()) {
      is_global_ptr_stmt = true;
      global_ptr = stmt->as<GlobalPtrStmt>();
    } else if (stmt->is<MatrixPtrStmt>() &&
               stmt->as<MatrixPtrStmt>()->origin->is<GlobalPtrStmt>()) {
      if (loop_unique_matrix_ptr_.find(stmt->as<MatrixPtrStmt>()) ==
          loop_unique_matrix_ptr_.end()) {
        return false;
      }

      is_global_ptr_stmt = true;
      global_ptr = stmt->as<MatrixPtrStmt>()->origin->as<GlobalPtrStmt>();
    }

    if (global_ptr) {
      auto snode = global_ptr->snode;
      if (loop_unique_ptr_[snode] == nullptr ||
          loop_unique_ptr_[snode]->indices.empty()) {
        // not uniquely accessed
        return false;
      }
      if (current_offloaded->mem_access_opt.has_flag(
              snode, SNodeAccessFlag::block_local) ||
          current_offloaded->mem_access_opt.has_flag(
              snode, SNodeAccessFlag::mesh_local)) {
        // BLS does not support write access yet so we keep atomic_adds.
        return false;
      }
      return true;
    }

    // Handle ExternalPtrStmt
    bool is_external_ptr_stmt = false;
    ExternalPtrStmt *dest_ptr = nullptr;
    if (stmt->is<ExternalPtrStmt>()) {
      is_external_ptr_stmt = true;
      dest_ptr = stmt->as<ExternalPtrStmt>();
    } else if (stmt->is<MatrixPtrStmt>() &&
               stmt->as<MatrixPtrStmt>()->origin->is<ExternalPtrStmt>()) {
      if (loop_unique_matrix_ptr_.find(stmt->as<MatrixPtrStmt>()) ==
          loop_unique_matrix_ptr_.end()) {
        return false;
      }

      is_external_ptr_stmt = true;
      dest_ptr = stmt->as<MatrixPtrStmt>()->origin->as<ExternalPtrStmt>();
    }

    if (is_external_ptr_stmt) {
      if (dest_ptr->indices.empty()) {
        return false;
      }
      ArgLoadStmt *arg_load_stmt = dest_ptr->base_ptr->as<ArgLoadStmt>();
      std::vector<int> arg_id = arg_load_stmt->arg_id;
      if (loop_unique_arr_ptr_[arg_id] == nullptr) {
        // Not loop unique
        return false;
      }
      return true;
      // TODO: Is BLS / Mem Access Opt a thing for any_arr?
    }
    return false;
  }

  void visit_loop(Block *body) override {
    cached_maps.emplace_back();
    LoopInvariantDetector::visit_loop(body);
    cached_maps.pop_back();
  }

  void add_writeback(AllocaStmt *alloca_stmt, Stmt *global_var, int depth) {
    auto final_value = std::make_unique<LocalLoadStmt>(alloca_stmt);
    auto global_store =
        std::make_unique<GlobalStoreStmt>(global_var, final_value.get());
    modifier.insert_after(get_loop_stmt(depth), std::move(global_store));
    modifier.insert_after(get_loop_stmt(depth), std::move(final_value));
  }

  void set_init_value(AllocaStmt *alloca_stmt, Stmt *global_var, int depth) {
    auto new_global_load = std::make_unique<GlobalLoadStmt>(global_var);
    auto local_store =
        std::make_unique<LocalStoreStmt>(alloca_stmt, new_global_load.get());
    modifier.insert_before(get_loop_stmt(depth), std::move(new_global_load));
    modifier.insert_before(get_loop_stmt(depth), std::move(local_store));
  }

  AllocaStmt *cache_global_to_local(Stmt *dest, CacheStatus status, int depth) {
    if (auto &[cached_status, alloca_stmt] = cached_maps[depth][dest];
        cached_status != CacheStatus::None) {
      // The global variable has already been cached.
      if (cached_status == CacheStatus::Read && status == CacheStatus::Write) {
        add_writeback(alloca_stmt, dest, depth);
        cached_status = CacheStatus::ReadWrite;
      }
      return alloca_stmt;
    }
    auto alloca_unique =
        std::make_unique<AllocaStmt>(dest->ret_type.ptr_removed());
    auto alloca_stmt = alloca_unique.get();
    modifier.insert_before(get_loop_stmt(depth), std::move(alloca_unique));
    set_init_value(alloca_stmt, dest, depth);
    if (status == CacheStatus::Write) {
      add_writeback(alloca_stmt, dest, depth);
    }
    cached_maps[depth][dest] = {status, alloca_stmt};
    return alloca_stmt;
  }

  const std::unordered_map<Stmt *, bool> &accesses_in(Block *loop) {
    auto [it, inserted] = loop_accesses_.try_emplace(loop);
    if (inserted) {
      auto &accesses = it->second;
      irpass::analysis::gather_statements(loop, [&](Stmt *stmt) {
        if (auto *load = stmt->cast<GlobalLoadStmt>()) {
          accesses[load->src] |= false;
        } else if (auto *store = stmt->cast<GlobalStoreStmt>()) {
          accesses[store->dest] |= true;
        } else if (auto *atomic = stmt->cast<AtomicOpStmt>()) {
          accesses[atomic->dest] |= true;
        } else if (auto *func_call = stmt->cast<FuncCallStmt>()) {
          for (auto *dest : func_call->get_store_destination()) {
            accesses[dest] |= true;
          }
          for (auto *src : func_call->get_load_pointers()) {
            accesses[src] |= false;
          }
        } else if (auto *call = stmt->cast<ExternalFuncCallStmt>()) {
          auto &operands = loop_external_operands_[loop];
          for (auto *operand : call->get_operands()) {
            if (operand && operand->ret_type.is_pointer()) {
              operands.push_back(operand);
            }
          }
        } else if (auto *op = stmt->cast<SNodeOpStmt>();
                   op && op->op_type == SNodeOpType::deactivate) {
          loop_deactivations_[loop].push_back(op);
        }
        return false;
      });
    }
    return it->second;
  }

  static bool may_overlap(Stmt *ptr1, Stmt *ptr2) {
    auto *element1 = ptr1->cast<MatrixPtrStmt>();
    auto *element2 = ptr2->cast<MatrixPtrStmt>();
    if ((element1 && !element1->component_snodes.empty()) ||
        (element2 && !element2->component_snodes.empty())) {
      // A component with a run-time index may be any of them.
      auto places1 = irpass::analysis::get_reached_places(ptr1);
      auto places2 = irpass::analysis::get_reached_places(ptr2);
      return std::find_first_of(places1.begin(), places1.end(),
                                places2.begin(),
                                places2.end()) != places1.end();
    }
    Stmt *base1 = element1 ? element1->origin : ptr1;
    Stmt *base2 = element2 ? element2->origin : ptr2;
    // Elements of two array arguments can be views of one buffer that start
    // at different components.
    const bool arrays_may_be_offset =
        (base1->is<ExternalPtrStmt>() || base2->is<ExternalPtrStmt>()) &&
        !irpass::analysis::same_array_argument(base1, base2);
    if (element1 && element2 && !arrays_may_be_offset &&
        base1->ret_type.ptr_removed()->is<TensorType>() &&
        base1->ret_type.ptr_removed() == base2->ret_type.ptr_removed()) {
      // Different components, both given by their index in the matrix.
      auto diff = irpass::analysis::value_diff_ptr_index(element1->offset,
                                                         element2->offset);
      if (diff.is_diff_certain && diff.diff_range != 0) {
        return false;
      }
    }
    return irpass::analysis::maybe_same_address(base1, base2);
  }

  // Whether |loop| accesses the memory of |ptr| through another pointer, for
  // example a whole matrix next to one component, and one of the two writes.
  // A local copy of |ptr| would miss the write or hide it. A deactivation of
  // the cell of |ptr| writes zero to it.
  bool has_overlapping_access(Stmt *ptr, Block *loop) {
    auto [it, inserted] =
        has_overlapping_access_.try_emplace(std::make_pair(ptr, loop), false);
    if (inserted) {
      auto &accesses = accesses_in(loop);
      for (auto *deactivation : loop_deactivations_[loop]) {
        if (irpass::analysis::may_deactivate(deactivation, ptr)) {
          it->second = true;
          return true;
        }
      }
      for (auto *operand : loop_external_operands_[loop]) {
        if (operand == ptr || may_overlap(ptr, operand)) {
          it->second = true;
          return true;
        }
      }
      auto own = accesses.find(ptr);
      const bool ptr_written = own != accesses.end() && own->second;
      for (auto &[other, other_written] : accesses) {
        if (other != ptr && (ptr_written || other_written) &&
            may_overlap(ptr, other)) {
          it->second = true;
          break;
        }
      }
    }
    return it->second;
  }

  std::optional<int> find_cache_depth_if_cacheable(Stmt *operand,
                                                   Block *current_scope) {
    if (is_dynamically_indexed(operand)) {
      return std::nullopt;
    }
    // A quantised place holds a stored value converted; a local copy would
    // hold it unconverted.
    if (contains_quant_type(operand->ret_type.ptr_removed())) {
      return std::nullopt;
    }
    if (!is_offload_unique(operand)) {
      return std::nullopt;
    }
    std::optional<int> depth;
    for (int n = loop_blocks.size() - 1; n > 0; n--) {
      if (is_operand_loop_invariant(operand, current_scope, n) &&
          !has_overlapping_access(operand, loop_blocks[n])) {
        depth = n;
      } else {
        break;
      }
    }
    return depth;
  }

  void visit(GlobalLoadStmt *stmt) override {
    if (auto depth = find_cache_depth_if_cacheable(stmt->src, stmt->parent)) {
      auto alloca_stmt =
          cache_global_to_local(stmt->src, CacheStatus::Read, depth.value());
      auto local_load = std::make_unique<LocalLoadStmt>(alloca_stmt);
      stmt->replace_usages_with(local_load.get());
      modifier.insert_before(stmt, std::move(local_load));
      modifier.erase(stmt);
    }
  }

  void visit(GlobalStoreStmt *stmt) override {
    if (auto depth = find_cache_depth_if_cacheable(stmt->dest, stmt->parent)) {
      auto alloca_stmt =
          cache_global_to_local(stmt->dest, CacheStatus::Write, depth.value());
      auto local_store =
          std::make_unique<LocalStoreStmt>(alloca_stmt, stmt->val);
      stmt->replace_usages_with(local_store.get());
      modifier.insert_before(stmt, std::move(local_store));
      modifier.erase(stmt);
    }
  }

  static bool run(IRNode *node, const CompileConfig &config) {
    bool modified = false;

    while (true) {
      CacheLoopInvariantGlobalVars eliminator(config);
      node->accept(&eliminator);
      if (eliminator.modifier.modify_ir())
        modified = true;
      else
        break;
    };

    return modified;
  }
};

namespace irpass {
bool cache_loop_invariant_global_vars(IRNode *root,
                                      const CompileConfig &config) {
  TI_AUTO_PROF;
  return CacheLoopInvariantGlobalVars::run(root, config);
}
}  // namespace irpass
}  // namespace taichi::lang
