// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/ir/control_flow_graph.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_set>

#include "taichi/common/exceptions.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/cfg_use_index.h"
#include "taichi/ir/statements.h"
#include "taichi/system/profiler.h"
#include "taichi/program/function.h"

namespace taichi::lang {

CFGNode::CFGNode(Block *block,
                 int begin_location,
                 int end_location,
                 bool is_parallel_executed,
                 CFGNode *prev_node_in_same_block)
    : block(block),
      begin_location(begin_location),
      end_location(end_location),
      is_parallel_executed(is_parallel_executed),
      prev_node_in_same_block(prev_node_in_same_block),
      next_node_in_same_block(nullptr) {
  if (prev_node_in_same_block != nullptr)
    prev_node_in_same_block->next_node_in_same_block = this;
  if (!empty()) {
    // For non-empty nodes, precompute |parent_blocks| to accelerate
    // get_store_forwarding_data().
    TI_ASSERT(begin_location >= 0);
    TI_ASSERT(block);
    auto parent_block = block;
    parent_blocks_.insert(parent_block);
    while (parent_block->parent_block()) {
      parent_block = parent_block->parent_block();
      parent_blocks_.insert(parent_block);
    }
  }
}

CFGNode::CFGNode() : CFGNode(nullptr, -1, -1, false, nullptr) {
}

void CFGNode::add_edge(CFGNode *from, CFGNode *to) {
  from->next.push_back(to);
  to->prev.push_back(from);
}

bool CFGNode::empty() const {
  return begin_location >= end_location;
}

std::size_t CFGNode::size() const {
  return end_location - begin_location;
}

void CFGNode::replace_uses(Stmt *from, Stmt *to) const {
  if (use_index)
    use_index->replace(from, to);
  else
    from->replace_usages_with(to);
}

void CFGNode::erase(int location) {
  TI_ASSERT(location >= begin_location && location < end_location);
  if (use_index)
    use_index->retired(block->statements[location].get());
  block->erase(location);
  end_location--;
  for (auto node = next_node_in_same_block; node != nullptr;
       node = node->next_node_in_same_block) {
    node->begin_location--;
    node->end_location--;
  }
}

void CFGNode::insert(std::unique_ptr<Stmt> &&new_stmt, int location) {
  TI_ASSERT(location >= begin_location && location <= end_location);
  auto *inserted = block->insert(std::move(new_stmt), location);
  if (use_index)
    use_index->inserted(inserted);
  end_location++;
  for (auto node = next_node_in_same_block; node != nullptr;
       node = node->next_node_in_same_block) {
    node->begin_location++;
    node->end_location++;
  }
}

void CFGNode::replace_with(int location,
                           std::unique_ptr<Stmt> &&new_stmt,
                           bool replace_usages) const {
  TI_ASSERT(location >= begin_location && location < end_location);
  auto *old = block->statements[location].get();
  if (replace_usages)
    replace_uses(old, new_stmt.get());
  block->replace_with(old, std::move(new_stmt), false);
  if (use_index) {
    use_index->retired(old);
    use_index->inserted(block->statements[location].get());
  }
}

bool CFGNode::contain_variable(const std::unordered_set<Stmt *> &var_set,
                               Stmt *var) {
  if (var->is<AllocaStmt>() || var->is<AdStackAllocaStmt>()) {
    return var_set.find(var) != var_set.end();
  } else {
    // TODO: How to optimize this?
    if (var_set.find(var) != var_set.end())
      return true;
    return std::any_of(var_set.begin(), var_set.end(), [&](Stmt *set_var) {
      return irpass::analysis::definitely_same_address(var, set_var);
    });
  }
}

bool CFGNode::contain_variable(
    const std::unordered_map<Stmt *, CFGNode::UseDefineStatus> &var_set,
    Stmt *var) {
  if (var->is<AllocaStmt>() || var->is<AdStackAllocaStmt>()) {
    if (var_set.find(var) != var_set.end()) {
      return var_set.at(var) != CFGNode::UseDefineStatus::PARTIAL;
    }
    return false;
  } else {
    // TODO: How to optimize this?
    if (var_set.find(var) != var_set.end()) {
      return var_set.at(var) != CFGNode::UseDefineStatus::PARTIAL;
    }
    return std::any_of(
        var_set.begin(), var_set.end(), [&](const auto &set_var) {
          if (irpass::analysis::definitely_same_address(var, set_var.first)) {
            return set_var.second != CFGNode::UseDefineStatus::PARTIAL;
          }
          return false;
        });
  }
}

bool CFGNode::may_contain_variable(
    const std::unordered_map<Stmt *, CFGNode::UseDefineStatus> &var_set,
    Stmt *var) {
  if (var->is<AllocaStmt>() || var->is<AdStackAllocaStmt>()) {
    return var_set.find(var) != var_set.end();
  } else {
    // TODO: How to optimize this?
    if (var_set.find(var) != var_set.end())
      return true;
    return std::any_of(
        var_set.begin(), var_set.end(), [&](const auto &set_var) {
          return irpass::analysis::maybe_same_address(var, set_var.first);
        });
  }
}

bool CFGNode::may_contain_variable(const std::unordered_set<Stmt *> &var_set,
                                   Stmt *var) {
  if (var->is<AllocaStmt>() || var->is<AdStackAllocaStmt>()) {
    return var_set.find(var) != var_set.end();
  } else {
    // TODO: How to optimize this?
    if (var_set.find(var) != var_set.end())
      return true;
    return std::any_of(var_set.begin(), var_set.end(), [&](Stmt *set_var) {
      return irpass::analysis::maybe_same_address(var, set_var);
    });
  }
}

bool CFGNode::reach_kill_variable(Stmt *var) const {
  // Does this node (definitely) kill a definition of var?
  return contain_variable(reach_kill, var);
}

namespace {

// Store-forwarding audit, a diagnostic. TI_NW_FWD_AUDIT is read once per
// process. Unset, empty or "0": off, and the pass does no extra work.
// "1": one line per affected access on stderr. Any other value: the path of
// a file the lines are appended to (one write per line, so that several
// processes can share it).
//
// A line is written when the rule used by Taichi 1.7.4 would have replaced
// the access with a stored value but the current rule does not, because a
// store that may write the same address lies between the definition and the
// access. For a load that means the old code returned a value that may be
// stale; for a store it means the old code deleted it as identical to the
// value already in memory.
struct FwdAuditConfig {
  bool enabled{false};
  std::string path;  // empty: stderr
};

const FwdAuditConfig &fwd_audit_config() {
  static const FwdAuditConfig config = [] {
    FwdAuditConfig c;
    const char *env = std::getenv("TI_NW_FWD_AUDIT");
    if (env == nullptr || env[0] == '\0' || std::string(env) == "0") {
      return c;
    }
    c.enabled = true;
    if (std::string(env) != "1") {
      c.path = env;
    }
    return c;
  }();
  return config;
}

std::string fwd_audit_kernel_name(Stmt *stmt) {
  // Stmt::get_callable() warns when there is no kernel; IR built directly
  // (C++ tests) has none, so walk the parents here.
  Block *block = stmt->parent;
  while (block != nullptr) {
    if (block->parent_callable() != nullptr) {
      return block->parent_callable()->get_name();
    }
    if (block->parent_stmt() == nullptr) {
      break;
    }
    block = block->parent_stmt()->parent;
  }
  return "<no kernel>";
}

std::string fwd_audit_pointer_name(Stmt *ptr) {
  if (auto global_ptr = ptr->cast<GlobalPtrStmt>()) {
    return fmt::format("field {}",
                       global_ptr->snode->get_node_type_name_hinted());
  }
  if (auto matrix_ptr = ptr->cast<MatrixPtrStmt>()) {
    return "element of " + fwd_audit_pointer_name(matrix_ptr->origin);
  }
  if (auto external_ptr = ptr->cast<ExternalPtrStmt>()) {
    return fmt::format("ndarray {}", external_ptr->base_ptr->name());
  }
  return fmt::format("{} {}", ptr->type_hint(), ptr->name());
}

void fwd_audit_report(Stmt *access,
                      Stmt *var,
                      Stmt *old_value,
                      Stmt *store_in_between) {
  static std::mutex mutex;
  const auto &config = fwd_audit_config();
  const bool is_load =
      access->is<GlobalLoadStmt>() || access->is<LocalLoadStmt>();
  const std::string line = fmt::format(
      "[TI_NW_FWD_AUDIT] kernel={} access={} {} pointer={} ({}) "
      "old_value={} new=kept, store {} may write the same address\n",
      fwd_audit_kernel_name(access), is_load ? "load" : "store", access->name(),
      var->name(), fwd_audit_pointer_name(var), old_value->name(),
      store_in_between->name());
  std::lock_guard<std::mutex> lock(mutex);
  if (config.path.empty()) {
    std::fputs(line.c_str(), stderr);
    std::fflush(stderr);
    return;
  }
  if (std::FILE *file = std::fopen(config.path.c_str(), "a")) {
    std::fputs(line.c_str(), file);
    std::fclose(file);
  }
}

bool is_deactivation(Stmt *stmt) {
  auto *op = stmt->cast<SNodeOpStmt>();
  return op && op->op_type == SNodeOpType::deactivate;
}

// Whether |stmt| stores to a quantised place. The data is converted before it
// is stored, so the place need not hold the data afterwards.
bool stores_quant(Stmt *stmt) {
  for (auto *dest : irpass::analysis::get_store_destination(stmt)) {
    if (is_quant(dest->ret_type.ptr_removed())) {
      return true;
    }
  }
  return false;
}

}  // namespace

// Returns the value that the access at |position| (a load from |var|, or a
// store to it) can take instead of reading memory, or nullptr. The value is
// returned only if every store that may have written var's address last,
// before |position|, stored that same value.
Stmt *CFGNode::get_store_forwarding_data(Stmt *var,
                                         int position,
                                         const StoresBefore &stores) const {
  // [Intra-node search]
  // Find the closest store before |position| in this node whose address is
  // definitely var's.
  int last_def_index = -1;
  for (int s = (int)stores.list.size() - 1; s >= 0; s--) {
    Stmt *store_stmt = stores.list[s];
    // store_ptr: prev-store dest_addr
    for (auto store_ptr : irpass::analysis::get_store_destination(store_stmt)) {
      // Exclude `store_ptr` as a potential store destination due to mixed
      // semantics of store statements for quant types. The store operation
      // involves implicit casting before storing, which may result in a loss of
      // precision. For example:
      //   <i32> $3 = const 233333
      //   <*qi4> $4 = global ptr [S3place<qi4><bit>], index [$1] activate=false
      //   $5 : global store [$4 <- $3]
      //   <i32> $6 = global load $4
      // The store cannot be forwarded because $3 is first casted to a qi4 and
      // then stored into $4. Since 233333 won't fit into a qi4, the store leads
      // to truncation, resulting in a different value stored in $4 compared to
      // $3.
      // TODO: Still forward the store if the value can be statically proven to
      // fit into the quant type.
      if (!is_quant(store_ptr->ret_type.ptr_removed()) &&
          irpass::analysis::definitely_same_address(var, store_ptr)) {
        last_def_index = s;
        break;
      }

      // Special case:
      // $1 = store $0, MatrixInitStmt(...)
      // ...
      // $2 = matrix ptr $0, offset
      // $3 = load $2
      // We can forward MatrixInitStmt->values[offset] to $3
      if (var->is<MatrixPtrStmt>() &&
          var->as<MatrixPtrStmt>()->offset->is<ConstStmt>()) {
        auto var_origin = var->as<MatrixPtrStmt>()->origin;
        // Check for same origin address
        if (irpass::analysis::definitely_same_address(var_origin, store_ptr)) {
          // Check for MatrixInitStmt
          Stmt *store_data = irpass::analysis::get_store_data(store_stmt);
          // Stores whose value is not an IR statement (native tensor
          // operations, bitcode calls) have no store data.
          if (store_data != nullptr && store_data->is<MatrixInitStmt>()) {
            last_def_index = s;
            break;
          }
        }
      }
    }
    if (last_def_index != -1) {
      break;
    }
  }

  // Check if store_stmt will ever influence the value of var
  auto may_contain_address = [&](Stmt *store_stmt, Stmt *var) {
    if (irpass::analysis::may_deactivate(store_stmt, var)) {
      return true;
    }
    for (auto store_ptr : irpass::analysis::get_store_destination(store_stmt)) {
      if (var->is<MatrixPtrStmt>() && !store_ptr->is<MatrixPtrStmt>()) {
        // check for aliased address with var
        if (irpass::analysis::maybe_same_address(
                var->as<MatrixPtrStmt>()->origin, store_ptr)) {
          return true;
        }
      }

      if (!var->is<MatrixPtrStmt>() && store_ptr->is<MatrixPtrStmt>()) {
        // check for aliased address with store_ptr
        if (irpass::analysis::maybe_same_address(
                store_ptr->as<MatrixPtrStmt>()->origin, var)) {
          return true;
        }
      }

      if (irpass::analysis::maybe_same_address(var, store_ptr)) {
        return true;
      }
    }
    return false;
  };

  // A statement that may have stored a value other than |result| to var's
  // address. A store to a quantised place stores its data converted.
  auto may_overwrite = [&](Stmt *result, Stmt *stmt) {
    return may_contain_address(stmt, var) &&
           (stores_quant(stmt) ||
            !irpass::analysis::same_value(
                result, irpass::analysis::get_store_data(stmt)));
  };

  // A local scalar variable has no other name, so only a store to the
  // variable itself, which the intra-node search finds, can change it.
  const bool is_tensor_involved = var->ret_type.ptr_removed()->is<TensorType>();
  const bool check_aliases = !(var->is<AllocaStmt>() && !is_tensor_involved);

  if (last_def_index != -1) {
    // result: the value to store
    Stmt *result =
        irpass::analysis::get_store_data(stores.list[last_def_index]);
    if (check_aliases) {
      // In between the store stmt and current stmt,
      // if there's a third-stmt that "may" have stored a "different value" to
      // the "same dest_addr", then we can't forward the stored data.
      for (int s = last_def_index + 1; s < (int)stores.list.size(); s++) {
        if (may_overwrite(result, stores.list[s])) {
          return nullptr;
        }
      }
    }
    return result;
  }

  // [Cross-node search]
  // No store in this node before |position| definitely writes var's address,
  // so the value comes either from a store in this node that may write it
  // or from the definitions reaching the node.
  Stmt *result = nullptr;
  bool result_visible = false;
  auto visible = [&](Stmt *stmt) {
    // Check if |stmt| is before |position| here.
    if (stmt->parent == block) {
      return stmt->parent->locate(stmt) < position;
    }
    // |parent_blocks| is precomputed in the constructor of CFGNode.
    // TODO: What if |stmt| appears in an ancestor of |block| but after
    //  |position|?
    return parent_blocks_.find(stmt->parent) != parent_blocks_.end();
  };
  /**
   * |stmt| is a definition in the UD-chain of |var|. Update |result| with
   * |stmt|. If either the stored data of |stmt| is not forwardable or the
   * stored data of |stmt| is not definitely the same as other definitions of
   * |var|, return false to show that there is no store-to-load forwardable
   * data.
   */
  auto update_result = [&](Stmt *stmt) {
    auto data = irpass::analysis::get_store_data(stmt);
    // A deactivation has no data. A quantised place holds the data of its
    // store converted, as in the intra-node search.
    if (!data || stores_quant(stmt)) {  // not forwardable
      return false;                     // return nullptr
    }
    if (!result) {
      result = data;
      result_visible = visible(data);
      return true;  // continue the following loops
    }
    if (!irpass::analysis::same_value(result, data)) {
      // check the special case of alloca (initialized to 0)
      if (!(result->is<AllocaStmt>() && data->is<ConstStmt>() &&
            data->as<ConstStmt>()->val.equal_value(0))) {
        return false;  // return nullptr
      }
    }
    if (!result_visible && visible(data)) {
      // pick the visible one for store-to-load forwarding
      result = data;
      result_visible = true;
    }
    return true;  // continue the following loops
  };

  // Definitions reaching the start of this node.
  for (auto stmt : reach_in) {
    // var == stmt is for the case that a global ptr is never stored.
    // In this case, stmt is from nodes[start_node]->reach_gen.
    if (var == stmt || may_contain_address(stmt, var)) {
      if (!update_result(stmt))
        return nullptr;
    }
  }

  // Stores of this node that survive to its end (reach_gen) and lie before
  // |position|: those in |stores|, and those this pass has already erased.
  // An erased store can no longer be located, and when it is the last one
  // visited here, nothing is forwarded.
  Stmt *last_gen_def = nullptr;
  for (auto stmt : reach_gen) {
    if (may_contain_address(stmt, var) &&
        (stmt->erased || stores.set.count(stmt) > 0)) {
      if (!update_result(stmt))
        return nullptr;
      last_gen_def = stmt;
    }
  }
  if (!result) {
    // The UD-chain is empty.
    auto offending_load = block->statements[position].get();
    ErrorEmitter(
        TaichiIrWarning(), offending_load,
        fmt::format("Loading variable {} before anything is stored to it.",
                    var->id));
    return nullptr;
  }
  if (!result_visible) {
    // The data is store-to-load forwardable but not visible at the place we
    // are going to forward. We cannot forward it in this case.
    return nullptr;
  }
  if (last_gen_def != nullptr && last_gen_def->erased) {
    return nullptr;
  }

  if (check_aliases) {
    // Without a surviving definition in this node, the statements of the
    // block before this node are checked as well. That is stricter than
    // needed, since their stores are covered by reach_in.
    if (last_gen_def == nullptr) {
      for (int i = 0; i < begin_location; i++) {
        if (may_overwrite(result, block->statements[i].get())) {
          return nullptr;
        }
      }
    }
    // Every store of this node before |position| that may write var's
    // address must store |result|, including stores that a later store in
    // this node overwrites. Those are missing from reach_gen, which describes
    // the end of the node, but they can still be the last write to var's
    // address when the load runs.
    for (Stmt *store_stmt : stores.list) {
      if (may_overwrite(result, store_stmt)) {
        if (fwd_audit_config().enabled) {
          // Taichi 1.7.4 checked only the statements from the last surviving
          // definition visited above up to |position|; without one, it
          // checked the whole block before |position|, as done here.
          bool old_rule_rejects = last_gen_def == nullptr;
          for (int i = old_rule_rejects ? position
                                        : block->locate(last_gen_def);
               i < position; i++) {
            if (may_overwrite(result, block->statements[i].get())) {
              old_rule_rejects = true;
              break;
            }
          }
          if (!old_rule_rejects) {
            fwd_audit_report(block->statements[position].get(), var, result,
                             store_stmt);
          }
        }
        return nullptr;
      }
    }
  }

  return result;
}

namespace {

// Whether the iterations of |loop| run one after the other. The loops at the
// top level of a kernel run in parallel, as offloaded tasks later.
bool is_serial_loop(Stmt *loop) {
  if (loop->is<WhileStmt>()) {
    return true;
  }
  auto *range_for = loop->cast<RangeForStmt>();
  if (!range_for) {
    return false;
  }
  Block *block = loop->parent;
  const bool at_top_level_of_a_kernel =
      block->parent_stmt() == nullptr &&
      dynamic_cast<Function *>(block->parent_callable()) == nullptr;
  return range_for->strictly_serialized || !at_top_level_of_a_kernel;
}

bool is_in_serial_loop(Stmt *stmt) {
  for (Block *block = stmt->parent; block != nullptr;) {
    Stmt *parent = block->parent_stmt();
    if (parent == nullptr) {
      return false;
    }
    if (is_serial_loop(parent)) {
      return true;
    }
    block = parent->parent;
  }
  return false;
}

// Whether |stmt| can have another value in another iteration of a serial loop.
// |known| holds the answers found so far.
bool varies_in_a_serial_loop(Stmt *stmt,
                             std::unordered_map<Stmt *, bool> &known) {
  if (stmt->is<ConstStmt>() || stmt->is<AllocaStmt>() ||
      stmt->is<AdStackAllocaStmt>() || stmt->is<ArgLoadStmt>()) {
    return false;
  }
  if (auto it = known.find(stmt); it != known.end()) {
    return it->second;
  }
  bool varies;
  if (auto *index = stmt->cast<LoopIndexStmt>()) {
    varies = is_serial_loop(index->loop);
  } else if (!is_in_serial_loop(stmt)) {
    varies = false;
  } else if (stmt->is<UnaryOpStmt>() || stmt->is<BinaryOpStmt>() ||
             stmt->is<TernaryOpStmt>() || stmt->is<MatrixInitStmt>() ||
             stmt->is<GlobalPtrStmt>() || stmt->is<MatrixOfGlobalPtrStmt>() ||
             stmt->is<MatrixPtrStmt>() || stmt->is<MatrixOfMatrixPtrStmt>() ||
             stmt->is<ExternalPtrStmt>() || stmt->is<GlobalTemporaryStmt>() ||
             stmt->is<ThreadLocalPtrStmt>() || stmt->is<BlockLocalPtrStmt>()) {
    // These have the same value for the same operands.
    varies = false;
    for (int i = 0; i < stmt->num_operands() && !varies; i++) {
      Stmt *op = stmt->operand(i);
      varies = op != nullptr && varies_in_a_serial_loop(op, known);
    }
  } else {
    varies = true;
  }
  known[stmt] = varies;
  return varies;
}

// Removes the addresses that are other places in other iterations. A store to
// x[i] in this iteration says nothing about x[i] of the one before or after
// it, although the statement of the address is the same. The alias analysis
// also compares addresses as of one iteration (x[i] and x[i + 1] differ). That
// is harmless as long as the address itself stays among the definitions and
// loads: a changing address must not be removed from them.
void keep_fixed_addresses(std::unordered_set<Stmt *> &addresses) {
  std::unordered_map<Stmt *, bool> known;
  for (auto it = addresses.begin(); it != addresses.end();) {
    it = varies_in_a_serial_loop(*it, known) ? addresses.erase(it)
                                             : std::next(it);
  }
}

}  // namespace

void CFGNode::reaching_definition_analysis(bool after_lower_access) {
  // Calculate |reach_gen| and |reach_kill|.
  reach_gen.clear();
  reach_kill.clear();
  for (int i = end_location - 1; i >= begin_location; i--) {
    // loop in reversed order
    auto stmt = block->statements[i].get();
    auto data_source_ptrs = irpass::analysis::get_store_destination(stmt);
    for (auto data_source_ptr : data_source_ptrs) {
      // stmt provides a data source
      if (after_lower_access &&
          !((data_source_ptr->is<MatrixPtrStmt>() &&
             data_source_ptr->as<MatrixPtrStmt>()->origin->is<AllocaStmt>()) ||
            (data_source_ptr->is<MatrixPtrStmt>() &&
             data_source_ptr->as<MatrixPtrStmt>()
                 ->origin->is<MatrixPtrStmt>()) ||
            data_source_ptr->is<AllocaStmt>())) {
        // After lower_access, we only analyze local variables.
        continue;
      }
      if (!reach_kill_variable(data_source_ptr)) {
        reach_gen.insert(stmt);
        reach_kill.insert(data_source_ptr);
      }
    }
    // A deactivation sets the places of a cell to zero. Which cell is not
    // known, so it reaches on as a definition without data and kills nothing.
    if (!after_lower_access && is_deactivation(stmt)) {
      reach_gen.insert(stmt);
    }
  }
  // Within the node the addresses are of one iteration. From here on
  // |reach_kill| is applied to definitions of other nodes, which can be of
  // another iteration.
  keep_fixed_addresses(reach_kill);
}

bool CFGNode::store_to_load_forwarding(bool after_lower_access,
                                       bool autodiff_enabled) {
  // Contains two separate parts:
  // 1. Store-to-load Forwarding: for each load stmt, find the closest previous
  // store stmt
  //        that stores to the same address as the load stmt, then replace
  //        load with the "val".
  // 2. Identical Store Elimination: for each store stmt, find the closest
  // previous store stmt
  //        that stores to the same address as the store stmt. If the "val"s
  //        are the same, then remove the store stmt.
  bool modified = false;
  // The stores of this node before statement i. A store is added when the
  // walk moves past it, unless it was erased.
  StoresBefore stores;
  Stmt *pending_store = nullptr;
  for (int i = begin_location; i < end_location; i++) {
    if (pending_store != nullptr) {
      if (!pending_store->erased) {
        stores.list.push_back(pending_store);
        stores.set.insert(pending_store);
      }
      pending_store = nullptr;
    }
    // Store-to-load forwarding
    auto stmt = block->statements[i].get();
    if (irpass::analysis::get_store_destination(stmt).size() > 0 ||
        is_deactivation(stmt)) {
      pending_store = stmt;
    }

    // result: the value to be store/load
    Stmt *result = nullptr;

    // [get_store_forwarding_data] find the store stmt that:
    // 1. stores to the same address and as the load stmt
    // 2. (one value at a time) closest to the load stmt but before the load
    // stmt
    Stmt *load_src = nullptr;
    if (auto local_load = stmt->cast<LocalLoadStmt>()) {
      result = get_store_forwarding_data(local_load->src, i, stores);
      load_src = local_load->src;
    } else if (auto global_load = stmt->cast<GlobalLoadStmt>()) {
      if (!after_lower_access && !autodiff_enabled) {
        result = get_store_forwarding_data(global_load->src, i, stores);
        load_src = global_load->src;
      }
    }

    // [Apply Load-Store-Forwarding]
    // replace load stmt with the value-"result"
    if (result) {
      // Forward the stored data |result|.
      if (result->is<AllocaStmt>()) {
        // TensorType does not apply to this special case
        if (result->ret_type.ptr_removed()->is<TensorType>())
          continue;

        // special case of alloca (initialized to 0)
        auto zero = Stmt::make<ConstStmt>(
            TypedConstant(result->ret_type.ptr_removed(), 0));
        replace_with(i, std::move(zero), true);
      } else {
        if (result->ret_type.ptr_removed()->is<TensorType>() &&
            !stmt->ret_type->is<TensorType>()) {
          TI_ASSERT(load_src->is<MatrixPtrStmt>() &&
                    load_src->as<MatrixPtrStmt>()->offset->is<ConstStmt>());
          TI_ASSERT(result->is<MatrixInitStmt>());

          int offset = load_src->as<MatrixPtrStmt>()
                           ->offset->as<ConstStmt>()
                           ->val.val_int32();

          result = result->as<MatrixInitStmt>()->values[offset];
        }

        replace_uses(stmt, result);
        erase(i);  // This causes end_location--
        i--;       // to cancel i++ in the for loop
        modified = true;
      }
      continue;
    }

    // [Identical store elimination]
    // find the store stmt that:
    // 1. stores to the same address as the current store stmt
    // 2. has the same store value as the current store stmt
    // 3. (one value at a time) closest to the current store stmt but before the
    // current store stmt then erase the current store stmt
    if (auto local_store = stmt->cast<LocalStoreStmt>()) {
      result = get_store_forwarding_data(local_store->dest, i, stores);
      if (result && result->is<AllocaStmt>() && !autodiff_enabled) {
        // TensorType does not apply to this special case
        if (result->ret_type.ptr_removed()->is<TensorType>()) {
          continue;
        }

        // special case of alloca (initialized to 0)
        if (auto stored_data = local_store->val->cast<ConstStmt>()) {
          if (stored_data->val.equal_value(0)) {
            erase(i);  // This causes end_location--
            i--;       // to cancel i++ in the for loop
            modified = true;
          }
        }
      } else {
        // not alloca
        if (irpass::analysis::same_value(result, local_store->val)) {
          erase(i);  // This causes end_location--
          i--;       // to cancel i++ in the for loop
          modified = true;
        }
      }
    } else if (auto global_store = stmt->cast<GlobalStoreStmt>()) {
      if (!after_lower_access) {
        result = get_store_forwarding_data(global_store->dest, i, stores);
        if (irpass::analysis::same_value(result, global_store->val)) {
          erase(i);  // This causes end_location--
          i--;       // to cancel i++ in the for loop
          modified = true;
        }
      }
    }
  }
  return modified;
}

void CFGNode::gather_loaded_snodes(std::unordered_set<SNode *> &snodes) const {
  // Gather the SNodes which this CFGNode loads.
  // Requires reaching definition analysis.
  std::unordered_set<Stmt *> killed_in_this_node;
  for (int i = begin_location; i < end_location; i++) {
    auto stmt = block->statements[i].get();
    auto load_ptrs = irpass::analysis::get_load_pointers(stmt);
    for (auto &load_ptr : load_ptrs) {
      if (auto global_ptr = load_ptr->cast<GlobalPtrStmt>()) {
        // Avoid computing the UD-chain if every SNode in this global ptr
        // are already loaded because it can be time-consuming.
        auto snode = global_ptr->snode;
        if (snodes.count(snode) > 0) {
          continue;
        }
        if (reach_in.find(global_ptr) != reach_in.end() &&
            !contain_variable(killed_in_this_node, global_ptr)) {
          // The UD-chain contains the value before this offloaded task.
          snodes.insert(snode);
        }
      }
    }
    auto store_ptrs = irpass::analysis::get_store_destination(stmt);
    for (auto &store_ptr : store_ptrs) {
      if (store_ptr->is<GlobalPtrStmt>()) {
        killed_in_this_node.insert(store_ptr);
      }
    }
  }
}

void CFGNode::live_variable_analysis(bool after_lower_access) {
  live_gen.clear();
  live_kill.clear();
  for (int i = begin_location; i < end_location; i++) {
    auto stmt = block->statements[i].get();

    // If stmt is a MatrixPtrStmt, the load only partially uses the original
    // address. Since MatrixPtrStmt relies on the original address, we need to
    // gen the aliased orginal address as well.
    auto load_ptrs =
        irpass::analysis::get_load_pointers(stmt, true /*get_alias*/);
    for (auto &load_ptr : load_ptrs) {
      if (!after_lower_access ||
          (load_ptr->is<MatrixPtrStmt>() &&
           load_ptr->as<MatrixPtrStmt>()->origin->is<AllocaStmt>()) ||
          (load_ptr->is<MatrixPtrStmt>() &&
           load_ptr->as<MatrixPtrStmt>()->origin->is<MatrixPtrStmt>()) ||
          (load_ptr->is<AllocaStmt>() || load_ptr->is<AdStackAllocaStmt>())) {
        // After lower_access, we only analyze local variables and stacks.
        if (!contain_variable(live_kill, load_ptr)) {
          live_gen.insert(load_ptr);
        }
      }
    }

    // If stmt is a MatrixPtrStmt, the store only partially defines the original
    // address. So it's not safe to fully kill the aliased original address
    // here.
    if (stmt->is<FuncCallStmt>()) {
      // The function may store to its destinations or not, so an earlier store
      // to them can still be read.
      continue;
    }
    auto store_ptrs = irpass::analysis::get_store_destination(stmt);
    // TODO: Consider AD-stacks in get_store_destination instead of here
    //  for store-to-load forwarding on AD-stacks
    // TODO: SNode deactivation is also a definite store
    if (auto stack_pop = stmt->cast<AdStackPopStmt>()) {
      store_ptrs = std::vector<Stmt *>(1, stack_pop->stack);
    } else if (auto stack_push = stmt->cast<AdStackPushStmt>()) {
      store_ptrs = std::vector<Stmt *>(1, stack_push->stack);
    } else if (auto stack_acc_adj = stmt->cast<AdStackAccAdjointStmt>()) {
      store_ptrs = std::vector<Stmt *>(1, stack_acc_adj->stack);
    }
    for (auto store_ptr : store_ptrs) {
      if (!after_lower_access ||
          (store_ptr->is<MatrixPtrStmt>() &&
           store_ptr->as<MatrixPtrStmt>()->origin->is<AllocaStmt>()) ||
          (store_ptr->is<MatrixPtrStmt>() &&
           store_ptr->as<MatrixPtrStmt>()->origin->is<MatrixPtrStmt>()) ||
          (store_ptr->is<AllocaStmt>() || store_ptr->is<AdStackAllocaStmt>())) {
        // After lower_access, we only analyze local variables and stacks.
        live_kill.insert(store_ptr);
      }
    }
  }
  // From here on |live_kill| is applied to loads of other nodes, which can be
  // of another iteration.
  keep_fixed_addresses(live_kill);
}

static void recursive_update_aliased_elements(
    const std::unordered_map<Stmt *, std::vector<Stmt *>>
        &tensor_to_matrix_ptrs_map,
    std::unordered_map<Stmt *, CFGNode::UseDefineStatus> &container,
    Stmt *key,
    bool to_erase) {
  if (tensor_to_matrix_ptrs_map.find(key) != tensor_to_matrix_ptrs_map.end()) {
    const auto &elements_address = tensor_to_matrix_ptrs_map.at(key);
    // Update aliased MatrixPtrStmt for TensorType<>*
    for (const auto &element_address : elements_address) {
      if (to_erase) {
        if (container.find(element_address) != container.end()) {
          container.erase(element_address);
        }
      } else {
        container[element_address] = CFGNode::UseDefineStatus::NONE;
        if (element_address->ret_type.ptr_removed()->is<TensorType>()) {
          container[element_address] = CFGNode::UseDefineStatus::FULL;
        }
      }

      // Recursively update aliased addresses
      recursive_update_aliased_elements(tensor_to_matrix_ptrs_map, container,
                                        element_address, to_erase);
    }
  }
}

static void recursive_update_aliased_parent(
    const std::unordered_map<Stmt *, Stmt *> &matrix_ptr_to_tensor_map,
    std::unordered_map<Stmt *, CFGNode::UseDefineStatus> &container,
    Stmt *key,
    bool to_erase) {
  if (matrix_ptr_to_tensor_map.find(key) != matrix_ptr_to_tensor_map.end()) {
    const auto &tensor_address = matrix_ptr_to_tensor_map.at(key);
    // no matter to_erase or not, the tensor_address is only partially defined
    // or used
    if (to_erase) {
      if (container.find(tensor_address) != container.end()) {
        container[tensor_address] = CFGNode::UseDefineStatus::PARTIAL;
      }
    } else {
      container[tensor_address] = CFGNode::UseDefineStatus::PARTIAL;
    }

    // Recursively update aliased addresses
    recursive_update_aliased_parent(matrix_ptr_to_tensor_map, container,
                                    tensor_address, to_erase);
  }
}

static void update_aliased_stmts(
    const std::unordered_map<Stmt *, std::vector<Stmt *>>
        &tensor_to_matrix_ptrs_map,
    const std::unordered_map<Stmt *, Stmt *> &matrix_ptr_to_tensor_map,
    std::unordered_map<Stmt *, CFGNode::UseDefineStatus> &container,
    Stmt *key,
    bool to_erase) {
  // Update aliased MatrixPtrStmt for TensorType<>*
  recursive_update_aliased_elements(tensor_to_matrix_ptrs_map, container, key,
                                    to_erase);

  // Update aliased TensorType<>* for MatrixPtrStmt
  recursive_update_aliased_parent(matrix_ptr_to_tensor_map, container, key,
                                  to_erase);
}

// Insert or erase "key" to "container".
// In case where "key" being MatrixPtrStmt, we also update the aliased original
// address. In case where "key" is involved with TensorType, we also update the
// alised MatrixPtrStmt
//
// CFGNode::UseDefineStatus is used to mark whether a TensorType'd address
// is fully or partially modified.
static void update_container_with_alias(
    const std::unordered_map<Stmt *, std::vector<Stmt *>>
        &tensor_to_matrix_ptrs_map,
    const std::unordered_map<Stmt *, Stmt *> &matrix_ptr_to_tensor_map,
    std::unordered_map<Stmt *, CFGNode::UseDefineStatus> &container,
    Stmt *key,
    bool to_erase) {
  if (to_erase) {
    container.erase(key);
  } else if (key->ret_type.ptr_removed()->is<TensorType>()) {
    container[key] = CFGNode::UseDefineStatus::FULL;
  } else {
    container[key] = CFGNode::UseDefineStatus::NONE;
  }
  // Recursively update aliased addresses
  update_aliased_stmts(tensor_to_matrix_ptrs_map, matrix_ptr_to_tensor_map,
                       container, key, to_erase);
}

bool CFGNode::dead_store_elimination(bool after_lower_access) {
  bool modified = false;
  // Map a variable to its nearest load
  std::unordered_map<Stmt *, Stmt *> live_load_in_this_node;

  // For any stmt with TensorType'd address, the address can be either partially
  // or fully stored/loaded, which will eventually influence the
  // dead-store-elimination strategy
  //
  // Here we use CFGNode::UseDefineStatus to mark whether a TensorType'd address
  // is fully or partially modified.
  std::unordered_map<Stmt *, CFGNode::UseDefineStatus> live_in_this_node;
  std::unordered_map<Stmt *, CFGNode::UseDefineStatus> killed_in_this_node;

  // Search for aliased addresses
  // tensor_to_matrix_ptrs_map: map MatrixPtrStmt->origin to list of
  //   MatrixPtrStmts
  // matrix_ptr_to_tensor_map: map MatrixPtrStmt to
  //   MatrixPtrStmt->origin
  std::unordered_map<Stmt *, std::vector<Stmt *>> tensor_to_matrix_ptrs_map;
  std::unordered_map<Stmt *, Stmt *> matrix_ptr_to_tensor_map;
  // Only addresses into a tensor: the origin can also be the place of the first
  // component of a field, and then the address need not be a part of it.
  auto map_element_address = [&](Stmt *ptr) {
    while (ptr != nullptr && ptr->is<MatrixPtrStmt>() &&
           matrix_ptr_to_tensor_map.count(ptr) == 0) {
      auto origin = ptr->as<MatrixPtrStmt>()->origin;
      if (!origin->ret_type.ptr_removed()->is<TensorType>()) {
        return;
      }
      tensor_to_matrix_ptrs_map[origin].push_back(ptr);
      matrix_ptr_to_tensor_map[ptr] = origin;
      ptr = origin;
    }
  };
  for (int i = begin_location; i < end_location; i++) {
    auto stmt = block->statements[i].get();
    map_element_address(stmt);
    // The address of an element can come from an earlier node, for example from
    // before an if. An access through it is an access to the tensor as well.
    for (int j = 0; j < stmt->num_operands(); j++) {
      map_element_address(stmt->operand(j));
    }
  }

  // Reverse order traversal, starting from the last IR to the first IR
  for (int i = end_location - 1; i >= begin_location; i--) {
    auto stmt = block->statements[i].get();
    if (stmt->is<FuncCallStmt>()) {
      killed_in_this_node.clear();
      live_load_in_this_node.clear();
      // What the function reads is live before the call, also if a later node
      // overwrites it.
      for (auto *load_ptr : irpass::analysis::get_load_pointers(stmt)) {
        update_container_with_alias(tensor_to_matrix_ptrs_map,
                                    matrix_ptr_to_tensor_map, live_in_this_node,
                                    load_ptr, false);
      }
      continue;
    }
    if (is_deactivation(stmt)) {
      // A load of a place in the deactivated cell after this statement reads
      // zero, not what a load before it read.
      for (auto it = live_load_in_this_node.begin();
           it != live_load_in_this_node.end();) {
        if (irpass::analysis::may_deactivate(stmt, it->first)) {
          it = live_load_in_this_node.erase(it);
        } else {
          ++it;
        }
      }
      continue;
    }
    auto store_ptrs = irpass::analysis::get_store_destination(stmt);

    // TODO: Consider AD-stacks in get_store_destination instead of here
    //  for store-to-load forwarding on AD-stacks
    if (auto stack_pop = stmt->cast<AdStackPopStmt>()) {
      store_ptrs = std::vector<Stmt *>(1, stack_pop->stack);
    } else if (auto stack_push = stmt->cast<AdStackPushStmt>()) {
      store_ptrs = std::vector<Stmt *>(1, stack_push->stack);
    } else if (auto stack_acc_adj = stmt->cast<AdStackAccAdjointStmt>()) {
      store_ptrs = std::vector<Stmt *>(1, stack_acc_adj->stack);
    } else if (stmt->is<AdStackAllocaStmt>()) {
      store_ptrs = std::vector<Stmt *>(1, stmt);
    }

    if (store_ptrs.size() == 1) {
      // Dead store elimination
      auto store_ptr = *store_ptrs.begin();

      if (!after_lower_access ||
          (store_ptr->is<MatrixPtrStmt>() &&
           store_ptr->as<MatrixPtrStmt>()->origin->is<AllocaStmt>()) ||
          (store_ptr->is<MatrixPtrStmt>() &&
           store_ptr->as<MatrixPtrStmt>()->origin->is<MatrixPtrStmt>()) ||
          (store_ptr->is<AllocaStmt>() || store_ptr->is<AdStackAllocaStmt>())) {
        // !may_contain_variable(live_in_this_node, store_ptr): address is not
        //      loaded after this store
        // contain_variable(killed_in_this_node, store_ptr): address is already
        //      stored by another store stmt in this node (thus killed)
        // !may_contain_variable(live_out, store_ptr): address is not used
        //      in the next nodes
        bool is_used_in_next_nodes = false;
        for (auto ptr : irpass::analysis::include_aliased_stmts(store_ptr)) {
          is_used_in_next_nodes |= may_contain_variable(live_out, ptr);
        }

        bool is_killed_in_current_node =
            contain_variable(killed_in_this_node, store_ptr);
        bool is_dead = is_killed_in_current_node || !is_used_in_next_nodes;
        is_dead &= !may_contain_variable(live_in_this_node, store_ptr);
        if (!stmt->is<AllocaStmt>() && !stmt->is<AdStackAllocaStmt>() &&
            !stmt->is<ExternalFuncCallStmt>() && is_dead) {
          // If an address is neither used in this node, nor used in the next
          // nodes, then we can consider eliminating any stores to this address
          // (it's not used anyway). There's two different scenerios though:
          // 1. Any direct store stmt can be eliminated immediately (LocalStore,
          //    GlobalStore, AdStackPush, ...)
          // 2. AtomicStmt (load + store): remove the store part, thus
          //    converting the AtomicStmt into a LoadStmt
          if (!stmt->is<AtomicOpStmt>()) {
            // Eliminate the dead store.
            erase(i);
            modified = true;
            continue;
          }
          auto atomic = stmt->cast<AtomicOpStmt>();
          // Weaken the atomic operation to a load.
          if (atomic->dest->is<AllocaStmt>()) {
            auto local_load = Stmt::make<LocalLoadStmt>(atomic->dest);
            local_load->ret_type = atomic->ret_type;
            // Notice that we have a load here
            // (the return value of AtomicOpStmt).
            update_container_with_alias(tensor_to_matrix_ptrs_map,
                                        matrix_ptr_to_tensor_map,
                                        live_in_this_node, atomic->dest, false);
            update_container_with_alias(
                tensor_to_matrix_ptrs_map, matrix_ptr_to_tensor_map,
                killed_in_this_node, atomic->dest, true);
            live_load_in_this_node[atomic->dest] = local_load.get();

            replace_with(i, std::move(local_load), true);
            modified = true;
            continue;
          } else if (!is_parallel_executed ||
                     (atomic->dest->is<GlobalPtrStmt>() &&
                      atomic->dest->as<GlobalPtrStmt>()->snode->is_scalar())) {
            // If this node is parallel executed, we can't weaken a global
            // atomic operation to a global load.
            // TODO: we can weaken it if it's element-wise (i.e. never
            //  accessed by other threads).
            auto global_load = Stmt::make<GlobalLoadStmt>(atomic->dest);
            global_load->ret_type = atomic->ret_type;
            // Notice that we have a load here
            // (the return value of AtomicOpStmt).
            update_container_with_alias(tensor_to_matrix_ptrs_map,
                                        matrix_ptr_to_tensor_map,
                                        live_in_this_node, atomic->dest, false);
            update_container_with_alias(
                tensor_to_matrix_ptrs_map, matrix_ptr_to_tensor_map,
                killed_in_this_node, atomic->dest, true);
            live_load_in_this_node[atomic->dest] = global_load.get();

            replace_with(i, std::move(global_load), true);
            modified = true;
            continue;
          }
        } else {
          // A non-eliminated store.
          // Insert to killed_in_this_node if it's stored in this node.
          update_container_with_alias(tensor_to_matrix_ptrs_map,
                                      matrix_ptr_to_tensor_map,
                                      killed_in_this_node, store_ptr, false);

          // Remove the address from live_in_this_node if it's stored in this
          // node.
          auto old_live_in_this_node = live_in_this_node;
          for (auto &var : old_live_in_this_node) {
            if (irpass::analysis::definitely_same_address(store_ptr,
                                                          var.first)) {
              update_container_with_alias(tensor_to_matrix_ptrs_map,
                                          matrix_ptr_to_tensor_map,
                                          live_in_this_node, store_ptr, true);
            }
          }
        }
      }
    }
    // A load that comes after this store is not a repetition of one that comes
    // before it. |killed_in_this_node| alone does not tell: a load between
    // the store and the earlier load removes the store from it, also for the
    // elements of a loaded tensor, and only statements with a single
    // destination are entered.
    for (auto store_ptr : store_ptrs) {
      auto *component = store_ptr->cast<MatrixPtrStmt>();
      if (after_lower_access &&
          !(store_ptr->is<AllocaStmt>() || store_ptr->is<AdStackAllocaStmt>() ||
            (component && (component->origin->is<AllocaStmt>() ||
                           component->origin->is<MatrixPtrStmt>())))) {
        // After lower_access, only loads of local variables and stacks are in
        // the map.
        continue;
      }
      if (store_ptr->is<AllocaStmt>() &&
          !store_ptr->ret_type.ptr_removed()->is<TensorType>()) {
        // A local scalar variable has no other name.
        live_load_in_this_node.erase(store_ptr);
        continue;
      }
      for (auto it = live_load_in_this_node.begin();
           it != live_load_in_this_node.end();) {
        if (irpass::analysis::maybe_same_address(store_ptr, it->first)) {
          it = live_load_in_this_node.erase(it);
        } else {
          ++it;
        }
      }
    }

    auto load_ptrs = irpass::analysis::get_load_pointers(stmt);
    if (load_ptrs.size() == 1 && store_ptrs.empty()) {
      // Identical load elimination
      auto load_ptr = load_ptrs.begin()[0];

      if (!after_lower_access ||
          (load_ptr->is<MatrixPtrStmt>() &&
           load_ptr->as<MatrixPtrStmt>()->origin->is<AllocaStmt>()) ||
          (load_ptr->is<MatrixPtrStmt>() &&
           load_ptr->as<MatrixPtrStmt>()->origin->is<MatrixPtrStmt>()) ||
          (load_ptr->is<AllocaStmt>() || load_ptr->is<AdStackAllocaStmt>())) {
        // live_load_in_this_node[addr]: tracks the
        //        next load to the same address
        // "!may_contain_variable(killed_in_this_node, load_ptr)": means it's
        //        not been stored in between the two loads
        if (live_load_in_this_node.find(load_ptr) !=
                live_load_in_this_node.end() &&
            !may_contain_variable(killed_in_this_node, load_ptr)) {
          // Only perform identical load elimination within a CFGNode.
          auto next_load_stmt = live_load_in_this_node[load_ptr];
          if (irpass::analysis::same_statements(stmt, next_load_stmt)) {
            replace_uses(next_load_stmt, stmt);
            erase(block->locate(next_load_stmt));
            modified = true;
          }
        }

        update_container_with_alias(tensor_to_matrix_ptrs_map,
                                    matrix_ptr_to_tensor_map,
                                    killed_in_this_node, load_ptr, true);
        live_load_in_this_node[load_ptr] = stmt;
      }
    }

    // Update live_in_this_node
    for (auto &load_ptr : load_ptrs) {
      if (!after_lower_access ||
          (load_ptr->is<MatrixPtrStmt>() &&
           load_ptr->as<MatrixPtrStmt>()->origin->is<AllocaStmt>()) ||
          (load_ptr->is<MatrixPtrStmt>() &&
           load_ptr->as<MatrixPtrStmt>()->origin->is<MatrixPtrStmt>()) ||
          (load_ptr->is<AllocaStmt>() || load_ptr->is<AdStackAllocaStmt>())) {
        // Addr is used in this node, so it's live in this node
        update_container_with_alias(tensor_to_matrix_ptrs_map,
                                    matrix_ptr_to_tensor_map, live_in_this_node,
                                    load_ptr, false);
      }
    }
  }
  return modified;
}

void ControlFlowGraph::erase(int node_id) {
  // Erase an empty node.
  TI_ASSERT(node_id >= 0 && node_id < (int)size());
  TI_ASSERT(nodes[node_id] && nodes[node_id]->empty());
  if (nodes[node_id]->prev_node_in_same_block) {
    nodes[node_id]->prev_node_in_same_block->next_node_in_same_block =
        nodes[node_id]->next_node_in_same_block;
  }
  if (nodes[node_id]->next_node_in_same_block) {
    nodes[node_id]->next_node_in_same_block->prev_node_in_same_block =
        nodes[node_id]->prev_node_in_same_block;
  }
  for (auto &prev_node : nodes[node_id]->prev) {
    prev_node->next.erase(std::find(
        prev_node->next.begin(), prev_node->next.end(), nodes[node_id].get()));
  }
  for (auto &next_node : nodes[node_id]->next) {
    next_node->prev.erase(std::find(
        next_node->prev.begin(), next_node->prev.end(), nodes[node_id].get()));
  }
  for (auto &prev_node : nodes[node_id]->prev) {
    for (auto &next_node : nodes[node_id]->next) {
      CFGNode::add_edge(prev_node, next_node);
    }
  }
  nodes[node_id].reset();
}

std::size_t ControlFlowGraph::size() const {
  return nodes.size();
}

CFGNode *ControlFlowGraph::back() const {
  return nodes.back().get();
}

void ControlFlowGraph::print_graph_structure() const {
  const int num_nodes = size();
  std::cout << "Control Flow Graph with " << num_nodes
            << " nodes:" << std::endl;
  std::unordered_map<CFGNode *, int> to_index;
  for (int i = 0; i < num_nodes; i++) {
    to_index[nodes[i].get()] = i;
  }
  for (int i = 0; i < num_nodes; i++) {
    std::string node_info = fmt::format("Node {} : ", i);
    if (nodes[i]->empty()) {
      node_info += "empty";
    } else {
      node_info += fmt::format(
          "{}~{} (size={})",
          nodes[i]->block->statements[nodes[i]->begin_location]->name(),
          nodes[i]->block->statements[nodes[i]->end_location - 1]->name(),
          nodes[i]->size());
    }
    if (!nodes[i]->prev.empty()) {
      std::vector<std::string> indices;
      for (auto prev_node : nodes[i]->prev) {
        indices.push_back(std::to_string(to_index[prev_node]));
      }
      node_info += fmt::format("; prev={{{}}}", fmt::join(indices, ", "));
    }
    if (!nodes[i]->next.empty()) {
      std::vector<std::string> indices;
      for (auto next_node : nodes[i]->next) {
        indices.push_back(std::to_string(to_index[next_node]));
      }
      node_info += fmt::format("; next={{{}}}", fmt::join(indices, ", "));
    }
    if (!nodes[i]->reach_in.empty()) {
      std::vector<std::string> indices;
      for (auto stmt : nodes[i]->reach_in) {
        indices.push_back(stmt->name());
      }
      node_info += fmt::format("; reach_in={{{}}}", fmt::join(indices, ", "));
    }
    if (!nodes[i]->reach_out.empty()) {
      std::vector<std::string> indices;
      for (auto stmt : nodes[i]->reach_out) {
        indices.push_back(stmt->name());
      }
      node_info += fmt::format("; reach_out={{{}}}", fmt::join(indices, ", "));
    }
    std::cout << node_info << std::endl;
  }
}

void ControlFlowGraph::reaching_definition_analysis(bool after_lower_access) {
  // Prerequisite analysis for load-store-forwarding to help determine
  // cross-block use-define chain
  //
  // The algorithm is separated into two parts:
  // 1. Determine reach_gen and reach_kill within each node
  // 2. Propagate reach_in and reach_out through the graph
  //
  // - reach_gen: instruction that defines a variable (store stmts) in the
  // current node
  // - reach_kill: address (GlobalPtrStmt, AllocaStmt, ...) that's been defined
  // (stored to) in the current node
  //
  // In general, reach_gen and reach_kill are the same except that reach_gen
  // tracks the store stmts and reach_kill tracks the address
  //
  // - reach_out: reach_gen + { reach_in's dest not in reach_kill }
  // - reach_in: collection of all the reach_out of previous nodes
  //
  // reach_out and reach_in is the ultimate result that helps analyze
  // cross-block use-define chain

  TI_AUTO_PROF;
  const int num_nodes = size();
  std::queue<CFGNode *> to_visit;
  std::unordered_map<CFGNode *, bool> in_queue;
  TI_ASSERT(nodes[start_node]->empty());
  nodes[start_node]->reach_gen.clear();
  nodes[start_node]->reach_kill.clear();
  for (int i = 0; i < num_nodes; i++) {
    for (int j = nodes[i]->begin_location; j < nodes[i]->end_location; j++) {
      auto stmt = nodes[i]->block->statements[j].get();
      if ((stmt->is<MatrixPtrStmt>() &&
           stmt->as<MatrixPtrStmt>()->origin->is<AllocaStmt>()) ||
          (stmt->is<MatrixPtrStmt>() &&
           stmt->as<MatrixPtrStmt>()->origin->is<MatrixPtrStmt>()) ||
          (!after_lower_access &&
           (stmt->is<GlobalPtrStmt>() || stmt->is<ExternalPtrStmt>() ||
            stmt->is<BlockLocalPtrStmt>() || stmt->is<ThreadLocalPtrStmt>() ||
            stmt->is<GlobalTemporaryStmt>() || stmt->is<MatrixPtrStmt>() ||
            stmt->is<GetChStmt>() || stmt->is<MatrixOfGlobalPtrStmt>() ||
            stmt->is<MatrixOfMatrixPtrStmt>()))) {
        // TODO: unify them
        // A global pointer that may contain some data before this kernel.
        nodes[start_node]->reach_gen.insert(stmt);
      } else if (auto func_call = stmt->cast<FuncCallStmt>()) {
        const auto &dests = func_call->func->stored_places.pointers();
        nodes[start_node]->reach_gen.insert(dests.begin(), dests.end());
      }
    }
  }

  for (int i = 0; i < num_nodes; i++) {
    if (i != start_node) {
      nodes[i]->reaching_definition_analysis(after_lower_access);
    }
    nodes[i]->reach_in.clear();
    nodes[i]->reach_out = nodes[i]->reach_gen;
    to_visit.push(nodes[i].get());
    in_queue[nodes[i].get()] = true;
  }

  // [The worklist algorithm]
  // Determines reach_in and reach_out for each node iteratively.
  while (!to_visit.empty()) {
    auto now = to_visit.front();
    to_visit.pop();
    in_queue[now] = false;

    now->reach_in.clear();
    for (auto prev_node : now->prev) {
      now->reach_in.insert(prev_node->reach_out.begin(),
                           prev_node->reach_out.end());
    }
    auto old_out = std::move(now->reach_out);
    now->reach_out = now->reach_gen;
    for (auto stmt : now->reach_in) {
      auto store_ptrs = irpass::analysis::get_store_destination(stmt);
      bool killed;
      if (is_deactivation(stmt)) {
        // No store definitely writes the cell that it deactivated.
        killed = false;
      } else if (store_ptrs.empty()) {  // the case of a global pointer
        killed = now->reach_kill_variable(stmt);
      } else {
        killed = true;
        for (auto store_ptr : store_ptrs) {
          if (!now->reach_kill_variable(store_ptr)) {
            killed = false;
            break;
          }
        }
      }
      if (!killed) {
        now->reach_out.insert(stmt);
      }
    }
    if (now->reach_out != old_out) {
      // changed
      for (auto next_node : now->next) {
        if (!in_queue[next_node]) {
          to_visit.push(next_node);
          in_queue[next_node] = true;
        }
      }
    }
  }
}

void ControlFlowGraph::live_variable_analysis(
    bool after_lower_access,
    const std::optional<LiveVarAnalysisConfig> &config_opt) {
  // [live_variable_analysis]
  // live_gen: address loaded with no previous stored in this node. One cannot
  // load before storing so
  //           addrs in live_gen must come from previous nodes
  // live_kill: address stored in this node
  // live_in: live_gen + (live_out - live_kill)
  // live_out: collection of all the live_in of next nodes
  TI_AUTO_PROF;
  const int num_nodes = size();
  std::queue<CFGNode *> to_visit;
  std::unordered_map<CFGNode *, bool> in_queue;
  TI_ASSERT(nodes[final_node]->empty());
  nodes[final_node]->live_gen.clear();
  nodes[final_node]->live_kill.clear();

  auto in_final_node_live_gen = [&config_opt](const Stmt *stmt) -> bool {
    if (stmt->is<AllocaStmt>() || stmt->is<AdStackAllocaStmt>()) {
      return false;
    }
    if (stmt->is<MatrixPtrStmt>() &&
        stmt->cast<MatrixPtrStmt>()->origin->is<AllocaStmt>()) {
      return false;
    }
    if (auto *gptr = stmt->cast<GlobalPtrStmt>();
        gptr && config_opt.has_value()) {
      const bool res = (config_opt->eliminable_snodes.count(gptr->snode) == 0);
      return res;
    }
    // A global pointer that may be loaded after this kernel.
    return true;
  };
  if (!after_lower_access) {
    for (int i = 0; i < num_nodes; i++) {
      for (int j = nodes[i]->begin_location; j < nodes[i]->end_location; j++) {
        auto stmt = nodes[i]->block->statements[j].get();
        for (auto store_ptr : irpass::analysis::get_store_destination(
                 stmt, true /*get_alias*/)) {
          if (in_final_node_live_gen(store_ptr)) {
            nodes[final_node]->live_gen.insert(store_ptr);
          }
        }
      }
    }
  }

  for (int i = num_nodes - 1; i >= 0; i--) {
    // push into the queue in reversed order to make it slightly faster
    if (i != final_node) {
      nodes[i]->live_variable_analysis(after_lower_access);
    }
    nodes[i]->live_out.clear();
    nodes[i]->live_in = nodes[i]->live_gen;
    to_visit.push(nodes[i].get());
    in_queue[nodes[i].get()] = true;
  }

  // The worklist algorithm.
  while (!to_visit.empty()) {
    auto now = to_visit.front();
    to_visit.pop();
    in_queue[now] = false;

    now->live_out.clear();
    for (auto next_node : now->next) {
      now->live_out.insert(next_node->live_in.begin(),
                           next_node->live_in.end());
    }
    auto old_in = std::move(now->live_in);
    now->live_in = now->live_gen;
    for (auto stmt : now->live_out) {
      if (!CFGNode::contain_variable(now->live_kill, stmt)) {
        now->live_in.insert(stmt);
      }
    }
    if (now->live_in != old_in) {
      // changed
      for (auto prev_node : now->prev) {
        if (!in_queue[prev_node]) {
          to_visit.push(prev_node);
          in_queue[prev_node] = true;
        }
      }
    }
  }
}

void ControlFlowGraph::simplify_graph() {
  // Simplify the graph structure, do not modify the IR.
  const int num_nodes = size();
  while (true) {
    bool modified = false;
    for (int i = 0; i < num_nodes; i++) {
      // If a node is empty with in-degree or out-degree <= 1, we can eliminate
      // it (except for the start node and the final node).
      if (nodes[i] && nodes[i]->empty() && i != start_node && i != final_node &&
          (nodes[i]->prev.size() <= 1 || nodes[i]->next.size() <= 1)) {
        erase(i);
        modified = true;
      }
    }
    if (!modified)
      break;
  }
  int new_num_nodes = 0;
  for (int i = 0; i < num_nodes; i++) {
    if (nodes[i]) {
      if (i != new_num_nodes) {
        nodes[new_num_nodes] = std::move(nodes[i]);
      }
      if (final_node == i) {
        final_node = new_num_nodes;
      }
      new_num_nodes++;
    }
  }
  nodes.resize(new_num_nodes);
}

bool ControlFlowGraph::unreachable_code_elimination() {
  // Note that container statements are not in the control-flow graph, so
  // this pass cannot eliminate container statements properly for now.
  TI_AUTO_PROF;
  std::unordered_set<CFGNode *> visited;
  std::queue<CFGNode *> to_visit;
  to_visit.push(nodes[start_node].get());
  visited.insert(nodes[start_node].get());
  // Breadth-first search
  while (!to_visit.empty()) {
    auto now = to_visit.front();
    to_visit.pop();
    for (auto &next : now->next) {
      if (visited.find(next) == visited.end()) {
        to_visit.push(next);
        visited.insert(next);
      }
    }
  }
  bool modified = false;
  for (auto &node : nodes) {
    if (visited.find(node.get()) == visited.end()) {
      // unreachable
      if (!node->empty()) {
        while (!node->empty())
          node->erase(node->end_location - 1);
        modified = true;
      }
    }
  }
  return modified;
}

bool ControlFlowGraph::store_to_load_forwarding(bool after_lower_access,
                                                bool autodiff_enabled) {
  // The key idea of load-store-forwarding is to find a use-define-chain,
  // which is essentially the load-store-chain in CHI IR.
  //
  // Analysis of the load-store-chain can be separated into two parts:
  // 1. cross-node (roughly means cross-blocks) analysis
  //    This is done in reaching_definition_analysis(), generating reach_in and
  //    reach_out
  //
  // 2. analysis within a node (intra-block analysis):
  //   This is done in CFGNode::store_to_load_forwarding() of each node

  TI_AUTO_PROF;
  reaching_definition_analysis(after_lower_access);
  const int num_nodes = size();
  bool modified = false;
  for (int i = 0; i < num_nodes; i++) {
    if (nodes[i]->store_to_load_forwarding(after_lower_access,
                                           autodiff_enabled))
      modified = true;
  }
  return modified;
}

bool ControlFlowGraph::dead_store_elimination(
    bool after_lower_access,
    const std::optional<LiveVarAnalysisConfig> &lva_config_opt) {
  TI_AUTO_PROF;
  live_variable_analysis(after_lower_access, lva_config_opt);
  const int num_nodes = size();
  bool modified = false;
  for (int i = 0; i < num_nodes; i++) {
    if (nodes[i]->dead_store_elimination(after_lower_access))
      modified = true;
  }
  return modified;
}

std::unordered_set<SNode *> ControlFlowGraph::gather_loaded_snodes() {
  TI_AUTO_PROF;
  reaching_definition_analysis(/*after_lower_access=*/false);
  const int num_nodes = size();
  std::unordered_set<SNode *> snodes;

  // Note: since global store may only partially modify a value state, the
  // result (which contains the modified and unmodified part) actually needs a
  // read from the previous version of the value state.
  //
  // I.e.,
  // output_value_state = merge(input_value_state, written_part)
  //
  // Therefore we include the nodes[final_node]->reach_in in snodes.
  for (auto &stmt : nodes[final_node]->reach_in) {
    if (auto global_ptr = stmt->cast<GlobalPtrStmt>()) {
      snodes.insert(global_ptr->snode);
    }
  }

  for (int i = 0; i < num_nodes; i++) {
    if (i != final_node) {
      nodes[i]->gather_loaded_snodes(snodes);
    }
  }
  return snodes;
}

void ControlFlowGraph::determine_ad_stack_size(int default_ad_stack_size) {
  /**
   * Determine all adaptive AD-stacks' necessary size using the Bellman-Ford
   * algorithm. When there is a positive loop (#pushes > #pops in a loop)
   * for an AD-stack, we cannot determine the size of the AD-stack, and
   * |default_ad_stack_size| is used. The time complexity is
   * O(num_statements + num_stacks * num_edges * num_nodes).
   */
  const int num_nodes = size();

  // max_increased_size[i][j] is the maximum number of (pushes - pops) of
  // stack |i| among all prefixes of the CFGNode |j|.
  std::unordered_map<AdStackAllocaStmt *, std::vector<int>> max_increased_size;

  // increased_size[i][j] is the number of (pushes - pops) of stack |i| in
  // the CFGNode |j|.
  std::unordered_map<AdStackAllocaStmt *, std::vector<int>> increased_size;

  std::unordered_map<CFGNode *, int> node_ids;
  std::unordered_set<AdStackAllocaStmt *> all_stacks;
  std::unordered_set<AdStackAllocaStmt *> indeterminable_stacks;

  for (int i = 0; i < num_nodes; i++)
    node_ids[nodes[i].get()] = i;

  for (int i = 0; i < num_nodes; i++) {
    for (int j = nodes[i]->begin_location; j < nodes[i]->end_location; j++) {
      Stmt *stmt = nodes[i]->block->statements[j].get();
      if (auto *stack = stmt->cast<AdStackAllocaStmt>()) {
        all_stacks.insert(stack);
        max_increased_size.insert(
            std::make_pair(stack, std::vector<int>(num_nodes, 0)));
        increased_size.insert(
            std::make_pair(stack, std::vector<int>(num_nodes, 0)));
      }
    }
  }

  // For each basic block we compute the increase of stack size. This is a
  // pre-processing step for the next maximum stack size determining algorithm.
  for (int i = 0; i < num_nodes; i++) {
    for (int j = nodes[i]->begin_location; j < nodes[i]->end_location; j++) {
      Stmt *stmt = nodes[i]->block->statements[j].get();
      if (auto *stack_push = stmt->cast<AdStackPushStmt>()) {
        auto *stack = stack_push->stack->as<AdStackAllocaStmt>();
        if (stack->max_size == 0 /*adaptive*/) {
          increased_size[stack][i]++;
          if (increased_size[stack][i] > max_increased_size[stack][i]) {
            max_increased_size[stack][i] = increased_size[stack][i];
          }
        }
      } else if (auto *stack_pop = stmt->cast<AdStackPopStmt>()) {
        auto *stack = stack_pop->stack->as<AdStackAllocaStmt>();
        if (stack->max_size == 0 /*adaptive*/) {
          increased_size[stack][i]--;
        }
      }
    }
  }

  // The maximum stack size determining algorithm -- run the Bellman-Ford
  // algorithm on each AD-stack separately.
  for (auto *stack : all_stacks) {
    // The maximum size of |stack| among all control flows starting at the
    // beginning of the IR.
    int max_size = 0;

    // max_size_at_node_begin[j] is the maximum size of |stack| among
    // all control flows starting at the beginning of the IR and ending at the
    // beginning of the CFGNode |j|. Initialize this array to -1 to make sure
    // that the first iteration of the Bellman-Ford algorithm fully updates
    // this array.
    std::vector<int> max_size_at_node_begin(num_nodes, -1);

    // The queue for the Bellman-Ford algorithm.
    std::queue<int> to_visit;

    // An optimization for the Bellman-Ford algorithm.
    std::vector<bool> in_queue(num_nodes);

    // An array for detecting positive loop in the Bellman-Ford algorithm.
    std::vector<int> times_pushed_in_queue(num_nodes, 0);

    max_size_at_node_begin[start_node] = 0;
    to_visit.push(start_node);
    in_queue[start_node] = true;
    times_pushed_in_queue[start_node]++;

    bool has_positive_loop = false;

    // The Bellman-Ford algorithm.
    while (!to_visit.empty()) {
      int node_id = to_visit.front();
      to_visit.pop();
      in_queue[node_id] = false;
      CFGNode *now = nodes[node_id].get();

      // Inside this CFGNode -- update the answer |max_size|
      const auto max_size_inside_this_node = max_increased_size[stack][node_id];
      const auto current_max_size =
          max_size_at_node_begin[node_id] + max_size_inside_this_node;
      if (current_max_size > max_size) {
        max_size = current_max_size;
      }
      // At the end of this CFGNode -- update the state
      // |max_size_at_node_begin| of other CFGNodes
      const auto increase_in_this_node = increased_size[stack][node_id];
      const auto current_size =
          max_size_at_node_begin[node_id] + increase_in_this_node;
      for (auto *next_node : now->next) {
        int next_node_id = node_ids[next_node];
        if (current_size > max_size_at_node_begin[next_node_id]) {
          max_size_at_node_begin[next_node_id] = current_size;
          if (!in_queue[next_node_id]) {
            if (times_pushed_in_queue[next_node_id] <= num_nodes) {
              to_visit.push(next_node_id);
              in_queue[next_node_id] = true;
              times_pushed_in_queue[next_node_id]++;
            } else {
              // A positive loop is found because a node is going to be pushed
              // into the queue the (num_nodes + 1)-th time.
              has_positive_loop = true;
              break;
            }
          }
        }
      }
      if (has_positive_loop) {
        break;
      }
    }

    if (has_positive_loop) {
      stack->max_size = default_ad_stack_size;
      indeterminable_stacks.insert(stack);
    } else {
      // Since we use |max_size| == 0 for adaptive sizes, we do not want stacks
      // with maximum capacity indeed equal to 0.
      TI_WARN_IF(max_size == 0,
                 "Unused autodiff stack {} should have been eliminated.",
                 stack->name());
      stack->max_size = max_size;
    }
  }

  // Print a debug message if we have indeterminable AD-stacks' sizes.
  if (!indeterminable_stacks.empty()) {
    std::vector<std::string> indeterminable_stacks_name;
    indeterminable_stacks_name.reserve(indeterminable_stacks.size());
    for (auto &stack : indeterminable_stacks) {
      indeterminable_stacks_name.push_back(stack->name());
    }
    TI_DEBUG(
        "Unable to determine the necessary size for autodiff stacks [{}]. "
        "Use "
        "configured size (CompileConfig::default_ad_stack_size) {} instead.",
        fmt::join(indeterminable_stacks_name, ", "), default_ad_stack_size);
  }
}

}  // namespace taichi::lang
