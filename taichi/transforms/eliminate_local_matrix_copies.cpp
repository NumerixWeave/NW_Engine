// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "taichi/ir/ir.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/visitors.h"
#include "taichi/program/function.h"
#include "taichi/system/profiler.h"

namespace taichi::lang {

namespace {

// The local matrix |ptr| points to as a whole, or nullptr. Shared arrays are
// left out: other threads write them.
AllocaStmt *get_local_matrix(Stmt *ptr) {
  auto *alloca = ptr->cast<AllocaStmt>();
  if (alloca && !alloca->is_shared &&
      alloca->ret_type.ptr_removed()->is<TensorType>()) {
    return alloca;
  }
  return nullptr;
}

// The load of a whole local matrix that |store| writes to another local matrix
// of the same type, or nullptr.
LocalLoadStmt *get_copied_load(LocalStoreStmt *store) {
  auto *load = store->val->cast<LocalLoadStmt>();
  if (!load) {
    return nullptr;
  }
  auto *source = get_local_matrix(load->src);
  auto *copy = get_local_matrix(store->dest);
  if (source && copy &&
      source->ret_type.ptr_removed() == copy->ret_type.ptr_removed()) {
    return load;
  }
  return nullptr;
}

// Finds the copies whose reads can go to the copied variable.
//
// Statements are numbered in program order, a container before its contents,
// so the contents of a statement are one interval of numbers.
class GatherLocalMatrixCopies : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  struct Copy {
    AllocaStmt *copy;
    AllocaStmt *source;
    LocalLoadStmt *load;
    LocalStoreStmt *store;
    Stmt *task;  // the parallel loop that holds the store
    bool load_has_other_uses;
  };

  explicit GatherLocalMatrixCopies(Block *root)
      : root_(root),
        in_kernel_(dynamic_cast<Function *>(root->parent_callable()) ==
                   nullptr) {
    root->accept(this);
  }

  void visit(Block *block) override {
    const bool holds_tasks = block == root_ && in_kernel_;
    for (auto &owned : block->statements) {
      Stmt *stmt = owned.get();
      if (holds_tasks) {
        task_ = becomes_parallel_task(stmt) ? stmt : nullptr;
      }
      position_++;
      record(stmt);
      if (stmt->is_container_statement()) {
        stmt->accept(this);
        last_position_[stmt] = position_;
      }
    }
  }

  // The replaceable copies in program order. A copy of a replaceable copy
  // comes after it.
  std::vector<Copy> run() {
    std::vector<Copy> result;
    // Backwards, so that a variable has the reads of its replaced copies
    // among its own when it is its turn.
    for (auto it = copies_.rbegin(); it != copies_.rend(); ++it) {
      if (!can_read_source(*it)) {
        continue;
      }
      const Variable &copy = variables_.at(it->copy);
      Variable &source = variables_.at(it->source);
      source.kept_whole |= copy.kept_whole;
      source.constant_reads |= copy.constant_reads;
      if (copy.last_use > source.last_use) {
        source.last_use = copy.last_use;
        source.last_user = copy.last_user;
      }
      it->load_has_other_uses = whole_loads_.at(it->load).num_uses > 1;
      result.push_back(*it);
    }
    std::reverse(result.begin(), result.end());
    return result;
  }

 private:
  struct Variable {
    Stmt *task{nullptr};  // the parallel loop that holds the variable
    int store{0};         // position of the first store of the whole variable
    bool stored{false};
    // Whether loads are the only uses besides that store.
    bool only_read{true};
    // Whether a statement of unknown effect takes the address.
    bool escapes{false};
    // Whether scalarization keeps the variable whole in memory: an element is
    // addressed by an index that is not a constant, or a native tensor
    // operation takes the variable.
    bool kept_whole{false};
    // Whether it is read by constant indices: through the address of an
    // element or of a swizzle, or whole for a use other than a store into
    // another local matrix. An atomic operation reads too: demote_atomics
    // turns it into a load and a store. A plain store does not count. Has a
    // meaning only if the variable is not kept whole: reads at other indices
    // are not told apart.
    bool constant_reads{false};
    int first_use{std::numeric_limits<int>::max()};
    int last_use{0};
    Stmt *last_user{nullptr};
    std::vector<int> writes;  // ascending positions
  };

  // A load of a whole variable.
  struct WholeLoad {
    int position;
    int num_uses;
    AllocaStmt *variable;
  };

  // The statements that the offload pass turns into parallel tasks when they
  // are at the top level of a kernel.
  static bool becomes_parallel_task(Stmt *stmt) {
    if (auto *range_for = stmt->cast<RangeForStmt>()) {
      return !range_for->strictly_serialized;
    }
    return stmt->is<StructForStmt>() || stmt->is<MeshForStmt>();
  }

  void record(Stmt *stmt) {
    if (auto *alloca = get_local_matrix(stmt)) {
      variables_[alloca].task = task_;
      variable_of_[alloca] = alloca;
      return;
    }
    for (int i = 0; i < stmt->num_operands(); i++) {
      Stmt *op = stmt->operand(i);
      if (op == nullptr) {
        continue;
      }
      if (auto it = whole_loads_.find(op); it != whole_loads_.end()) {
        it->second.num_uses++;
        auto *store = stmt->cast<LocalStoreStmt>();
        if (!store || !get_local_matrix(store->dest)) {
          variables_.at(it->second.variable).constant_reads = true;
        }
      }
      if (auto it = variable_of_.find(op); it != variable_of_.end()) {
        record_use(stmt, op, it->second);
      }
    }
  }

  // |stmt| uses |ptr|, the address of |alloca| or of a part of it.
  void record_use(Stmt *stmt, Stmt *ptr, AllocaStmt *alloca) {
    Variable &var = variables_.at(alloca);
    auto *store = stmt->cast<LocalStoreStmt>();
    const bool is_store = store && store->dest == ptr && store->val != ptr;
    if (is_store && ptr == alloca && !var.stored) {
      var.stored = true;
      var.store = position_;
      var.writes.push_back(position_);
      if (auto *load = get_copied_load(store)) {
        copies_.push_back(
            {alloca, load->src->as<AllocaStmt>(), load, store, task_, false});
      }
      return;
    }

    var.first_use = std::min(var.first_use, position_);
    var.last_use = position_;
    var.last_user = stmt;
    if (stmt->is<LocalLoadStmt>()) {
      if (ptr == alloca) {
        whole_loads_[stmt] = {position_, 0, alloca};
      } else {
        var.constant_reads = true;
      }
      return;
    }
    if (auto *element = stmt->cast<MatrixPtrStmt>()) {
      if (!element->offset->is<ConstStmt>()) {
        var.kept_whole = true;
      }
      variable_of_[stmt] = alloca;
      return;
    }
    if (stmt->is<NwTensorOpStmt>()) {
      var.kept_whole = true;
    }

    // Everything else may write the variable. A statement that only forms
    // another address is included, and the uses of that address count too.
    var.only_read = false;
    var.writes.push_back(position_);
    if (stmt->is<MatrixOfMatrixPtrStmt>() || stmt->is<ReferenceStmt>()) {
      auto [it, is_new] = variable_of_.try_emplace(stmt, alloca);
      if (!is_new && it->second != alloca) {
        // Later uses of this address are recorded for one variable only.
        variables_.at(it->second).escapes = true;
        var.escapes = true;
      }
      return;
    }
    // These use the address only while they run. Any other statement could
    // keep it.
    auto *atomic = stmt->cast<AtomicOpStmt>();
    const bool is_atomic = atomic && atomic->dest == ptr && atomic->val != ptr;
    if (is_atomic) {
      var.constant_reads = true;
    }
    if (!is_store && !is_atomic && !stmt->is<FuncCallStmt>() &&
        !stmt->is<NwTensorOpStmt>()) {
      var.escapes = true;
    }
  }

  bool can_read_source(const Copy &c) const {
    const Variable &copy = variables_.at(c.copy);
    const Variable &source = variables_.at(c.source);
    // A variable declared outside a parallel loop is one global temporary for
    // all threads. A copy made inside the loop belongs to one thread: it can
    // stay in a register, and a write by another thread does not reach it.
    if (!copy.only_read || source.escapes || source.task != c.task) {
      return false;
    }
    // Scalarization splits a local matrix into scalars, which then stay in
    // registers, only if it is not kept whole. The reads of both variables go
    // to one: if only one of them is kept whole, the reads by constant
    // indices of the other would go to memory, and loads from memory are not
    // merged as the scalars are.
    if (copy.kept_whole != source.kept_whole &&
        (copy.kept_whole ? source : copy).constant_reads) {
      return false;
    }
    // The load, the store and the reads must run in this order each time the
    // block of the store runs. The load and the store are in one block, the
    // reads follow the store in it or below it. A loop around the block then
    // makes a new copy before the reads of each iteration, so a write of the
    // source after the reads is seen by the new copy as well.
    Block *block = c.store->parent;
    if (c.load->parent != block || copy.first_use < copy.store) {
      return false;
    }
    int end = copy.store;
    if (copy.last_user != nullptr) {
      Stmt *last = copy.last_user;
      while (last != nullptr && last->parent != block) {
        last = last->parent->parent_stmt();
      }
      if (last == nullptr) {
        return false;
      }
      // A container counts to its end: it can be a loop that writes the source
      // after the last read and then reads again.
      auto it = last_position_.find(last);
      end = it == last_position_.end() ? copy.last_use : it->second;
    }
    auto write = std::upper_bound(source.writes.begin(), source.writes.end(),
                                  whole_loads_.at(c.load).position);
    return write == source.writes.end() || *write > end;
  }

  Block *root_;
  bool in_kernel_;
  Stmt *task_{nullptr};
  int position_{0};
  std::unordered_map<AllocaStmt *, Variable> variables_;
  // The variable that an address belongs to.
  std::unordered_map<Stmt *, AllocaStmt *> variable_of_;
  std::unordered_map<Stmt *, WholeLoad> whole_loads_;
  // The position of the last statement in a container.
  std::unordered_map<Stmt *, int> last_position_;
  std::vector<Copy> copies_;
};

// Sends the reads of each replaced copy to the variable it copies.
class RedirectReads : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  explicit RedirectReads(
      const std::unordered_map<Stmt *, AllocaStmt *> &source_of)
      : source_of_(source_of) {
  }

  void visit(LocalLoadStmt *stmt) override {
    redirect(stmt->src);
  }

  void visit(MatrixPtrStmt *stmt) override {
    redirect(stmt->origin);
  }

 private:
  void redirect(Stmt *&ptr) {
    if (auto it = source_of_.find(ptr); it != source_of_.end()) {
      ptr = it->second;
    }
  }

  const std::unordered_map<Stmt *, AllocaStmt *> &source_of_;
};

}  // namespace

namespace irpass {

// A matrix argument of an inlined ti.func, and a matrix assigned to a new
// name, is a variable that receives a copy of another one. Where both hold the
// same value at every read of the copy, the reads go to the original and the
// copy is removed. eliminate_immutable_local_vars forwards the stored value
// instead, which is impossible for a variable that is read by index. A copy
// also stays where it would be split into scalars and the original would not,
// or the reverse, and the one that would be split is read by constant indices.
void eliminate_local_matrix_copies(IRNode *root) {
  TI_AUTO_PROF;
  auto copies = GatherLocalMatrixCopies(root->as<Block>()).run();
  if (copies.empty()) {
    return;
  }
  std::unordered_map<Stmt *, AllocaStmt *> source_of;
  std::unordered_map<Block *, std::unordered_set<Stmt *>> to_erase;
  for (const auto &c : copies) {
    // The source can be a replaced copy itself; it then has its entry already.
    auto it = source_of.find(c.source);
    AllocaStmt *source = it == source_of.end() ? c.source : it->second;
    source_of[c.copy] = source;
    to_erase[c.copy->parent].insert(c.copy);
    to_erase[c.store->parent].insert(c.store);
    if (!c.load_has_other_uses) {
      to_erase[c.load->parent].insert(c.load);
    }
  }
  RedirectReads redirect(source_of);
  root->accept(&redirect);
  for (auto &[block, stmts] : to_erase) {
    block->erase(std::move(stmts));
  }
}

}  // namespace irpass

}  // namespace taichi::lang
