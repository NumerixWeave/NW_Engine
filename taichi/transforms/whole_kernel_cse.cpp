// Modified for NW Engine by Shmuel Osovski, 2026; the whole-kernel CSE changes
// draw on Quadrants pull requests 577 by Alexis Duburcq and 1013 by Zhaofeng
// Luo and Hugh Perkins. See PROVENANCE.md.

#include "taichi/ir/ir.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/visitors.h"
#include "taichi/system/profiler.h"

#include <typeindex>

namespace taichi::lang {

// Lists, for every statement, the statements that have it as an operand.
// Container statements count as users through their own operands (the
// condition of an if, the bounds of a range-for). A statement that uses
// another one twice is listed twice.
class CollectUsers : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  explicit CollectUsers(std::unordered_map<Stmt *, std::vector<Stmt *>> &users)
      : users_(users) {
    invoke_default_visitor = true;
  }

  void visit(Stmt *stmt) override {
    add_user(stmt);
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    add_user(stmt);
  }

 private:
  void add_user(Stmt *stmt) {
    for (int i = 0; i < stmt->num_operands(); i++) {
      if (auto *operand = stmt->operand(i)) {
        users_[operand].push_back(stmt);
      }
    }
  }

  std::unordered_map<Stmt *, std::vector<Stmt *>> &users_;
};

// Whole Kernel Common Subexpression Elimination
class WholeKernelCSE : public BasicStmtVisitor {
 private:
  std::unordered_set<int> visited_;
  std::unordered_map<std::size_t, std::vector<Stmt *>> visible_stmts_;
  std::vector<std::size_t> inserts_;
  DelayedIRModifier modifier_;

  // The users of every statement under root_, so that replacing a statement
  // touches its users instead of walking the kernel. Built at the first
  // elimination or hoist of a round and kept current by replace_uses().
  // Within a round no statement is freed: hoisted statements wait in
  // modifier_, erased ones stay in their block's trash bin, and eliminated
  // ones stay in place until the round ends. The index is rebuilt in every
  // round, so it matches the IR the round starts from, including what other
  // passes changed since the last call.
  IRNode *root_;
  std::unordered_map<Stmt *, std::vector<Stmt *>> users_;
  bool users_built_{false};

  // Statements eliminated in this round, erased together at its end. Erasing
  // them one by one costs a search of the block each, which is quadratic
  // when a large block loses many statements.
  std::vector<Stmt *> eliminated_;

  // The SNodes that the kernel deactivates, itself or in the real functions
  // it calls. A deactivated cell of a pointer SNode can be given back to its
  // allocator, so an address looked up before the deactivation is stale
  // after it. Lookups in these SNodes are not merged.
  std::unordered_set<SNode *> deactivated_;

  // The pointer, hash and dynamic SNodes that the kernel activates, itself or
  // in the real functions it calls. A lookup that does not activate gives the
  // ambient element for an inactive cell, and another address once the cell
  // is activated, so such lookups in these SNodes are not merged. Activating
  // lookups give the cell itself and are merged unless the SNode is also
  // deactivated.
  std::unordered_set<SNode *> activated_;

 public:
  using BasicStmtVisitor::visit;

  explicit WholeKernelCSE(IRNode *root) : root_(root) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
    deactivated_ = irpass::analysis::gather_deactivations_with_calls(root);
    activated_ = irpass::analysis::gather_activations(root);
  }

  // Whether the address that |stmt| computes is also right at a later
  // statement with the same operands. lower_access looks up the cell of an
  // element of a matrix field where its MatrixPtrStmt stands, and the cells
  // of other accesses where the access stands, so the rules for lookups
  // apply to those MatrixPtrStmts as well. The activate flag of a
  // GlobalPtrStmt is true until flag_access sets it, so it does not tell
  // here whether the lookup will activate: an element of a matrix field below
  // a SNode that the kernel activates or deactivates is not merged at all.
  // Its lookups are merged after lower_access, by the rule for
  // SNodeLookupStmts, where the flag is right.
  bool address_stays_valid(Stmt *stmt) const {
    if (auto *lookup = stmt->cast<SNodeLookupStmt>()) {
      return deactivated_.count(lookup->snode) == 0 &&
             (lookup->activate || activated_.count(lookup->snode) == 0);
    }
    if (auto *element = stmt->cast<MatrixPtrStmt>()) {
      if (auto *ptr = element->origin->cast<GlobalPtrStmt>()) {
        for (SNode *snode = ptr->snode; snode != nullptr;
             snode = snode->parent) {
          if (deactivated_.count(snode) > 0 || activated_.count(snode) > 0) {
            return false;
          }
        }
      }
    }
    return true;
  }

  bool is_done(Stmt *stmt) {
    return visited_.find(stmt->instance_id) != visited_.end();
  }

  void set_done(Stmt *stmt) {
    visited_.insert(stmt->instance_id);
  }

  static std::size_t operand_hash(const Stmt *stmt) {
    std::size_t hash_code{0};
    auto hash_type = std::type_index(typeid(*stmt)).hash_code();
    if (stmt->is<GlobalPtrStmt>() || stmt->is<LoopUniqueStmt>()) {
      // special cases in common_statement_eliminable()
      return hash_type;
    }
    auto op = stmt->get_operands();
    for (auto &x : op) {
      if (x == nullptr)
        continue;
      // Hash the addresses of the operand pointers.
      hash_code =
          (hash_code * 33) ^
          (std::hash<unsigned long>{}(reinterpret_cast<unsigned long>(x)));
    }
    return hash_type ^ hash_code;
  }

  static bool common_statement_eliminable(Stmt *this_stmt, Stmt *prev_stmt) {
    // Is this_stmt eliminable given that prev_stmt appears before it and has
    // the same type with it?
    if (typeid(*this_stmt) != typeid(*prev_stmt))
      return false;
    if (this_stmt->is<GlobalPtrStmt>()) {
      auto this_ptr = this_stmt->as<GlobalPtrStmt>();
      auto prev_ptr = prev_stmt->as<GlobalPtrStmt>();
      return irpass::analysis::definitely_same_address(this_ptr, prev_ptr) &&
             (this_ptr->activate == prev_ptr->activate || prev_ptr->activate);
    }
    if (this_stmt->is<ExternalPtrStmt>()) {
      auto this_ptr = this_stmt->as<ExternalPtrStmt>();
      auto prev_ptr = prev_stmt->as<ExternalPtrStmt>();
      return irpass::analysis::definitely_same_address(this_ptr, prev_ptr);
    }
    if (this_stmt->is<LoopUniqueStmt>()) {
      auto this_loop_unique = this_stmt->as<LoopUniqueStmt>();
      auto prev_loop_unique = prev_stmt->as<LoopUniqueStmt>();
      return irpass::analysis::same_value(this_loop_unique->input,
                                          prev_loop_unique->input);
    }
    return irpass::analysis::same_statements(this_stmt, prev_stmt);
  }

  Stmt *find_candidate(Stmt *stmt, std::size_t hash) {
    auto it = visible_stmts_.find(hash);
    if (it == visible_stmts_.end())
      return nullptr;
    // In the outermost matching scope, prefer activation so a pointer from
    // before activation cannot replace a later access to the same cell.
    // Otherwise keep the earliest match, including LoopUniqueStmt and
    // ExternalPtrStmt candidates proven equal only after their first visit.
    Stmt *match = nullptr;
    for (auto *candidate : it->second) {
      if (match && match->parent != candidate->parent)
        break;
      if (!common_statement_eliminable(stmt, candidate))
        continue;
      if (auto *ptr = candidate->cast<GlobalPtrStmt>(); ptr && ptr->activate)
        return candidate;
      if (!match)
        match = candidate;
    }
    return match;
  }

  // Makes every user of old_stmt use new_stmt instead. When mark_undone is
  // set, the users are checked again in this round or the next, because
  // their operands changed. A statement is used only where it dominates:
  // in its block's subtree, at the top level of the enclosing blocks, and
  // for a statement directly in an offload, in every block of that offload.
  void replace_uses(Stmt *old_stmt, Stmt *new_stmt, bool mark_undone) {
    if (!users_built_) {
      // Built before a hoist extracts anything, so that hoisted statements
      // stay listed while they wait for insertion.
      CollectUsers collect(users_);
      root_->accept(&collect);
      users_built_ = true;
    }
    auto it = users_.find(old_stmt);
    if (it == users_.end())
      return;
    auto old_users = std::move(it->second);
    users_.erase(it);
    auto &new_users = users_[new_stmt];
    for (auto *user : old_users) {
      // Skip a second entry of a user that held old_stmt twice, and a
      // statement a hoist has erased.
      if (user->erased || !user->has_operand(old_stmt))
        continue;
      if (mark_undone)
        visited_.erase(user->instance_id);
      user->replace_operand_with(old_stmt, new_stmt);
      new_users.push_back(user);
    }
  }

  bool erase_eliminated() {
    if (eliminated_.empty())
      return false;
    // Group by block in order of elimination, so the work does not depend
    // on statement addresses.
    std::unordered_map<Block *, std::size_t> group_of;
    std::vector<std::pair<Block *, std::unordered_set<Stmt *>>> groups;
    for (auto *stmt : eliminated_) {
      auto [it, inserted] = group_of.emplace(stmt->parent, groups.size());
      if (inserted)
        groups.emplace_back(stmt->parent, std::unordered_set<Stmt *>());
      groups[it->second].second.insert(stmt);
    }
    for (auto &[block, stmts] : groups) {
      block->erase(std::move(stmts));
    }
    eliminated_.clear();
    return true;
  }

  void visit(Stmt *stmt) override {
    if (!stmt->common_statement_eliminable())
      return;
    if (!address_stays_valid(stmt))
      return;
    // container_statement does not need to be CSE-ed
    if (stmt->is_container_statement())
      return;
    // Generic visitor for all CSE-able statements.
    auto hash = operand_hash(stmt);
    if (!is_done(stmt)) {
      if (auto *prev = find_candidate(stmt, hash)) {
        if (auto *unique = stmt->cast<LoopUniqueStmt>()) {
          // Merge the "covers" information into the surviving statement.
          auto &covers = prev->as<LoopUniqueStmt>()->covers;
          covers.insert(unique->covers.begin(), unique->covers.end());
        }
        replace_uses(stmt, prev, /*mark_undone=*/true);
        eliminated_.push_back(stmt);
        return;
      }
      set_done(stmt);
    }
    visible_stmts_[hash].push_back(stmt);
    inserts_.push_back(hash);
  }

  void visit(Block *stmt_list) override {
    auto scope_begin = inserts_.size();
    for (auto &stmt : stmt_list->statements) {
      stmt->accept(this);
    }
    while (inserts_.size() > scope_begin) {
      auto it = visible_stmts_.find(inserts_.back());
      it->second.pop_back();
      if (it->second.empty())
        visible_stmts_.erase(it);
      inserts_.pop_back();
    }
  }

  // Moves the first (or last) statement of both branches in front of (or
  // behind) the if when the two are the same. The true branch's copy is kept
  // and the false branch's copy is erased. Its users are not marked undone,
  // so a user already checked in an earlier round is not checked again in
  // this call because of the hoist alone.
  void hoist_common_statement(IfStmt *if_stmt, bool front) {
    auto &true_clause = if_stmt->true_statements;
    auto &false_clause = if_stmt->false_statements;
    if (true_clause->statements.empty() || false_clause->statements.empty())
      return;
    int true_index = front ? 0 : (int)true_clause->size() - 1;
    int false_index = front ? 0 : (int)false_clause->size() - 1;
    auto *true_stmt = true_clause->statements[true_index].get();
    auto *false_stmt = false_clause->statements[false_index].get();
    if (!irpass::analysis::same_statements(true_stmt, false_stmt))
      return;
    replace_uses(false_stmt, true_stmt, /*mark_undone=*/false);
    // Directly modify the branches because it won't invalidate any
    // iterators.
    auto common_stmt = true_clause->extract(true_index);
    if (front) {
      modifier_.insert_before(if_stmt, std::move(common_stmt));
    } else {
      modifier_.insert_after(if_stmt, std::move(common_stmt));
    }
    false_clause->erase(false_index);
  }

  void visit(IfStmt *if_stmt) override {
    if (if_stmt->true_statements) {
      if (if_stmt->true_statements->statements.empty()) {
        if_stmt->set_true_statements(nullptr);
      }
    }

    if (if_stmt->false_statements) {
      if (if_stmt->false_statements->statements.empty()) {
        if_stmt->set_false_statements(nullptr);
      }
    }

    if (if_stmt->true_statements && if_stmt->false_statements) {
      hoist_common_statement(if_stmt, /*front=*/true);
      hoist_common_statement(if_stmt, /*front=*/false);
    }

    if (if_stmt->true_statements)
      if_stmt->true_statements->accept(this);
    if (if_stmt->false_statements)
      if_stmt->false_statements->accept(this);
  }

  static bool run(IRNode *node) {
    WholeKernelCSE eliminator(node);
    bool modified = false;
    while (true) {
      node->accept(&eliminator);
      // Hoisted statements are inserted before eliminated ones are erased,
      // in the order DelayedIRModifier::modify_ir uses.
      bool round_modified = eliminator.modifier_.modify_ir();
      if (eliminator.erase_eliminated())
        round_modified = true;
      eliminator.users_.clear();
      eliminator.users_built_ = false;
      if (!round_modified)
        break;
      modified = true;
    }
    return modified;
  }
};

namespace irpass {
bool whole_kernel_cse(IRNode *root) {
  TI_AUTO_PROF;
  return WholeKernelCSE::run(root);
}
}  // namespace irpass

}  // namespace taichi::lang
