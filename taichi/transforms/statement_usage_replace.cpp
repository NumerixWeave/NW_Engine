// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/ir/cfg_use_index.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/visitors.h"
#include "taichi/system/profiler.h"

namespace taichi::lang {

// Replace all usages statement A with a new statement B.
// Note that the original statement A is NOT replaced.
template <typename Edit>
class StatementUsageReplace : public IRVisitor {
  // The reason why we don't use BasicStmtVisitor is we don't want to go into
  // FrontendForStmt.
 public:
  Edit edit;

  explicit StatementUsageReplace(Edit edit) : edit(edit) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(Stmt *stmt) override {
    edit(stmt);
  }

  void visit(WhileStmt *stmt) override {
    edit(stmt);
    stmt->body->accept(this);
  }

  void visit(IfStmt *if_stmt) override {
    edit(if_stmt);
    if (if_stmt->true_statements)
      if_stmt->true_statements->accept(this);
    if (if_stmt->false_statements) {
      if_stmt->false_statements->accept(this);
    }
  }

  void visit(Block *stmt_list) override {
    for (auto &stmt : stmt_list->statements) {
      stmt->accept(this);
    }
  }

  void visit(RangeForStmt *stmt) override {
    edit(stmt);
    stmt->body->accept(this);
  }

  void visit(StructForStmt *stmt) override {
    stmt->body->accept(this);
  }

  void visit(MeshForStmt *stmt) override {
    stmt->body->accept(this);
  }

  void visit(OffloadedStmt *stmt) override {
    stmt->all_blocks_accept(this);
  }

  void run(IRNode *root, Stmt *old_stmt) {
    if (root != nullptr) {
      // If root is specified, simply traverse the root.
      root->accept(this);
      return;
    }

    // statements inside old_stmt->parent
    TI_ASSERT(old_stmt->parent != nullptr);
    old_stmt->parent->accept(this);
    auto current_block = old_stmt->parent->parent_block();

    // statements outside old_stmt->parent: bottom-up
    while (current_block != nullptr) {
      for (auto &stmt : current_block->statements) {
        edit(stmt.get());
      }
      current_block = current_block->parent_block();
    }
  }
};

namespace irpass {

void replace_all_usages_with(IRNode *root, Stmt *old_stmt, Stmt *new_stmt) {
  TI_AUTO_PROF;
  StatementUsageReplace replacer([&](Stmt *stmt) {
    stmt->replace_operand_with(old_stmt, new_stmt);
  });
  replacer.run(root, old_stmt);
}

}  // namespace irpass

namespace {

bool verify_cfg_use_index() {
  static const bool enabled = [] {
    const char *value = std::getenv("TI_NW_CFG_VERIFY_USE_INDEX");
    return value && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

bool slot_less(const CFGUseIndex::Slot &a, const CFGUseIndex::Slot &b) {
  if (a.first == b.first)
    return a.second < b.second;
  return std::less<Stmt *>{}(a.first, b.first);
}

}  // namespace

class CFGUseIndex::Collector : public BasicStmtVisitor {
 public:
  explicit Collector(CFGUseIndex &index) : index_(index) {
    invoke_default_visitor = true;
  }
  using BasicStmtVisitor::visit;

  void visit(Block *block) override {
    if (block->parent_block() != parent_ ||
        !index_.blocks_.insert(block).second) {
      index_.supported_ = false;
      return;
    }
    auto *previous = parent_;
    parent_ = block;
    for (const auto &stmt : block->statements) {
      if (stmt->parent != block ||
          (stmt->is_container_statement() && !known_container(stmt.get()))) {
        index_.supported_ = false;
        break;
      }
      stmt->accept(this);
    }
    parent_ = previous;
  }

  void visit(Stmt *stmt) override {
    index_.inserted(stmt);
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    index_.record(stmt);
  }

 private:
  static bool known_container(Stmt *stmt) {
    return stmt->is<IfStmt>() || stmt->is<WhileStmt>() ||
           stmt->is<RangeForStmt>() || stmt->is<StructForStmt>() ||
           stmt->is<MeshForStmt>() || stmt->is<OffloadedStmt>();
  }

  CFGUseIndex &index_;
  Block *parent_{nullptr};
};

bool CFGUseIndex::enabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("TI_NW_CFG_USE_INDEX");
    return !value || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

CFGUseIndex::~CFGUseIndex() {
  if (!verify_cfg_use_index())
    return;
  if (!enabled())
    std::fprintf(stderr, "CFG use index: off\n");
  else
    std::fprintf(stderr, "CFG use index: verified=%d fallbacks=%d\n",
                 verified_, fallbacks_);
}

void CFGUseIndex::record(Stmt *stmt) {
  for (int i = 0; i < stmt->num_operands(); ++i) {
    if (auto *operand = stmt->operand(i))
      uses_[operand].emplace_back(stmt, i);
  }
}

void CFGUseIndex::inserted(Stmt *stmt) {
  if (!built_ || !supported_)
    return;
  if (stmt->is_container_statement()) {
    supported_ = false;
    return;
  }
  record(stmt);
}

void CFGUseIndex::retired(Stmt *stmt) {
  // The block keeps removed statements alive in its trash bin.
  if (!built_ || !supported_)
    return;
  if (stmt->is_container_statement())
    supported_ = false;
  else
    retired_.insert(stmt);
}

bool CFGUseIndex::in_scope(Block *definition, Stmt *user) const {
  // The subtree visitor descends into these containers without editing
  // their operands. The direct ancestor scan edits every statement.
  if (!(user->is<StructForStmt>() || user->is<MeshForStmt>() ||
        user->is<OffloadedStmt>())) {
    for (auto *block = user->parent; block; block = block->parent_block())
      if (block == definition)
        return true;
  }
  for (auto *block = definition->parent_block(); block;
       block = block->parent_block())
    if (block == user->parent)
      return true;
  return false;
}

void CFGUseIndex::replace(Stmt *from, Stmt *to) {
  if (!built_) {
    auto *root = from->parent;
    while (root->parent_block())
      root = root->parent_block();
    built_ = true;
    Collector collector(*this);
    root->accept(&collector);
  }
  if (!supported_ || !blocks_.count(from->parent)) {
    // The visitor may update a previously indexed operand in an ancestor.
    supported_ = false;
    ++fallbacks_;
    from->replace_usages_with(to);
    return;
  }

  std::vector<Slot> edits;
  auto found = uses_.find(from);
  if (found != uses_.end()) {
    auto candidates = std::move(found->second);
    uses_.erase(found);
    for (const auto &slot : candidates) {
      auto *user = slot.first;
      if (retired_.count(user))
        continue;
      if (in_scope(from->parent, user))
        edits.push_back(slot);
      else
        uses_[from].push_back(slot);
    }
  }

  if (verify_cfg_use_index()) {
    std::vector<Slot> expected;
    StatementUsageReplace enumerate([&](Stmt *stmt) {
      for (int i = 0; i < stmt->num_operands(); ++i)
        if (stmt->operand(i) == from)
          expected.emplace_back(stmt, i);
    });
    enumerate.run(nullptr, from);
    std::sort(expected.begin(), expected.end(), slot_less);
    std::sort(edits.begin(), edits.end(), slot_less);
    if (expected != edits) {
      std::fprintf(stderr,
                   "CFG use index mismatch for statement $%d: "
                   "%zu visitor slots, %zu indexed slots\n",
                   from->id, expected.size(), edits.size());
      std::abort();
    }
    ++verified_;
  }

  for (const auto &[user, i] : edits) {
    user->set_operand(i, to);
    uses_[to].emplace_back(user, i);
  }
}

}  // namespace taichi::lang
