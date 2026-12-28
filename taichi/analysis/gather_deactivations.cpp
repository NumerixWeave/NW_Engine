// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/ir/ir.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/visitors.h"
#include "taichi/program/function.h"

namespace taichi::lang {

class GatherDeactivations : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  std::unordered_set<SNode *> snodes;
  IRNode *root;
  bool include_calls;

  GatherDeactivations(IRNode *root, bool include_calls)
      : root(root), include_calls(include_calls) {
  }

  void visit(SNodeOpStmt *stmt) override {
    if (stmt->op_type == SNodeOpType::deactivate) {
      if (snodes.find(stmt->snode) == snodes.end()) {
        snodes.insert(stmt->snode);
      }
    }
  }

  void visit(FuncCallStmt *stmt) override {
    if (include_calls) {
      const auto &called = stmt->func->deactivated_snodes;
      snodes.insert(called.begin(), called.end());
    }
  }

  std::unordered_set<SNode *> run() {
    root->accept(this);
    return snodes;
  }
};

// Gathers the pointer, hash and dynamic SNodes in which cells may be
// activated: by an activating pointer or lookup, by an activate, append or
// allocate operation, or in a called function.
class GatherActivations : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  std::unordered_set<SNode *> snodes;

  GatherActivations() {
    allow_undefined_visitor = true;
  }

  void add_with_ancestors(SNode *snode) {
    for (; snode != nullptr; snode = snode->parent) {
      if (irpass::analysis::inactive_lookup_is_ambient(snode)) {
        snodes.insert(snode);
      }
    }
  }

  void visit(GlobalPtrStmt *stmt) override {
    if (stmt->activate) {
      add_with_ancestors(stmt->snode);
    }
  }

  void visit(SNodeLookupStmt *stmt) override {
    if (stmt->activate) {
      add_with_ancestors(stmt->snode);
    }
  }

  void visit(SNodeOpStmt *stmt) override {
    if (SNodeOpStmt::need_activation(stmt->op_type)) {
      add_with_ancestors(stmt->snode);
    }
  }

  void visit(FuncCallStmt *stmt) override {
    const auto &called = stmt->func->activated_snodes;
    snodes.insert(called.begin(), called.end());
  }
};

namespace irpass::analysis {
std::unordered_set<SNode *> gather_deactivations(IRNode *root) {
  GatherDeactivations gather(root, /*include_calls=*/false);
  return gather.run();
}

std::unordered_set<SNode *> gather_deactivations_with_calls(IRNode *root) {
  GatherDeactivations gather(root, /*include_calls=*/true);
  return gather.run();
}

std::unordered_set<SNode *> gather_activations(IRNode *root) {
  GatherActivations gather;
  root->accept(&gather);
  return gather.snodes;
}

bool inactive_lookup_is_ambient(const SNode *snode) {
  return snode->type == SNodeType::pointer || snode->type == SNodeType::hash ||
         snode->type == SNodeType::dynamic;
}
}  // namespace irpass::analysis

}  // namespace taichi::lang
