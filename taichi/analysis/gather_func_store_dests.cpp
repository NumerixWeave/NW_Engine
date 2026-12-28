// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include <stack>
#include "taichi/ir/analysis.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/visitors.h"
#include "taichi/ir/control_flow_graph.h"
#include "taichi/program/function.h"

namespace taichi::lang {

// Gathers the field places that every function stores to and loads from, and
// the SNodes in which it activates and deactivates cells, itself or in the
// functions it calls. A deactivation counts as a store to every place below
// the deactivated SNode: those places read as zero afterwards.
class GatherFuncStoreDests : public BasicStmtVisitor {
 private:
  struct Accesses {
    std::unordered_set<SNode *> stored_places;
    std::unordered_set<SNode *> loaded_places;
    std::unordered_set<SNode *> deactivated_snodes;
    std::unordered_set<SNode *> activated_snodes;

    void merge(Accesses &other) {
      stored_places.merge(other.stored_places);
      loaded_places.merge(other.loaded_places);
      deactivated_snodes.merge(other.deactivated_snodes);
      activated_snodes.merge(other.activated_snodes);
    }
  };
  Accesses results_;
  Function *current_func_;
  struct TarjanData {
    std::unordered_map<Function *, int> func_dfn;
    std::unordered_map<Function *, int> func_low;
    std::unordered_set<Function *> func_in_stack;
    std::stack<Function *> func_stack;
  };
  TarjanData &tarjan_data_;

  static Accesses run(Function *func, TarjanData &tarjan_data) {
    TI_ASSERT(tarjan_data.func_dfn.count(func) == 0);
    tarjan_data.func_dfn[func] = tarjan_data.func_low[func] =
        tarjan_data.func_dfn.size();
    tarjan_data.func_in_stack.insert(func);
    tarjan_data.func_stack.push(func);
    GatherFuncStoreDests searcher(func, tarjan_data);
    func->ir->accept(&searcher);
    if (tarjan_data.func_low[func] == tarjan_data.func_dfn[func]) {
      while (true) {
        auto top = tarjan_data.func_stack.top();
        tarjan_data.func_stack.pop();
        tarjan_data.func_in_stack.erase(top);
        top->stored_places.add(searcher.results_.stored_places);
        top->loaded_places.add(searcher.results_.loaded_places);
        const auto &results = searcher.results_;
        top->deactivated_snodes.insert(results.deactivated_snodes.begin(),
                                       results.deactivated_snodes.end());
        top->activated_snodes.insert(results.activated_snodes.begin(),
                                     results.activated_snodes.end());
        if (top == func) {
          break;
        }
      }
    }
    return searcher.results_;
  }

  // Variables and ndarrays have no places: the former are local or, if passed
  // by reference, named by the call, and so are the latter.
  void add_accesses(Stmt *stmt) {
    using irpass::analysis::get_reached_places;
    for (auto *dest : irpass::analysis::get_store_destination(stmt)) {
      for (auto *place : get_reached_places(dest)) {
        results_.stored_places.insert(place);
      }
    }
    for (auto *src : irpass::analysis::get_load_pointers(stmt)) {
      for (auto *place : get_reached_places(src)) {
        results_.loaded_places.insert(place);
      }
    }
  }

  static void add_places_below(SNode *snode,
                               std::unordered_set<SNode *> &places) {
    if (snode->is_place()) {
      places.insert(snode);
    }
    for (auto &child : snode->ch) {
      add_places_below(child.get(), places);
    }
  }

  void add_activated(SNode *snode) {
    for (; snode != nullptr; snode = snode->parent) {
      if (irpass::analysis::inactive_lookup_is_ambient(snode)) {
        results_.activated_snodes.insert(snode);
      }
    }
  }

  // Deactivations, and activations by a store to a field, an activating
  // lookup or an activate, append or allocate operation. A call adds those of
  // its function separately.
  void add_activity(Stmt *stmt) {
    if (auto *op = stmt->cast<SNodeOpStmt>()) {
      if (op->op_type == SNodeOpType::deactivate) {
        results_.deactivated_snodes.insert(op->snode);
        add_places_below(op->snode, results_.stored_places);
      } else if (SNodeOpStmt::need_activation(op->op_type)) {
        add_activated(op->snode);
      }
      return;
    }
    if (auto *lookup = stmt->cast<SNodeLookupStmt>()) {
      if (lookup->activate) {
        add_activated(lookup->snode);
      }
      return;
    }
    for (auto *dest : irpass::analysis::get_store_destination(stmt)) {
      for (auto *place : irpass::analysis::get_reached_places(dest)) {
        add_activated(place);
      }
    }
  }

  static void run(IRNode *ir, TarjanData &tarjan_data) {
    GatherFuncStoreDests searcher(nullptr, tarjan_data);
    ir->accept(&searcher);
  }

 public:
  using BasicStmtVisitor::visit;

  GatherFuncStoreDests(Function *func, TarjanData &tarjan_data)
      : current_func_(func), tarjan_data_(tarjan_data) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(Stmt *stmt) override {
    if (!current_func_) {
      return;
    }
    add_accesses(stmt);
    add_activity(stmt);
  }

  void visit(FuncCallStmt *stmt) override {
    auto func = stmt->func;
    if (!current_func_) {
      if (!tarjan_data_.func_dfn.count(func)) {
        run(func, tarjan_data_);
      }
      return;
    }
    // What is passed by reference, and the places already known for |func|.
    add_accesses(stmt);
    if (!tarjan_data_.func_dfn.count(func)) {
      auto result = run(func, tarjan_data_);
      results_.merge(result);
      tarjan_data_.func_low[current_func_] = std::min(
          tarjan_data_.func_low[current_func_], tarjan_data_.func_low[func]);
    } else if (tarjan_data_.func_in_stack.count(func)) {
      tarjan_data_.func_low[current_func_] = std::min(
          tarjan_data_.func_low[current_func_], tarjan_data_.func_dfn[func]);
    }
    // Otherwise |func| is complete, and add_accesses() has added its places.
    // Its SNodes, complete or as far as they are known in a recursion:
    results_.deactivated_snodes.insert(func->deactivated_snodes.begin(),
                                       func->deactivated_snodes.end());
    results_.activated_snodes.insert(func->activated_snodes.begin(),
                                     func->activated_snodes.end());
  }

  static void run(IRNode *ir) {
    TarjanData tarjan_data;
    run(ir, tarjan_data);
  }
};

namespace irpass::analysis {
void gather_func_store_dests(IRNode *ir) {
  GatherFuncStoreDests::run(ir);
}

}  // namespace irpass::analysis

}  // namespace taichi::lang
