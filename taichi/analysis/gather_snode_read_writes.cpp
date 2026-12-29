// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/ir/ir.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/visitors.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/statements.h"

#include <algorithm>

namespace taichi::lang {

namespace irpass::analysis {

std::vector<SNode *> get_reached_places(Stmt *ptr) {
  auto *component = ptr->cast<MatrixPtrStmt>();
  Stmt *base = component ? component->origin : ptr;
  SNode *first = nullptr;
  if (auto *global_ptr = base->cast<GlobalPtrStmt>()) {
    first = global_ptr->snode;
  } else if (auto *get_ch = base->cast<GetChStmt>()) {
    first = get_ch->output_snode;
  }
  if (first == nullptr)
    return {};
  if (component && !component->component_snodes.empty())
    return component->component_snodes;

  auto *tensor_type = base->ret_type.ptr_removed()->cast<TensorType>();
  if ((!component && !tensor_type) || first->parent == nullptr)
    return {first};

  // The components of a matrix are consecutive children of one SNode.
  auto &siblings = first->parent->ch;
  int begin = 0;
  int end = (int)siblings.size();
  if (tensor_type) {
    begin = first->parent->child_id(first);
    end = std::min(end, begin + tensor_type->get_num_elements());
    if (component && component->offset->is<ConstStmt>()) {
      int index = component->offset->as<ConstStmt>()->val.val_int();
      if (0 <= index && begin + index < end)
        return {siblings[begin + index].get()};
    }
  }
  // A component at an unknown distance from a single place may be any sibling.
  std::vector<SNode *> places;
  for (int i = begin; i < end; i++) {
    places.push_back(siblings[i].get());
  }
  return places;
}

// Returns the set of SNodes that are read or written
std::pair<std::unordered_set<SNode *>, std::unordered_set<SNode *>>
gather_snode_read_writes(IRNode *root) {
  std::pair<std::unordered_set<SNode *>, std::unordered_set<SNode *>> accessed;
  irpass::analysis::gather_statements(root, [&](Stmt *stmt) {
    if (auto *func_call = stmt->cast<FuncCallStmt>()) {
      for (auto *dest : func_call->get_store_destination()) {
        for (auto *place : get_reached_places(dest))
          accessed.second.insert(place);
      }
      return false;
    }
    Stmt *ptr = nullptr;
    bool read = false, write = false;
    if (auto global_load = stmt->cast<GlobalLoadStmt>()) {
      read = true;
      ptr = global_load->src;
    } else if (auto global_store = stmt->cast<GlobalStoreStmt>()) {
      write = true;
      ptr = global_store->dest;
    } else if (auto global_atomic = stmt->cast<AtomicOpStmt>()) {
      read = true;
      write = true;
      ptr = global_atomic->dest;
    }
    if (ptr) {
      for (auto *place : get_reached_places(ptr)) {
        if (read)
          accessed.first.insert(place);
        if (write)
          accessed.second.insert(place);
      }
    }
    return false;
  });
  return accessed;
}
}  // namespace irpass::analysis

}  // namespace taichi::lang
