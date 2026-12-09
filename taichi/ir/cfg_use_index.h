// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#pragma once

#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "taichi/ir/ir.h"

namespace taichi::lang {

class CFGUseIndex {
 public:
  using Slot = std::pair<Stmt *, int>;

  static bool enabled();
  ~CFGUseIndex();
  void replace(Stmt *from, Stmt *to);
  void inserted(Stmt *stmt);
  void retired(Stmt *stmt);

 private:
  class Collector;
  void record(Stmt *stmt);
  bool in_scope(Block *definition, Stmt *user) const;

  std::unordered_map<Stmt *, std::vector<Slot>> uses_;
  std::unordered_set<Block *> blocks_;
  std::unordered_set<Stmt *> retired_;
  bool built_{false};
  bool supported_{true};
  int verified_{0};
  int fallbacks_{0};
};

}  // namespace taichi::lang
