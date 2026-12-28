// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "llvm/IR/Module.h"
#include "taichi/common/serialization.h"

namespace taichi::lang {

class OffloadedTask {
 public:
  std::string name;
  int block_dim{0};
  int grid_dim{0};
  int dynamic_shared_array_bytes{0};

  // If set, the task is a range-for whose trip count the launcher computes
  // from the kernel arguments, and |grid_dim| is the upper limit of the grid.
  // A bound is the i32 at range_*_arg in the kernel's argument struct (a
  // scalar argument, or one axis of an array shape), or the constant range_*
  // if range_*_arg is empty. If not set, the grid is |grid_dim|.
  bool grid_from_args{false};
  int range_begin{0};
  int range_end{0};
  std::vector<int> range_begin_arg;
  std::vector<int> range_end_arg;

  // Number of blocks for a range-for over [begin, end): one thread per
  // iteration, at least one block and at most |max_grid_dim|. Raises an error
  // if |max_grid_dim| or |block_dim| is not positive.
  static int get_range_for_grid_dim(int max_grid_dim,
                                    int block_dim,
                                    std::int64_t begin,
                                    std::int64_t end) {
    TI_ASSERT(max_grid_dim > 0);
    TI_ASSERT(block_dim > 0);
    const std::int64_t num_threads = std::max<std::int64_t>(end - begin, 0);
    const std::int64_t num_blocks = (num_threads + block_dim - 1) / block_dim;
    return (int)std::min<std::int64_t>(max_grid_dim,
                                       std::max<std::int64_t>(num_blocks, 1));
  }

  explicit OffloadedTask(const std::string &name = "",
                         int block_dim = 0,
                         int grid_dim = 0,
                         int dynamic_shared_array_bytes = 0)
      : name(name),
        block_dim(block_dim),
        grid_dim(grid_dim),
        dynamic_shared_array_bytes(dynamic_shared_array_bytes) {};

  // JSON: the kernel offline cache, which holds every field.
  L_JSON_SERDE_FIELDS(name,
                      block_dim,
                      grid_dim,
                      dynamic_shared_array_bytes,
                      grid_from_args,
                      range_begin,
                      range_end,
                      range_begin_arg,
                      range_end_arg)

  // Binary: LLVM AOT module metadata, which keeps the Taichi 1.7.4 layout. A
  // task loaded from it has |grid_from_args| unset.
  TI_IO_DECL {
    TI_IO(name, block_dim, grid_dim, dynamic_shared_array_bytes);
  }
};

struct LLVMCompiledTask {
  std::vector<OffloadedTask> tasks;
  std::unique_ptr<llvm::Module> module{nullptr};
  std::unordered_set<int> used_tree_ids;
  std::unordered_set<int> struct_for_tls_sizes;
  LLVMCompiledTask() = default;
  LLVMCompiledTask(LLVMCompiledTask &&) = default;
  LLVMCompiledTask &operator=(LLVMCompiledTask &&) = default;
  LLVMCompiledTask(std::vector<OffloadedTask> tasks,
                   std::unique_ptr<llvm::Module> module,
                   std::unordered_set<int> used_tree_ids,
                   std::unordered_set<int> struct_for_tls_sizes)
      : tasks(std::move(tasks)),
        module(std::move(module)),
        used_tree_ids(std::move(used_tree_ids)),
        struct_for_tls_sizes(std::move(struct_for_tls_sizes)) {
  }
  LLVMCompiledTask clone() const;
  TI_IO_DEF(tasks);
};

struct LLVMCompiledKernel {
  std::vector<OffloadedTask> tasks;
  std::unique_ptr<llvm::Module> module{nullptr};
  LLVMCompiledKernel() = default;
  LLVMCompiledKernel(LLVMCompiledKernel &&) = default;
  LLVMCompiledKernel &operator=(LLVMCompiledKernel &&) = default;
  LLVMCompiledKernel(std::vector<OffloadedTask> tasks,
                     std::unique_ptr<llvm::Module> module)
      : tasks(std::move(tasks)), module(std::move(module)) {
  }
  LLVMCompiledKernel clone() const;
  TI_IO_DEF(tasks);
};

}  // namespace taichi::lang
