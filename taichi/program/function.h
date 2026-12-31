// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>
#include "taichi/ir/ir.h"
#include "taichi/program/callable.h"
#include "taichi/program/function_key.h"

namespace taichi::lang {

class Program;
class SNode;

// A set of field places with one pointer to each, whose indices are unknown.
// The pointers belong to this object and not to the body of a function, whose
// statements are freed while it is optimized.
class FieldPlaces {
 public:
  void add(const std::unordered_set<SNode *> &places);

  [[nodiscard]] const std::unordered_set<SNode *> &places() const {
    return places_;
  }

  [[nodiscard]] const std::vector<Stmt *> &pointers() const {
    return pointers_;
  }

 private:
  std::unordered_set<SNode *> places_;
  std::vector<Stmt *> pointers_;
  std::vector<std::unique_ptr<Stmt>> stmts_;
};

class Function;

// The part of a cache key that comes from one real function: its parameters,
// return types and AST.
struct FunctionAstData {
  std::string data;
  // The real functions called in the body. |data| refers to them by their
  // position in this list.
  std::vector<Function *> callees;
  // Whether the body itself calls a function of a shared library.
  bool calls_shared_object{false};
};

class Function : public Callable {
 public:
  enum class IRStage : int {
    None = 0,
    AST = 1,
    InitialIR = 2,
    BeforeLowerAccess = 3,
    OptimizedIR = 4
  };

  FunctionKey func_key;

  Function(Program *program, const FunctionKey &func_key);

  // Set the function body to a frontend Python function which generates the C++
  // AST.
  void set_function_body(const std::function<void()> &func);

  // Set the function body to a CHI IR.
  void set_function_body(std::unique_ptr<IRNode> func_body);

  [[nodiscard]] std::string get_name() const override;

  // Empty while the body is being built, if that failed, and if the body was
  // not built from an AST.
  const std::optional<FunctionAstData> &try_get_ast_serialization_data() const {
    return ast_serialization_data_;
  }

  void set_ir_stage(IRStage type) {
    ir_stage_ = type;
  }

  IRStage ir_stage() const {
    return ir_stage_;
  }

  // Records the first error of lowering this function or a function that it
  // calls. The body then stays partly lowered and must not be used.
  void set_compile_error(std::exception_ptr error);

  // Throws the recorded error, if there is one.
  void rethrow_compile_error() const;

  // The field places that this function stores to and loads from, itself or in
  // the functions it calls. Variables and ndarrays are arguments of the call.
  FieldPlaces stored_places;
  FieldPlaces loaded_places;

  // The SNodes in which this function, itself or in the functions it calls,
  // deactivates cells, and the pointer, hash and dynamic SNodes in which it
  // may activate cells. The places below a deactivated SNode are also in
  // |stored_places|.
  std::unordered_set<SNode *> deactivated_snodes;
  std::unordered_set<SNode *> activated_snodes;

 private:
  IRStage ir_stage_{IRStage::None};
  std::exception_ptr compile_error_;
  std::optional<FunctionAstData> ast_serialization_data_;
};

}  // namespace taichi::lang
