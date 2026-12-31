// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/program/function.h"
#include "taichi/program/program.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/analysis/offline_cache_util.h"

namespace taichi::lang {

void FieldPlaces::add(const std::unordered_set<SNode *> &places) {
  for (auto *place : places) {
    // Lists of dynamic SNodes are not read or written through loads and stores.
    if (!place->is_place() || !places_.insert(place).second)
      continue;
    // No analysis relates the value of a random number to another index.
    std::vector<Stmt *> indices;
    for (int i = 0; i < place->num_active_indices; i++) {
      stmts_.push_back(
          std::make_unique<RandStmt>(DataType(PrimitiveType::i32)));
      indices.push_back(stmts_.back().get());
    }
    auto ptr = std::make_unique<GlobalPtrStmt>(place, indices,
                                               /*activate=*/false);
    ptr->ret_type.set_is_pointer(true);
    pointers_.push_back(ptr.get());
    stmts_.push_back(std::move(ptr));
  }
}

Function::Function(Program *program, const FunctionKey &func_key)
    : func_key(func_key) {
  this->program = program;
  arch = program->compile_config().arch;
}

void Function::set_function_body(const std::function<void()> &func) {
  // Stays empty if |func| throws.
  ast_serialization_data_.reset();
  context = std::make_unique<FrontendContext>(program->compile_config().arch,
                                              /*is_kernel_=*/false);
  ir = context->get_root();
  ir_stage_ = IRStage::AST;
  compile_error_ = nullptr;

  TI_ASSERT(ir->is<Block>());
  ir->as<Block>()->set_parent_callable(this);

  func();
  finalize_params();
  finalize_rets();

  // The in-memory cache uses the key too, so this does not depend on
  // offline_cache.
  ast_serialization_data_ =
      serialize_function(*this, program->compile_config());
}

void Function::set_function_body(std::unique_ptr<IRNode> func_body) {
  ast_serialization_data_.reset();
  ir = std::move(func_body);

  TI_ASSERT(ir->is<Block>());
  ir->as<Block>()->set_parent_callable(this);

  ir_stage_ = IRStage::InitialIR;
  compile_error_ = nullptr;
}

void Function::set_compile_error(std::exception_ptr error) {
  if (!compile_error_) {
    compile_error_ = std::move(error);
  }
}

void Function::rethrow_compile_error() const {
  if (compile_error_) {
    std::rethrow_exception(compile_error_);
  }
}

std::string Function::get_name() const {
  return func_key.get_full_name();
}

}  // namespace taichi::lang
