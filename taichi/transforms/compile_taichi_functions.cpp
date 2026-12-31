// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/ir/transforms.h"
#include "taichi/ir/visitors.h"
#include "taichi/ir/statements.h"
#include "taichi/program/function.h"
#include "taichi/program/compile_config.h"

namespace taichi::lang {

class CompileTaichiFunctions : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  CompileTaichiFunctions(const CompileConfig &compile_config,
                         Function::IRStage target_stage)
      : compile_config_(compile_config), target_stage_(target_stage) {
  }

  void visit(FuncCallStmt *stmt) override {
    auto *func = stmt->func;
    // Functions are lowered in place and once, so a failed one cannot be
    // compiled again: every later use reports its first error.
    func->rethrow_compile_error();
    const auto ir_type = func->ir_stage();
    if (ir_type < target_stage_) {
      try {
        irpass::compile_function(func->ir.get(), compile_config_, func,
                                 /*autodiff_mode=*/AutodiffMode::kNone,
                                 /*verbose=*/compile_config_.print_ir,
                                 target_stage_);
        func->ir->accept(this);
      } catch (...) {
        // Keep the error so callers and later uses of the partly lowered body fail
        // consistently.
        func->set_compile_error(std::current_exception());
        throw;
      }
    }
  }

  static void run(IRNode *ir,
                  const CompileConfig &compile_config,
                  Function::IRStage target_stage) {
    CompileTaichiFunctions ctf{compile_config, target_stage};
    ir->accept(&ctf);
  }

 private:
  const CompileConfig &compile_config_;
  Function::IRStage target_stage_;
};

namespace irpass {

void compile_taichi_functions(IRNode *ir,
                              const CompileConfig &compile_config,
                              Function::IRStage target_stage) {
  TI_AUTO_PROF;
  CompileTaichiFunctions::run(ir, compile_config, target_stage);
}

}  // namespace irpass

}  // namespace taichi::lang
