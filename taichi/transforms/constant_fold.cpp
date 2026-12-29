// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include <cmath>
#include <deque>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "taichi/ir/analysis.h"
#include "taichi/ir/ir.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/visitors.h"
#include "taichi/transforms/constant_fold.h"
#include "taichi/program/program.h"

namespace taichi::lang {
namespace {
template <typename T>
T sar(T value, unsigned int amount) {
  return value < 0 ? ~(~value >> amount) : value >> amount;
}

template <typename T>
T shr(T value, unsigned int shift) {
  return static_cast<T>(
      static_cast<typename std::make_unsigned<T>::type>(value) >> shift);
}
}  // namespace

class ConstantFold : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;
  DelayedIRModifier modifier;

  explicit ConstantFold(IRNode *root) : root_(root) {
  }

  static bool is_good_type(DataType dt) {
    // ConstStmt of `bad` types like `i8` is not supported by LLVM.
    // Discussion:
    // https://github.com/taichi-dev/taichi/pull/839#issuecomment-625902727
    if (dt->is_primitive(PrimitiveTypeID::i32) ||
        dt->is_primitive(PrimitiveTypeID::i64) ||
        dt->is_primitive(PrimitiveTypeID::u1) ||
        dt->is_primitive(PrimitiveTypeID::u32) ||
        dt->is_primitive(PrimitiveTypeID::u64) ||
        dt->is_primitive(PrimitiveTypeID::f32) ||
        dt->is_primitive(PrimitiveTypeID::f64))
      return true;
    else
      return false;
  }

  std::optional<TypedConstant> get_scalar_value_to_replace(BinaryOpStmt *stmt,
                                                           ConstStmt *lhs,
                                                           ConstStmt *rhs,
                                                           DataType dst_type) {
    TypedConstant new_constant(dst_type);

    if (stmt->op_type == BinaryOpType::pow) {
      if (is_integral(rhs->ret_type)) {
        auto rhs_val = rhs->val.val_int();
        if (rhs_val < 0 && is_integral(dst_type)) {
          TI_ERROR("Negative exponent in pow(int, int) is not allowed.");
        }
      }
    }

    // Type check should have been done at this point.
    auto dt = lhs->val.dt;

    std::optional<TypedConstant> res = std::nullopt;
    switch (stmt->op_type) {
#define COMMA ,
#define HANDLE_REAL_AND_INTEGRAL_BINARY(OP_TYPE, PREFIX, OP_CPP)              \
  case BinaryOpType::OP_TYPE: {                                               \
    if (dt->is_primitive(PrimitiveTypeID::f32) ||                             \
        dt->is_primitive(PrimitiveTypeID::f64)) {                             \
      res = TypedConstant(dst_type,                                           \
                          PREFIX(lhs->val.val_cast_to_float64()               \
                                     OP_CPP rhs->val.val_cast_to_float64())); \
    } else if (dt->is_primitive(PrimitiveTypeID::i32) ||                      \
               dt->is_primitive(PrimitiveTypeID::i64)) {                      \
      res = TypedConstant(                                                    \
          dst_type, PREFIX(lhs->val.val_int() OP_CPP rhs->val.val_int()));    \
    } else if (dt->is_primitive(PrimitiveTypeID::u32) ||                      \
               dt->is_primitive(PrimitiveTypeID::u64)) {                      \
      res = TypedConstant(                                                    \
          dst_type, PREFIX(lhs->val.val_uint() OP_CPP rhs->val.val_uint()));  \
    } else if (dt->is_primitive(PrimitiveTypeID::u1)) {                       \
      res = TypedConstant(dst_type,                                           \
                          PREFIX(int32(lhs->val.val_uint1())                  \
                                     OP_CPP int32(rhs->val.val_uint1())));    \
    }                                                                         \
    break;                                                                    \
  }

      HANDLE_REAL_AND_INTEGRAL_BINARY(mul, , *)
      HANDLE_REAL_AND_INTEGRAL_BINARY(add, , +)
      HANDLE_REAL_AND_INTEGRAL_BINARY(sub, , -)
      HANDLE_REAL_AND_INTEGRAL_BINARY(floordiv, std::floor, /)
      HANDLE_REAL_AND_INTEGRAL_BINARY(div, , /)
      HANDLE_REAL_AND_INTEGRAL_BINARY(cmp_lt, , <)
      HANDLE_REAL_AND_INTEGRAL_BINARY(cmp_le, , <=)
      HANDLE_REAL_AND_INTEGRAL_BINARY(cmp_gt, , >)
      HANDLE_REAL_AND_INTEGRAL_BINARY(cmp_ge, , >=)
      HANDLE_REAL_AND_INTEGRAL_BINARY(cmp_eq, , ==)
      HANDLE_REAL_AND_INTEGRAL_BINARY(cmp_ne, , !=)

      HANDLE_REAL_AND_INTEGRAL_BINARY(max, std::max, COMMA)
      HANDLE_REAL_AND_INTEGRAL_BINARY(min, std::min, COMMA)
      HANDLE_REAL_AND_INTEGRAL_BINARY(atan2, std::atan2, COMMA)
      HANDLE_REAL_AND_INTEGRAL_BINARY(pow, std::pow, COMMA)
#undef HANDLE_REAL_AND_INTEGRAL_BINARY

#define HANDLE_INTEGRAL_BINARY(OP_TYPE, PREFIX, OP_CPP)                        \
  case BinaryOpType::OP_TYPE: {                                                \
    if (dt->is_primitive(PrimitiveTypeID::i32)) {                              \
      res = TypedConstant(                                                     \
          dst_type, PREFIX(lhs->val.val_int32() OP_CPP rhs->val.val_int32())); \
    } else if (dt->is_primitive(PrimitiveTypeID::i64)) {                       \
      res = TypedConstant(                                                     \
          dst_type, PREFIX(lhs->val.val_int() OP_CPP rhs->val.val_int()));     \
    } else if (dt->is_primitive(PrimitiveTypeID::u32) ||                       \
               dt->is_primitive(PrimitiveTypeID::u64)) {                       \
      res = TypedConstant(                                                     \
          dst_type, PREFIX(lhs->val.val_uint() OP_CPP rhs->val.val_uint()));   \
    }                                                                          \
    break;                                                                     \
  }

      HANDLE_INTEGRAL_BINARY(mod, , %)
      HANDLE_INTEGRAL_BINARY(bit_and, , &)
      HANDLE_INTEGRAL_BINARY(bit_or, , |)
      HANDLE_INTEGRAL_BINARY(bit_xor, , ^)
      HANDLE_INTEGRAL_BINARY(bit_shl, , <<)
      HANDLE_INTEGRAL_BINARY(bit_shr, shr, COMMA)
      HANDLE_INTEGRAL_BINARY(bit_sar, sar, COMMA)
#undef HANDLE_INTEGRAL_BINARY
#undef COMMA

      case BinaryOpType::truediv:
        TI_ERROR("{} should have been lowered.",
                 binary_op_type_name(stmt->op_type));
        break;

      default:
        break;
    }

    return res;
  }

  void visit(BinaryOpStmt *stmt) override {
    auto lhs = stmt->lhs;
    auto rhs = stmt->rhs;

    if (lhs->is<ConstStmt>() && rhs->is<ConstStmt>()) {
      auto typed_constant = get_scalar_value_to_replace(
          stmt, lhs->as<ConstStmt>(), rhs->as<ConstStmt>(), stmt->ret_type);
      if (!typed_constant)
        return;

      TypedConstant new_constant = *typed_constant;
      insert_and_erase(stmt, new_constant);
    } else if (lhs->is<MatrixInitStmt>() && rhs->is<MatrixInitStmt>()) {
      int num_values = rhs->as<MatrixInitStmt>()->values.size();

      std::vector<TypedConstant> typed_constants;
      for (int i = 0; i < num_values; i++) {
        auto scalar_lhs =
            lhs->as<MatrixInitStmt>()->values[i]->cast<ConstStmt>();
        auto scalar_rhs =
            rhs->as<MatrixInitStmt>()->values[i]->cast<ConstStmt>();
        if (!scalar_lhs || !scalar_rhs)
          return;

        auto typed_constant = get_scalar_value_to_replace(
            stmt, scalar_lhs, scalar_rhs, stmt->ret_type.get_element_type());
        if (!typed_constant)
          return;

        TypedConstant new_constant = *typed_constant;
        typed_constants.push_back(new_constant);
      }
      insert_and_erase(stmt, typed_constants);
    }
  }

  std::optional<TypedConstant> get_scalar_value_to_replace(UnaryOpStmt *stmt,
                                                           ConstStmt *operand,
                                                           DataType dst_type) {
    if (stmt->is_cast() && stmt->op_type == UnaryOpType::cast_bits) {
      // An f16 constant holds an f32 value, not the bits of the f16.
      if (dst_type->is_primitive(PrimitiveTypeID::f16) ||
          operand->val.dt->is_primitive(PrimitiveTypeID::f16))
        return std::nullopt;
      TypedConstant new_constant(dst_type);
      new_constant.value_bits = operand->val.value_bits;
      return new_constant;
    }
    const auto dt = operand->val.dt;
    if (!is_good_type(dt))
      return std::nullopt;

    std::optional<TypedConstant> res = std::nullopt;
    switch (stmt->op_type) {
#define HANDLE_REAL_AND_INTEGRAL_UNARY(OP_TYPE, OP_CPP)                \
  case UnaryOpType::OP_TYPE: {                                         \
    if (dt->is_primitive(PrimitiveTypeID::f32) ||                      \
        dt->is_primitive(PrimitiveTypeID::f64)) {                      \
      res = TypedConstant(dst_type, OP_CPP(operand->val.val_float())); \
    } else if (dt->is_primitive(PrimitiveTypeID::i32) ||               \
               dt->is_primitive(PrimitiveTypeID::i64)) {               \
      res = TypedConstant(dst_type, OP_CPP(operand->val.val_int()));   \
    } else if (dt->is_primitive(PrimitiveTypeID::u32) ||               \
               dt->is_primitive(PrimitiveTypeID::u64)) {               \
      res = TypedConstant(dst_type, OP_CPP(operand->val.val_uint()));  \
    }                                                                  \
    break;                                                             \
  }

      HANDLE_REAL_AND_INTEGRAL_UNARY(neg, -)
      HANDLE_REAL_AND_INTEGRAL_UNARY(sqrt, std::sqrt)
      HANDLE_REAL_AND_INTEGRAL_UNARY(round, std::round)
      HANDLE_REAL_AND_INTEGRAL_UNARY(floor, std::floor)
      HANDLE_REAL_AND_INTEGRAL_UNARY(ceil, std::ceil)
      HANDLE_REAL_AND_INTEGRAL_UNARY(abs, std::fabs)
      HANDLE_REAL_AND_INTEGRAL_UNARY(sin, std::sin)
      HANDLE_REAL_AND_INTEGRAL_UNARY(asin, std::asin)
      HANDLE_REAL_AND_INTEGRAL_UNARY(cos, std::cos)
      HANDLE_REAL_AND_INTEGRAL_UNARY(acos, std::acos)
      HANDLE_REAL_AND_INTEGRAL_UNARY(tan, std::tan)
      HANDLE_REAL_AND_INTEGRAL_UNARY(tanh, std::tanh)
      HANDLE_REAL_AND_INTEGRAL_UNARY(log, std::log)
      HANDLE_REAL_AND_INTEGRAL_UNARY(exp, std::exp)
      HANDLE_REAL_AND_INTEGRAL_UNARY(rsqrt, 1.0 / std::sqrt)
      HANDLE_REAL_AND_INTEGRAL_UNARY(erf, std::erf)
      HANDLE_REAL_AND_INTEGRAL_UNARY(erfc, std::erfc)
#undef HANDLE_REAL_AND_INTEGRAL_UNARY

#define HANDLE_INTEGRAL_UNARY(OP_TYPE, OP_CPP)                        \
  case UnaryOpType::OP_TYPE: {                                        \
    if (dt->is_primitive(PrimitiveTypeID::i32) ||                     \
        dt->is_primitive(PrimitiveTypeID::i64)) {                     \
      res = TypedConstant(dst_type, OP_CPP(operand->val.val_int()));  \
    } else if (dt->is_primitive(PrimitiveTypeID::u32) ||              \
               dt->is_primitive(PrimitiveTypeID::u64)) {              \
      res = TypedConstant(dst_type, OP_CPP(operand->val.val_uint())); \
    } else if (dt->is_primitive(PrimitiveTypeID::u1)) {               \
      res = TypedConstant(dst_type, !operand->val.val_uint1());       \
    }                                                                 \
    break;                                                            \
  }

      HANDLE_INTEGRAL_UNARY(bit_not, ~)
      HANDLE_INTEGRAL_UNARY(logic_not, !)
#undef HANDLE_INTEGRAL_UNARY

      case UnaryOpType::cast_value: {
        if (dt->is_primitive(PrimitiveTypeID::f32) ||
            dt->is_primitive(PrimitiveTypeID::f64)) {
          res = TypedConstant(dst_type, operand->val.val_float());
        } else if (dt->is_primitive(PrimitiveTypeID::i32) ||
                   dt->is_primitive(PrimitiveTypeID::i64)) {
          res = TypedConstant(dst_type, operand->val.val_int());
        } else if (dt->is_primitive(PrimitiveTypeID::u32) ||
                   dt->is_primitive(PrimitiveTypeID::u64)) {
          res = TypedConstant(dst_type, operand->val.val_uint());
        } else if (dt->is_primitive(PrimitiveTypeID::u1)) {
          res = TypedConstant(dst_type, operand->val.val_uint1());
        }
        break;
      }
      default:
        return std::nullopt;
    }
    return res;
  }

  void visit(UnaryOpStmt *stmt) override {
    if (stmt->is_cast() && stmt->cast_type == stmt->operand->ret_type) {
      replace_usages(stmt, stmt->operand);
      modifier.erase(stmt);
      return;
    }

    if (auto operand = stmt->operand->cast<ConstStmt>()) {
      auto typed_constant =
          get_scalar_value_to_replace(stmt, operand, stmt->ret_type);
      if (!typed_constant)
        return;

      TypedConstant new_constant = *typed_constant;
      insert_and_erase(stmt, new_constant);
    } else if (auto operand = stmt->operand->cast<MatrixInitStmt>()) {
      std::vector<TypedConstant> typed_constants;
      for (auto &scalar_operand : operand->values) {
        auto const_scalar_operand = scalar_operand->cast<ConstStmt>();
        if (!const_scalar_operand)
          return;

        auto typed_constant = get_scalar_value_to_replace(
            stmt, const_scalar_operand, stmt->ret_type.get_element_type());
        if (!typed_constant)
          return;

        TypedConstant new_constant = *typed_constant;
        typed_constants.push_back(new_constant);
      }
      insert_and_erase(stmt, typed_constants);
    }
  }

  static bool run(IRNode *node) {
    ConstantFold folder(node);
    bool modified = false;

    while (true) {
      node->accept(&folder);
      // The round's insertions and erasures change the IR, so the next round
      // lists the users again.
      folder.users_.clear();
      folder.users_built_ = false;
      if (folder.modifier.modify_ir()) {
        modified = true;
      } else {
        break;
      }
    }

    return modified;
  }

 private:
  // The users of every statement that a replacement may have to rewrite, as
  // (user, operand index) pairs, so that a folded statement's users are
  // found without walking the IR. Built at the first replacement of a round
  // and kept current by replace_usages(). Within a round the IR is not
  // otherwise changed: new statements wait in the modifier, and folded ones
  // stay in their blocks until the round ends.
  IRNode *root_;
  std::unordered_map<Stmt *, std::vector<std::pair<Stmt *, int>>> users_;
  bool users_built_{false};

  // Lists the users under root_ and, like Stmt::replace_usages_with, those
  // directly in the blocks that enclose root_.
  void build_users() {
    users_ = irpass::analysis::gather_statement_usages(root_);
    Block *block = nullptr;
    if (auto *root_block = root_->cast<Block>()) {
      block = root_block->parent_block();
    } else {
      block = root_->as<Stmt>()->parent;
    }
    for (; block != nullptr; block = block->parent_block()) {
      for (auto &stmt : block->statements) {
        if (stmt.get() == root_)
          continue;
        for (int i = 0; i < stmt->num_operands(); i++) {
          if (auto *operand = stmt->operand(i))
            users_[operand].emplace_back(stmt.get(), i);
        }
      }
    }
    users_built_ = true;
  }

  // Whether the blocks of `owner` that StatementUsageReplace visits include
  // `block`. It visits the bodies of loops, both branches of an if and every
  // block of an offloaded statement, and nothing inside other statements.
  static bool usage_replace_enters(Stmt *owner, Block *block) {
    if (owner->is<IfStmt>() || owner->is<OffloadedStmt>())
      return true;
    if (auto *loop = owner->cast<WhileStmt>())
      return block == loop->body.get();
    if (auto *loop = owner->cast<RangeForStmt>())
      return block == loop->body.get();
    if (auto *loop = owner->cast<StructForStmt>())
      return block == loop->body.get();
    if (auto *loop = owner->cast<MeshForStmt>())
      return block == loop->body.get();
    return false;
  }

  // Whether Stmt::replace_usages_with on old_stmt rewrites the operands of
  // user. That walk visits old_stmt's block and the blocks nested in it that
  // usage_replace_enters() allows, where it leaves the operands of
  // struct-for, mesh-for and offloaded statements alone, and then every
  // statement directly in an enclosing block. A user it does not reach keeps
  // old_stmt as its operand.
  static bool reached_by_usage_replace(Stmt *old_stmt, Stmt *user) {
    Block *home = old_stmt->parent;
    Block *block = user->parent;
    if (block == nullptr)
      return false;
    for (auto *outer = home->parent_block(); outer != nullptr;
         outer = outer->parent_block()) {
      if (outer == block)
        return true;
    }
    if (user->is<StructForStmt>() || user->is<MeshForStmt>() ||
        user->is<OffloadedStmt>())
      return false;
    while (block != home) {
      auto *owner = block->parent_stmt();
      if (owner == nullptr || !usage_replace_enters(owner, block))
        return false;
      block = owner->parent;
      if (block == nullptr)
        return false;
    }
    return true;
  }

  // Does what old_stmt->replace_usages_with(new_stmt) does, through the list
  // of old_stmt's users instead of a walk over its block, so the cost no
  // longer grows with the size of the block for every folded statement.
  void replace_usages(Stmt *old_stmt, Stmt *new_stmt) {
    if (!users_built_)
      build_users();
    auto it = users_.find(old_stmt);
    if (it == users_.end())
      return;
    auto old_users = std::move(it->second);
    users_.erase(it);
    std::vector<std::pair<Stmt *, int>> kept;
    std::vector<std::pair<Stmt *, int>> moved;
    for (auto &use : old_users) {
      if (reached_by_usage_replace(old_stmt, use.first)) {
        use.first->replace_operand_with(old_stmt, new_stmt);
        moved.push_back(use);
      } else {
        kept.push_back(use);
      }
    }
    if (!kept.empty())
      users_[old_stmt] = std::move(kept);
    // The rewritten users are listed under new_stmt so that the list stays a
    // complete record of uses. In valid IR no later replacement of the round
    // reads these entries: a new constant is never folded, and the operand
    // of a no-op cast is visited before the cast.
    if (!moved.empty()) {
      auto &new_users = users_[new_stmt];
      new_users.insert(new_users.end(), moved.begin(), moved.end());
    }
  }

  void insert_and_erase(Stmt *stmt, const TypedConstant &new_constant) {
    auto evaluated = Stmt::make<ConstStmt>(new_constant);
    replace_usages(stmt, evaluated.get());
    modifier.insert_before(stmt, std::move(evaluated));
    modifier.erase(stmt);
  }

  void insert_and_erase(Stmt *stmt,
                        const std::vector<TypedConstant> &new_constants) {
    std::vector<Stmt *> values;
    for (auto &new_constant : new_constants) {
      auto const_stmt = Stmt::make<ConstStmt>(new_constant);
      values.push_back(const_stmt.get());
      modifier.insert_before(stmt, std::move(const_stmt));
    }

    auto evaluated = Stmt::make<MatrixInitStmt>(values);
    evaluated->ret_type = stmt->ret_type;

    replace_usages(stmt, evaluated.get());
    modifier.insert_before(stmt, std::move(evaluated));
    modifier.erase(stmt);
  }
};

const PassID ConstantFoldPass::id = "ConstantFoldPass";

namespace irpass {

bool constant_fold(IRNode *root) {
  TI_AUTO_PROF;
  return ConstantFold::run(root);
}

}  // namespace irpass

}  // namespace taichi::lang
