// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>

#include "gtest/gtest.h"

#include "taichi/ir/statements.h"
#include "taichi/ir/ir_builder.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/type_factory.h"
#include "tests/cpp/program/test_program.h"

namespace taichi::lang {

class ConstantFoldTest : public ::testing::Test {
 protected:
  void run_constant_fold() {
    ir = builder.extract_ir();
    ASSERT_TRUE(ir->is<Block>());
    auto *ir_block = ir->as<Block>();
    irpass::type_check(ir_block, CompileConfig());

    irpass::constant_fold(ir_block);
    irpass::die(ir_block);

    EXPECT_EQ(ir_block->size(), 4);
    EXPECT_TRUE(ir_block->statements[1]->is<ConstStmt>());
  }

  IRBuilder builder;
  std::unique_ptr<Block> ir;
};

TEST_F(ConstantFoldTest, UnaryNeg) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_int32(1);
  auto *out = builder.create_neg(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            -1);
}

TEST_F(ConstantFoldTest, UnarySqrt) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_int32(4);
  auto *out = builder.create_sqrt(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            2);
}

TEST_F(ConstantFoldTest, UnaryRound) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(3.4);
  auto *out = builder.create_round(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            3);
}

TEST_F(ConstantFoldTest, UnaryFloor) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(3.4);
  auto *out = builder.create_floor(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            3);
}

TEST_F(ConstantFoldTest, UnaryCeil) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(3.4);
  auto *out = builder.create_ceil(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            4);
}

TEST_F(ConstantFoldTest, UnaryBitCast) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_int32(1);
  auto *out = builder.create_bit_cast(op, PrimitiveType::f32);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              1.4013e-45, 1e-3);
}

TEST_F(ConstantFoldTest, UnaryBitCastDefinesAllBytes) {
  // The operand is constructed in memory whose bytes are all 0xFF.
  alignas(TypedConstant) unsigned char memory[sizeof(TypedConstant)];
  std::memset(memory, 0xFF, sizeof(memory));
  auto *one = new (memory) TypedConstant(1.0f);

  auto block = std::make_unique<Block>();
  auto *operand = block->push_back<ConstStmt>(*one);
  auto *cast = block->push_back<UnaryOpStmt>(UnaryOpType::cast_bits, operand);
  cast->as<UnaryOpStmt>()->cast_type = PrimitiveType::i32;
  irpass::type_check(block.get(), CompileConfig());
  irpass::constant_fold(block.get());

  auto *folded = block->back()->cast<ConstStmt>();
  ASSERT_NE(folded, nullptr);
  EXPECT_EQ(folded->val.val_int32(), 0x3F800000);
  EXPECT_EQ(folded->val.value_bits, 0x3F800000u);
}

TEST_F(ConstantFoldTest, UnaryBitCastOfF16IsNotFolded) {
  for (auto [from, to] : {std::pair{PrimitiveType::f16, PrimitiveType::u16},
                          std::pair{PrimitiveType::u16, PrimitiveType::f16}}) {
    auto block = std::make_unique<Block>();
    auto *operand = block->push_back<ConstStmt>(TypedConstant(from, 1));
    auto *cast = block->push_back<UnaryOpStmt>(UnaryOpType::cast_bits, operand);
    cast->as<UnaryOpStmt>()->cast_type = to;
    irpass::type_check(block.get(), CompileConfig());
    irpass::constant_fold(block.get());
    EXPECT_TRUE(block->back()->is<UnaryOpStmt>());
  }
}

TEST_F(ConstantFoldTest, UnaryAbs) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(-3.4);
  auto *out = builder.create_abs(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              3.4, 1e-4);
}

TEST_F(ConstantFoldTest, UnarySin) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(1);
  auto *out = builder.create_sin(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              0.84147, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryAsin) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(1);
  auto *out = builder.create_asin(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              1.5708, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryCos) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(0.5);
  auto *out = builder.create_cos(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              0.877582, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryAcos) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(0.5);
  auto *out = builder.create_acos(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              1.0471976, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryTan) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(0.5);
  auto *out = builder.create_tan(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              0.546302, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryTanh) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(0.5);
  auto *out = builder.create_tanh(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              0.462117, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryExp) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(0.5);
  auto *out = builder.create_exp(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              1.648721, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryLog) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(4);
  auto *out = builder.create_log(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_NEAR(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
              1.38629, 1e-4);
}

TEST_F(ConstantFoldTest, UnaryBitNot) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_int32(1);
  auto *out = builder.create_not(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            -2);
}

TEST_F(ConstantFoldTest, UnaryLogicNot) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_int32(1);
  auto *out = builder.create_logical_not(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            0);
}

TEST_F(ConstantFoldTest, UnaryCastValue) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_int32(1);
  auto *out = builder.create_cast(op, PrimitiveType::f32);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            1);
}

TEST_F(ConstantFoldTest, UnaryRsqrt) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *op = builder.get_float32(4);
  auto *out = builder.create_rsqrt(op);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            0.5);
}

TEST_F(ConstantFoldTest, BinaryMul) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(1);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_mul(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            2);
}

TEST_F(ConstantFoldTest, BinaryAdd) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *one = builder.get_int32(1);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_add(one, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            3);
}

TEST_F(ConstantFoldTest, BinarySub) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *one = builder.get_int32(1);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_sub(one, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            -1);
}

TEST_F(ConstantFoldTest, BinaryFloorDiv) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *one = builder.get_float32(1);
  auto *rhs = builder.get_float32(2);
  auto *out = builder.create_floordiv(one, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            0);
}

TEST_F(ConstantFoldTest, BinaryDiv) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *one = builder.get_float32(1);
  auto *rhs = builder.get_float32(2);
  auto *out = builder.create_div(one, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            0.5);
}

TEST_F(ConstantFoldTest, BinaryMod) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(3);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_mod(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            1);
}

TEST_F(ConstantFoldTest, BinaryMax) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(3);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_max(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            3);
}

TEST_F(ConstantFoldTest, BinaryMin) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(3);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_min(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            2);
}

TEST_F(ConstantFoldTest, BinaryBitAnd) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(3);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_and(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            2);
}

TEST_F(ConstantFoldTest, BinaryBitOr) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(3);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_or(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            3);
}

TEST_F(ConstantFoldTest, BinaryBitShl) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(3);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_shl(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            12);
}

TEST_F(ConstantFoldTest, BinaryBitShrInt32) {
  auto *x = builder.create_arg_load({0}, get_data_type<int>(), false, 0);
  auto *lhs = builder.get_int32(-1);
  auto *rhs = builder.get_uint32(2);
  auto *out = builder.create_shr(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_int(),
            1073741823);
}

TEST_F(ConstantFoldTest, BinaryBitShrInt64) {
  auto *x = builder.create_arg_load({0}, get_data_type<int64_t>(), false, 0);
  auto *lhs = builder.get_int64(-1);
  auto *rhs = builder.get_uint32(2);
  auto *out = builder.create_shr(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_int(),
            4611686018427387903);
}

TEST_F(ConstantFoldTest, BinaryBitSar) {
  auto *x = builder.create_arg_load({0}, get_data_type<int>(), false, 0);
  auto *lhs = builder.get_int32(-1);
  auto *rhs = builder.get_uint32(2);
  auto *out = builder.create_sar(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_int(), -1);
}

TEST_F(ConstantFoldTest, BinaryCmpLt) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(1);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_cmp_lt(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            1);
}

TEST_F(ConstantFoldTest, BinaryCmpGt) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(2);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_cmp_gt(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            0);
}

TEST_F(ConstantFoldTest, BinaryCmpGe) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(2);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_cmp_ge(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            1);
}

TEST_F(ConstantFoldTest, BinaryCmpEq) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(2);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_cmp_eq(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            1);
}

TEST_F(ConstantFoldTest, BinaryCmpNes) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(2);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_cmp_ne(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            0);
}

TEST_F(ConstantFoldTest, BinaryPow) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(2);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_pow(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            4);
}

TEST_F(ConstantFoldTest, BinaryAtan2) {
  auto *x = builder.create_arg_load({0}, get_data_type<float>(), false, 0);
  auto *lhs = builder.get_int32(0);
  auto *rhs = builder.get_int32(2);
  auto *out = builder.create_atan2(lhs, rhs);
  auto *result = builder.create_sub(x, out);
  builder.create_return(result);

  run_constant_fold();

  EXPECT_EQ(ir->as<Block>()->statements[1]->as<ConstStmt>()->val.val_float(),
            0.);
}
// The tests below check where the users of a folded statement end up. The
// expected text is the printed IR after one run of the pass, with statement
// ids numbered in program order. The new constants are inserted in front of
// the statement they replace, which the pass erases; constants that are no
// longer used stay until dead code elimination removes them.
class ConstantFoldUsersTest : public ::testing::Test {
 protected:
  Stmt *arg_i32() {
    return builder.create_arg_load({0}, PrimitiveType::i32, false, 0);
  }

  // Type-checks the built IR, runs the pass, checks that it reports a change
  // and that a second run finds nothing left, and returns the printed IR.
  std::string fold() {
    ir = builder.extract_ir();
    auto *block = ir->as<Block>();
    irpass::type_check(block, CompileConfig());
    EXPECT_TRUE(irpass::constant_fold(block));
    EXPECT_FALSE(irpass::constant_fold(block));
    return printed();
  }

  std::string printed() {
    irpass::re_id(ir.get());
    std::string text;
    irpass::print(ir.get(), &text);
    return text;
  }

  IRBuilder builder;
  std::unique_ptr<Block> ir;
};

TEST_F(ConstantFoldUsersTest, SeveralUsersInSameBlock) {
  auto *x = arg_i32();
  auto *sum = builder.create_add(builder.get_int32(2), builder.get_int32(3));
  builder.create_add(x, sum);
  builder.create_mul(sum, x);
  builder.create_cmp_lt(x, sum);
  builder.create_sub(sum, x);

  EXPECT_EQ(fold(), R"(kernel {
  <i32> $0 = argload[0]
  <i32> $1 = const 2
  <i32> $2 = const 3
  <i32> $3 = const 5
  <i32> $4 = add $0 $3
  <i32> $5 = mul $3 $0
  <u1> $6 = cmp_lt $0 $3
  <i32> $7 = sub $3 $0
}
)");
}

TEST_F(ConstantFoldUsersTest, UsersInNestedBlocks) {
  auto *x = arg_i32();
  auto *sum = builder.create_add(builder.get_int32(2), builder.get_int32(3));
  auto *loop = builder.create_range_for(builder.get_int32(0), x);
  {
    auto _ = builder.get_loop_guard(loop);
    auto *i = builder.get_loop_index(loop);
    builder.create_add(i, sum);
    auto *branch = builder.create_if(builder.create_cmp_lt(i, x));
    {
      auto _ = builder.get_if_guard(branch, true);
      builder.create_mul(sum, x);
      auto *inner = builder.create_while_true();
      {
        auto _ = builder.get_loop_guard(inner);
        builder.create_sub(x, sum);
        builder.create_break();
      }
    }
    {
      auto _ = builder.get_if_guard(branch, false);
      builder.create_add(sum, i);
    }
  }

  EXPECT_EQ(fold(), R"(kernel {
  <i32> $0 = argload[0]
  <i32> $1 = const 2
  <i32> $2 = const 3
  <i32> $3 = const 5
  <i32> $4 = const 0
  $5 : for in range($4, $0) block_dim=adaptive {
    <i32> $6 = loop $5 index 0
    <i32> $7 = add $6 $3
    <u1> $8 = cmp_lt $6 $0
    $9 : if $8 {
      <i32> $10 = mul $3 $0
      $11 : while true {
        <i32> $12 = sub $0 $3
        <i32> $13 = const 0
        $14 : while control nullptr, $13
      }
    } else {
      <i32> $15 = add $3 $6
    }
  }
}
)");
}

// The folded statement sits in a loop body; later statements of that body
// use it through their own blocks and, for the if, as its condition.
TEST_F(ConstantFoldUsersTest, UsersInLaterSiblingBlocks) {
  auto *x = arg_i32();
  auto *loop = builder.create_range_for(builder.get_int32(0), x);
  {
    auto _ = builder.get_loop_guard(loop);
    auto *flag =
        builder.create_cmp_lt(builder.get_int32(1), builder.get_int32(2));
    auto *first = builder.create_if(flag);
    {
      auto _ = builder.get_if_guard(first, true);
      builder.create_add(x, x);
    }
    auto *second = builder.create_if(builder.create_cmp_eq(x, x));
    {
      auto _ = builder.get_if_guard(second, false);
      builder.create_and(flag, builder.create_cmp_ne(x, x));
    }
    auto *inner = builder.create_while_true();
    {
      auto _ = builder.get_loop_guard(inner);
      builder.create_logical_not(flag);
      builder.create_break();
    }
  }

  EXPECT_EQ(fold(), R"(kernel {
  <i32> $0 = argload[0]
  <i32> $1 = const 0
  $2 : for in range($1, $0) block_dim=adaptive {
    <i32> $3 = const 1
    <i32> $4 = const 2
    <u1> $5 = const true
    $6 : if $5 {
      <i32> $7 = add $0 $0
    }
    <u1> $8 = cmp_eq $0 $0
    $9 : if $8 {
    } else {
      <u1> $10 = cmp_ne $0 $0
      <u1> $11 = bit_and $5 $10
    }
    $12 : while true {
      <u1> $13 = const false
      <i32> $14 = const 0
      $15 : while control nullptr, $14
    }
  }
}
)");
}

// Folding one statement makes its user foldable in the same run.
TEST_F(ConstantFoldUsersTest, ChainOfFolds) {
  auto *x = builder.create_arg_load({0}, PrimitiveType::f32, false, 0);
  auto *sum = builder.create_add(builder.get_int32(2), builder.get_int32(3));
  auto *product = builder.create_mul(sum, builder.get_int32(4));
  auto *negated = builder.create_neg(product);
  auto *as_float = builder.create_cast(negated, PrimitiveType::f32);
  builder.create_add(x, as_float);
  builder.create_mul(as_float, negated);

  EXPECT_EQ(fold(), R"(kernel {
  <f32> $0 = argload[0]
  <i32> $1 = const 2
  <i32> $2 = const 3
  <i32> $3 = const 5
  <i32> $4 = const 4
  <i32> $5 = const 20
  <i32> $6 = const -20
  <f32> $7 = const -20
  <f32> $8 = add $0 $7
  <f32> $9 = const -20
  <f32> $10 = const 400
}
)");
}

// The user of a folded statement is a cast to its own type, which the same
// run replaces by its operand, by then the new constant.
TEST_F(ConstantFoldUsersTest, UserReplacedInSameRun) {
  auto *x = arg_i32();
  auto *sum = builder.create_add(builder.get_int32(2), builder.get_int32(3));
  auto *same = builder.create_cast(sum, PrimitiveType::i32);
  builder.create_add(x, same);
  auto *loop = builder.create_range_for(builder.get_int32(0), same);
  {
    auto _ = builder.get_loop_guard(loop);
    builder.create_mul(same, sum);
  }
  auto *self = builder.create_cast(x, PrimitiveType::i32);
  builder.create_sub(self, same);

  EXPECT_EQ(fold(), R"(kernel {
  <i32> $0 = argload[0]
  <i32> $1 = const 2
  <i32> $2 = const 3
  <i32> $3 = const 5
  <i32> $4 = add $0 $3
  <i32> $5 = const 0
  $6 : for in range($5, $3) block_dim=adaptive {
    <i32> $7 = const 25
  }
  <i32> $8 = sub $0 $3
}
)");
}

TEST_F(ConstantFoldUsersTest, IntegerAndBitOperations) {
  auto *x = arg_i32();
  auto *masked =
      builder.create_and(builder.get_int32(12), builder.get_int32(10));
  auto *shifted =
      builder.create_shr(builder.get_int32(-8), builder.get_int32(28));
  auto *arith = builder.create_sar(builder.get_int32(-8), builder.get_int32(1));
  auto *bits =
      builder.create_bit_cast(builder.get_float32(1.0f), PrimitiveType::i32);
  auto *inverted = builder.create_not(builder.get_int32(5));
  builder.create_add(x, masked);
  builder.create_add(x, shifted);
  builder.create_add(x, arith);
  builder.create_add(x, bits);
  builder.create_add(x, inverted);

  EXPECT_EQ(fold(), R"(kernel {
  <i32> $0 = argload[0]
  <i32> $1 = const 12
  <i32> $2 = const 10
  <i32> $3 = const 8
  <i32> $4 = const -8
  <i32> $5 = const 28
  <i32> $6 = const 15
  <i32> $7 = const -8
  <i32> $8 = const 1
  <i32> $9 = const -4
  <f32> $10 = const 1
  <i32> $11 = const 1065353216
  <i32> $12 = const 5
  <i32> $13 = const -6
  <i32> $14 = add $0 $3
  <i32> $15 = add $0 $6
  <i32> $16 = add $0 $9
  <i32> $17 = add $0 $11
  <i32> $18 = add $0 $13
}
)");
}

TEST_F(ConstantFoldUsersTest, MatrixOperands) {
  auto *x = arg_i32();
  auto *vec2 =
      TypeFactory::get_instance().get_tensor_type({2}, PrimitiveType::i32);
  auto make = [&](Stmt *a, Stmt *b) {
    auto *m = builder.create_matrix_init({a, b});
    m->ret_type = vec2;
    return m;
  };
  auto *lhs = make(builder.get_int32(1), builder.get_int32(2));
  auto *rhs = make(builder.get_int32(3), builder.get_int32(4));
  auto *sum = builder.create_add(lhs, rhs);
  auto *negated = builder.create_neg(sum);
  auto *other = make(x, x);
  builder.create_add(other, negated);
  builder.create_mul(sum, other);

  EXPECT_EQ(fold(), R"(kernel {
  <i32> $0 = argload[0]
  <i32> $1 = const 1
  <i32> $2 = const 2
  <[Tensor (2) i32]> $3 = [$1, $2]
  <i32> $4 = const 3
  <i32> $5 = const 4
  <[Tensor (2) i32]> $6 = [$4, $5]
  <i32> $7 = const 4
  <i32> $8 = const 6
  <[Tensor (2) i32]> $9 = [$7, $8]
  <i32> $10 = const -4
  <i32> $11 = const -6
  <[Tensor (2) i32]> $12 = [$10, $11]
  <[Tensor (2) i32]> $13 = [$0, $0]
  <[Tensor (2) i32]> $14 = add $13 $12
  <[Tensor (2) i32]> $15 = mul $9 $13
}
)");
}

// Sibling blocks of an offloaded statement are outside the reach of the
// usage replacement, so a use in another block of the same offload is left
// pointing at the folded statement after the pass erases it, as the pass did
// before it kept a list of users.
TEST_F(ConstantFoldUsersTest, UseInOtherBlockOfOffloadIsLeft) {
  auto block = std::make_unique<Block>();
  auto *task = block
                   ->push_back<OffloadedStmt>(OffloadedStmt::TaskType::serial,
                                              Arch::x64, nullptr)
                   ->as<OffloadedStmt>();
  task->tls_epilogue = std::make_unique<Block>();
  task->tls_epilogue->set_parent_stmt(task);
  auto *two = task->body->push_back<ConstStmt>(TypedConstant(2));
  auto *three = task->body->push_back<ConstStmt>(TypedConstant(3));
  auto *sum =
      task->body->push_back<BinaryOpStmt>(BinaryOpType::add, two, three);
  sum->ret_type = PrimitiveType::i32;
  auto *inside = task->body->push_back<UnaryOpStmt>(UnaryOpType::neg, sum);
  inside->ret_type = PrimitiveType::i32;
  auto *outside =
      task->tls_epilogue->push_back<BinaryOpStmt>(BinaryOpType::mul, sum, sum);
  outside->ret_type = PrimitiveType::i32;

  EXPECT_TRUE(irpass::constant_fold(block.get()));
  ASSERT_EQ(task->body->size(), 4);
  auto *folded = task->body->statements[2]->cast<ConstStmt>();
  ASSERT_NE(folded, nullptr);
  EXPECT_EQ(folded->val.val_int32(), 5);
  auto *negated = task->body->statements[3]->cast<ConstStmt>();
  ASSERT_NE(negated, nullptr);
  EXPECT_EQ(negated->val.val_int32(), -5);
  EXPECT_EQ(outside->operand(0), sum);
  EXPECT_EQ(outside->operand(1), sum);
}

// The same for a statement folded in the prologue and used in the body.
TEST_F(ConstantFoldUsersTest, UseInBodyOfPrologueStatementIsLeft) {
  auto block = std::make_unique<Block>();
  auto *task = block
                   ->push_back<OffloadedStmt>(OffloadedStmt::TaskType::serial,
                                              Arch::x64, nullptr)
                   ->as<OffloadedStmt>();
  task->tls_prologue = std::make_unique<Block>();
  task->tls_prologue->set_parent_stmt(task);
  auto *two = task->tls_prologue->push_back<ConstStmt>(TypedConstant(2));
  auto *three = task->tls_prologue->push_back<ConstStmt>(TypedConstant(3));
  auto *sum = task->tls_prologue->push_back<BinaryOpStmt>(BinaryOpType::add,
                                                          two, three);
  sum->ret_type = PrimitiveType::i32;
  auto *inside =
      task->tls_prologue->push_back<BinaryOpStmt>(BinaryOpType::mul, sum, two);
  inside->ret_type = PrimitiveType::i32;
  auto *outside = task->body->push_back<UnaryOpStmt>(UnaryOpType::neg, sum);
  outside->ret_type = PrimitiveType::i32;

  EXPECT_TRUE(irpass::constant_fold(block.get()));
  ASSERT_EQ(task->tls_prologue->size(), 4);
  auto *folded = task->tls_prologue->statements[2]->cast<ConstStmt>();
  ASSERT_NE(folded, nullptr);
  EXPECT_EQ(folded->val.val_int32(), 5);
  auto *product = task->tls_prologue->statements[3]->cast<ConstStmt>();
  ASSERT_NE(product, nullptr);
  EXPECT_EQ(product->val.val_int32(), 10);
  ASSERT_EQ(task->body->size(), 1);
  EXPECT_EQ(outside->operand(0), sum);
}

// The pass runs on one branch of an if. Like Stmt::replace_usages_with, it
// rewrites a use directly in the enclosing block, outside the root it was
// given, and leaves a use nested in a later container of that block, which
// the replacement does not reach.
TEST_F(ConstantFoldUsersTest, RootInsideKernelRewritesEnclosingBlock) {
  auto kernel = std::make_unique<Block>();
  auto *one = kernel->push_back<ConstStmt>(TypedConstant(1));
  auto *branch = kernel->push_back<IfStmt>(one)->as<IfStmt>();
  branch->set_true_statements(std::make_unique<Block>());
  auto *root = branch->true_statements.get();
  auto *two = root->push_back<ConstStmt>(TypedConstant(2));
  auto *three = root->push_back<ConstStmt>(TypedConstant(3));
  auto *sum = root->push_back<BinaryOpStmt>(BinaryOpType::add, two, three);
  sum->ret_type = PrimitiveType::i32;
  auto *top = kernel->push_back<BinaryOpStmt>(BinaryOpType::mul, sum, one);
  top->ret_type = PrimitiveType::i32;
  auto *later = kernel->push_back<IfStmt>(one)->as<IfStmt>();
  later->set_true_statements(std::make_unique<Block>());
  auto *nested =
      later->true_statements->push_back<UnaryOpStmt>(UnaryOpType::neg, sum);
  nested->ret_type = PrimitiveType::i32;

  EXPECT_TRUE(irpass::constant_fold(root));
  ASSERT_EQ(root->size(), 3);
  auto *folded = root->statements[2]->cast<ConstStmt>();
  ASSERT_NE(folded, nullptr);
  EXPECT_EQ(folded->val.val_int32(), 5);
  EXPECT_EQ(top->operand(0), folded);
  EXPECT_EQ(top->operand(1), one);
  EXPECT_EQ(nested->operand(0), sum);
  EXPECT_EQ(kernel->size(), 4);
}

}  // namespace taichi::lang
