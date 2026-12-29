// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include <cstring>
#include <new>

#include "gtest/gtest.h"

#include "taichi/ir/type_factory.h"

namespace taichi::lang {

TEST(Type, TypeToString) {
  auto f16 = TypeFactory::get_instance().get_primitive_real_type(16);
  EXPECT_EQ(f16->to_string(), "f16");

  auto f32 = TypeFactory::get_instance().get_primitive_real_type(32);
  auto i32 = TypeFactory::get_instance().get_primitive_int_type(32, true);
  auto u32 = TypeFactory::get_instance().get_primitive_int_type(32, false);
  auto u16 = TypeFactory::get_instance().get_primitive_int_type(16, false);
  auto qi5 = TypeFactory::get_instance().get_quant_int_type(5, true, i32);
  auto qu7 = TypeFactory::get_instance().get_quant_int_type(7, false, i32);
  auto qfl = TypeFactory::get_instance().get_quant_float_type(qi5, qu7, f32);

  auto bs1 = TypeFactory::get_instance().get_bit_struct_type(
      /*physical_type=*/u16, /*member_types=*/{qi5, qu7},
      /*member_bit_offsets=*/{0, 5}, /*member_exponents=*/{-1, -1},
      /*member_exponent_users=*/{{}, {}});
  EXPECT_EQ(bs1->to_string(), "bs(0: qi5@0, 1: qu7@5)");

  auto bs2 = TypeFactory::get_instance().get_bit_struct_type(
      /*physical_type=*/u32, /*member_types=*/{qu7, qfl, qu7, qfl},
      /*member_bit_offsets=*/{0, 7, 12, 19},
      /*member_exponents=*/{-1, 0, -1, 2},
      /*member_exponent_users=*/{{1}, {}, {3}, {}});
  EXPECT_EQ(bs2->to_string(),
            "bs(0: qu7@0, 1: qfl(d=qi5 e=qu7 c=f32)@7 exp=0, 2: qu7@12, 3: "
            "qfl(d=qi5 e=qu7 c=f32)@19 exp=2)");

  auto bs3 = TypeFactory::get_instance().get_bit_struct_type(
      /*physical_type=*/u32, /*member_types=*/{qu7, qfl, qfl},
      /*member_bit_offsets=*/{0, 7, 12}, /*member_exponents=*/{-1, 0, 0},
      /*member_exponent_users=*/{{1, 2}, {}, {}});
  EXPECT_EQ(bs3->to_string(),
            "bs(0: qu7@0, 1: qfl(d=qi5 e=qu7 c=f32)@7 shared_exp=0, 2: "
            "qfl(d=qi5 e=qu7 c=f32)@12 shared_exp=0)");

  auto qi1 = TypeFactory::get_instance().get_quant_int_type(1, true, i32);
  auto qa = TypeFactory::get_instance().get_quant_array_type(i32, qi1, 32);
  EXPECT_EQ(qa->to_string(), "qa(qi1x32)");
}

// value_bits of a constant constructed in memory whose bytes are all 0xFF.
template <typename... Args>
uint64 bits_over_ones(const Args &...args) {
  alignas(TypedConstant) unsigned char memory[sizeof(TypedConstant)];
  std::memset(memory, 0xFF, sizeof(memory));
  return (new (memory) TypedConstant(args...))->value_bits;
}

TEST(TypedConstant, ConstructorsDefineAllBytes) {
  EXPECT_EQ(bits_over_ones(), 0u);
  EXPECT_EQ(bits_over_ones(PrimitiveType::f32), 0u);

  EXPECT_EQ(bits_over_ones(float32(1)), 0x3F800000u);
  EXPECT_EQ(bits_over_ones(float64(1)), 0x3FF0000000000000u);
  EXPECT_EQ(bits_over_ones(int8(-1)), 0xFFu);
  EXPECT_EQ(bits_over_ones(int16(-1)), 0xFFFFu);
  EXPECT_EQ(bits_over_ones(int32(-1)), 0xFFFFFFFFu);
  EXPECT_EQ(bits_over_ones(int64(1)), 1u);
  EXPECT_EQ(bits_over_ones(uint1(true)), 1u);
  EXPECT_EQ(bits_over_ones(uint8(1)), 1u);
  EXPECT_EQ(bits_over_ones(uint16(1)), 1u);
  EXPECT_EQ(bits_over_ones(uint32(1)), 1u);
  EXPECT_EQ(bits_over_ones(uint64(1)), 1u);

  for (auto dt : {PrimitiveType::i8, PrimitiveType::i16, PrimitiveType::i32,
                  PrimitiveType::i64, PrimitiveType::u1, PrimitiveType::u8,
                  PrimitiveType::u16, PrimitiveType::u32, PrimitiveType::u64}) {
    EXPECT_EQ(bits_over_ones(dt, 1), 1u) << dt->to_string();
  }
  // An f16 constant holds an f32 value.
  EXPECT_EQ(bits_over_ones(PrimitiveType::f16, 1), 0x3F800000u);
  EXPECT_EQ(bits_over_ones(PrimitiveType::f32, 1), 0x3F800000u);
  EXPECT_EQ(bits_over_ones(PrimitiveType::f64, 1), 0x3FF0000000000000u);
}

}  // namespace taichi::lang
