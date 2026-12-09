// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include <cstdint>
#include <cstring>
#include <sstream>

#include "gtest/gtest.h"
#include "taichi/codegen/compiled_kernel_data.h"
#include "taichi/codegen/llvm/ptx_cache.h"

namespace taichi::lang {
namespace {

TEST(OfflineCache, PtxEnvelope) {
  ptx_cache::Parts parts;
  ASSERT_TRUE(ptx_cache::decode("plain ir", parts));
  EXPECT_EQ(parts.ir, "plain ir");
  EXPECT_TRUE(parts.ptx.empty());
  auto bytes = ptx_cache::encode({"kernel ir", "stamp", "kernel ptx"});
  ASSERT_TRUE(ptx_cache::decode(bytes, parts));
  EXPECT_EQ(parts.ir, "kernel ir");
  EXPECT_EQ(parts.stamp, "stamp");
  EXPECT_EQ(parts.ptx, "kernel ptx");
  for (size_t n = ptx_cache::magic.size(); n < bytes.size(); ++n)
    EXPECT_FALSE(ptx_cache::decode(bytes.substr(0, n), parts)) << n;
  EXPECT_FALSE(ptx_cache::decode(bytes + "x", parts));
  bytes[31] = static_cast<char>(0xff);
  EXPECT_FALSE(ptx_cache::decode(bytes, parts));
  bytes[31] = 0;
  bytes[6] = 2;
  EXPECT_FALSE(ptx_cache::decode(bytes, parts));
}

TEST(OfflineCache, CorruptTic) {
  using File = CompiledKernelDataFile;
  File file;
  file.set_arch(Arch::cuda);
  file.set_metadata("{}");
  file.set_src_code("source");
  std::ostringstream out;
  ASSERT_EQ(file.dump(out, "key-build"), File::Err::kNoError);
  const auto bytes = out.str();
  auto load = [](const std::string &contents) {
    std::istringstream in(contents);
    File parsed;
    return parsed.load(in, "key-build");
  };
  ASSERT_EQ(load(bytes), File::Err::kNoError);
  for (size_t n = 0; n < bytes.size(); ++n)
    EXPECT_NE(load(bytes.substr(0, n)), File::Err::kNoError) << n;
  EXPECT_EQ(load(bytes + "extra"), File::Err::kCorruptedFile);
  auto changed = bytes;
  changed[bytes.size() - File::kHashSize - 1] ^= 1;
  EXPECT_EQ(load(changed), File::Err::kCorruptedFile);
  for (auto offset : {File::kHeadSize + sizeof(uint32_t),
                      File::kHeadSize + sizeof(uint32_t) + sizeof(uint64_t)}) {
    changed = bytes;
    uint64_t invalid = uint64_t{1} << 60;
    std::memcpy(changed.data() + offset, &invalid, sizeof(invalid));
    EXPECT_EQ(load(changed), File::Err::kCorruptedFile);
  }

  std::istringstream in(bytes);
  CompiledKernelData::Err err;
  EXPECT_FALSE(CompiledKernelData::load(in, &err, Arch::x64, "key-build"));
  EXPECT_EQ(err, CompiledKernelData::Err::kArchNotMatched);
}

}  // namespace
}  // namespace taichi::lang
