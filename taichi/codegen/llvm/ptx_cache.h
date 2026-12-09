// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace taichi::lang::ptx_cache {

inline constexpr std::string_view magic{"NWPTX\0", 6};

struct Parts {
  std::string_view ir, stamp, ptx;
};

inline std::string encode(const Parts &parts) {
  std::string result(magic);
  result.append("\1\0", 2);
  for (std::uint64_t length :
       {parts.ir.size(), parts.stamp.size(), parts.ptx.size()}) {
    for (int i = 0; i < 8; ++i, length >>= 8)
      result.push_back(static_cast<char>(length & 0xff));
  }
  result.append(parts.ir).append(parts.stamp).append(parts.ptx);
  return result;
}

// Plain IR carries no stamp or PTX. Check each length against the remaining
// bytes before narrowing it or advancing to the next field.
inline bool decode(std::string_view bytes, Parts &parts) {
  parts = {};
  if (bytes.substr(0, magic.size()) != magic) {
    parts.ir = bytes;
    return true;
  }
  if (bytes.size() < 32 || bytes[6] != 1 || bytes[7] != 0)
    return false;
  auto body = bytes.substr(32);
  size_t offset = 8;
  for (auto *part : {&parts.ir, &parts.stamp, &parts.ptx}) {
    std::uint64_t length = 0;
    for (int i = 0; i < 8; ++i)
      length |= std::uint64_t(static_cast<unsigned char>(bytes[offset++]))
                << (8 * i);
    if (length > body.size())
      return false;
    *part = body.substr(0, length);
    body.remove_prefix(length);
  }
  return body.empty() && !parts.stamp.empty() && !parts.ptx.empty();
}

}  // namespace taichi::lang::ptx_cache
