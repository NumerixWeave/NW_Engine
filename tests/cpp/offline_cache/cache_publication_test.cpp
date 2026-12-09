// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include <atomic>
#include <fstream>
#include <iterator>
#include <thread>

#include "gtest/gtest.h"
#include "taichi/common/cleanup.h"
#include "taichi/util/offline_cache.h"

namespace taichi::lang {
namespace {

namespace fs = std::filesystem;

class OfflineCachePublication : public ::testing::Test {
 protected:
  void SetUp() override {
    for (unsigned i = 0;; ++i) {
      auto candidate =
          fs::temp_directory_path() / ("nw-cache-test-" + std::to_string(i));
      if (fs::create_directory(candidate)) {
        dir = candidate;
        break;
      }
    }
    lock_path = (dir / "ticache.lock").string();
    target = (dir / "kernel.tic").string();
    std::ofstream(target) << "old bytes";
  }

  void TearDown() override {
    if (!dir.empty())
      fs::remove_all(dir);
  }

  std::string read_target() {
    std::ifstream in(target, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
  }

  fs::path dir;
  std::string lock_path;
  std::string target;
};

TEST_F(OfflineCachePublication, ReplacesCompleteFile) {
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  ASSERT_TRUE(lock);
#if defined(TI_PLATFORM_WINDOWS)
  // This handle permits replacement. Ordinary Windows readers can block it.
  HANDLE old = CreateFileA(
      target.c_str(), GENERIC_READ,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  ASSERT_NE(old, INVALID_HANDLE_VALUE);
  auto close = make_cleanup([&] { CloseHandle(old); });
#else
  std::ifstream old(target);
  ASSERT_TRUE(old);
#endif
  ASSERT_TRUE(offline_cache::write_cache_file(
      target, lock_path, [&](auto &out) {
        out << "new" << std::flush;
        EXPECT_EQ(read_target(), "old bytes");
        out << " complete bytes";
        return true;
      }));
  EXPECT_EQ(read_target(), "new complete bytes");
#if defined(TI_PLATFORM_WINDOWS)
  char bytes[32];
  DWORD count;
  ASSERT_TRUE(ReadFile(old, bytes, sizeof(bytes), &count, nullptr));
  EXPECT_EQ(std::string(bytes, count), "old bytes");
#else
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(old), {}), "old bytes");
#endif
}

#if defined(TI_PLATFORM_WINDOWS)
TEST_F(OfflineCachePublication, OpenReaderCanBlockReplacement) {
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  ASSERT_TRUE(lock);
  HANDLE reader = CreateFileA(target.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                              nullptr);
  ASSERT_NE(reader, INVALID_HANDLE_VALUE);
  auto close = make_cleanup([&] { CloseHandle(reader); });
  EXPECT_FALSE(offline_cache::write_cache_file(
      target, lock_path, [](auto &out) { return bool(out << "new bytes"); }));
  EXPECT_EQ(read_target(), "old bytes");
  EXPECT_EQ(std::distance(fs::directory_iterator(dir), fs::directory_iterator()),
            2);
}
#else
TEST_F(OfflineCachePublication, ConcurrentReaderSeesOnlyCompleteVersions) {
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  ASSERT_TRUE(lock);
  const std::string a(16384, 'a');
  const std::string b(32768, 'b');
  std::ofstream(target, std::ios::binary) << a;
  std::atomic<unsigned> reads{0};
  std::atomic<bool> done{false};
  std::thread reader([&] {
    while (!done.load()) {
      const auto bytes = read_target();
      EXPECT_TRUE(bytes == a || bytes == b);
      ++reads;
    }
  });
  for (unsigned i = 0; i < 64; ++i) {
    const auto &bytes = i % 2 ? a : b;
    const bool saved = offline_cache::write_cache_file(
        target, lock_path, [&](std::ostream &out) {
          const auto half = bytes.size() / 2;
          out.write(bytes.data(), half).flush();
          const auto before = reads.load();
          while (reads.load() - before < 2)
            std::this_thread::yield();
          return bool(out.write(bytes.data() + half, half));
        });
    EXPECT_TRUE(saved);
    if (!saved)
      break;
  }
  done = true;
  reader.join();
  EXPECT_EQ(read_target(), a);
}
#endif

TEST_F(OfflineCachePublication, FailedWriteKeepsOldFile) {
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  ASSERT_TRUE(lock);
  for (bool stream_failure : {false, true}) {
    EXPECT_FALSE(offline_cache::write_cache_file(
        target, lock_path, [&](auto &out) {
          out << "partial";
          if (stream_failure)
            out.setstate(std::ios::badbit);
          return stream_failure;
        }));
    EXPECT_EQ(read_target(), "old bytes");
    EXPECT_EQ(
        std::distance(fs::directory_iterator(dir), fs::directory_iterator()), 2);
  }
}

TEST_F(OfflineCachePublication, NestedModuleUsesRootLock) {
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  ASSERT_TRUE(lock);
  const auto sub = dir / "sub";
  fs::create_directory(sub);
  const auto module = sub / "kernel.ll";
  ASSERT_TRUE(offline_cache::write_cache_file(
      module.string(), lock_path, [](auto &out) { return bool(out << "IR"); }));
  EXPECT_TRUE(fs::exists(module));
  EXPECT_EQ(std::distance(fs::directory_iterator(sub), fs::directory_iterator()),
            1);
}

TEST_F(OfflineCachePublication, CleansOnlyStaleFilesForHeldLock) {
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  ASSERT_TRUE(lock);
  const auto stale = dir / "ticache.lock.123.0.tmp";
  const auto fresh = dir / "ticache.lock.123.1.tmp";
  const auto other = dir / "metadata.lock.123.0.tmp";
  const auto unrelated = dir / "ticache.lock.notes.tmp";
  for (const auto &path : {stale, fresh, other, unrelated}) {
    std::ofstream{path} << "partial";
    if (path != fresh)
      fs::last_write_time(path, fs::file_time_type::clock::now() -
                                    std::chrono::hours{48});
  }
  offline_cache::remove_stale_cache_files(lock_path);
  EXPECT_FALSE(fs::exists(stale));
  EXPECT_TRUE(fs::exists(fresh));
  EXPECT_TRUE(fs::exists(other));
  EXPECT_TRUE(fs::exists(unrelated));
  EXPECT_TRUE(fs::exists(lock_path));
}

}  // namespace
}  // namespace taichi::lang
