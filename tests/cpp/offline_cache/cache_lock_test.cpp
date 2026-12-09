// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include "gtest/gtest.h"
#include "taichi/common/cleanup.h"
#include "taichi/util/lock.h"

#if !defined(TI_PLATFORM_WINDOWS)
#include <sys/wait.h>

namespace taichi {
namespace {

TEST(OfflineCacheLock, ExitWithoutCleanupReleasesLock) {
  char path[] = "/tmp/taichi-cache-lock-XXXXXX";
  int fd = ::mkstemp(path);
  ASSERT_GE(fd, 0);
  ::close(fd);
  auto cleanup = make_cleanup([&] { ::unlink(path); });
  const pid_t pid = ::fork();
  ASSERT_NE(pid, -1);
  if (pid == 0) {
    CacheFileLock lock(path, kCacheSkipTimeout);
    ::_exit(lock ? 0 : 1);
  }
  int status{};
  ASSERT_EQ(::waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  ASSERT_EQ(::access(path, F_OK), 0);
  CacheFileLock lock(path, kCacheSkipTimeout);
  EXPECT_TRUE(lock);
}

void check_contention(const std::string &path) {
  using namespace std::chrono;
  {
    CacheFileLock owner(path, kCacheWriteTimeout);
    ASSERT_TRUE(owner);
    ASSERT_EQ(::setenv("TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS", "0", 1), 0);
    CacheFileLock second(path, milliseconds{0});
    EXPECT_FALSE(second);
    EXPECT_NE(second.failure_message().find("timed out after 100 ms"),
              std::string::npos);
    const pid_t pid = ::fork();
    ASSERT_NE(pid, -1);
    if (pid == 0) {
      const auto start = steady_clock::now();
      CacheFileLock contender(path, milliseconds{0});
      const auto elapsed = steady_clock::now() - start;
      const bool timed_out =
          !contender && elapsed >= milliseconds{100} && elapsed < seconds{5};
      ::_exit(timed_out ? 0 : 1);
    }
    int status{};
    ASSERT_EQ(::waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
  }
  CacheFileLock unavailable(path + "/lock", kCacheWriteTimeout);
  EXPECT_FALSE(unavailable);
  const std::error_code error(ENOTDIR, std::generic_category());
  EXPECT_EQ(unavailable.failure_message(),
            "locking is not available here: " + std::to_string(error.value()) +
                " (" + error.message() + ")");
  CacheFileLock next(path, kCacheWriteTimeout);
  EXPECT_TRUE(next);
}

TEST(OfflineCacheLock, ContentionUsesEnvironmentDeadline) {
  // The child inherits the override before its first lock.
  const char *name = "TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS";
  const char *prior = std::getenv(name);
  const bool was_set = prior != nullptr;
  const std::string saved = was_set ? prior : "";
  auto restore = make_cleanup([&] {
    if (was_set)
      ::setenv(name, saved.c_str(), 1);
    else
      ::unsetenv(name);
  });
  ASSERT_EQ(::setenv(name, "100", 1), 0);
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  ASSERT_EXIT(
      {
        char path[] = "/tmp/taichi-cache-lock-XXXXXX";
        int fd = ::mkstemp(path);
        if (fd < 0)
          ::_exit(1);
        ::close(fd);
        check_contention(path);
        ::unlink(path);
        ::_exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

}  // namespace
}  // namespace taichi
#endif
