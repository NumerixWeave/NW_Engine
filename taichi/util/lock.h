// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <system_error>
#include <thread>

#include "taichi/common/platform_macros.h"

#if defined(TI_PLATFORM_WINDOWS)
#include "taichi/platform/windows/windows.h"
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace taichi {

constexpr std::chrono::milliseconds kCacheWriteTimeout{30000};
constexpr std::chrono::milliseconds kCacheSkipTimeout{200};

inline std::chrono::milliseconds cache_lock_timeout(
    std::chrono::milliseconds fallback) {
  static const int override_ms = [] {
    const char *s = std::getenv("TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS");
    if (!s)
      return -1;
    int ms{};
    const auto end = s + std::strlen(s);
    const auto parsed = std::from_chars(s, end, ms);
    return parsed.ec == std::errc{} && parsed.ptr == end && ms >= 0 ? ms : -1;
  }();
  return override_ms < 0 ? fallback : std::chrono::milliseconds{override_ms};
}

// Keep the file so all contenders lock the same inode. The OS releases the
// lock when the last handle closes.
// A forked child keeps the lock until it closes the descriptor, execs or exits.
// Shared POSIX caches require a file system that honors flock across all
// sharing processes. Node-local flock cannot exclude writers on other nodes.
// The file is opened for writing although nothing is written: on NFS an
// exclusive flock is carried by a byte-range lock, which needs a writable
// descriptor.
class CacheFileLock {
 public:
  CacheFileLock(const std::string &path, std::chrono::milliseconds fallback)
      : timeout_(cache_lock_timeout(fallback)) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + timeout_;
#if defined(TI_PLATFORM_WINDOWS)
    handle_ = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                          OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) {
      error_ = {static_cast<int>(GetLastError()), std::system_category()};
      return;
    }
#else
    fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0660);
    if (fd_ < 0) {
      error_ = {errno, std::generic_category()};
      return;
    }
#endif
    for (;;) {
#if defined(TI_PLATFORM_WINDOWS)
      OVERLAPPED offset{};
      locked_ = LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK |
                                        LOCKFILE_FAIL_IMMEDIATELY,
                           0, 1, 0, &offset);
      if (locked_)
        return;
      error_ = {static_cast<int>(GetLastError()), std::system_category()};
      if (error_.value() != ERROR_LOCK_VIOLATION)
        return;
#else
      // flock locks each open file description independently, even when
      // two cache managers in the same process open the same path.
      locked_ = ::flock(fd_, LOCK_EX | LOCK_NB) == 0;
      if (locked_)
        return;
      error_ = {errno, std::generic_category()};
      if (error_.value() != EWOULDBLOCK && error_.value() != EINTR)
        return;
#endif
      const auto now = Clock::now();
      if (now >= deadline) {
        timed_out_ = true;
        return;
      }
      std::this_thread::sleep_until(
          std::min(deadline, now + std::chrono::milliseconds{25}));
    }
  }

  ~CacheFileLock() {
#if defined(TI_PLATFORM_WINDOWS)
    if (handle_ != INVALID_HANDLE_VALUE)
      CloseHandle(handle_);
#else
    if (fd_ >= 0)
      ::close(fd_);
#endif
  }

  CacheFileLock(const CacheFileLock &) = delete;
  CacheFileLock &operator=(const CacheFileLock &) = delete;

  explicit operator bool() const {
    return locked_;
  }

  std::string failure_message() const {
    const auto reason =
        timed_out_ ? "timed out after " + std::to_string(timeout_.count()) + " ms"
                   : "locking is not available here";
    return reason + ": " + std::to_string(error_.value()) + " (" +
           error_.message() + ")";
  }

 private:
  std::chrono::milliseconds timeout_;
  std::error_code error_;
  bool timed_out_{false};
  bool locked_{false};
#if defined(TI_PLATFORM_WINDOWS)
  HANDLE handle_{INVALID_HANDLE_VALUE};
#else
  int fd_{-1};
#endif
};

}  // namespace taichi
