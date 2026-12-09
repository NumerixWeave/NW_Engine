// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/util/offline_cache.h"

#include <atomic>
#include <fstream>
#include <mutex>
#include <regex>

#include "picosha2.h"

#if !defined(TI_PLATFORM_WINDOWS)
#include <sys/stat.h>
#endif

namespace taichi::lang::offline_cache {

constexpr std::size_t offline_cache_key_length = 65;
constexpr std::size_t min_mangled_name_length = offline_cache_key_length + 2;

std::string cache_digest(const uint8 *bytes, std::size_t size) {
  picosha2::hash256_one_by_one hasher;
  hasher.process(bytes, bytes + size);
  hasher.finish();
  return picosha2::get_hash_hex_string(hasher);
}

namespace {
std::mutex build_id_mutex;
std::string build_id_override;

std::string reserve_cache_temp(const std::string &path,
                               const std::string &prefix,
                               unsigned create_mode) {
  static std::atomic<uint64_t> sequence{0};
  const auto pid = static_cast<unsigned>(PID::get_pid());
#if !defined(TI_PLATFORM_WINDOWS)
  struct stat existing{};
  const bool replacing = ::stat(path.c_str(), &existing) == 0;
  if (replacing)
    create_mode = existing.st_mode & 0777;
  else if (errno != ENOENT)
    return {};
#endif
  for (;;) {
    auto temp = fmt::format("{}.{}.{}.tmp", prefix, pid, sequence.fetch_add(1));
    // Exclusive creation also handles a pid reused after a writer died.
#if defined(TI_PLATFORM_WINDOWS)
    if (auto *file = std::fopen(temp.c_str(), "wbx")) {
      if (std::fclose(file) == 0)
        return temp;
      taichi::remove(temp);
      return {};
    }
#else
    int fd = ::open(temp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC,
                    create_mode);
    if (fd >= 0) {
      const bool ok = !replacing || ::fchmod(fd, create_mode) == 0;
      if (::close(fd) == 0 && ok)
        return temp;
      taichi::remove(temp);
      return {};
    }
#endif
    if (errno != EEXIST)
      return {};
  }
}
}  // namespace

// Rename makes each completed write visible at once. No fsync is needed for
// this rebuildable cache: losing an entry only costs a recompile.
// On Windows an open reader can block replacement. The old file stays in
// place and the temporary file is removed.
bool write_cache_file(const std::string &path,
                      const std::string &lock_path,
                      const std::function<bool(std::ostream &)> &write,
                      std::ios::openmode mode,
                      unsigned create_mode) {
  namespace fs = std::filesystem;
  const auto dir = fs::path(path).parent_path();
  const fs::path lock(lock_path);
  // Nested AOT outputs use the module root lock and a separate temp prefix.
  auto prefix = lock_path;
  if (dir != lock.parent_path()) {
    prefix = path + ".aot";
    remove_stale_cache_files(prefix);
  }
  const auto temp = reserve_cache_temp(path, prefix, create_mode);
  if (temp.empty())
    return false;
  auto cleanup = make_cleanup([&] { taichi::remove(temp); });
  std::ofstream out(temp, mode);
  if (!out || !write(out))
    return false;
  out.flush();
  out.close();
  if (!out)
    return false;
#if defined(TI_PLATFORM_WINDOWS)
  return MoveFileExW(std::filesystem::path(temp).c_str(),
                     std::filesystem::path(path).c_str(),
                     MOVEFILE_REPLACE_EXISTING);
#else
  return std::rename(temp.c_str(), path.c_str()) == 0;
#endif
}

void remove_stale_cache_files(const std::string &lock_path) {
  namespace fs = std::filesystem;
  // A day leaves ample time for a single write. The lock excludes even a
  // suspended writer, and its name separates caches sharing a directory.
  constexpr std::chrono::hours kStaleCacheTempAge{24};
  static const std::regex temp_suffix{R"([0-9]+\.[0-9]+\.tmp)"};
  const auto cutoff = fs::file_time_type::clock::now() - kStaleCacheTempAge;
  const fs::path lock(lock_path);
  const auto prefix = lock.filename().string() + ".";
  std::error_code ec;
  for (fs::directory_iterator it(lock.parent_path(), ec), end; !ec && it != end;
       it.increment(ec)) {
    const auto &path = it->path();
    const auto name = path.filename().string();
    if (name.compare(0, prefix.size(), prefix) != 0 ||
        !std::regex_match(name.begin() + prefix.size(), name.end(), temp_suffix))
      continue;
    std::error_code error;
    if (fs::is_regular_file(fs::symlink_status(path, error)) &&
        fs::last_write_time(path, error) < cutoff && !error)
      fs::remove(path, error);
  }
}

std::string metadata_build_id() {
  {
    std::lock_guard<std::mutex> lock(build_id_mutex);
    if (!build_id_override.empty()) {
      return build_id_override;
    }
  }
  return taichi::get_commit_hash();
}

void set_metadata_build_id_override(const std::string &build_id) {
  std::lock_guard<std::mutex> lock(build_id_mutex);
  build_id_override = build_id;
}

void disable_offline_cache_if_needed(CompileConfig *config) {
  TI_ASSERT(config);
  if (config->offline_cache) {
    if (config->print_preprocessed_ir || config->print_ir ||
        config->print_accessor_ir) {
      config->offline_cache = false;
      TI_WARN(
          "Disable offline_cache because print_preprocessed_ir or print_ir or "
          "print_accessor_ir is enabled");
    }
  }
}

std::string get_cache_path_by_arch(const std::string &base_path, Arch arch) {
  std::string subdir;
  if (arch_uses_llvm(arch)) {
    subdir = kLlvmCachSubPath;
  } else if (arch_uses_spirv(arch)) {
    subdir = kSpirvCacheSubPath;
  } else if (arch == Arch::dx12) {
    subdir = "dx12";
  } else {
    return base_path;
  }
  return taichi::join_path(base_path, subdir);
}

std::string mangle_name(const std::string &primal_name,
                        const std::string &key) {
  // Result: {primal_name}{key: char[65]}_{(checksum(primal_name)) ^
  // checksum(key)}
  if (key.size() != offline_cache_key_length) {
    return primal_name;
  }
  std::size_t checksum1{0}, checksum2{0};
  for (auto &e : primal_name) {
    checksum1 += std::size_t(e);
  }
  for (auto &e : key) {
    checksum2 += std::size_t(e);
  }
  return fmt::format("{}{}_{}", primal_name, key, checksum1 ^ checksum2);
}

bool try_demangle_name(const std::string &mangled_name,
                       std::string &primal_name,
                       std::string &key) {
  if (mangled_name.size() < min_mangled_name_length) {
    return false;
  }

  std::size_t checksum{0}, checksum1{0}, checksum2{0};
  auto pos = mangled_name.find_last_of('_');
  if (pos == std::string::npos) {
    return false;
  }
  try {
    checksum = std::stoull(mangled_name.substr(pos + 1));
  } catch (const std::exception &) {
    return false;
  }

  std::size_t i = 0, primal_len = pos - offline_cache_key_length;
  for (i = 0; i < primal_len; ++i) {
    checksum1 += (int)mangled_name[i];
  }
  for (; i < pos; ++i) {
    checksum2 += (int)mangled_name[i];
  }
  if ((checksum1 ^ checksum2) != checksum) {
    return false;
  }

  primal_name = mangled_name.substr(0, primal_len);
  key = mangled_name.substr(primal_len, offline_cache_key_length);
  TI_ASSERT(key.size() == offline_cache_key_length);
  TI_ASSERT(primal_name.size() + key.size() == pos);
  return true;
}

std::size_t clean_offline_cache_files(const std::string &path) {
  std::vector<const char *> sub_dirs = {kLlvmCachSubPath, kSpirvCacheSubPath,
                                        kMetalCacheSubPath};

  auto is_cache_filename = [](const std::string &name) {
    const auto ext = taichi::filename_extension(name);
    return ext == kLlvmCacheFilenameBCExt || ext == kLlvmCacheFilenameLLExt ||
           ext == kSpirvCacheFilenameExt || ext == kMetalCacheFilenameExt ||
           ext == kTiCacheFilenameExt || ext == "tcb";
  };

  std::size_t count = 0;

  // Temp implementation. We will refactor the offline cache
  taichi::traverse_directory(
      path, [&count, &sub_dirs, &is_cache_filename, &path](
                const std::string &name, bool is_dir) {
        if (is_dir) {  // ~/.cache/taichi/ticache/llvm ...
          for (auto subdir : sub_dirs) {
            auto subpath = taichi::join_path(path, subdir);

            if (taichi::path_exists(subpath)) {
              taichi::traverse_directory(
                  subpath, [&count, &is_cache_filename, &subpath](
                               const std::string &name, bool is_dir) {
                    if (is_cache_filename(name) && !is_dir) {
                      const auto fpath = taichi::join_path(subpath, name);
                      TI_TRACE("Removing {}", fpath);
                      bool ok = taichi::remove(fpath);
                      count += ok ? 1 : 0;
                      TI_WARN_IF(!ok, "Remove {} failed", fpath);
                    }
                  });
            }
          }
        } else if (is_cache_filename(name)) {
          const auto fpath = taichi::join_path(path, name);
          TI_TRACE("Removing {}", fpath);
          bool ok = taichi::remove(fpath);
          count += ok ? 1 : 0;
          TI_WARN_IF(!ok, "Remove {} failed", fpath);
        }
      });

  return count;
}

}  // namespace taichi::lang::offline_cache
