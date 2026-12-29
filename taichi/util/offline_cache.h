// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <cstdint>
#include <ctime>
#include <functional>
#include <ostream>
#include <queue>
#include <string>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "taichi/common/core.h"
#include "taichi/common/cleanup.h"
#include "taichi/common/version.h"
#include "taichi/rhi/arch.h"
#include "taichi/util/io.h"
#include "taichi/util/lock.h"
#include "taichi/program/compile_config.h"
#include "taichi/system/profiler.h"

namespace taichi::lang {
namespace offline_cache {

constexpr char kLlvmCacheFilenameLLExt[] = "ll";
constexpr char kLlvmCacheFilenameBCExt[] = "bc";
constexpr char kSpirvCacheFilenameExt[] = "spv";
constexpr char kMetalCacheFilenameExt[] = "metal";
constexpr char kTiCacheFilenameExt[] = "tic";
constexpr char kLlvmCachSubPath[] = "llvm";
constexpr char kSpirvCacheSubPath[] = "gfx";
constexpr char kMetalCacheSubPath[] = "metal";

// The caller holds the lock at lock_path for staging, publication and cleanup.
bool write_cache_file(const std::string &path,
                      const std::string &lock_path,
                      const std::function<bool(std::ostream &)> &write,
                      std::ios::openmode mode = std::ios::binary,
                      unsigned create_mode = 0666);
void remove_stale_cache_files(const std::string &lock_path);

using Version = std::uint16_t[3];  // {MAJOR, MINOR, PATCH}

// Metadata files begin with a version field. Taichi 1.7.4 writes {1, 7, 4}
// there and rejects a file with any other value before parsing the rest.
// Every NW Engine build also reports 1.7.4, so that check cannot tell two
// fork builds apart. Metadata types that declare a `build_id` member (the
// kernel offline cache) therefore use a fork layout: their version field
// holds a stamp of their own, followed by the id of the build that wrote
// the file:
//
//   {kForkMetadataMark, kForkMetadataFormat, 0}, build id, upstream fields
//
// Metadata types without `build_id` (LLVM AOT modules) keep the Taichi 1.7.4
// layout and version check unchanged.
//
// Fork metadata ends with a SHA-256 checksum over the serialized bytes.
// Readers check the version before decoding layout-specific fields.
constexpr std::uint16_t kForkMetadataMark = 0x4E57;  // ASCII "NW"
constexpr std::uint16_t kForkMetadataFormat = 2;

// Id of the build whose metadata this process accepts and writes: the source
// commit embedded at configure time (TI_COMMIT_HASH), unless a test override
// is set.
std::string metadata_build_id();

// Replaces metadata_build_id() for the rest of the process; an empty string
// restores the build's own id. Only for tests that simulate a cache written
// by another build.
void set_metadata_build_id_override(const std::string &build_id);

// The leading fields of every metadata file in the fork layout.
struct MetadataHeader {
  Version version{};
  std::string build_id;

  TI_IO_DEF(version, build_id);
};

// True for metadata types in the fork layout, which declare `build_id`
// directly after `version` in their TI_IO_DEF.
template <typename MetadataType, typename = void>
struct uses_fork_metadata_layout : std::false_type {};

template <typename MetadataType>
struct uses_fork_metadata_layout<
    MetadataType,
    std::void_t<decltype(std::declval<MetadataType &>().build_id)>>
    : std::true_type {};

std::string cache_digest(const uint8 *bytes, std::size_t size);

template <typename MetadataType>
bool write_cache_metadata(const MetadataType &data,
                          const std::string &path,
                          const std::string &lock_path) {
  return write_cache_file(path, lock_path, [&](std::ostream &out) {
    BinaryOutputSerializer writer;
    writer.initialize();
    writer(data);
    writer.finalize();
    writer.write_to_stream(out);
    if constexpr (uses_fork_metadata_layout<MetadataType>::value)
      out << cache_digest(writer.data.data(), writer.head);
    return out.good();
  });
}

inline bool is_fork_metadata_version(const Version &ver) {
  return ver[0] == kForkMetadataMark && ver[1] == kForkMetadataFormat &&
         ver[2] == 0;
}

inline bool is_taichi_metadata_version(const Version &ver) {
  return ver[0] == TI_VERSION_MAJOR && ver[1] == TI_VERSION_MINOR &&
         ver[2] == TI_VERSION_PATCH;
}

// Marks fork-layout metadata as written by this build. Writers stamp the
// metadata they create; metadata loaded from a file already carries the same
// marks, since loading accepts nothing else.
template <typename MetadataType>
void stamp_metadata(MetadataType &data) {
  static_assert(uses_fork_metadata_layout<MetadataType>::value);
  data.version[0] = kForkMetadataMark;
  data.version[1] = kForkMetadataFormat;
  data.version[2] = 0;
  data.build_id = metadata_build_id();
}

enum CleanCacheFlags {
  NotClean = 0b000,
  CleanOldVersion = 0b001,
  CleanOldUsed = 0b010,
  CleanOldCreated = 0b100
};

enum CleanCachePolicy {
  Never = NotClean,
  OnlyOldVersion = CleanOldVersion,
  LRU = CleanOldVersion | CleanOldUsed,
  FIFO = CleanOldVersion | CleanOldCreated
};

inline CleanCachePolicy string_to_clean_cache_policy(const std::string &str) {
  if (str == "never") {
    return Never;
  } else if (str == "version") {
    return OnlyOldVersion;
  } else if (str == "lru") {
    return LRU;
  } else if (str == "fifo") {
    return FIFO;
  }
  return Never;
}

template <typename KernelMetadataType>
struct Metadata {
  using KernelMetadata = KernelMetadataType;

  Version version{};
  std::string build_id;
  std::size_t size{0};  // byte
  std::unordered_map<std::string, KernelMetadata> kernels;

  // NOTE: "version" and "build_id" must be the first fields to be serialized
  // (see MetadataHeader)
  TI_IO_DEF(version, build_id, size, kernels);
};

enum class LoadMetadataError {
  kNoError,
  kCorrupted,
  kFileNotFound,
  kVersionNotMatched,
  // The file may exist but could not be read, so its contents are unknown.
  // Callers must neither replace it nor remove the files it lists.
  kUnavailable,
};

template <typename MetadataType>
inline LoadMetadataError load_metadata_with_checking(
    MetadataType &result,
    const std::string &filepath) {
  std::ifstream in(filepath, std::ios::binary | std::ios::ate);
  auto unavailable = [&] {
    TI_DEBUG("Offline cache metadata file {} could not be read", filepath);
    return LoadMetadataError::kUnavailable;
  };
  if (!in) {
    // A stream does not say why it failed to open. Only a path that is known
    // to be absent counts as missing.
    std::error_code ec;
    if (std::filesystem::status(filepath, ec).type() !=
        std::filesystem::file_type::not_found)
      return unavailable();
    TI_DEBUG("Offline cache metadata file {} not found", filepath);
    return LoadMetadataError::kFileNotFound;
  }

  using VerType = std::remove_reference_t<decltype(result.version)>;
  static_assert(std::is_same_v<VerType, Version>);

  auto corrupted = [&] {
    TI_DEBUG("Offline cache metadata file {} has invalid length or contents",
             filepath);
    return LoadMetadataError::kCorrupted;
  };
  const std::streamoff size = in.tellg();
  if (size < 0)
    return unavailable();
  std::vector<uint8> bytes;
  constexpr std::size_t digest_size = 64;
  constexpr bool fork_layout = uses_fork_metadata_layout<MetadataType>::value;
  constexpr auto min_size = sizeof(std::size_t) + sizeof(VerType) +
                            (fork_layout ? sizeof(std::size_t) + digest_size
                                         : 0);
  if (size < static_cast<std::streamoff>(min_size) ||
      static_cast<uint64_t>(size) > bytes.max_size()) {
    // Some systems open a directory for reading and report a size for it.
    std::error_code ec;
    return std::filesystem::is_regular_file(filepath, ec) ? corrupted()
                                                          : unavailable();
  }
  try {
    bytes.resize(static_cast<std::size_t>(size));
  } catch (const std::bad_alloc &) {
    return unavailable();
  }
  // Writers replace the file by rename, so an open file keeps its length and
  // a short read is an I/O error, not damage.
  in.seekg(0);
  if (!in.read(reinterpret_cast<char *>(bytes.data()), size))
    return unavailable();
  auto length = bytes.size();
  if constexpr (fork_layout) {
    // Verify the whole JIT payload before the serializer reads any field.
    length -= digest_size;
    const auto digest = cache_digest(bytes.data(), length);
    if (!std::equal(digest.begin(), digest.end(), bytes.begin() + length))
      return corrupted();
  }

  VerType ver{};
  if (!read_from_binary(ver, bytes.data(), length, false))
    return corrupted();
  if constexpr (fork_layout) {
    if (!is_fork_metadata_version(ver)) {
      TI_DEBUG(
          "The offline cache metadata file {} has another version or layout "
          "(version field={}.{}.{})",
          filepath, ver[0], ver[1], ver[2]);
      return LoadMetadataError::kVersionNotMatched;
    }

    // Kernels compiled by another build may differ in code generation even
    // though both builds report the same Taichi version. Such a file is
    // reported like an old version, so callers ignore it and the cache
    // cleaner removes it.
    MetadataHeader header;
    if (!read_from_binary(header, bytes.data(), length, false)) {
      return corrupted();
    }
    if (header.build_id != metadata_build_id()) {
      TI_DEBUG(
          "The offline cache metadata file {} was written by another build "
          "(build id {}, this build {})",
          filepath, header.build_id, metadata_build_id());
      return LoadMetadataError::kVersionNotMatched;
    }
  } else {
    if (!is_taichi_metadata_version(ver)) {
      TI_DEBUG("The offline cache metadata file {} is old (version={}.{}.{})",
               filepath, ver[0], ver[1], ver[2]);
      return LoadMetadataError::kVersionNotMatched;
    }
  }
  MetadataType parsed;
  if (!read_from_binary(parsed, bytes.data(), length))
    return corrupted();
  result = std::move(parsed);
  return LoadMetadataError::kNoError;
}

struct CacheCleanerConfig {
  std::string path;
  CleanCachePolicy policy;
  int max_size{0};
  double cleaning_factor{0.f};
  std::string metadata_filename;
  std::string debugging_metadata_filename;
  std::string metadata_lock_name;
};

template <typename MetadataType>
struct CacheCleanerUtils {
  using KernelMetaData = typename MetadataType::KernelMetadata;

  static bool save_debugging_metadata(const CacheCleanerConfig &config,
                                      const std::string &lock_path,
                                      const MetadataType &data) {
    TI_NOT_IMPLEMENTED;
  }

  // To get cache files name
  static std::vector<std::string> get_cache_files(
      const CacheCleanerConfig &config,
      const KernelMetaData &kernel_meta) {
    TI_NOT_IMPLEMENTED;
  }

  // To remove other files except cache files and offline cache metadta files
  static void remove_other_files(const CacheCleanerConfig &config) {
    TI_NOT_IMPLEMENTED;
  }

  // To check if a file is cache file
  static bool is_valid_cache_file(const CacheCleanerConfig &config,
                                  const std::string &name) {
    TI_NOT_IMPLEMENTED;
  }
};

template <typename MetadataType>
class CacheCleaner {
  using Utils = CacheCleanerUtils<MetadataType>;
  using KernelMetadata = typename MetadataType::KernelMetadata;

 public:
  static void run(const CacheCleanerConfig &config) {
    TI_ASSERT(!config.path.empty());
    TI_ASSERT(config.max_size > 0);
    TI_ASSERT(!config.metadata_filename.empty());
    TI_ASSERT(!config.metadata_lock_name.empty());
    const auto policy = config.policy;
    const auto &path = config.path;
    const auto metadata_file =
        taichi::join_path(path, config.metadata_filename);
    const auto debugging_metadata_file =
        taichi::join_path(path, config.debugging_metadata_filename);

    if (policy == (std::size_t)NotClean) {
      return;
    }
    // A directory that cannot be examined is left alone, like a missing one.
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
      return;
    }

    MetadataType cache_data;
    std::vector<std::string> files_to_rm;
    bool ok_rm_meta = false;

    const auto lock_path = taichi::join_path(path, config.metadata_lock_name);
    taichi::ScopedProfiler lock_profiler("cache_cleaner_lock_wait");
    CacheFileLock lock(lock_path, kCacheSkipTimeout);
    lock_profiler.stop();
    if (!lock) {
      TI_WARN("Could not lock {}: {}. Skipping offline cache cleaning.",
              lock_path, lock.failure_message());
      return;
    }
    remove_stale_cache_files(lock_path);

    // 1. Remove/Update metadata files
    {
      auto _ = make_cleanup([] { TI_DEBUG("Stop cleaning cache"); });
      TI_DEBUG("Start cleaning cache");

      using Error = LoadMetadataError;
      Error error = load_metadata_with_checking(cache_data, metadata_file);
      if (error == Error::kFileNotFound || error == Error::kUnavailable) {
        return;
      } else if (error == Error::kCorrupted ||
                 error == Error::kVersionNotMatched) {
        if (policy &
            CleanOldVersion) {  // Remove cache files and metadata files
          // List the files first: once the index is gone, nothing would lead a
          // later run back to files that could not be listed now.
          std::vector<std::string> cache_files;
          for (std::filesystem::directory_iterator it(path, ec), end;
               !ec && it != end; it.increment(ec)) {
            const auto name = it->path().filename().string();
            std::error_code status_error;
            if (!it->is_directory(status_error) &&
                Utils::is_valid_cache_file(config, name))
              cache_files.push_back(name);
          }
          if (ec) {
            TI_WARN("Could not list {}: {}. Skipping offline cache cleaning.",
                    path, ec.message());
            return;
          }
          TI_DEBUG("Removing all cache files");
          if (taichi::remove(metadata_file)) {
            if (!config.debugging_metadata_filename.empty())
              taichi::remove(debugging_metadata_file);
            Utils::remove_other_files(config);
            for (const auto &name : cache_files)
              taichi::remove(taichi::join_path(path, name));
          }
        }
        return;
      }

      if (cache_data.size < config.max_size ||
          static_cast<std::size_t>(config.cleaning_factor *
                                   cache_data.kernels.size()) == 0) {
        return;
      }

      // LRU or FIFO
      using KerData = std::pair<const std::string, KernelMetadata>;
      using Comparator = std::function<bool(const KerData *, const KerData *)>;
      using PriQueue =
          std::priority_queue<const KerData *, std::vector<const KerData *>,
                              Comparator>;

      Comparator cmp{nullptr};
      if (policy & CleanOldUsed) {  // LRU
        cmp = [](const KerData *a, const KerData *b) -> bool {
          return a->second.last_used_at < b->second.last_used_at;
        };
      } else if (policy & CleanOldCreated) {  // FIFO
        cmp = [](const KerData *a, const KerData *b) -> bool {
          return a->second.created_at < b->second.created_at;
        };
      }

      if (cmp) {
        PriQueue q(cmp);
        std::size_t cnt = config.cleaning_factor * cache_data.kernels.size();
        TI_ASSERT(cnt != 0);
        for (const auto &e : cache_data.kernels) {
          if (q.size() == cnt && cmp(&e, q.top())) {
            q.pop();
          }
          if (q.size() < cnt) {
            q.push(&e);
          }
        }
        TI_ASSERT(q.size() <= cnt);
        while (!q.empty()) {
          const auto *e = q.top();
          for (const auto &f : Utils::get_cache_files(config, e->second)) {
            files_to_rm.push_back(f);
          }
          cache_data.size -= e->second.size;
          cache_data.kernels.erase(e->first);
          q.pop();
        }

        if (cache_data.kernels.empty()) {  // Remove
          ok_rm_meta = taichi::remove(metadata_file);
          if (!config.debugging_metadata_filename.empty())
            taichi::remove(debugging_metadata_file);
          Utils::remove_other_files(config);
        } else {  // Update
          ok_rm_meta =
              write_cache_metadata(cache_data, metadata_file, lock_path);
          TI_WARN_IF(!ok_rm_meta, "Could not write {}", metadata_file);
        }
      }
    }

    // 2. Remove cache files
    if (ok_rm_meta) {
      if (!cache_data.kernels.empty() &&
          !Utils::save_debugging_metadata(config, lock_path, cache_data)) {
        TI_WARN("Could not write {}", debugging_metadata_file);
      }
      for (const auto &f : files_to_rm) {
        auto file_path = taichi::join_path(path, f);
        taichi::remove(file_path);
      }
    }
  }
};

void disable_offline_cache_if_needed(CompileConfig *config);
std::string get_cache_path_by_arch(const std::string &base_path, Arch arch);
std::string mangle_name(const std::string &primal_name, const std::string &key);
bool try_demangle_name(const std::string &mangled_name,
                       std::string &primal_name,
                       std::string &key);

// utils to manage the offline cache files
std::size_t clean_offline_cache_files(const std::string &path);

}  // namespace offline_cache
}  // namespace taichi::lang
