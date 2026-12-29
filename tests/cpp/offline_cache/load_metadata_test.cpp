// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "gtest/gtest.h"
#include "taichi/common/version.h"
#include "taichi/util/offline_cache.h"

#ifdef TI_WITH_LLVM
#include "taichi/runtime/llvm/llvm_offline_cache.h"
#endif  // TI_WITH_LLVM

namespace taichi::lang {

namespace {

namespace oc = offline_cache;

inline void gen_old_version(oc::Version &ver) {
  auto &[major, minor, patch] = ver;
  major = std::max(TI_VERSION_MAJOR - 1, 0);
  minor = std::max(TI_VERSION_MINOR - 1, 0);
  patch = std::max(TI_VERSION_PATCH - 1, 0);
}

template <typename MetadataType>
MetadataType gen_metadata(const oc::Version &ver) {
  MetadataType result;
  result.size = 1024;
  std::copy(std::begin(ver), std::end(ver), std::begin(result.version));
  result.kernels["1"] = {};
  result.kernels["2"] = {};
  return result;
}

template <typename MetadataType>
MetadataType gen_old_metadata() {
  oc::Version old_ver{};
  gen_old_version(old_ver);
  MetadataType result = gen_metadata<MetadataType>(old_ver);
  if constexpr (oc::uses_fork_metadata_layout<MetadataType>::value) {
    result.build_id = oc::metadata_build_id();
  }
  return result;
}

// Metadata in the Taichi 1.7.4 layout, stamped with this Taichi version.
template <typename MetadataType>
MetadataType gen_taichi_metadata() {
  oc::Version ver{TI_VERSION_MAJOR, TI_VERSION_MINOR, TI_VERSION_PATCH};
  return gen_metadata<MetadataType>(ver);
}

// Metadata in the fork layout, written by this build.
template <typename MetadataType>
MetadataType gen_fork_metadata() {
  oc::Version unset_ver{};
  MetadataType result = gen_metadata<MetadataType>(unset_ver);
  oc::stamp_metadata(result);
  return result;
}

template <typename MetadataType>
MetadataType gen_other_build_metadata() {
  MetadataType result = gen_fork_metadata<MetadataType>();
  result.build_id = oc::metadata_build_id() + "-other";
  return result;
}

// The Taichi 1.7.4 layout: the version, then the size and the kernels, with
// no build id. LLVM AOT module metadata has this layout too.
template <typename KernelMetadataType>
struct TaichiLayoutMetadata {
  using KernelMetadata = KernelMetadataType;

  oc::Version version{};
  std::size_t size{0};
  std::unordered_map<std::string, KernelMetadata> kernels;

  TI_IO_DEF(version, size, kernels);
};

template <typename MetadataType>
std::string write_temp_metadata(const MetadataType &data) {
  std::string file = fmt::format("{}.tcb", std::tmpnam(nullptr));
  const auto lock_path = file + ".lock";
  auto cleanup = make_cleanup([&] { taichi::remove(lock_path); });
  CacheFileLock lock(lock_path, kCacheWriteTimeout);
  EXPECT_TRUE(lock);
  if (lock)
    EXPECT_TRUE(oc::write_cache_metadata(data, file, lock_path));
  return file;
}

std::string write_corrupted_metadata(std::string file) {
  std::ofstream(file, std::ios::app | std::ios::binary)
      << "I-AM-BAD-BYTES" << std::flush;
  return file;
}

// Kernel offline cache: only metadata in the fork layout written by this
// build is accepted.
template <typename MetadataType, typename OtherLayoutType>
void load_fork_metadata_test() {
  static_assert(oc::uses_fork_metadata_layout<MetadataType>::value);
  static_assert(!oc::uses_fork_metadata_layout<OtherLayoutType>::value);
  std::string fake_file = fmt::format("{}.tcb", std::tmpnam(nullptr));
  std::string true_file =
      write_temp_metadata(gen_fork_metadata<MetadataType>());
  std::string old_file = write_temp_metadata(gen_old_metadata<MetadataType>());
  std::string corrupted_file = write_corrupted_metadata(
      write_temp_metadata(gen_fork_metadata<MetadataType>()));
  std::string other_build_file =
      write_temp_metadata(gen_other_build_metadata<MetadataType>());
  std::string taichi_layout_file =
      write_temp_metadata(gen_taichi_metadata<OtherLayoutType>());

  using Error = oc::LoadMetadataError;
  Error error = Error::kNoError;

  // Load a non-existing metadata file
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, fake_file);
    EXPECT_EQ(error, Error::kFileNotFound);
  }
  // Load a old metadata file
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, old_file);
    EXPECT_EQ(error, Error::kVersionNotMatched);
  }
  // Load a corrupted metadata file
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, corrupted_file);
    EXPECT_EQ(error, Error::kCorrupted);
  }
  for (auto length : {sizeof(std::size_t) + sizeof(oc::Version), size_t{1},
                      size_t{0}}) {
    std::filesystem::resize_file(corrupted_file, length);
    MetadataType data;
    EXPECT_EQ(oc::load_metadata_with_checking(data, corrupted_file),
              Error::kCorrupted);
    EXPECT_TRUE(data.kernels.empty());
  }
  // Load a metadata file written by another build
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, other_build_file);
    EXPECT_EQ(error, Error::kVersionNotMatched);
    EXPECT_TRUE(data.kernels.empty());
  }
  // Load a metadata file in the Taichi 1.7.4 layout (no build id)
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, taichi_layout_file);
    EXPECT_EQ(error, Error::kCorrupted);
    EXPECT_TRUE(data.kernels.empty());
  }
  // Load a correct metadata file
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, true_file);
    auto [major, minor, patch] = data.version;
    EXPECT_EQ(error, Error::kNoError);
    EXPECT_EQ(major, oc::kForkMetadataMark);
    EXPECT_EQ(minor, oc::kForkMetadataFormat);
    EXPECT_EQ(patch, 0);
    EXPECT_EQ(data.build_id, oc::metadata_build_id());
    EXPECT_EQ(data.size, 1024);
    EXPECT_TRUE(data.kernels.count("1"));
    EXPECT_TRUE(data.kernels.count("2"));
  }

  taichi::remove(true_file);
  taichi::remove(old_file);
  taichi::remove(corrupted_file);
  taichi::remove(other_build_file);
  taichi::remove(taichi_layout_file);
}

// LLVM AOT module metadata: the Taichi 1.7.4 layout and version check; the
// build id is not involved.
template <typename MetadataType, typename ForkLayoutType>
void load_taichi_metadata_test() {
  static_assert(!oc::uses_fork_metadata_layout<MetadataType>::value);
  static_assert(oc::uses_fork_metadata_layout<ForkLayoutType>::value);
  std::string fake_file = fmt::format("{}.tcb", std::tmpnam(nullptr));
  std::string true_file =
      write_temp_metadata(gen_taichi_metadata<MetadataType>());
  std::string old_file = write_temp_metadata(gen_old_metadata<MetadataType>());
  std::string corrupted_file = write_corrupted_metadata(
      write_temp_metadata(gen_taichi_metadata<MetadataType>()));
  std::string fork_layout_file =
      write_temp_metadata(gen_fork_metadata<ForkLayoutType>());

  using Error = oc::LoadMetadataError;
  Error error = Error::kNoError;

  // Load a non-existing metadata file
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, fake_file);
    EXPECT_EQ(error, Error::kFileNotFound);
  }
  // Load a old metadata file
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, old_file);
    EXPECT_EQ(error, Error::kVersionNotMatched);
  }
  // Load a corrupted metadata file
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, corrupted_file);
    EXPECT_EQ(error, Error::kCorrupted);
  }
  // Load a metadata file in the fork layout
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, fork_layout_file);
    EXPECT_EQ(error, Error::kCorrupted);
    EXPECT_TRUE(data.kernels.empty());
  }
  // Load a correct metadata file, whatever the build id override says
  oc::set_metadata_build_id_override("another-build");
  {
    MetadataType data;
    error = oc::load_metadata_with_checking(data, true_file);
    auto [major, minor, patch] = data.version;
    EXPECT_EQ(error, Error::kNoError);
    EXPECT_EQ(major, TI_VERSION_MAJOR);
    EXPECT_EQ(minor, TI_VERSION_MINOR);
    EXPECT_EQ(patch, TI_VERSION_PATCH);
    EXPECT_EQ(data.size, 1024);
    EXPECT_TRUE(data.kernels.count("1"));
    EXPECT_TRUE(data.kernels.count("2"));
  }
  oc::set_metadata_build_id_override("");

  taichi::remove(true_file);
  taichi::remove(old_file);
  taichi::remove(corrupted_file);
  taichi::remove(fork_layout_file);
}

}  // namespace

// FIXME: (penguinliong) This structure has a same prototype as the actual types
// including `OfflineCacheKernelMetadata`s. It's currently used only for the
// tests and should probably be removed in the future.
struct KernelMetadataBase {
  std::string kernel_key;
  std::size_t size{0};          // byte
  std::time_t created_at{0};    // sec
  std::time_t last_used_at{0};  // sec

  TI_IO_DEF(kernel_key, size, created_at, last_used_at);
};

using TestMetadata = offline_cache::Metadata<KernelMetadataBase>;

namespace offline_cache {

template <>
struct CacheCleanerUtils<TestMetadata> {
  static bool save_debugging_metadata(const CacheCleanerConfig &,
                                      const std::string &,
                                      const TestMetadata &) {
    return true;
  }

  static std::vector<std::string> get_cache_files(
      const CacheCleanerConfig &,
      const KernelMetadataBase &kernel) {
    return {kernel.kernel_key + ".tic"};
  }

  static void remove_other_files(const CacheCleanerConfig &) {
  }

  static bool is_valid_cache_file(const CacheCleanerConfig &,
                                  const std::string &name) {
    return filename_extension(name) == kTiCacheFilenameExt;
  }
};

}  // namespace offline_cache

// A symlink to itself cannot be opened by any user, including root.
TEST(OfflineCache, UnreadableMetadata) {
  namespace fs = std::filesystem;
  const fs::path dir = fmt::format("{}-cache", std::tmpnam(nullptr));
  ASSERT_TRUE(fs::create_directory(dir));
  auto cleanup = make_cleanup([&] { fs::remove_all(dir); });
  const auto index = dir / "ticache.tcb";
  const auto kernel = dir / "kernel.tic";
  std::error_code ec;
  fs::create_symlink(index, index, ec);
  if (ec)
    GTEST_SKIP() << "symlinks are not available: " << ec.message();
  std::ofstream(kernel) << "kernel";

  TestMetadata data;
  data.size = 7;
  EXPECT_EQ(oc::load_metadata_with_checking(data, index.string()),
            oc::LoadMetadataError::kUnavailable);
  EXPECT_EQ(data.size, 7);

  oc::CacheCleanerConfig config;
  config.path = dir.string();
  config.policy = oc::LRU;
  config.max_size = 1;
  config.cleaning_factor = 1.0;
  config.metadata_filename = "ticache.tcb";
  config.metadata_lock_name = "ticache.lock";
  oc::CacheCleaner<TestMetadata>::run(config);
  EXPECT_TRUE(fs::is_symlink(index));
  EXPECT_TRUE(fs::exists(kernel));

  // A directory is not a damaged index either. Depending on the system and on
  // its size, it fails to open, to fit into memory or to be read.
  fs::remove(index);
  fs::create_directory(index);
  for (int entries : {0, 64}) {
    for (int i = 0; i < entries; ++i)
      std::ofstream(index / fmt::format("a-file-in-the-directory-{}", i));
    EXPECT_EQ(oc::load_metadata_with_checking(data, index.string()),
              oc::LoadMetadataError::kUnavailable);
    oc::CacheCleaner<TestMetadata>::run(config);
    EXPECT_TRUE(fs::is_directory(index));
    EXPECT_TRUE(fs::exists(kernel));
  }
  fs::remove_all(index);

  // A damaged index stays too if the files beside it cannot be listed.
  std::ofstream(index) << "damaged";
  fs::permissions(dir, fs::perms::owner_write | fs::perms::owner_exec);
  fs::directory_iterator(dir, ec);
  const bool unlistable = bool(ec);  // false for root
  EXPECT_NO_THROW(oc::CacheCleaner<TestMetadata>::run(config));
  fs::permissions(dir, fs::perms::owner_all);
  if (unlistable) {
    EXPECT_TRUE(fs::exists(index));
    EXPECT_TRUE(fs::exists(kernel));
  }

  // A damaged index is readable, and the same call removes the cache.
  std::ofstream(index) << "damaged";
  std::ofstream(kernel) << "kernel";
  oc::CacheCleaner<TestMetadata>::run(config);
  EXPECT_FALSE(fs::exists(index));
  EXPECT_FALSE(fs::exists(kernel));

  // A cache directory that cannot be examined is skipped without a throw.
  const auto loop = dir / "loop";
  fs::create_symlink(loop, loop);
  config.path = loop.string();
  EXPECT_NO_THROW(oc::CacheCleaner<TestMetadata>::run(config));
}

TEST(OfflineCache, LoadMetadata) {
  using ForkLayout = oc::Metadata<KernelMetadataBase>;
  using TaichiLayout = TaichiLayoutMetadata<KernelMetadataBase>;
  load_fork_metadata_test<ForkLayout, TaichiLayout>();
  load_taichi_metadata_test<TaichiLayout, ForkLayout>();
#ifdef TI_WITH_LLVM
  load_fork_metadata_test<ForkLayout, LlvmOfflineCache>();
  load_taichi_metadata_test<LlvmOfflineCache, ForkLayout>();
#endif  // TI_WITH_LLVM
}

}  // namespace taichi::lang
