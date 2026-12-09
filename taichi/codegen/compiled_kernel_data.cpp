// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "compiled_kernel_data.h"
#include "taichi/common/logging.h"
#include "taichi/system/profiler.h"

#include "picosha2.h"

namespace taichi::lang {

static CompiledKernelData::Err translate_err(CompiledKernelDataFile::Err err) {
  switch (err) {
    case CompiledKernelDataFile::Err::kNoError:
      return CompiledKernelData::Err::kNoError;
    case CompiledKernelDataFile::Err::kNotTicFile:
      return CompiledKernelData::Err::kNotTicFile;
    case CompiledKernelDataFile::Err::kCorruptedFile:
      return CompiledKernelData::Err::kCorruptedFile;
    case CompiledKernelDataFile::Err::kOutOfMemory:
      return CompiledKernelData::Err::kOutOfMemory;
    case CompiledKernelDataFile::Err::kIOStreamError:
      return CompiledKernelData::Err::kIOStreamError;
  }
  return CompiledKernelData::Err::kUnknown;
}

CompiledKernelDataFile::Err CompiledKernelDataFile::dump(
    std::ostream &os,
    const std::string &identity) {
  try {
    update_hash(identity);
    std::uint32_t arch = static_cast<std::uint32_t>(arch_);
    std::uint64_t metadata_size = metadata_.size();
    std::uint64_t src_code_size = src_code_.size();
    bool io_success =
        os.write(head_, std::size(head_)) &&
        os.write((const char *)&arch, sizeof(arch)) &&
        os.write((const char *)&metadata_size, sizeof(metadata_size)) &&
        os.write((const char *)&src_code_size, sizeof(src_code_size)) &&
        os.write((const char *)metadata_.data(), metadata_size) &&
        os.write((const char *)src_code_.data(), src_code_size) &&
        os.write((const char *)hash_.data(), kHashSize);
    if (!io_success) {
      return Err::kIOStreamError;
    }
  } catch (std::bad_alloc &) {
    return Err::kOutOfMemory;
  }
  return Err::kNoError;
}

CompiledKernelDataFile::Err CompiledKernelDataFile::load(
    std::istream &is,
    const std::string &identity) {
  try {
    if (!is.read(head_, std::size(head_))) {
      return Err::kIOStreamError;
    } else if (std::strncmp(head_, kHeadStr, kHeadSize) != 0) {
      return Err::kNotTicFile;
    }
    std::uint32_t arch;
    std::uint64_t metadata_size;
    std::uint64_t src_code_size;
    bool io_success = is.read((char *)&arch, sizeof(arch)) &&
                      is.read((char *)&metadata_size, sizeof(metadata_size)) &&
                      is.read((char *)&src_code_size, sizeof(src_code_size));
    if (!io_success) {
      return Err::kIOStreamError;
    }
    const auto body = is.tellg();
    is.seekg(0, std::ios::end);
    const auto remaining = is.tellg() - body;
    if (!is || body < 0 || remaining < static_cast<std::streamoff>(kHashSize))
      return Err::kCorruptedFile;
    // Bound both lengths by the bytes on disk before allocating either string.
    const auto payload = static_cast<std::uint64_t>(remaining) - kHashSize;
    if (metadata_size > payload || src_code_size != payload - metadata_size ||
        metadata_size > metadata_.max_size() ||
        src_code_size > src_code_.max_size())
      return Err::kCorruptedFile;
    is.seekg(body);
    arch_ = static_cast<Arch>(arch);
    metadata_.resize(metadata_size);
    src_code_.resize(src_code_size);
    hash_.resize(kHashSize);
    io_success = is.read((char *)metadata_.data(), metadata_size) &&
                 is.read((char *)src_code_.data(), src_code_size) &&
                 is.read((char *)hash_.data(), kHashSize);
    if (!io_success) {
      return Err::kIOStreamError;
    }
    if (update_hash(identity)) {
      return Err::kCorruptedFile;
    }
  } catch (std::bad_alloc &) {
    return Err::kOutOfMemory;
  }
  return Err::kNoError;
}

bool CompiledKernelDataFile::update_hash(const std::string &identity) {
  picosha2::hash256_one_by_one hasher;
  if (!identity.empty()) {
    // Bind the cache digest to the requested build and kernel, including the
    // boundary between metadata and source.
    const auto header = fmt::format("{}:{}:{}:{}:", identity.size(), identity,
                                    static_cast<int>(arch_), metadata_.size());
    hasher.process(header.begin(), header.end());
  }
  hasher.process(metadata_.begin(), metadata_.end());
  hasher.process(src_code_.begin(), src_code_.end());
  hasher.finish();
  auto hash = picosha2::get_hash_hex_string(hasher);
  if (hash == hash_) {
    return false;
  }
  hash_ = std::move(hash);
  TI_ASSERT(hash_.size() == kHashSize);
  return true;
}

#if !defined(TI_WITH_LLVM)
CompiledKernelData::Creator *const CompiledKernelData::llvm_creator = nullptr;
#endif

#if !defined(TI_WITH_VULKAN) && !defined(TI_WITH_OPENGL) && \
    !defined(TI_WITH_DX11) && !defined(TI_WITH_METAL)
CompiledKernelData::Creator *const CompiledKernelData::spriv_creator = nullptr;
#endif

CompiledKernelData::Err CompiledKernelData::load(std::istream &is) {
  try {
    Err err = Err::kNoError;
    CompiledKernelDataFile file;
    if (err = translate_err(file.load(is)); err != Err::kNoError) {
      return err;
    }
    return load_impl(file);
  } catch (const std::bad_alloc &) {
    return Err::kOutOfMemory;
  } catch (const std::exception &) {
    return Err::kCorruptedFile;
  }
}

CompiledKernelData::Err CompiledKernelData::dump(
    std::ostream &os,
    const std::string &identity) const {
  try {
    Err err = Err::kNoError;
    CompiledKernelDataFile file;
    if (err = dump_impl(file); err != Err::kNoError) {
      return err;
    }
    TI_PROFILER("tic_file_hash_and_write");
    return translate_err(file.dump(os, identity));
  } catch (std::bad_alloc &) {
    return Err::kOutOfMemory;
  }
}

// static functions
std::unique_ptr<CompiledKernelData> CompiledKernelData::load(
    std::istream &is,
    Err *p_err,
    std::optional<Arch> expected_arch,
    const std::string &identity,
    bool ptx_eligible) {
  Err err = Err::kNoError;
  CompiledKernelDataFile file;
  std::unique_ptr<CompiledKernelData> result{nullptr};
  try {
    {
      TI_PROFILER("tic_file_read_and_hash");
      err = translate_err(file.load(is, identity));
    }
    if (err == Err::kNoError && expected_arch && file.arch() != *expected_arch)
      err = Err::kArchNotMatched;
    if (err == Err::kNoError) {
      result = create(file.arch(), err);
    }
    if (err == Err::kNoError) {
      TI_ASSERT(result);
      result->ptx_eligible = ptx_eligible;
      err = result->load_impl(file);
    }
  } catch (const std::bad_alloc &) {
    err = Err::kOutOfMemory;
  } catch (const std::exception &) {
    err = Err::kCorruptedFile;
  }
  if (err != Err::kNoError)
    result.reset();
  if (p_err) {
    *p_err = err;
  }
  return result;
}

std::string CompiledKernelData::get_err_msg(Err err) {
  switch (err) {
    case Err::kNoError:
      return "Success";
    case Err::kNotTicFile:
      return "The file is not TIC file";
    case Err::kCorruptedFile:
      return "Invalid file length, checksum or cache identity";
    case Err::kParseMetadataFailed:
      return "Parse metadata failed";
    case Err::kParseSrcCodeFailed:
      return "Parse src code failed";
    case Err::kArchNotMatched:
      return "Arch not matched";
    case Err::kSerMetadataFailed:
      return "Serialize metadata failed";
    case Err::kSerSrcCodeFailed:
      return "Serialize src code failed";
    case Err::kIOStreamError:
      return "IO error";
    case Err::kOutOfMemory:
      return "Out of memory";
    case Err::kTiWithoutLLVM:
      return "The taichi is not built with llvm";
    case Err::kTiWithoutSpirv:
      return "The taichi is not built with spirv";
    case Err::kCompiledKernelDataBroken:
      return "The CompiledKernelData is broken";
    case Err::kUnknown:
      return "Unkown error";
  }
}

std::unique_ptr<CompiledKernelData> CompiledKernelData::create(Arch arch,
                                                               Err &err) {
  err = Err::kUnknown;
  if (arch_uses_llvm(arch)) {
    if (llvm_creator) {
      err = Err::kNoError;
      return llvm_creator();
    } else {
      err = Err::kTiWithoutLLVM;
    }
  } else if (arch_uses_spirv(arch)) {
    if (spriv_creator) {
      err = Err::kNoError;
      return spriv_creator();
    } else {
      err = Err::kTiWithoutSpirv;
    }
  }
  return nullptr;
}

}  // namespace taichi::lang
