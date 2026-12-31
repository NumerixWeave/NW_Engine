// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "taichi/rhi/arch.h"

namespace taichi::lang {

// A kind and width of number. Bitcode does not tell signed integers from
// unsigned ones.
struct ExternalElement {
  bool is_real{false};
  int bits{0};

  bool operator==(const ExternalElement &o) const {
    return is_real == o.is_real && bits == o.bits;
  }
  // "f64", or "i32/u32".
  std::string name() const;
  // Whether a function that accesses such numbers may be given |argument|.
  bool accepts(const ExternalElement &argument) const {
    return bits == argument.bits && (!is_real || argument.is_real);
  }
};

// An argument of a call: the variable whose address is passed.
struct ExternalArgument {
  // Nothing if it is no number; then the type is not checked.
  std::optional<ExternalElement> element;
  // The type, for messages.
  std::string type;
};

struct ExternalParameter {
  // The LLVM type, for messages.
  std::string type;
  // False for a parameter passed by value.
  bool is_address{false};
  // The numbers that the function loads and stores through the address. Set
  // only if every use of the address is understood and all have one width. An
  // integer tells only the width: code also reads the bits of a floating-point
  // number as an integer.
  std::optional<ExternalElement> element;
};

// What the bitcode shows of a function that it defines.
struct ExternalFunction {
  std::vector<ExternalParameter> parameters;
  bool is_variadic{false};
  // An inline function or template instance. Such functions are callable but
  // left out of the list of functions in messages.
  bool is_inline{false};
  // Why a kernel cannot call the function; empty if it can.
  std::string obstacle;
};

// The LLVM bitcode of an external call, read once when the caller names the
// file. The statements of all calls share one immutable object, and code
// generation links |bytes|, so the file may change or disappear meanwhile.
struct ExternalBitcode {
  struct Exports {
    // The target of the module. May be empty.
    std::string triple;
    // Why no kernel can use the module; empty if one can.
    std::string obstacle;
    // By name, all functions with a body.
    std::map<std::string, ExternalFunction> functions;
    // The strong external definitions. Two bodies in one task cannot both have
    // the same one; static, inline and weak symbols do not clash.
    std::vector<std::string> symbols;
    // Functions and variables that are used and only declared, LLVM intrinsics
    // included.
    std::vector<std::string> undefined;
    // Global variables that can change or are thread-local.
    std::vector<std::string> mutable_globals;
    // The functions that contain inline assembly, those that call through a
    // pointer and those that contain a fence or an atomic instruction.
    std::vector<std::string> inline_assembly;
    std::vector<std::string> indirect_calls;
    std::vector<std::string> atomics;
  };

  const std::string bytes;
  // SHA-256 of |bytes| in hexadecimal. It identifies the content in cache keys
  // and comparisons.
  const std::string hash;
  // The file that the caller named. For messages only.
  const std::string name;
  // What calls are checked against. Empty for an object made without load();
  // its calls are checked by code generation only.
  const std::optional<Exports> exports;

  ExternalBitcode(std::string bytes,
                  std::string name,
                  std::optional<Exports> exports = std::nullopt);

  // Parses |bytes| and records the functions. Throws TaichiSyntaxError with
  // |name| and the reason if they are not valid bitcode, if their target
  // does not fit |arch|, or if they need code to run before the first call.
  static std::shared_ptr<ExternalBitcode> load(std::string bytes,
                                               std::string name,
                                               Arch arch);

  // Why kernels for |arch| cannot use the bitcode; empty if they can or if the
  // functions are not known.
  std::string target_error(Arch arch) const;

  struct CallError {
    // Whether it is about the arguments and not about the function.
    bool is_type_error{false};
    std::string message;
  };

  // Why |function| cannot be called with |arguments|. Nothing if it can or if
  // the functions are not known. The message calls the bitcode |owner|.
  std::optional<CallError> call_error(
      const std::string &owner,
      const std::string &function,
      const std::vector<ExternalArgument> &arguments) const;

  // The name and a short hash, for printed IR and messages.
  std::string label() const;
};

}  // namespace taichi::lang
