// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#pragma once

#include <optional>
#include <string>
#include <vector>

#include "taichi/ir/type.h"
#include "taichi/rhi/arch.h"

namespace taichi::lang::nw {

// Native tensor operations reached through NwTensorOpStmt. Each operation has
// a fixed operand signature, a native body per element type (f32, f64) in a
// bitcode file of its own (runtime_module/runtime_nw.cpp), and a calling
// convention versioned by kNativeAbiVersion.
enum class TensorOp : int {
#define PER_NW_TENSOR_OP(name) name,
#include "taichi/inc/nw_tensor_ops.inc.h"
#undef PER_NW_TENSOR_OP
};

// Version of the calling convention between NwTensorOpStmt lowering and the
// native bodies: argument order, pointer/value kinds and storage layouts.
// Change it whenever any of those change.
constexpr int kNativeAbiVersion = 1;

// Whether LLVM may inline the native body into the calling task. kDefault
// takes the per-operation, per-backend default (native_outline_by_default());
// kOutline keeps a call of every operation, kInline lets LLVM inline every one,
// on every backend.
enum class InlinePolicy : int { kDefault = 0, kInline = 1, kOutline = 2 };

const char *op_name(TensorOp op);
std::optional<TensorOp> op_from_name(const std::string &name);
std::vector<std::string> op_names();

// Checks the operand types of |op| and returns the output types. On failure
// returns a non-empty diagnostic and leaves |outputs| unspecified. Inputs are
// value types (scalar or TensorType); outputs are the value types of the
// local variables the operation writes.
std::string infer_output_types(TensorOp op,
                               const std::vector<DataType> &inputs,
                               std::vector<DataType> *outputs);

// Floating element type shared by the float operands (f32 or f64).
DataType op_element_type(TensorOp op, const std::vector<DataType> &inputs);

// Integer arguments appended after the pointer arguments of the native call,
// derived from the input types (for example the dimension n).
std::vector<int> native_static_args(TensorOp op,
                                    const std::vector<DataType> &inputs);

// Symbol of the native body: nw_<op>_<f32|f64>.
std::string native_symbol(TensorOp op, DataType element_type);

// Whether the body is outlined (kept as a call) on |arch| when the policy is
// kDefault: true on every backend for the full transform, the mode products
// on legs 0 and 2 (tensor4_mode2), the compensated
// summation steps, and the bounded symmetric eigenvalues and least squares;
// true on every backend except CUDA for the Mandel transform and its
// accumulating form, the triangular solve, the Cholesky factorization and
// solve and the generated operations whose row says so; false for those on CUDA, for the LU factorizations and solves on
// every backend, and for the ABI probes.
bool native_outline_by_default(TensorOp op, Arch arch);

// Whether a call of |op| under |policy| on |arch| is outlined (noinline at the
// call site). The code generator and the offline-cache key both use it.
bool native_outlined(TensorOp op, InlinePolicy policy, Arch arch);

// Build identity of the native bodies: ABI version, SHA-256 of the native
// body source and the source commit of the build. It is serialized into the
// offline-cache key of every kernel that uses a native tensor operation, so a
// change of any of them invalidates those kernels.
std::string native_identity();

// SHA-256 of the native body source of this build. The bitcode file with the
// bodies holds the same value (runtime_module/runtime_nw.cpp).
const char *native_body_sha256();

// Replaces native_identity() for the rest of the process; an empty string
// restores the build identity. Only for tests that check that the identity
// reaches the cache key.
void set_native_identity_override(const std::string &identity);

}  // namespace taichi::lang::nw
