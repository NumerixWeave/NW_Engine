// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Native bodies of the ti.nw tensor operations (NwTensorOpStmt). Included by
// runtime_nw.cpp inside its extern "C" block, so it is compiled into the
// bitcode file runtime_nw_<arch>.bc of the host and of CUDA. The SHA-256 of
// this file is part of the offline-cache key of every kernel that calls one of
// these functions.
//
// Calling convention (ABI version 1, nw::kNativeAbiVersion):
//   void nw_<op>_<f32|f64>(outputs..., inputs..., static ints...)
// Every operand is a pointer to the first element of a local variable, or of
// the global temporary that replaces one read by a later task; tensors are
// stored row-major (element [i][j] of an n x m matrix at i*m+j).
// Outputs never alias inputs or each other, and every element of every
// output is written for valid static dimensions. LU solve writes nothing if
// its order or column count is outside 1..9, since the output extent is then
// unknown. Static ints are i32 values fixed at compile time.
//
// Storage of the fourth-order tensor operands:
//   full (T4/T4_9): 9x9, M[3i+j][3k+l] = C[i][j][k][l];
//   Mandel (T4_6):  6x6 on Sym(3), order xx, yy, zz, xy, xz, yz, with
//                   shear coordinates scaled by sqrt(2) (orthonormal basis).
//
// Floating-point semantics: this bitcode is compiled without fast-math
// options, so no instruction of these bodies carries fast-math flags, and LLVM
// keeps those flags per instruction, also when a body is inlined into a
// kernel compiled with fast_math. Additions and subtractions are therefore
// neither reassociated nor simplified away. Clang's default contraction
// (-ffp-contract=on) emits a * b + c written in one expression as a
// multiply-add, which the code generator may compute as one FMA.
//
// On a CPU backend these bodies are compiled for the host, like the kernels
// that call them: TaichiLLVMContext::link_nw_native_bodies removes the baseline
// target that the bitcode names from them. Their multiply-adds are
// fused where the host has FMA, whatever the fast_math setting and whether a
// body stays a call or is inlined, and no other multiplication is fused into
// an addition. On CUDA, multiply-adds are fused only with fast_math, and with
// fast_math the code generator also fuses a multiplication into a later
// addition of its result when both end up in the same basic block, across
// expressions, so there the rounding of such sums depends on how the
// optimized body is laid out. One exception holds on every backend: in a
// body inlined into a kernel, a multiply-add whose operands are all known at
// compile time is folded by LLVM as a fused operation, also where the target
// would not fuse it at run time.
//
// Packed f32 operations. For a CUDA target from sm_100 on (a GB10 is sm_121)
// the vectorizer of the pipeline joins pairs of f32 operations into one packed
// instruction (mul.rn.ftz.f32x2, add.rn.ftz.f32x2). It chooses the pairs by
// the code around them, so a body that is a call, the same body inlined into a
// kernel and the inline Taichi form are packed differently. On a GB10 results
// of packed code differ from those of separate operations in the last bits,
// also without fast_math, although the emitted PTX contains no multiply-add
// and every operation in it names its rounding, so the difference arises below
// the PTX. "The same bits" below therefore holds without fast_math on the
// CPU backends, in f64 on CUDA, and in f32 on CUDA only where nothing is
// packed: below sm_100, or with TI_NW_CUDA_SLP=0. Elsewhere the forms agree to
// a few units of rounding of the terms.
//
// The compensated sums below rely on the absence of fast-math flags and
// contain no multiplication. Kept as calls (the default), nothing is fused
// into them; inlined on CUDA with fast_math, a caller's product that feeds
// the term may be fused into the step's first addition. That changes last
// bits but not the compensation: fma(a, b, c) is the correctly rounded sum of
// the exact product and c. They also rely on LLVM 22: the "unsafe-fp-math"
// function attribute that the CUDA backend adds to every function does not
// let its code generator reassociate unflagged arithmetic, whereas older LLVM
// versions did so when the function was also marked no-signed-zeros.

#if ARCH_cuda
// Square roots of CUDA's libdevice, which is linked into every CUDA module;
// the CUDA code generator lowers ti.sqrt to the same functions. The CUDA
// bitcode is compiled for the host triple with errno-setting math, so
// std::sqrt would leave a call to the C library's sqrt, which does not exist
// on the device.
f32 __nv_sqrtf(f32 x);
f64 __nv_sqrt(f64 x);
// The other libdevice functions that the CUDA code generator calls for
// ti.abs and ti.log.
f32 __nv_fabsf(f32 x);
f64 __nv_fabs(f64 x);
f32 __nv_logf(f32 x);
f64 __nv_log(f64 x);
// And for ti.exp, ti.sin, ti.cos and ti.acos.
f32 __nv_expf(f32 x);
f64 __nv_exp(f64 x);
f32 __nv_sinf(f32 x);
f64 __nv_sin(f64 x);
f32 __nv_cosf(f32 x);
f64 __nv_cos(f64 x);
f32 __nv_acosf(f32 x);
f64 __nv_acos(f64 x);
f32 __nv_powf(f32 x, f32 y);
f64 __nv_pow(f64 x, f64 y);
#endif

// Loop unrolling. Every loop of these bodies is marked, on CUDA, either for
// full unrolling (`#pragma clang loop unroll(full)`) or to stay rolled
// (NW_ROLLED_ON_CUDA), so that its form is the one each body was designed for
// and depends neither on the CUDA pipeline's unrolling switch
// (TI_NW_CUDA_LOOP_UNROLL, on by default) nor on the unroller's size
// thresholds. A loop is fully unrolled where that turns every index of a
// small local array into a constant and the array fits in registers; it stays
// rolled where its trip count is known only at run time, or where unrolling
// would keep more values live than the 255 registers of a CUDA thread. The
// rolled mark applies to the CUDA bitcode only: the CPU pipeline's
// unrolling of these loops is left as it was.
#if ARCH_cuda
#define NW_ROLLED_ON_CUDA _Pragma("clang loop unroll(disable)")
#else
#define NW_ROLLED_ON_CUDA
#endif

extern "C++" {
namespace nw_native {

// Helpers shared by the bodies below. The finiteness test and the absolute
// value work on the bit pattern, so they give the IEEE result also for
// infinities and NaNs, whatever fast-math flags the surrounding code has.

// Whether x is neither infinite nor NaN: its exponent bits are not all ones.
inline bool nw_isfinite(f32 x) {
  return (taichi_union_cast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

inline bool nw_isfinite(f64 x) {
  return (taichi_union_cast<u64>(x) & 0x7ff0000000000000ull) !=
         0x7ff0000000000000ull;
}

// How a body tests its values and fills its outputs.
//
// A body that reports a status for non-finite values tests many values and
// then fills or keeps many outputs. Written value by value, as
// `ok = ok & nw_isfinite(x)` or by counting the finite ones, each test
// becomes a floating-point comparison of its own in the generated code and
// each count a selection, and a device whose double precision is slow pays
// for every one of them: eleven such tests made the 3x3 inverse a sixth
// slower in f64 than the same arithmetic in Taichi code. Instead:
//
//   - Combine first, decide once. nw_exponent_carry(x) is an integer word
//     whose top bit is set exactly when x is infinite or NaN. OR the words of
//     all the values of one decision and test the top bit once with
//     nw_carry_set. The words of values computed later (a reciprocal, a
//     pivot) are ORed into the same word before the last decision. Only
//     integer operations are involved, and no comparison of a single value
//     is left for the optimizer to turn back into a floating-point test.
//   - Keep nw_isfinite for a test whose result steers a loop or an early
//     exit, where there is nothing to combine it with.
//   - One accepted flag, one selection per output. Derive a single bool
//     from the combined decisions, compute every output unconditionally, and
//     write `out = accepted ? value : fill` once per output. No branch around
//     the arithmetic, no selection inside it, no second pass over outputs.
//   - Compare a floating-point value only where the arithmetic meaning is
//     wanted (det == 0, a pivot against a tolerance), once.
//   - A fill that is a NaN is built from its bits (nw_quiet_nan), never by
//     arithmetic, so that it is the same NaN under every fast-math setting.

// An integer whose top bit is set exactly when x is infinite or NaN: the
// exponent field plus one unit of it carries into the sign position only
// when all exponent bits are ones. Words of several values may be ORed.
inline u32 nw_exponent_carry(f32 x) {
  return (taichi_union_cast<u32>(x) & 0x7f800000u) + 0x00800000u;
}

inline u64 nw_exponent_carry(f64 x) {
  return (taichi_union_cast<u64>(x) & 0x7ff0000000000000ull) +
         0x0010000000000000ull;
}

// Whether a word of nw_exponent_carry, or an OR of such words, has its top
// bit set: one of the values was infinite or NaN.
inline bool nw_carry_set(u32 word) {
  return (word >> 31) != 0u;
}

inline bool nw_carry_set(u64 word) {
  return (word >> 63) != 0ull;
}

// |x| with the sign bit cleared: abs(-0) is +0 and a NaN stays a NaN.
inline f32 nw_abs(f32 x) {
  return taichi_union_cast<f32>(taichi_union_cast<u32>(x) & 0x7fffffffu);
}

inline f64 nw_abs(f64 x) {
  return taichi_union_cast<f64>(taichi_union_cast<u64>(x) &
                                0x7fffffffffffffffull);
}

// Square root: libdevice on CUDA, the C library on the CPU backends.
inline f32 nw_sqrt(f32 x) {
#if ARCH_cuda
  return __nv_sqrtf(x);
#else
  return std::sqrt(x);
#endif
}

inline f64 nw_sqrt(f64 x) {
#if ARCH_cuda
  return __nv_sqrt(x);
#else
  return std::sqrt(x);
#endif
}

// Functions of the generated bodies. A generated body must return what the
// inline Taichi form of its formula returns, so each helper is, per backend,
// the function the Taichi code generator emits for the same operation:
//
//   ti.sqrt  CPU   the llvm.sqrt intrinsic      here std::sqrt (nw_sqrt)
//            CUDA  __nv_sqrtf, __nv_sqrt        the same functions
//   ti.abs   CPU   abs_f32, abs_f64 (runtime)   the same functions
//            CUDA  __nv_fabsf, __nv_fabs        the same functions
//   ti.max   both  the llvm.maxnum intrinsic    __builtin_fmax: llvm.maxnum
//   ti.min   both  the llvm.minnum intrinsic    __builtin_fmin: llvm.minnum
//   ti.log   CPU   log_f32, log_f64 (runtime)   the same functions
//            CUDA  __nv_logf, __nv_log; with fast_math in f32
//                  __nv_fast_logf                __nv_logf, __nv_log
//   ti.exp   CPU   exp_f32, exp_f64 (runtime)   the same functions
//            CUDA  __nv_expf, __nv_exp          the same functions
//   ti.sin   CPU   sin_f32, sin_f64 (runtime)   the same functions
//            CUDA  __nv_sinf, __nv_sin; with fast_math in f32
//                  __nv_fast_sinf                __nv_sinf, __nv_sin
//   ti.cos   CPU   cos_f32, cos_f64 (runtime)   the same functions
//            CUDA  __nv_cosf, __nv_cos; with fast_math in f32
//                  __nv_fast_cosf                __nv_cosf, __nv_cos
//   ti.acos  CPU   acos_f32, acos_f64 (runtime) the same functions
//            CUDA  __nv_acosf, __nv_acos        the same functions
//   ti.pow   CPU   pow_f32, pow_f64 (runtime)   the same functions
//            CUDA  __nv_powf, __nv_pow          the same functions
//     (a power with a constant exponent of 0, 1, 1/2 or a whole number is
//     rewritten by Taichi before code generation and is no call of these)
//
// Where the two forms return the same bits of a function of the same argument,
// without fast_math:
//   sqrt: always. On the CPU both are correctly rounded (the instruction of
//     the intrinsic; the C library's sqrt as IEEE 754 requires of it). On
//     CUDA both call one function in one module, so they are equal whatever
//     instruction the device compiler selects for it.
//   abs: always for a number. For a NaN both give a NaN; its sign and
//     payload are those of one function on each backend.
//   max, min: always, except the sign of a zero result when the operands
//     are zeros of opposite sign: LLVM leaves that choice to the instruction
//     selection of each use. A NaN operand gives the other operand.
//   log, exp, sin, cos, acos, pow: always; one function on each backend. This
//     rests on the runtime being compiled with errno-setting math, which
//     keeps each a call of its own: without it a compiler may join the sine
//     and the cosine of one argument into one call of another function,
//     which need not round as the two do.
// With fast_math:
//   The inline form carries the flags reassoc, ninf, nsz and afn on the
//   intrinsics, a body carries none. The compiler may then rewrite the
//   inline form around a function (sqrt(x) * sqrt(x), a maximum with a
//   known sign); the two forms agree to rounding of the terms.
//   On CUDA the square root stays one function in both forms. Whether it
//   is the rounded or the approximate instruction is not stated here: the
//   module's functions carry the attribute that used to select the
//   approximate one under every math setting, and what the code generator
//   makes of it has not been read from the generated code.
//   log in f32 on CUDA: the inline form calls __nv_fast_logf and a body
//   __nv_logf, two different functions. Their difference is bounded by the
//   absolute error of the fast one, of the order of one unit of f32 rounding
//   at 1, not by a relative error of the result.
//   sin and cos in f32 on CUDA: likewise __nv_fast_sinf and __nv_fast_cosf
//   inline and __nv_sinf and __nv_cosf in a body. The fast ones have a
//   bounded absolute error for arguments of moderate size and none that is
//   stated for large ones; a test holds the difference to the rounding of 1
//   plus that of the argument.
// Between backends and types nothing is bit for bit: the C library and
// libdevice round a logarithm differently (each within about one unit in the
// last place), and an f32 body calls the f32 function, never the f64 one.
// The helpers follow the constant below.

// A constant that has one value in f32 and another in f64, chosen by the
// type of the first argument. Both values are written as f64 literals; the
// f32 one is exact in f32.
inline f32 nw_by_type(f32, f64 single, f64) {
  return f32(single);
}

inline f64 nw_by_type(f64, f64, f64 dbl) {
  return dbl;
}

// The same for an integer of the width of the type: the exponent mask or the
// lowest exponent bit of a bit pattern.
inline i32 nw_int_by_type(f32, i64 single, i64) {
  return i32(single);
}

inline i64 nw_int_by_type(f64, i64, i64 dbl) {
  return dbl;
}

// The bit pattern of a value as a signed integer, and the value of a bit
// pattern: ti.bit_cast between a float type and the integer of its width.
inline i32 nw_bits(f32 x) {
  return taichi_union_cast<i32>(x);
}

inline i64 nw_bits(f64 x) {
  return taichi_union_cast<i64>(x);
}

inline f32 nw_from_bits(i32 bits) {
  return taichi_union_cast<f32>(bits);
}

inline f64 nw_from_bits(i64 bits) {
  return taichi_union_cast<f64>(bits);
}

// |x| as the integer of its bits, nonnegative and in the order of |x|.
inline i32 nw_magnitude(f32 x) {
  return nw_bits(x) & 0x7fffffff;
}

inline i64 nw_magnitude(f64 x) {
  return nw_bits(x) & 0x7fffffffffffffffll;
}

inline f32 nw_fabs(f32 x) {
#if ARCH_cuda
  return __nv_fabsf(x);
#else
  return abs_f32(x);
#endif
}

inline f64 nw_fabs(f64 x) {
#if ARCH_cuda
  return __nv_fabs(x);
#else
  return abs_f64(x);
#endif
}

inline f32 nw_fmax(f32 a, f32 b) {
  return __builtin_fmaxf(a, b);
}

inline f64 nw_fmax(f64 a, f64 b) {
  return __builtin_fmax(a, b);
}

inline f32 nw_fmin(f32 a, f32 b) {
  return __builtin_fminf(a, b);
}

inline f64 nw_fmin(f64 a, f64 b) {
  return __builtin_fmin(a, b);
}

inline f32 nw_log(f32 x) {
#if ARCH_cuda
  return __nv_logf(x);
#else
  return log_f32(x);
#endif
}

inline f64 nw_log(f64 x) {
#if ARCH_cuda
  return __nv_log(x);
#else
  return log_f64(x);
#endif
}

inline f32 nw_exp(f32 x) {
#if ARCH_cuda
  return __nv_expf(x);
#else
  return exp_f32(x);
#endif
}

inline f64 nw_exp(f64 x) {
#if ARCH_cuda
  return __nv_exp(x);
#else
  return exp_f64(x);
#endif
}

inline f32 nw_sin(f32 x) {
#if ARCH_cuda
  return __nv_sinf(x);
#else
  return sin_f32(x);
#endif
}

inline f64 nw_sin(f64 x) {
#if ARCH_cuda
  return __nv_sin(x);
#else
  return sin_f64(x);
#endif
}

inline f32 nw_cos(f32 x) {
#if ARCH_cuda
  return __nv_cosf(x);
#else
  return cos_f32(x);
#endif
}

inline f64 nw_cos(f64 x) {
#if ARCH_cuda
  return __nv_cos(x);
#else
  return cos_f64(x);
#endif
}

inline f32 nw_acos(f32 x) {
#if ARCH_cuda
  return __nv_acosf(x);
#else
  return acos_f32(x);
#endif
}

inline f64 nw_acos(f64 x) {
#if ARCH_cuda
  return __nv_acos(x);
#else
  return acos_f64(x);
#endif
}

inline f32 nw_pow(f32 x, f32 y) {
#if ARCH_cuda
  return __nv_powf(x, y);
#else
  return pow_f32(x, y);
#endif
}

inline f64 nw_pow(f64 x, f64 y) {
#if ARCH_cuda
  return __nv_pow(x, y);
#else
  return pow_f64(x, y);
#endif
}

// out[i][j][k][l] = A[i][a] A[j][b] A[k][c] A[l][d] C[a][b][c][d], applied as
// four mode products, one index at a time.
//
// Every loop stays rolled on CUDA, and the two 81-element temporaries stay in
// per-thread local memory. Fully unrolled in f64, the body would keep about
// 290 32-bit registers live at once (an estimate, not a measured count), more
// than the 255 a CUDA thread can use, so it would spill and the code would
// grow many times over. The body is kept a call (see
// nw::native_outline_by_default), so a module holds one copy of it.
template <typename T>
inline void tensor4_transform_full(T *out, const T *c, const T *a) {
  T t0[81];
  T t1[81];
  // index (i, j, k, l) -> ((i * 3 + j) * 3 + k) * 3 + l, i.e. 27i + 9j + 3k + l
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < 3; ++i)
    NW_ROLLED_ON_CUDA
    for (int r = 0; r < 27; ++r) {
      T s = 0;
      NW_ROLLED_ON_CUDA
      for (int q = 0; q < 3; ++q)
        s += a[i * 3 + q] * c[q * 27 + r];
      t0[i * 27 + r] = s;
    }
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < 3; ++i)
    NW_ROLLED_ON_CUDA
    for (int j = 0; j < 3; ++j)
      NW_ROLLED_ON_CUDA
      for (int r = 0; r < 9; ++r) {
        T s = 0;
        NW_ROLLED_ON_CUDA
        for (int q = 0; q < 3; ++q)
          s += a[j * 3 + q] * t0[i * 27 + q * 9 + r];
        t1[i * 27 + j * 9 + r] = s;
      }
  NW_ROLLED_ON_CUDA
  for (int ij = 0; ij < 9; ++ij)
    NW_ROLLED_ON_CUDA
    for (int k = 0; k < 3; ++k)
      NW_ROLLED_ON_CUDA
      for (int l = 0; l < 3; ++l) {
        T s = 0;
        NW_ROLLED_ON_CUDA
        for (int q = 0; q < 3; ++q)
          s += a[k * 3 + q] * t1[ij * 9 + q * 3 + l];
        t0[ij * 9 + k * 3 + l] = s;
      }
  NW_ROLLED_ON_CUDA
  for (int ijk = 0; ijk < 27; ++ijk)
    NW_ROLLED_ON_CUDA
    for (int l = 0; l < 3; ++l) {
      T s = 0;
      NW_ROLLED_ON_CUDA
      for (int q = 0; q < 3; ++q)
        s += a[l * 3 + q] * t0[ijk * 3 + q];
      out[ijk * 3 + l] = s;
    }
}

// out[i][j][k][l] = A[i][m] B[k][n] C[m][j][n][l], applied as two mode
// products: first t[i][j][n][l] = A[i][m] C[m][j][n][l] (leg 0), then
// out[i][j][k][l] = B[k][n] t[i][j][n][l] (leg 2). Same index layout and
// loop form as tensor4_transform_full: the loops stay rolled and the
// 81-element temporary stays in memory, and the body is kept a call (see
// nw::native_outline_by_default), so a kernel holds one copy of it whatever
// its number of call sites. No symmetry of C is assumed. The loops are marked
// to stay rolled on CUDA, like those of tensor4_transform_full.
template <typename T>
inline void tensor4_mode2(T *out, const T *c, const T *a, const T *b) {
  T t[81];
  // index (i, j, k, l) -> 27i + 9j + 3k + l
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < 3; ++i)
    NW_ROLLED_ON_CUDA
    for (int r = 0; r < 27; ++r) {
      T s = 0;
      NW_ROLLED_ON_CUDA
      for (int q = 0; q < 3; ++q)
        s += a[i * 3 + q] * c[q * 27 + r];
      t[i * 27 + r] = s;
    }
  NW_ROLLED_ON_CUDA
  for (int ij = 0; ij < 9; ++ij)
    NW_ROLLED_ON_CUDA
    for (int k = 0; k < 3; ++k)
      NW_ROLLED_ON_CUDA
      for (int l = 0; l < 3; ++l) {
        T s = 0;
        NW_ROLLED_ON_CUDA
        for (int q = 0; q < 3; ++q)
          s += b[k * 3 + q] * t[ij * 9 + q * 3 + l];
        out[ij * 9 + k * 3 + l] = s;
      }
}

// Mandel index -> (p, q) of the canonical order xx, yy, zz, xy, xz, yz.
inline int mandel_p(int alpha) {
  return alpha < 3 ? alpha : (alpha == 5 ? 1 : 0);
}

inline int mandel_q(int alpha) {
  return alpha < 3 ? alpha : (alpha == 3 ? 1 : 2);
}

// The two Mandel bodies below compute Q C Q^T with Q[alpha][beta] =
// E_alpha : (A E_beta A^T), the Mandel matrix of X -> A X A^T on Sym(3). Q
// maps Sym(3) to itself for every A, so Q C Q^T is the Mandel operator of the
// full 4-leg transform of C. Both bodies call the same two helpers, so they
// share every operation except the start value of each output's sum.
//
// mandel_q_and_qc builds Q (qm) and tmp = Q C. Q is built in closed form.
// With alpha = (r, s) and beta = (p, q) in the order of mandel_p and
// mandel_q, and E_alpha = e_r e_r^T for r = s, else
// (e_r e_s^T + e_s e_r^T) / sqrt(2):
//   r = s, p = q:   Q = A[r][p]^2
//   r = s, p != q:  Q = sqrt(2) A[r][p] A[r][q]
//   r != s, p = q:  Q = sqrt(2) A[r][p] A[s][p]
//   r != s, p != q: Q = A[r][p] A[s][q] + A[r][q] A[s][p]
// Every product of two entries of A is formed once. Building Q from
// m = A E_beta A^T instead forms each mixed product twice, in both operand
// orders; contracted into FMAs, the two copies are different operations,
// so LLVM cannot merge them.
//
// Every loop of the Mandel helpers is marked for full unrolling, so that it is
// unrolled whatever the unroller's size thresholds and also with the CUDA
// pipeline's unrolling off (TI_NW_CUDA_LOOP_UNROLL=0), where only marked loops
// are unrolled.
// Left rolled, the loops index qm and tmp with loop variables, so the arrays
// stay in per-thread local memory and every element access is a memory
// access. Fully unrolled, every index is a constant and the arrays become
// registers. Every addition in the helpers is written as a * b + c, which
// Clang already contracts, so fast_math leaves the code generator no
// multiplication to fuse into an addition inside the body. The full body is
// not unrolled (see tensor4_transform_full).
template <typename T>
inline void mandel_q_and_qc(T *qm, T *tmp, const T *c, const T *a) {
  const T sqrt2 = T(1.41421356237309504880168872420969807857);
#pragma clang loop unroll(full)
  for (int alpha = 0; alpha < 6; ++alpha) {
    const int r = mandel_p(alpha);
    const int s = mandel_q(alpha);
#pragma clang loop unroll(full)
    for (int beta = 0; beta < 6; ++beta) {
      const int p = mandel_p(beta);
      const int q = mandel_q(beta);
      T value;
      if (r == s && p == q) {
        value = a[r * 3 + p] * a[r * 3 + p];
      } else if (r == s) {
        value = sqrt2 * (a[r * 3 + p] * a[r * 3 + q]);
      } else if (p == q) {
        value = sqrt2 * (a[r * 3 + p] * a[s * 3 + p]);
      } else {
        value = a[r * 3 + p] * a[s * 3 + q] + a[r * 3 + q] * a[s * 3 + p];
      }
      qm[alpha * 6 + beta] = value;
    }
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < 6; ++i)
#pragma clang loop unroll(full)
    for (int j = 0; j < 6; ++j) {
      T s = 0;
#pragma clang loop unroll(full)
      for (int k = 0; k < 6; ++k)
        s += qm[i * 6 + k] * c[k * 6 + j];
      tmp[i * 6 + j] = s;
    }
}

// out[i][j] = start[i][j] + sum_k tmp[i][k] Q[j][k], summed in this order:
// s = start[i][j]; s += tmp[i][0] Q[j][0]; ...; s += tmp[i][5] Q[j][5].
// start is zero when Accumulate is false (acc is then not read and may be
// null) and acc[i][j] when it is true. Each step is one a * b + c expression,
// which Clang emits as a multiply-add that the code generator may fuse into
// one FMA (on a CPU backend it does so where the host has FMA, on CUDA with
// fast_math; otherwise the product and the sum are rounded separately, in the
// same order). With Accumulate the incoming value is thus the addend of the
// first step rather than a separate addition after the last.
template <typename T, bool Accumulate>
inline void mandel_qc_qt(T *out, const T *acc, const T *qm, const T *tmp) {
#pragma clang loop unroll(full)
  for (int i = 0; i < 6; ++i)
#pragma clang loop unroll(full)
    for (int j = 0; j < 6; ++j) {
      T s = Accumulate ? acc[i * 6 + j] : T(0);
#pragma clang loop unroll(full)
      for (int k = 0; k < 6; ++k)
        s += tmp[i * 6 + k] * qm[j * 6 + k];
      out[i * 6 + j] = s;
    }
}

// out = Q C Q^T.
template <typename T>
inline void tensor4_transform_mandel(T *out, const T *c, const T *a) {
  T qm[36];
  T tmp[36];
  mandel_q_and_qc<T>(qm, tmp, c, a);
  mandel_qc_qt<T, false>(out, nullptr, qm, tmp);
}

// out = acc + Q C Q^T, with acc[i][j] as the first term of each output's sum
// (see mandel_qc_qt). A kernel that adds several transforms into one
// accumulator, acc = acc + Q_k C_k Q_k^T, then carries each output through
// one chain of FMAs over all of them. The result differs from
// acc + tensor4_transform_mandel(c, a) in rounding, because the additions
// happen in another order. acc is an input like c and a and never aliases
// out.
template <typename T>
inline void tensor4_transform_mandel_acc(T *out,
                                         const T *acc,
                                         const T *c,
                                         const T *a) {
  T qm[36];
  T tmp[36];
  mandel_q_and_qc<T>(qm, tmp, c, a);
  mandel_qc_qt<T, true>(out, acc, qm, tmp);
}

// ABI probes test the calling convention, not speed; their loops run over n,
// a run-time value in the body, and stay rolled.
//
// ABI probe: out[k] = 2 in[k] + k for the n elements of a scalar or tensor.
template <typename T>
inline void abi_probe_affine(T *out, const T *in, int n) {
  NW_ROLLED_ON_CUDA
  for (int k = 0; k < n; ++k)
    out[k] = T(2) * in[k] + T(k);
}

// ABI probe of a factor-like result: copy = a (n x n), perm[k] = n - 1 - k,
// status = 1000 n + number of negative entries of a.
template <typename T>
inline void abi_probe_factor(T *copy,
                             int *perm,
                             int *status,
                             const T *a,
                             int n) {
  int negative = 0;
  NW_ROLLED_ON_CUDA
  for (int k = 0; k < n * n; ++k) {
    copy[k] = a[k];
    if (a[k] < T(0))
      ++negative;
  }
  NW_ROLLED_ON_CUDA
  for (int k = 0; k < n; ++k)
    perm[k] = n - 1 - k;
  *status = 1000 * n + negative;
}

// Compensated summation keeps the rounding error of each addition in a second
// variable. Both steps take the running sum s, the compensation c and the next
// term x, and return the new s and c; the total of the terms folded so far is
// s + c, and the first step starts from s = c = 0.

// Kahan's step: the term is corrected by c before it is added, and c becomes
// the part of the corrected term that the addition lost. The sign convention
// (c is added) gives the same sums as the textbook form, where c is
// subtracted.
template <typename T>
inline void compensated_kahan_step(T *sum_out,
                                   T *comp_out,
                                   const T *sum,
                                   const T *comp,
                                   const T *term) {
  const T s = *sum;
  const T y = *term + *comp;
  const T t = s + y;
  *comp_out = y - (t - s);
  *sum_out = t;
}

// Neumaier's step: the error of s + x is computed exactly from whichever
// operand is larger in magnitude and accumulated in c, so a term larger than
// the running sum does not discard what c holds (where Kahan's step does).
template <typename T>
inline void compensated_neumaier_step(T *sum_out,
                                      T *comp_out,
                                      const T *sum,
                                      const T *comp,
                                      const T *term) {
  const T s = *sum;
  const T x = *term;
  const T t = s + x;
  const T abs_s = s < T(0) ? -s : s;
  const T abs_x = x < T(0) ? -x : x;
  const T lost = abs_s >= abs_x ? (s - t) + x : (x - t) + s;
  *comp_out = *comp + lost;
  *sum_out = t;
}

// The four groups below each hold the bodies of one family of local solvers
// and a macro NW_DEFINE_<GROUP>_OPS(T) that defines the extern "C" entry
// points of that family for element type T; the macros are expanded for f32
// and f64 at the end of this file. A group without bodies has an empty macro.

// ==== Partial-pivot LU ====
//
// Equilibrated LU factorization of a square matrix J with one pass of row-then-column
// equilibration and scaled partial pivoting, and the solve of J x = b with
// the factor. The arithmetic and its order are part of the interface, so that
// callers get the same rounding as from the same algorithm written in Taichi:
//
//   row_scale[r] = max_c |J[r][c]|
//   col_scale[c] = max over r with row_scale[r] > 0 of |J[r][c]| / row_scale[r]
//   then every row or column scale <= 0 becomes 1 (the column scales use
//   the row scales before this step)
//   work[r][c]   = J[r][c] / (row_scale[r] * col_scale[c])
//   eq_scale[r]  = max_c |work[r][c]|
//
// Column k of the elimination takes as pivot the row p >= k of largest
// |work[p][k]| / eq_scale[p] (0 where eq_scale[p] <= 0). The comparison is
// strict, so of tied rows the lowest wins. Rows p and k of work, eq_scale and
// perm are exchanged; the scaled pivot |work[k][k]| / eq_scale[k] (0 where
// eq_scale[k] <= 0) enters min_scaled_pivot. If not (scaled pivot > tol) the
// factorization fails and stops: work, perm and min_scaled_pivot keep their
// values at that point. Otherwise each row r > k gets f = work[r][k] / pivot,
// stored in work[r][k], and work[r][e] -= f * work[k][e] for e = k+1..n-1.
// Each update is one a * b + c expression (see the top of this file for when
// it is fused).
//
// min_scaled_pivot starts at 1. The first scaled pivot is at most 1 (a ratio
// of an element to its row's largest magnitude), so the start value never
// survives. Status: 0 when every pivot passed, 1 when one failed or tol is
// negative (no elimination step then runs, and min_scaled_pivot stays 1), and
// 2 when an element of J or tol is infinite or NaN; then the outputs are
// those of the same arithmetic and may hold infinities or NaNs.
//
// Without equilibration both scales are one. Column k chooses the lowest row
// p >= k with maximal |work[p][k]|. min_scaled_pivot holds the smallest
// absolute pivot tested, or one before the first test. A nonfinite intermediate
// pivot candidate stops elimination with status 2.
//
// Two forms of the factorization and the solve compute this arithmetic in
// this order: the register form (lu_factor_small, lu_solve_small, below
// lu_solve_fixed) and the general form (lu_factor_fixed, lu_solve_fixed).
// lu_factor chooses between them by order, element type and backend, lu_solve
// by order; see the comment above lu_factor.
//
// General form. The column loop of the elimination stays rolled, and with it
// the loops nested in it (pivot search, row updates), whose bounds depend on
// the column: it indexes work with the column, and fully unrolled the 81
// elements of work (162 32-bit registers in f64) and its temporaries would
// exceed the 255 registers of a CUDA thread. So do the loop over the
// right-hand-side columns of the solve, whose count is a run-time value, and
// the copy of the matrix into lu in the unscaled factorization, n^2 moves
// done once, outside the elimination. These loops are marked
// NW_ROLLED_ON_CUDA; the other loops, of a fixed trip count for a fixed
// order, are marked for full unrolling. With a run-time order (N = 0) a loop
// marked for full unrolling cannot be unrolled and stays rolled.
constexpr i32 kStatusZeroPivot = 1;  // STATUS_ZERO_PIVOT in ti.nw.solvers.

template <typename T>
inline T lu_larger(T current, T value) {
  return value > current ? value : current;
}

// N is the fixed order, or zero for a loop bounded by the validated order.
template <typename T, int N, bool Equilibrate>
inline void lu_factor_fixed(T *lu,
                            i32 *perm,
                            T *row_scale,
                            T *col_scale,
                            i32 *status,
                            T *min_scaled_pivot,
                            const T *a,
                            const T *pivot_tol,
                            int order) {
  const int n = N ? N : order;
  const T zero = T(0);
  const T one = T(1);
  const T tol = *pivot_tol;

  // One word for tol and every entry of a: decided once.
  auto input_carry = nw_exponent_carry(tol);
#pragma clang loop unroll(full)
  for (int k = 0; k < n * n; ++k)
    input_carry |= nw_exponent_carry(a[k]);
  bool finite = !nw_carry_set(input_carry);

  T eq_scale[N ? N : 9];
  if (Equilibrate) {
#pragma clang loop unroll(full)
    for (int r = 0; r < n; ++r) {
      T m = zero;
#pragma clang loop unroll(full)
      for (int c = 0; c < n; ++c)
        m = lu_larger(m, nw_abs(a[r * n + c]));
      row_scale[r] = m;
    }
#pragma clang loop unroll(full)
    for (int c = 0; c < n; ++c) {
      T m = zero;
#pragma clang loop unroll(full)
      for (int r = 0; r < n; ++r) {
        if (row_scale[r] > zero)
          m = lu_larger(m, nw_abs(a[r * n + c]) / row_scale[r]);
      }
      col_scale[c] = m;
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < n; ++k) {
      if (row_scale[k] <= zero)
        row_scale[k] = one;
      if (col_scale[k] <= zero)
        col_scale[k] = one;
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < n; ++r) {
      T m = zero;
#pragma clang loop unroll(full)
      for (int c = 0; c < n; ++c) {
        const T w = a[r * n + c] / (row_scale[r] * col_scale[c]);
        lu[r * n + c] = w;
        m = lu_larger(m, nw_abs(w));
      }
      eq_scale[r] = m;
    }
  } else {
    NW_ROLLED_ON_CUDA
    for (int r = 0; r < n; ++r) {
      row_scale[r] = col_scale[r] = T(1);
      NW_ROLLED_ON_CUDA
      for (int c = 0; c < n; ++c)
        lu[r * n + c] = a[r * n + c];
    }
  }
#pragma clang loop unroll(full)
  for (int k = 0; k < n; ++k)
    perm[k] = k;

  // A negative tolerance would let a zero pivot pass.
  bool success = !(tol < zero);
  T min_pivot = one;
  NW_ROLLED_ON_CUDA
  for (int k = 0; k < n; ++k) {
    if (!success)
      break;
    int best = k;
    T best_ratio = zero;
    // The candidates of one column share a word: one decision per column.
    auto column_carry = nw_exponent_carry(zero);
    NW_ROLLED_ON_CUDA
    for (int p = k; p < n; ++p) {
      const T magnitude = nw_abs(lu[p * n + k]);
      if (!Equilibrate)
        column_carry |= nw_exponent_carry(magnitude);
      T ratio = magnitude;
      if (Equilibrate)
        ratio = eq_scale[p] <= zero ? zero : magnitude / eq_scale[p];
      if (ratio > best_ratio) {
        best_ratio = ratio;
        best = p;
      }
    }
    finite = finite & !nw_carry_set(column_carry);
    if (!Equilibrate && !finite)
      break;
    if (best != k) {
#pragma clang loop unroll(full)
      for (int c = 0; c < n; ++c) {
        const T t = lu[k * n + c];
        lu[k * n + c] = lu[best * n + c];
        lu[best * n + c] = t;
      }
      if (Equilibrate) {
        const T s = eq_scale[k];
        eq_scale[k] = eq_scale[best];
        eq_scale[best] = s;
      }
      const i32 q = perm[k];
      perm[k] = perm[best];
      perm[best] = q;
    }
    const T pivot = lu[k * n + k];
    T scaled_pivot = nw_abs(pivot);
    if (Equilibrate)
      scaled_pivot = eq_scale[k] <= zero ? zero : scaled_pivot / eq_scale[k];
    if ((!Equilibrate && k == 0) || scaled_pivot < min_pivot)
      min_pivot = scaled_pivot;
    if (!(scaled_pivot > tol)) {
      success = false;
    } else {
      NW_ROLLED_ON_CUDA
      for (int r = k + 1; r < n; ++r) {
        const T f = lu[r * n + k] / pivot;
        lu[r * n + k] = f;
        NW_ROLLED_ON_CUDA
        for (int e = k + 1; e < n; ++e)
          lu[r * n + e] -= f * lu[k * n + e];
      }
    }
  }
  *status = !finite ? 2 : (success ? 0 : kStatusZeroPivot);
  *min_scaled_pivot = min_pivot;
}

// Solve each RHS column independently, in the same operation order as a
// vector solve. For one column b, apply the row permutation and scales during
// forward substitution. For i = 0..n-1, start acc = b[perm[i]] / row_scale[perm[i]],
// subtract lu[i][j] * y[j] for j = 0..i-1 in increasing order, and set y[i] = acc.
// For i = n-1..0, start acc = y[i], subtract lu[i][j] * z[j] for j = i+1..n-1
// in increasing order, and set z[i] = acc / lu[i][i]. Finally x[i] = z[i] / col_scale[i].
// The unit-scale specialization omits both scale divisions.
// No finiteness check is made, so a nonfinite RHS reaches x in its column.
// If status is nonzero or any permutation entry is outside 0..n-1, only
// status and the permutation are read, and every entry of x is zero.
template <typename T, int N, bool Matrix, bool Scaled>
inline void lu_solve_fixed(T *x,
                           const T *lu,
                           const i32 *perm,
                           const T *row_scale,
                           const T *col_scale,
                           const i32 *status,
                           const T *rhs,
                           int order,
                           int columns) {
  const int cols = Matrix ? columns : 1;
  const int n = N ? N : order;
  bool usable = *status == 0;
#pragma clang loop unroll(full)
  for (int k = 0; k < n; ++k)
    usable = usable & (perm[k] >= 0) & (perm[k] < n);
  if (!usable) {
#pragma clang loop unroll(full)
    for (int k = 0; k < n * cols; ++k)
      x[k] = T(0);
    return;
  }
  NW_ROLLED_ON_CUDA
  for (int col = 0; col < cols; ++col) {
    T y[N ? N : 9];
#pragma clang loop unroll(full)
    for (int i = 0; i < n; ++i) {
      const i32 p = perm[i];
      T acc = rhs[p * cols + col];
      if (Scaled)
        acc /= row_scale[p];
#pragma clang loop unroll(full)
      for (int j = 0; j < n; ++j) {
        if (j < i)
          acc -= lu[i * n + j] * y[j];
      }
      y[i] = acc;
    }
    T z[N ? N : 9];
#pragma clang loop unroll(full)
    for (int step = 0; step < n; ++step) {
      const int i = n - 1 - step;
      T acc = y[i];
#pragma clang loop unroll(full)
      for (int j = 0; j < n; ++j) {
        if (j > i)
          acc -= lu[i * n + j] * z[j];
      }
      z[i] = acc / lu[i * n + i];
    }
#pragma clang loop unroll(full)
    for (int c = 0; c < n; ++c)
      x[c * cols + col] = Scaled ? z[c] / col_scale[c] : z[c];
  }
}

// Register form, orders 2 to 5.
//
// lu_factor_in_registers and lu_substitute_small perform the operations of
// lu_factor_fixed and lu_solve_fixed, divisions included, on the same values
// in the same order, each update being the same a - b * c expression. A
// target and fast_math setting fuse the same multiply-adds in both forms (see
// the top of this file), so the two forms write the same bits, with the one
// exception stated there: an inlined multiply-add whose operands are all
// known at compile time is folded as a fused operation, and the two forms
// need not expose the same operands as constants. Only the shape of the code
// differs:
//   - every loop runs over 0..N-1 (or 0..N*N-1), with "row below the pivot"
//     or the triangular bound as a condition, and is marked for full
//     unrolling, so that every array index is a constant;
//   - the pivot row is a run-time value that is never used as an index: the
//     rows k and best of the work matrix, eq_scale and the permutation are
//     exchanged by selects on best == p for every p > k, and the solve
//     gathers b[perm[i]] and row_scale[perm[i]] the same way;
//   - the operands are read into local arrays once and the outputs written
//     once at the end. A store to an output pointer may alias an input as far
//     as LLVM knows (the ABI excludes it, the IR does not say so), so working
//     through the pointers would force reloads; local arrays with constant
//     indices are promoted to registers instead.
// Once the body is inlined, every operand, local array and result is
// accessed at constant indices only, so LLVM can promote all of them to
// registers (test_nw_lu_small checks the CUDA PTX for local memory). At N = 5
// in f64 the work matrix takes 50 32-bit registers, the three scale vectors
// and the permutation 35 more, well inside the 255 of a CUDA thread.
//
// As in lu_factor_fixed, elimination stops at the first column whose pivot
// fails the test (and, without equilibration, at the first nonfinite pivot
// candidate). Here the later columns are skipped by a branch on a flag, so the
// loop has a single exit and still unrolls completely.
//
// Multipliers and back-substitution quotients are divisions by the pivot, as
// in the general form. Multiplying by a rounded reciprocal instead changes
// results beyond rounding: a quotient that is the largest finite value can
// become infinite, a later near-tie between pivot candidates can resolve to
// another row, and a Newton step that division makes exact can miss by one
// unit in the last place and change the convergence status.
template <typename T, int N, bool Equilibrate>
inline i32 lu_factor_in_registers(T *w,
                                  i32 *pm,
                                  T *rs,
                                  T *cs,
                                  T *min_scaled_pivot,
                                  const T *a,
                                  T tol) {
  const T zero = T(0);
  const T one = T(1);

  // One word for tol and every entry of a: decided once.
  auto input_carry = nw_exponent_carry(tol);
  T in[N * N];
#pragma clang loop unroll(full)
  for (int k = 0; k < N * N; ++k) {
    in[k] = a[k];
    input_carry |= nw_exponent_carry(in[k]);
  }
  bool finite = !nw_carry_set(input_carry);

  T eq_scale[N];
  if (Equilibrate) {
#pragma clang loop unroll(full)
    for (int r = 0; r < N; ++r) {
      T m = zero;
#pragma clang loop unroll(full)
      for (int c = 0; c < N; ++c)
        m = lu_larger(m, nw_abs(in[r * N + c]));
      rs[r] = m;
    }
#pragma clang loop unroll(full)
    for (int c = 0; c < N; ++c) {
      T m = zero;
#pragma clang loop unroll(full)
      for (int r = 0; r < N; ++r) {
        if (rs[r] > zero)
          m = lu_larger(m, nw_abs(in[r * N + c]) / rs[r]);
      }
      cs[c] = m;
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < N; ++k) {
      if (rs[k] <= zero)
        rs[k] = one;
      if (cs[k] <= zero)
        cs[k] = one;
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < N; ++r) {
      T m = zero;
#pragma clang loop unroll(full)
      for (int c = 0; c < N; ++c) {
        const T v = in[r * N + c] / (rs[r] * cs[c]);
        w[r * N + c] = v;
        m = lu_larger(m, nw_abs(v));
      }
      eq_scale[r] = m;
    }
  } else {
#pragma clang loop unroll(full)
    for (int r = 0; r < N; ++r) {
      rs[r] = cs[r] = one;
      eq_scale[r] = one;  // exchanged with the rows, never tested
#pragma clang loop unroll(full)
      for (int c = 0; c < N; ++c)
        w[r * N + c] = in[r * N + c];
    }
  }
#pragma clang loop unroll(full)
  for (int k = 0; k < N; ++k)
    pm[k] = k;

  // A negative tolerance would let a zero pivot pass.
  bool success = !(tol < zero);
  bool stopped = !success;
  T min_pivot = one;
#pragma clang loop unroll(full)
  for (int k = 0; k < N; ++k) {
    if (!stopped) {
      // The lowest row p >= k of largest ratio, as a value, not an index.
      int best = k;
      T best_ratio = zero;
      // The candidates of one column share a word: one decision per column.
      auto column_carry = nw_exponent_carry(zero);
#pragma clang loop unroll(full)
      for (int p = 0; p < N; ++p) {
        if (p >= k) {
          const T magnitude = nw_abs(w[p * N + k]);
          if (!Equilibrate)
            column_carry |= nw_exponent_carry(magnitude);
          T ratio = magnitude;
          if (Equilibrate)
            ratio = eq_scale[p] <= zero ? zero : magnitude / eq_scale[p];
          const bool take = ratio > best_ratio;
          best_ratio = take ? ratio : best_ratio;
          best = take ? p : best;
        }
      }
      finite = finite & !nw_carry_set(column_carry);
      if (!Equilibrate && !finite) {
        stopped = true;
      } else {
        // Exchange rows k and best; nothing moves when best == k.
#pragma clang loop unroll(full)
        for (int c = 0; c < N; ++c) {
          const T row_k = w[k * N + c];
          T moved = row_k;
#pragma clang loop unroll(full)
          for (int p = 0; p < N; ++p) {
            if (p > k) {
              const T row_p = w[p * N + c];
              moved = best == p ? row_p : moved;
              w[p * N + c] = best == p ? row_k : row_p;
            }
          }
          w[k * N + c] = moved;
        }
        {
          const T eq_k = eq_scale[k];
          const i32 pm_k = pm[k];
          T eq_moved = eq_k;
          i32 pm_moved = pm_k;
#pragma clang loop unroll(full)
          for (int p = 0; p < N; ++p) {
            if (p > k) {
              const T eq_p = eq_scale[p];
              const i32 pm_p = pm[p];
              eq_moved = best == p ? eq_p : eq_moved;
              pm_moved = best == p ? pm_p : pm_moved;
              eq_scale[p] = best == p ? eq_k : eq_p;
              pm[p] = best == p ? pm_k : pm_p;
            }
          }
          eq_scale[k] = eq_moved;
          pm[k] = pm_moved;
        }
        const T pivot = w[k * N + k];
        T scaled_pivot = nw_abs(pivot);
        if (Equilibrate)
          scaled_pivot =
              eq_scale[k] <= zero ? zero : scaled_pivot / eq_scale[k];
        if ((!Equilibrate && k == 0) || scaled_pivot < min_pivot)
          min_pivot = scaled_pivot;
        if (!(scaled_pivot > tol)) {
          success = false;
          stopped = true;
        } else {
#pragma clang loop unroll(full)
          for (int r = 0; r < N; ++r) {
            if (r > k) {
              const T f = w[r * N + k] / pivot;
              w[r * N + k] = f;
#pragma clang loop unroll(full)
              for (int e = 0; e < N; ++e) {
                if (e > k)
                  w[r * N + e] -= f * w[k * N + e];
              }
            }
          }
        }
      }
    }
  }
  *min_scaled_pivot = min_pivot;
  return !finite ? 2 : (success ? 0 : kStatusZeroPivot);
}

// The register form of lu_factor, orders 2 to 5 where lu_factor selects it,
// with the outputs of lu_factor_fixed written once at the end.
template <typename T, int N, bool Equilibrate>
inline void lu_factor_small(T *lu,
                            i32 *perm,
                            T *row_scale,
                            T *col_scale,
                            i32 *status,
                            T *min_scaled_pivot,
                            const T *a,
                            const T *pivot_tol) {
  T w[N * N];
  i32 pm[N];
  T rs[N];
  T cs[N];
  T minimum;
  const i32 code = lu_factor_in_registers<T, N, Equilibrate>(
      w, pm, rs, cs, &minimum, a, *pivot_tol);
#pragma clang loop unroll(full)
  for (int k = 0; k < N * N; ++k)
    lu[k] = w[k];
#pragma clang loop unroll(full)
  for (int k = 0; k < N; ++k) {
    perm[k] = pm[k];
    row_scale[k] = rs[k];
    col_scale[k] = cs[k];
  }
  *status = code;
  *min_scaled_pivot = minimum;
}

// x = U^{-1} L^{-1} P b / col_scale for one column b, as lu_solve_fixed
// computes it: y[i] = b[pm[i]] / rsp[i] - sum_{j < i} f[i][j] y[j], then
// z[i] = (y[i] - sum_{j > i} f[i][j] z[j]) / f[i][i], x = z / cs. rsp[i] is
// the row scale of row pm[i] (unused without Scaled). Every pm[i] must lie in
// 0..N-1; b[pm[i]] is gathered by selects.
template <typename T, int N, bool Scaled>
inline void lu_substitute_small(T *out,
                                const T *f,
                                const i32 *pm,
                                const T *rsp,
                                const T *cs,
                                const T *b) {
  T y[N];
#pragma clang loop unroll(full)
  for (int i = 0; i < N; ++i) {
    const i32 p = pm[i];
    T acc = b[0];
#pragma clang loop unroll(full)
    for (int q = 1; q < N; ++q)
      acc = p == q ? b[q] : acc;
    if (Scaled)
      acc /= rsp[i];
#pragma clang loop unroll(full)
    for (int j = 0; j < N; ++j) {
      if (j < i)
        acc -= f[i * N + j] * y[j];
    }
    y[i] = acc;
  }
  T z[N];
#pragma clang loop unroll(full)
  for (int step = 0; step < N; ++step) {
    const int i = N - 1 - step;
    T acc = y[i];
#pragma clang loop unroll(full)
    for (int j = 0; j < N; ++j) {
      if (j > i)
        acc -= f[i * N + j] * z[j];
    }
    z[i] = acc / f[i * N + i];
  }
#pragma clang loop unroll(full)
  for (int c = 0; c < N; ++c)
    out[c] = Scaled ? z[c] / cs[c] : z[c];
}

// rsp[i] = rs[pm[i]], gathered by selects; every pm[i] lies in 0..N-1.
template <typename T, int N>
inline void lu_gather_row_scales(T *rsp, const T *rs, const i32 *pm) {
#pragma clang loop unroll(full)
  for (int i = 0; i < N; ++i) {
    T s = rs[0];
#pragma clang loop unroll(full)
    for (int q = 1; q < N; ++q)
      s = pm[i] == q ? rs[q] : s;
    rsp[i] = s;
  }
}

// lu_solve for orders 2 to 5, with the contract of lu_solve_fixed: a nonzero
// status or a permutation entry outside 0..N-1 gives zeros, and then only
// status and perm are read. The loop over the right-hand-side columns runs
// over the largest count, 9, with col < cols as a condition, so that it
// unrolls; cols is a static operand, a constant once the body is inlined.
template <typename T, int N, bool Matrix, bool Scaled>
inline void lu_solve_small(T *x,
                           const T *lu,
                           const i32 *perm,
                           const T *row_scale,
                           const T *col_scale,
                           const i32 *status,
                           const T *rhs,
                           int columns) {
  const int cols = Matrix ? columns : 1;
  i32 pm[N];
  bool usable = *status == 0;
#pragma clang loop unroll(full)
  for (int k = 0; k < N; ++k) {
    pm[k] = perm[k];
    usable = usable & (pm[k] >= 0) & (pm[k] < N);
  }
  if (!usable) {
#pragma clang loop unroll(full)
    for (int k = 0; k < N * 9; ++k)
      if (k < N * cols)
        x[k] = T(0);
    return;
  }
  T f[N * N];
#pragma clang loop unroll(full)
  for (int k = 0; k < N * N; ++k)
    f[k] = lu[k];
  T rsp[N];
  T cs[N];
  if (Scaled) {
    T rs[N];
#pragma clang loop unroll(full)
    for (int k = 0; k < N; ++k) {
      rs[k] = row_scale[k];
      cs[k] = col_scale[k];
    }
    lu_gather_row_scales<T, N>(rsp, rs, pm);
  }
#pragma clang loop unroll(full)
  for (int col = 0; col < 9; ++col) {
    if (col < cols) {
      T b[N];
#pragma clang loop unroll(full)
      for (int q = 0; q < N; ++q)
        b[q] = rhs[q * cols + col];
      T column[N];
      lu_substitute_small<T, N, Scaled>(column, f, pm, rsp, cs, b);
#pragma clang loop unroll(full)
      for (int c = 0; c < N; ++c)
        x[c * cols + col] = column[c];
    }
  }
}

// Which body factors orders 2 to 5, by order, element type and backend:
//
//              order 2    order 3    order 4    order 5
//   CUDA f64   register   register   register   register
//   CUDA f32   register   register   register   general
//   others     general    general    general    general
//
// Time of the equilibrated register form over the general form on a GB10
// (CUDA, 2^20 points): order 3 0.97 in f64 and 0.82 in f32; order 5 1.02 in
// f64 and 1.11 in f32 (1.897 against 1.703 ns per point; 1.08 in an earlier
// run), which is why order 5 in f32 keeps the general form. Orders 2 and 4
// and the unscaled factorization were not timed; they follow the same table.
// On the CPU of the same machine the register form was slower (ns per point,
// register / general: order 3 f64 3.585 / 3.052, f32 3.228 / 2.811; order 5
// f64 12.842 / 8.436, f32 11.738 / 7.991).
//
// The two forms do the same divisions and updates. They differ in the row
// exchange: the register form makes two selects per row below the pivot and
// per column, N^2 (N - 1) for the matrix before optimization (100 at N = 5),
// whatever the pivot, where the general form indexes memory and swaps two
// rows only when they differ. Which part of that costs the time was not
// measured. Both forms do the same arithmetic, so the choice changes speed only.
// The solves (lu_solve_small) gather by selects only once per row and take
// the register form on every backend.
//
// The choice is a constant of each instantiation, so a native bitcode file
// holds lu_factor_small only for the entries marked register;
// test_nw_lu_small reads the table from there.
constexpr bool lu_factor_uses_registers(bool cuda, bool is_f32, int order) {
  return cuda && order >= 2 && order <= 5 && !(is_f32 && order == 5);
}

#if ARCH_cuda
constexpr bool kLuOnCuda = true;
#else
constexpr bool kLuOnCuda = false;
#endif

template <typename T, int N>
constexpr bool kLuRegisterFactor =
    lu_factor_uses_registers(kLuOnCuda, sizeof(T) == sizeof(f32), N);

template <typename T, bool Equilibrate>
inline void lu_factor(T *lu,
                      i32 *perm,
                      T *row_scale,
                      T *col_scale,
                      i32 *status,
                      T *min_scaled_pivot,
                      const T *a,
                      const T *pivot_tol,
                      int order) {
  if (order < 1 || order > 9) {
    *status = kStatusZeroPivot;
    *min_scaled_pivot = T(0);
    return;
  }
  if (order == 9)
    lu_factor_fixed<T, 9, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol, order);
  else if (order == 7)
    lu_factor_fixed<T, 7, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol, order);
  else if (order == 6)
    lu_factor_fixed<T, 6, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol, order);
  else if (kLuRegisterFactor<T, 5> && order == 5)
    lu_factor_small<T, 5, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol);
  else if (kLuRegisterFactor<T, 4> && order == 4)
    lu_factor_small<T, 4, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol);
  else if (kLuRegisterFactor<T, 3> && order == 3)
    lu_factor_small<T, 3, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol);
  else if (kLuRegisterFactor<T, 2> && order == 2)
    lu_factor_small<T, 2, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol);
  else
    lu_factor_fixed<T, 0, Equilibrate>(lu, perm, row_scale, col_scale, status,
                                       min_scaled_pivot, a, pivot_tol, order);
}

// The general form for every order 1 to 9 on every backend, also where
// lu_factor takes the register form: the rolled reference that the register
// form is tested and measured against (operation lu_factor_rolled,
// equilibrated).
template <typename T>
inline void lu_factor_general(T *lu,
                              i32 *perm,
                              T *row_scale,
                              T *col_scale,
                              i32 *status,
                              T *min_scaled_pivot,
                              const T *a,
                              const T *pivot_tol,
                              int order) {
  if (order < 1 || order > 9) {
    *status = kStatusZeroPivot;
    *min_scaled_pivot = T(0);
    return;
  }
  lu_factor_fixed<T, 0, true>(lu, perm, row_scale, col_scale, status,
                              min_scaled_pivot, a, pivot_tol, order);
}

template <bool Matrix, bool Scaled = true, typename T>
inline void lu_solve(T *x,
                     const T *lu,
                     const i32 *perm,
                     const T *row_scale,
                     const T *col_scale,
                     const i32 *status,
                     const T *rhs,
                     int order,
                     int cols) {
  if (order < 1 || order > 9 || cols < 1 || cols > 9)
    return;
  if (order == 9)
    lu_solve_fixed<T, 9, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                     status, rhs, order, cols);
  else if (order == 7)
    lu_solve_fixed<T, 7, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                     status, rhs, order, cols);
  else if (order == 6)
    lu_solve_fixed<T, 6, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                     status, rhs, order, cols);
  else if (order == 5)
    lu_solve_small<T, 5, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                         status, rhs, cols);
  else if (order == 4)
    lu_solve_small<T, 4, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                         status, rhs, cols);
  else if (order == 3)
    lu_solve_small<T, 3, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                         status, rhs, cols);
  else if (order == 2)
    lu_solve_small<T, 2, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                         status, rhs, cols);
  else
    lu_solve_fixed<T, 0, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                     status, rhs, order, cols);
}

// The general solve of one vector for every order 1 to 9 (operation
// lu_solve_vec_rolled), the reference of lu_solve_small; see
// lu_factor_general.
template <typename T>
inline void lu_solve_vec_general(T *x,
                                 const T *lu,
                                 const i32 *perm,
                                 const T *row_scale,
                                 const T *col_scale,
                                 const i32 *status,
                                 const T *rhs,
                                 int order) {
  if (order < 1 || order > 9)
    return;
  lu_solve_fixed<T, 0, false, true>(x, lu, perm, row_scale, col_scale, status,
                                    rhs, order, 1);
}

// Combined factor and solve. lu_factor_solve_vec(A, tol, b) -> (x, status),
// orders 2 to 5: lu_factor<T, true> followed by lu_solve of one vector, the
// same two bodies with the same dispatch, on local variables in place of the
// factor outputs. x and status are therefore those of factor then solve, for
// every input, bit for bit with the same arithmetic. The body keeps no factor:
// as a call ("outline" policy) it passes A, b, x and status instead of the
// factor's n^2 + 3n + 2 values; inlined, the factor variables are locals of
// the body that LLVM promotes like the kernel's own.
template <typename T, int N>
inline void lu_factor_solve_vec_small(T *x,
                                      i32 *status,
                                      const T *a,
                                      const T *pivot_tol,
                                      const T *rhs) {
  T lu[N * N];
  i32 perm[N];
  T row_scale[N];
  T col_scale[N];
  T minimum;
  lu_factor<T, true>(lu, perm, row_scale, col_scale, status, &minimum, a,
                     pivot_tol, N);
  lu_solve<false>(x, lu, perm, row_scale, col_scale, status, rhs, N, 1);
}

// Orders outside 2..5 are rejected by the type check; for them the body
// reports a failed pivot and a zero solution.
template <typename T>
inline void lu_factor_solve_vec(T *x,
                                i32 *status,
                                const T *a,
                                const T *pivot_tol,
                                const T *rhs,
                                int order) {
  if (order == 2)
    lu_factor_solve_vec_small<T, 2>(x, status, a, pivot_tol, rhs);
  else if (order == 3)
    lu_factor_solve_vec_small<T, 3>(x, status, a, pivot_tol, rhs);
  else if (order == 4)
    lu_factor_solve_vec_small<T, 4>(x, status, a, pivot_tol, rhs);
  else if (order == 5)
    lu_factor_solve_vec_small<T, 5>(x, status, a, pivot_tol, rhs);
  else {
    if (order >= 1 && order <= 9) {
      NW_ROLLED_ON_CUDA
      for (int k = 0; k < order; ++k)
        x[k] = T(0);
    }
    *status = kStatusZeroPivot;
  }
}

// Row-scaled elimination of the augmented matrix [A | B], orders 1 to 9 and 1
// to 10 columns: lu_row_scaled_solve(A, tol, B, every) -> (X, status) with
// X = A^{-1} B. With every == 0 only the first column of B is read and solved
// and the other columns of X are zero, so that a caller can solve one vector
// in most calls and a matrix in some with one copy of this body.
//
//   m_r       = max_c |A[r][c]|,  s_r = 1 / m_r
//   R[r][c]   = A[r][c] s_r,  Y[r][c] = B[r][c] s_r
//   c_k       = max_r |R[r][k]|, before the elimination
//   column k:  the pivot is the lowest row p >= k of largest |R[p][k]|
//              q_k = 1 / R[k][k];  f = R[r][k] q_k for each r > k, and
//              exactly 1 or -1 where R[r][k] is R[k][k] or -R[k][k];
//              row r of [R | Y] -= f times row k
//   X[i][c]   = (Y[i][c] - sum_{j > i} R[i][j] X[j][c]) q_i, from i = n - 1
//
// The work is 2n divisions, where lu_factor does 2n^2 + n(n + 1)/2 + n +
// n(n - 1)/2 (154 at n = 7) and lu_solve 3n for each column.
//
// The pivots and the singular test are those of lu_factor in exact
// arithmetic. lu_factor divides the columns of R by c_k as well and each
// pivot candidate by the largest entry of its row of that matrix. That entry
// is 1 for every nonzero row and the division by c_k is the same for all
// candidates of a column, so the row of largest |R[p][k]| is chosen by both,
// and its test |R[k][k]| / c_k > tol is the test |R[k][k]| > tol c_k here.
// The two results differ by rounding, and so can the verdict on a matrix at the
// limit of the test. A row that is equal to another or its negative is always
// found: its multiplier is exactly 1 or -1, as the quotient of lu_factor is, and
// the row is eliminated to exact zeros. With the product by the rounded q_k it
// could keep entries of rounding size, whose pivot can pass after a division
// by a small one.
//
// Status, in this order:
//   2 (STATUS_NONFINITE)  an element of A or tol is infinite or NaN;
//   1 (STATUS_ZERO_PIVOT) tol < 0, a pivot fails its test or is below the
//     smallest normal number, or a row maximum m_r is outside [2^-126, 2^126]
//     in f32 or [2^-1022, 2^1022] in f64, where s_r or m_r is not a normal
//     number (a zero row among them; lu_factor also solves the others);
//   0 otherwise.
// X is zero unless the status is 0. B is not tested: a nonfinite element
// reaches X in its own column.
//
// Magnitudes are compared as the integers of their bits, which order like the
// values, so that searching, scaling limits and tests use no floating-point
// comparison: a GPU with few double-precision units pays for one as for a
// product. The result is that of the same comparisons of the values, bit for
// bit: they differ for a NaN only, and an elimination that meets one is discarded.
//
// Every loop runs over constant bounds and rows are exchanged by selects, so
// that inlined, where order and column count are constants, all arrays are
// indexed by constants and can be registers on CUDA, as far as the 255 of a
// thread reach; a CPU has too few for the larger orders. The arithmetic
// has no early exit: a failed elimination runs to its end and is discarded.
template <typename T, int N>
inline void lu_row_scaled_solve_fixed(T *x,
                                      i32 *status,
                                      const T *a,
                                      T tol,
                                      const T *b,
                                      bool every,
                                      int cols) {
  const T zero = T(0);
  const T one = T(1);
  const auto smallest = nw_bits(T(nw_by_type(zero, 0x1p-126, 0x1p-1022)));
  const auto largest = nw_bits(T(nw_by_type(zero, 0x1p126, 0x1p1022)));
  T w[N * N];
  T y[N * 10];
  decltype(nw_bits(zero)) column_max[N];
  T inv_pivot[N];
  auto carry = nw_exponent_carry(tol);
  bool ok = !(tol < zero);
#pragma clang loop unroll(full)
  for (int c = 0; c < N; ++c)
    column_max[c] = 0;
#pragma clang loop unroll(full)
  for (int r = 0; r < N; ++r) {
    decltype(nw_bits(zero)) row_max = 0;
#pragma clang loop unroll(full)
    for (int c = 0; c < N; ++c) {
      const T value = a[r * N + c];
      carry |= nw_exponent_carry(value);
      w[r * N + c] = value;
      row_max = lu_larger(row_max, nw_magnitude(value));
    }
    ok = ok & (row_max >= smallest) & (row_max <= largest);
    const T scale = one / nw_from_bits(row_max);
#pragma clang loop unroll(full)
    for (int c = 0; c < N; ++c) {
      const T value = w[r * N + c] * scale;
      w[r * N + c] = value;
      column_max[c] = lu_larger(column_max[c], nw_magnitude(value));
    }
    y[r * cols] = b[r * cols] * scale;
#pragma clang loop unroll(full)
    for (int c = 1; c < cols; ++c)
      y[r * cols + c] = zero;
    if (every) {
#pragma clang loop unroll(full)
      for (int c = 1; c < cols; ++c)
        y[r * cols + c] = b[r * cols + c] * scale;
    }
  }
#pragma clang loop unroll(full)
  for (int k = 0; k < N; ++k) {
    int best = k;
    auto best_value = nw_magnitude(w[k * N + k]);
#pragma clang loop unroll(full)
    for (int p = 0; p < N; ++p) {
      if (p > k) {
        const auto value = nw_magnitude(w[p * N + k]);
        const bool take = value > best_value;
        best_value = take ? value : best_value;
        best = take ? p : best;
      }
    }
    // While ok holds, every entry of the scaled rows and every multiplier f is
    // finite (|f| <= 1), so nothing below can break down before ok is false.
    const T limit = tol * nw_from_bits(column_max[k]);
    ok = ok & (best_value > nw_bits(limit)) & (best_value >= smallest);
#pragma clang loop unroll(full)
    for (int p = 0; p < N; ++p) {
      if (p > k) {
        const bool swap = best == p;
#pragma clang loop unroll(full)
        for (int c = 0; c < N; ++c) {
          if (c >= k) {
            const T upper = w[k * N + c];
            const T lower = w[p * N + c];
            w[k * N + c] = swap ? lower : upper;
            w[p * N + c] = swap ? upper : lower;
          }
        }
        const T upper = y[k * cols];
        const T lower = y[p * cols];
        y[k * cols] = swap ? lower : upper;
        y[p * cols] = swap ? upper : lower;
      }
    }
    const T inverse = one / w[k * N + k];
    inv_pivot[k] = inverse;
    T f[N];
#pragma clang loop unroll(full)
    for (int r = 0; r < N; ++r) {
      if (r > k) {
        // The product need not round to 1 for equal values; see above. Equal
        // values differ in no bit and opposite ones in the sign bit alone.
        const T value = w[r * N + k];
        const auto unlike = nw_bits(value) ^ nw_bits(w[k * N + k]);
        const T sign = unlike == 0 ? one : -one;
        f[r] = nw_magnitude(nw_from_bits(unlike)) == 0 ? sign : value * inverse;
#pragma clang loop unroll(full)
        for (int e = 0; e < N; ++e) {
          if (e > k)
            w[r * N + e] -= f[r] * w[k * N + e];
        }
        y[r * cols] -= f[r] * y[k * cols];
      }
    }
    if (every) {
#pragma clang loop unroll(full)
      for (int p = 0; p < N; ++p) {
        if (p > k) {
          const bool swap = best == p;
#pragma clang loop unroll(full)
          for (int c = 1; c < cols; ++c) {
            const T upper = y[k * cols + c];
            const T lower = y[p * cols + c];
            y[k * cols + c] = swap ? lower : upper;
            y[p * cols + c] = swap ? upper : lower;
          }
        }
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < N; ++r) {
        if (r > k) {
#pragma clang loop unroll(full)
          for (int c = 1; c < cols; ++c)
            y[r * cols + c] -= f[r] * y[k * cols + c];
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (int step = 0; step < N; ++step) {
    const int i = N - 1 - step;
    T acc = y[i * cols];
#pragma clang loop unroll(full)
    for (int j = 0; j < N; ++j) {
      if (j > i)
        acc -= w[i * N + j] * y[j * cols];
    }
    y[i * cols] = acc * inv_pivot[i];
  }
  if (every) {
#pragma clang loop unroll(full)
    for (int step = 0; step < N; ++step) {
      const int i = N - 1 - step;
#pragma clang loop unroll(full)
      for (int c = 1; c < cols; ++c) {
        T acc = y[i * cols + c];
#pragma clang loop unroll(full)
        for (int j = 0; j < N; ++j) {
          if (j > i)
            acc -= w[i * N + j] * y[j * cols + c];
        }
        y[i * cols + c] = acc * inv_pivot[i];
      }
    }
  }
  const i32 code = nw_carry_set(carry) ? 2 : (ok ? 0 : kStatusZeroPivot);
  *status = code;
#pragma clang loop unroll(full)
  for (int k = 0; k < N * cols; ++k)
    x[k] = code == 0 ? y[k] : zero;
}

// The type check admits only orders 1 to 9 and 1 to 10 columns; for others
// the body writes the status alone, since the extent of x is then unknown.
template <typename T>
inline void lu_row_scaled_solve(T *x,
                                i32 *status,
                                const T *a,
                                const T *tol,
                                const T *b,
                                const i32 *every,
                                int order,
                                int cols) {
  if (order < 1 || order > 9 || cols < 1 || cols > 10) {
    *status = kStatusZeroPivot;
    return;
  }
  const bool all = *every != 0;
  if (order == 1)
    lu_row_scaled_solve_fixed<T, 1>(x, status, a, *tol, b, all, cols);
  else if (order == 2)
    lu_row_scaled_solve_fixed<T, 2>(x, status, a, *tol, b, all, cols);
  else if (order == 3)
    lu_row_scaled_solve_fixed<T, 3>(x, status, a, *tol, b, all, cols);
  else if (order == 4)
    lu_row_scaled_solve_fixed<T, 4>(x, status, a, *tol, b, all, cols);
  else if (order == 5)
    lu_row_scaled_solve_fixed<T, 5>(x, status, a, *tol, b, all, cols);
  else if (order == 6)
    lu_row_scaled_solve_fixed<T, 6>(x, status, a, *tol, b, all, cols);
  else if (order == 7)
    lu_row_scaled_solve_fixed<T, 7>(x, status, a, *tol, b, all, cols);
  else if (order == 8)
    lu_row_scaled_solve_fixed<T, 8>(x, status, a, *tol, b, all, cols);
  else
    lu_row_scaled_solve_fixed<T, 9>(x, status, a, *tol, b, all, cols);
}

#define NW_DEFINE_EQUILIBRATED_LU_OPS(T)                                      \
  void nw_lu_row_scaled_solve_##T(T *x, i32 *status, T *a, T *tol, T *b,      \
                                  i32 *every, i32 n, i32 cols) {              \
    nw_native::lu_row_scaled_solve<T>(x, status, a, tol, b, every, n, cols);  \
  }                                                                           \
  void nw_lu_factor_equilibrated_##T(T *lu, i32 *perm, T *rs, T *cs,          \
                                     i32 *status, T *minimum, T *a, T *tol,   \
                                     i32 n) {                                 \
    nw_native::lu_factor<T, true>(lu, perm, rs, cs, status, minimum, a, tol,  \
                                  n);                                         \
  }                                                                           \
  void nw_lu_factor_unscaled_##T(T *lu, i32 *perm, T *rs, T *cs, i32 *status, \
                                 T *minimum, T *a, T *tol, i32 n) {           \
    nw_native::lu_factor<T, false>(lu, perm, rs, cs, status, minimum, a, tol, \
                                   n);                                        \
  }                                                                           \
  void nw_lu_solve_vec_##T(T *x, T *lu, i32 *perm, T *rs, T *cs, i32 *status, \
                           T *rhs, i32 n) {                                   \
    nw_native::lu_solve<false>(x, lu, perm, rs, cs, status, rhs, n, 1);       \
  }                                                                           \
  void nw_lu_solve_mat_##T(T *x, T *lu, i32 *perm, T *rs, T *cs, i32 *status, \
                           T *rhs, i32 n, i32 m) {                            \
    nw_native::lu_solve<true>(x, lu, perm, rs, cs, status, rhs, n, m);        \
  }                                                                           \
  void nw_lu_solve_unscaled_##T(T *x, T *lu, i32 *perm, i32 *status, T *rhs,  \
                                i32 n, i32 m) {                               \
    nw_native::lu_solve<true, false, T>(x, lu, perm, nullptr, nullptr, status, \
                                        rhs, n, m);                           \
  }                                                                           \
  void nw_lu_factor_solve_vec_##T(T *x, i32 *status, T *a, T *tol, T *rhs,    \
                                  i32 n) {                                    \
    nw_native::lu_factor_solve_vec<T>(x, status, a, tol, rhs, n);             \
  }                                                                           \
  void nw_lu_factor_rolled_##T(T *lu, i32 *perm, T *rs, T *cs, i32 *status,   \
                               T *minimum, T *a, T *tol, i32 n) {             \
    nw_native::lu_factor_general<T>(lu, perm, rs, cs, status, minimum, a,     \
                                    tol, n);                                  \
  }                                                                           \
  void nw_lu_solve_vec_rolled_##T(T *x, T *lu, i32 *perm, T *rs, T *cs,       \
                                  i32 *status, T *rhs, i32 n) {               \
    nw_native::lu_solve_vec_general<T>(x, lu, perm, rs, cs, status, rhs, n);  \
  }
// ==== End of partial-pivot LU ====

// ==== Triangular solve: triangular_solve ====
//
// x with T x = b for the triangle T of the n x n matrix a selected by flags
// (bit 0 lower, bit 1 transposed, bit 2 unit diagonal). Status 0 on success;
// 1 when a pivot p has p == 0 or |p| <= tol, or tol is negative; 2 when tol or
// a value read is infinite or NaN. With a status other than 0, x is zero. n is
// fixed at compile time by the type check; no operand is used as an index.
template <int Bound, typename T>
inline void triangular_row(T *x, int &code, const T *a, const T *b, T tol,
                           int flags, int n, int step) {
  const bool trans = flags & 2;
  const bool forward = bool(flags & 1) != trans;
  const int i = forward ? step : n - 1 - step;
  T sum = b[i];
  if (!nw_isfinite(sum))
    code = 2;
#pragma clang loop unroll(full)
  for (int j = 0; j < Bound; ++j) {
    if (j < n && (forward ? j < i : j > i)) {
      const T v = a[trans ? j * n + i : i * n + j];
      if (!nw_isfinite(v))
        code = 2;
      if (code == 0)
        sum -= v * x[j];
    }
  }
  if (!(flags & 4)) {
    const T pivot = a[i * n + i];
    if (!nw_isfinite(pivot))
      code = 2;
    if (code == 0) {
      if (pivot == T(0) || nw_abs(pivot) <= tol)
        code = 1;
      else
        sum /= pivot;
    }
  }
  if (!nw_isfinite(sum))
    code = 2;
  x[i] = code == 0 ? sum : T(0);
}

template <typename T>
inline void triangular_solve(T *x, int *status, const T *a, const T *b,
                             T tol, int flags, int n) {
  int code = !nw_isfinite(tol) ? 2 : (tol < T(0) ? 1 : 0);
  if (n <= 6) {
#pragma clang loop unroll(full)
    for (int step = 0; step < 6; ++step)
      if (step < n)
        triangular_row<6>(x, code, a, b, tol, flags, n, step);
  } else {
    // Larger matrices are processed one row at a time to limit live registers.
#pragma clang loop unroll(disable)
    for (int step = 0; step < n; ++step)
      triangular_row<16>(x, code, a, b, tol, flags, n, step);
  }
  if (code != 0) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      if (i < n)
        x[i] = T(0);
  }
  *status = code;
}

#define NW_DEFINE_TRIANGULAR_SOLVE_OPS(T)                                 \
  void nw_triangular_solve_##T(T *x, i32 *status, T *a, T *b, T *tol,     \
                               i32 *flags, i32 n) {                       \
    nw_native::triangular_solve(x, status, a, b, *tol, *flags, n);        \
  }
// ==== End of triangular solve ====

// ==== Cholesky: cholesky_factor, cholesky_solve_vec ====
//
// cholesky_factor(A, tol) -> (L, status) computes A = L L^T for an n x n
// matrix A, reading only its lower triangle (A[i][j] with i >= j); the strict
// upper triangle is never read and may hold anything, NaN included. Entries
// are computed row by row (i = 0..n-1) and within a row column by column
// (j = 0..i), each from
//   s = A[i][j]; s = s - L[i][k] L[j][k] for k = 0, 1, ..., j - 1,
// then
//   j < i:  L[i][j] = s / L[j][j], or 0 when L[j][j] is not positive;
//   j == i: L[i][i] = sqrt(s) when s is finite, s > tol and s > 0;
//           otherwise L[i][i] = 0 and A is not positive definite.
// A failed diagonal does not stop the factorization: later entries are
// computed with the zero entries it leaves, so the work does not depend on
// the data. status is
//   2 (non-finite) if tol or an entry of the lower triangle of A is
//     infinite or NaN;
//   3 (not positive definite) otherwise, if a diagonal failed or tol < 0;
//   0 otherwise,
// the codes STATUS_NONFINITE, STATUS_NOT_SPD and STATUS_OK of the Python
// solvers module. With a status other than 0 every entry of L is 0, so no
// partial factor, infinity or NaN reaches the caller; the strict upper
// triangle of L is always 0. An overflow inside the factorization makes a
// later diagonal s infinite or NaN, so it reports 3.
//
// cholesky_solve_vec(L, status, b) -> x solves L y = b and then L^T x = y,
// reading only the lower triangle of L:
//   y[i] = (b[i] - sum_{k < i} L[i][k] y[k]) / L[i][i],      i = 0..n-1,
//   x[i] = (y[i] - sum_{k > i} L[k][i] x[k]) / L[i][i],      i = n-1..0,
// each sum subtracted term by term in increasing k. When status is not 0
// (a failed or never written factor), x is the zero vector, so the factor's
// status tells the caller why. With a valid factor nothing is checked for
// finiteness: an infinite or NaN entry of b reaches x, as in lu_solve_vec.
//
// Every subtraction s - p q is one expression, which Clang emits as a
// multiply-add (see the floating-point notes at the top of this file).
//
// The bodies come in two forms with the same arithmetic in the same order.
// For n = 3 and n = 6 every loop runs over the full range 0..n-1 with the
// triangular bounds as conditions, and is marked for full unrolling: every
// index is then a constant and L, A, b and x stay in registers. L and A of
// f64 take 72 32-bit registers each at n = 6, well inside the 255 a CUDA
// thread can use. Other sizes use loops over the run-time n, marked to stay
// rolled on CUDA, which keep the code short and the operands in local memory.

constexpr i32 kCholeskyOk = 0;
constexpr i32 kCholeskyNonfinite = 2;
constexpr i32 kCholeskyNotSpd = 3;

// Stores entry (i, j), i >= j, of L from its reduced value s and records a
// failed diagonal in |spd|.
template <typename T>
inline void cholesky_store(T *l, bool *spd, T s, T tol, int n, int i, int j) {
  if (i == j) {
    const bool ok = nw_isfinite(s) & (s > tol) & (s > T(0));
    *spd = *spd & ok;
    l[i * n + i] = ok ? nw_sqrt(s) : T(0);
  } else {
    const T d = l[j * n + j];
    l[i * n + j] = d > T(0) ? s / d : T(0);
  }
}

inline i32 cholesky_status(bool finite, bool spd) {
  return !finite ? kCholeskyNonfinite : (spd ? kCholeskyOk : kCholeskyNotSpd);
}

template <typename T, int N>
inline void cholesky_factor_fixed(T *l, i32 *status, const T *a, T tol) {
  // One word for tol and the lower triangle of a: decided once, after the loops.
  auto input_carry = nw_exponent_carry(tol);
  bool spd = !(tol < T(0));
#pragma clang loop unroll(full)
  for (int i = 0; i < N; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < N; ++j) {
      if (j > i) {
        l[i * N + j] = T(0);
      } else {
        input_carry |= nw_exponent_carry(a[i * N + j]);
        T s = a[i * N + j];
#pragma clang loop unroll(full)
        for (int k = 0; k < N; ++k) {
          if (k < j)
            s = s - l[i * N + k] * l[j * N + k];
        }
        cholesky_store<T>(l, &spd, s, tol, N, i, j);
      }
    }
  }
  const i32 code = cholesky_status(!nw_carry_set(input_carry), spd);
  *status = code;
  if (code != kCholeskyOk) {
#pragma clang loop unroll(full)
    for (int k = 0; k < N * N; ++k)
      l[k] = T(0);
  }
}

template <typename T>
inline void cholesky_factor_rolled(T *l,
                                   i32 *status,
                                   const T *a,
                                   T tol,
                                   int n) {
  auto input_carry = nw_exponent_carry(tol);
  bool spd = !(tol < T(0));
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < n; ++i) {
    NW_ROLLED_ON_CUDA
    for (int j = 0; j <= i; ++j) {
      input_carry |= nw_exponent_carry(a[i * n + j]);
      T s = a[i * n + j];
      NW_ROLLED_ON_CUDA
      for (int k = 0; k < j; ++k)
        s = s - l[i * n + k] * l[j * n + k];
      cholesky_store<T>(l, &spd, s, tol, n, i, j);
    }
    NW_ROLLED_ON_CUDA
    for (int j = i + 1; j < n; ++j)
      l[i * n + j] = T(0);
  }
  const i32 code = cholesky_status(!nw_carry_set(input_carry), spd);
  *status = code;
  if (code != kCholeskyOk) {
    NW_ROLLED_ON_CUDA
    for (int k = 0; k < n * n; ++k)
      l[k] = T(0);
  }
}

template <typename T>
inline void cholesky_factor(T *l, i32 *status, const T *a, const T *tol,
                            int n) {
  if (n == 3)
    cholesky_factor_fixed<T, 3>(l, status, a, *tol);
  else if (n == 6)
    cholesky_factor_fixed<T, 6>(l, status, a, *tol);
  else
    cholesky_factor_rolled<T>(l, status, a, *tol, n);
}

template <typename T, int N>
inline void cholesky_solve_vec_fixed(T *x,
                                     const T *l,
                                     const i32 *status,
                                     const T *b) {
  const bool ok = *status == kCholeskyOk;
#pragma clang loop unroll(full)
  for (int i = 0; i < N; ++i) {
    T s = b[i];
#pragma clang loop unroll(full)
    for (int k = 0; k < N; ++k) {
      if (k < i)
        s = s - l[i * N + k] * x[k];
    }
    x[i] = s / l[i * N + i];
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < N; ++r) {
    const int i = N - 1 - r;
    T s = x[i];
#pragma clang loop unroll(full)
    for (int k = 0; k < N; ++k) {
      if (k > i)
        s = s - l[k * N + i] * x[k];
    }
    x[i] = s / l[i * N + i];
  }
  if (!ok) {
#pragma clang loop unroll(full)
    for (int i = 0; i < N; ++i)
      x[i] = T(0);
  }
}

template <typename T>
inline void cholesky_solve_vec_rolled(T *x,
                                      const T *l,
                                      const i32 *status,
                                      const T *b,
                                      int n) {
  const bool ok = *status == kCholeskyOk;
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < n; ++i) {
    T s = b[i];
    NW_ROLLED_ON_CUDA
    for (int k = 0; k < i; ++k)
      s = s - l[i * n + k] * x[k];
    x[i] = s / l[i * n + i];
  }
  NW_ROLLED_ON_CUDA
  for (int i = n - 1; i >= 0; --i) {
    T s = x[i];
    NW_ROLLED_ON_CUDA
    for (int k = i + 1; k < n; ++k)
      s = s - l[k * n + i] * x[k];
    x[i] = s / l[i * n + i];
  }
  if (!ok) {
    NW_ROLLED_ON_CUDA
    for (int i = 0; i < n; ++i)
      x[i] = T(0);
  }
}

// A failed or unwritten factor may have zero diagonals; the divisions then
// give infinities or NaNs that the final zeroing replaces.
template <typename T>
inline void cholesky_solve_vec(T *x,
                               const T *l,
                               const i32 *status,
                               const T *b,
                               int n) {
  if (n == 3)
    cholesky_solve_vec_fixed<T, 3>(x, l, status, b);
  else if (n == 6)
    cholesky_solve_vec_fixed<T, 6>(x, l, status, b);
  else
    cholesky_solve_vec_rolled<T>(x, l, status, b, n);
}

#define NW_DEFINE_CHOLESKY_OPS(T)                                           \
  void nw_cholesky_factor_##T(T *l, i32 *status, T *a, T *tol, i32 n) {     \
    nw_native::cholesky_factor<T>(l, status, a, tol, n);                    \
  }                                                                         \
  void nw_cholesky_solve_vec_##T(T *x, T *l, i32 *status, T *b, i32 n) {    \
    nw_native::cholesky_solve_vec<T>(x, l, status, b, n);                   \
  }
// ==== End of Cholesky ====

// ==== Bounded symmetric eigenvalues and least squares: sym_eigvals_bounded,
// ==== sym_lstsq_bounded ====
//
// Both operations work on the leading k x k block of an n x n matrix a
// (row-major, 1 <= n <= 9), where k is read at run time, and read only the
// lower triangle of that block (a[i][j] with j <= i < k); the block is taken
// to be symmetric. Entries outside it are never read.
//
// Status (the codes of ti.nw.solvers): 0 ok; 1 when k < 0 or k > n, or when
// the Jacobi iteration did not converge; 2 when an operand that is read is
// infinite or NaN, or when a result is not representable (it overflows).
// With a status other than 0 every output element is zero, so no infinity or
// NaN leaves these bodies. k = 0 reads nothing and returns status 0 with
// zero outputs.
//
// Method: the block is divided by its largest magnitude, so that products of
// two entries neither overflow nor underflow, and diagonalized by cyclic
// Jacobi rotations in row order, A = V diag(d) V^T. A rotation of the pair
// (p, q) is skipped when |a[p][q]| <= eps (the machine epsilon; the scaled
// block has largest magnitude 1), and the iteration has converged when a
// whole sweep rotates nothing. The off-diagonal part then has Frobenius norm
// below k eps, so each d[i] is within k eps of an eigenvalue of the rotated
// matrix, and with the rounding of the rotations the eigenvalues are those
// of a matrix within a small multiple of k eps |A| of A: the accuracy of a
// LAPACK symmetric eigensolver, absolute in the largest eigenvalue.
// The method converges quadratically once the off-diagonal part is small;
// small matrices typically take six to ten sweeps (Press et al., Numerical
// Recipes, "Jacobi Transformations of a Symmetric Matrix").
// kSymBoundedMaxSweeps bounds the loop well above that, and reaching it is
// reported as status 1 instead of returning an unconverged result.
//
// Fast math: the instructions of these bodies carry no fast-math flags (see
// the top of this file). Finiteness of the operands and of the results is
// tested on bit patterns. Between those tests every value that is compared
// or divided by is finite: the scaled block and its rotations stay of order
// k, and theta * theta of order (k / eps)^2. Every divisor is nonzero by the
// test that guards it.
//
// The loops run over k, which is not known at compile time, for a number of
// sweeps that depends on the data, so they stay rolled (every loop is marked
// NW_ROLLED_ON_CUDA) and the work matrices (81 elements each) stay in memory.

constexpr int kSymBoundedMaxN = 9;
constexpr int kSymBoundedMaxSweeps = 64;

// Machine epsilon of T: the distance from 1 to the next number.
template <typename T>
inline T sym_bounded_epsilon() {
  return sizeof(T) == 4 ? T(1.1920928955078125e-7) : T(2.220446049250313e-16);
}

// Copies the lower triangle of the leading k x k block of a (n x n) into
// both triangles of w (rows kSymBoundedMaxN apart), divided by the largest
// magnitude of the block, which is stored in *scale. When that magnitude is
// zero, w is not written. Returns false when an entry of the triangle is not
// finite.
template <typename T>
inline bool sym_bounded_load(T *w, T *scale, const T *a, int n, int k) {
  T largest = T(0);
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i)
    NW_ROLLED_ON_CUDA
    for (int j = 0; j <= i; ++j) {
      const T value = a[i * n + j];
      if (!nw_isfinite(value))
        return false;
      const T magnitude = nw_abs(value);
      if (magnitude > largest)
        largest = magnitude;
    }
  *scale = largest;
  if (largest == T(0))
    return true;
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i)
    NW_ROLLED_ON_CUDA
    for (int j = 0; j <= i; ++j) {
      const T value = a[i * n + j] / largest;
      w[i * kSymBoundedMaxN + j] = value;
      w[j * kSymBoundedMaxN + i] = value;
    }
  return true;
}

// Cyclic Jacobi on the symmetric k x k matrix w, whose largest magnitude is
// 1 on entry. On return w is diagonal up to entries of magnitude at most eps,
// and its diagonal holds the eigenvalues in no particular order. When v is
// not null it holds the identity on entry and the eigenvectors as columns on
// return (w_in = v diag(w) v^T). Returns false when the sweeps ran out.
//
// A rotation takes the smaller of the two angles that annihilate w[p][q]
// (|t| <= 1), the choice for which the cyclic method converges. theta is
// finite because |w[p][q]| > eps, and theta * theta cannot overflow because
// the diagonal stays below k in magnitude.
template <typename T>
inline bool sym_bounded_jacobi(T *w, T *v, int k) {
  const int m = kSymBoundedMaxN;
  const T eps = sym_bounded_epsilon<T>();
  NW_ROLLED_ON_CUDA
  for (int sweep = 0; sweep < kSymBoundedMaxSweeps; ++sweep) {
    int rotations = 0;
    NW_ROLLED_ON_CUDA
    for (int p = 0; p + 1 < k; ++p)
      NW_ROLLED_ON_CUDA
      for (int q = p + 1; q < k; ++q) {
        const T apq = w[p * m + q];
        if (!(nw_abs(apq) > eps))
          continue;
        ++rotations;
        const T app = w[p * m + p];
        const T aqq = w[q * m + q];
        const T theta = (aqq - app) / (T(2) * apq);
        const T sign = theta >= T(0) ? T(1) : T(-1);
        const T t = sign / (nw_abs(theta) + nw_sqrt(theta * theta + T(1)));
        const T c = T(1) / nw_sqrt(t * t + T(1));
        const T s = t * c;
        w[p * m + p] = app - t * apq;
        w[q * m + q] = aqq + t * apq;
        w[p * m + q] = T(0);
        w[q * m + p] = T(0);
        NW_ROLLED_ON_CUDA
        for (int j = 0; j < k; ++j) {
          if (j == p || j == q)
            continue;
          const T ajp = w[j * m + p];
          const T ajq = w[j * m + q];
          const T new_p = c * ajp - s * ajq;
          const T new_q = s * ajp + c * ajq;
          w[j * m + p] = new_p;
          w[p * m + j] = new_p;
          w[j * m + q] = new_q;
          w[q * m + j] = new_q;
        }
        if (v != nullptr) {
          NW_ROLLED_ON_CUDA
          for (int j = 0; j < k; ++j) {
            const T vjp = v[j * m + p];
            const T vjq = v[j * m + q];
            v[j * m + p] = c * vjp - s * vjq;
            v[j * m + q] = s * vjp + c * vjq;
          }
        }
      }
    if (rotations == 0)
      return true;
  }
  return false;
}

// evals[0..k) = the eigenvalues of the block in ascending order,
// evals[k..n) = 0.
template <typename T>
inline void sym_eigvals_bounded(T *evals,
                                int *status,
                                const T *a,
                                const int *active_n,
                                int n) {
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < n; ++i)
    evals[i] = T(0);
  const int k = *active_n;
  if (k < 0 || k > n) {
    *status = 1;
    return;
  }
  *status = 0;
  if (k == 0)
    return;
  T w[kSymBoundedMaxN * kSymBoundedMaxN];
  T scale = T(0);
  if (!sym_bounded_load<T>(w, &scale, a, n, k)) {
    *status = 2;
    return;
  }
  // A zero block has zero eigenvalues.
  if (scale == T(0))
    return;
  if (!sym_bounded_jacobi<T>(w, nullptr, k)) {
    *status = 1;
    return;
  }
  T d[kSymBoundedMaxN];
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i) {
    d[i] = w[i * kSymBoundedMaxN + i] * scale;
    if (!nw_isfinite(d[i])) {
      *status = 2;
      return;
    }
  }
  // Insertion sort, ascending.
  NW_ROLLED_ON_CUDA
  for (int i = 1; i < k; ++i) {
    const T value = d[i];
    int j = i;
    NW_ROLLED_ON_CUDA
    while (j > 0 && d[j - 1] > value) {
      d[j] = d[j - 1];
      --j;
    }
    d[j] = value;
  }
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i)
    evals[i] = d[i];
}

// x[0..k) = the minimum-norm least-squares solution of A x = b for the
// symmetric block A (definite, semi-definite or indefinite) and b[0..k);
// x[k..n) = 0. With A = V diag(d) V^T, x = sum over the kept i of
// v_i (v_i . b) / d[i], where i is kept when |d[i]| > rcond * max_j |d[j]|
// (and d[i] is not zero); rank is the number of kept i. The singular values
// of a symmetric matrix are |d[i]|, so this is the solution a singular value
// decomposition gives with the same cutoff; no product A^T A is formed. A
// zero block gives x = 0 and rank 0 with status 0. rcond is read whenever
// k > 0; a negative rcond acts as zero.
template <typename T>
inline void sym_lstsq_bounded(T *x,
                              int *rank,
                              int *status,
                              const T *a,
                              const T *b,
                              const T *rcond,
                              const int *active_n,
                              int n) {
  const int m = kSymBoundedMaxN;
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < n; ++i)
    x[i] = T(0);
  *rank = 0;
  const int k = *active_n;
  if (k < 0 || k > n) {
    *status = 1;
    return;
  }
  *status = 0;
  if (k == 0)
    return;
  bool finite = nw_isfinite(*rcond);
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i)
    finite = finite && nw_isfinite(b[i]);
  T w[kSymBoundedMaxN * kSymBoundedMaxN];
  T v[kSymBoundedMaxN * kSymBoundedMaxN];
  T scale = T(0);
  if (!finite || !sym_bounded_load<T>(w, &scale, a, n, k)) {
    *status = 2;
    return;
  }
  if (scale == T(0))
    return;
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i)
    NW_ROLLED_ON_CUDA
    for (int j = 0; j < k; ++j)
      v[i * m + j] = i == j ? T(1) : T(0);
  if (!sym_bounded_jacobi<T>(w, v, k)) {
    *status = 1;
    return;
  }
  T largest = T(0);
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i) {
    const T magnitude = nw_abs(w[i * m + i]);
    if (magnitude > largest)
      largest = magnitude;
  }
  const T cutoff = *rcond * largest;
  T y[kSymBoundedMaxN];
  NW_ROLLED_ON_CUDA
  for (int j = 0; j < k; ++j)
    y[j] = T(0);
  int kept = 0;
  NW_ROLLED_ON_CUDA
  for (int i = 0; i < k; ++i) {
    // The eigenvalue of the scaled block; that of the block is scale times
    // it. The coefficient dot / (scale * lambda) is formed as two divisions:
    // by lambda first when |lambda| >= 1, by scale first otherwise. The first
    // quotient is then no larger in magnitude than dot (first case) or than
    // the coefficient (second case), so it overflows only where the
    // coefficient does; the product scale * lambda itself could overflow.
    const T lambda = w[i * m + i];
    const T magnitude = nw_abs(lambda);
    if (!(magnitude > cutoff) || !(magnitude > T(0)))
      continue;
    ++kept;
    T dot = T(0);
    NW_ROLLED_ON_CUDA
    for (int j = 0; j < k; ++j)
      dot += v[j * m + i] * b[j];
    const T coefficient =
        magnitude >= T(1) ? dot / lambda / scale : dot / scale / lambda;
    NW_ROLLED_ON_CUDA
    for (int j = 0; j < k; ++j)
      y[j] += coefficient * v[j * m + i];
  }
  NW_ROLLED_ON_CUDA
  for (int j = 0; j < k; ++j) {
    if (!nw_isfinite(y[j])) {
      *status = 2;
      return;
    }
  }
  NW_ROLLED_ON_CUDA
  for (int j = 0; j < k; ++j)
    x[j] = y[j];
  *rank = kept;
}

#define NW_DEFINE_SYM_BOUNDED_OPS(T)                                           \
  void nw_sym_eigvals_bounded_##T(T *evals, i32 *status, T *a, i32 *active_n,  \
                                  i32 n) {                                     \
    nw_native::sym_eigvals_bounded<T>(evals, status, a, active_n, n);          \
  }                                                                            \
  void nw_sym_lstsq_bounded_##T(T *x, i32 *rank, i32 *status, T *a, T *b,      \
                                T *rcond, i32 *active_n, i32 n) {              \
    nw_native::sym_lstsq_bounded<T>(x, rank, status, a, b, rcond, active_n,    \
                                    n);                                        \
  }
// ==== End of bounded symmetric eigenvalues and least squares ====

// ==== Generated bodies ====
//
// The bodies in nw_generated/, one file per operation, included at the end of
// this file through nw_generated/list.h, are written by
// misc/nw_tools/native-gen/nwgen.py and are not edited by hand. Each is the
// inline form of an operation of ti.nw, recorded from the Python function
// that its row of python/taichi/nw/_native_table.py names and written as
// scalar code with branches: the Python function is the one definition of the
// arithmetic, and a test compares the files with what the generator writes.
// Those files are part of the body hash of the offline-cache key.
//
//   - One operation per statement. Every product is stored in a variable of
//     its own before it is added or subtracted, so Clang forms no
//     multiply-add here (it contracts within one expression only) and a body
//     has the roundings of the Taichi code compiled without fast_math. On
//     CUDA with fast_math the code generator may still fuse them (see the top
//     of this file), as it may in the Taichi code.
//   - No loop and no array. Inlined, a body holds its operands, its
//     intermediate values and its results in registers; each body states how
//     many values of the element type it holds at once in the order written.
//     A body with many results is written result by result, each stored as
//     soon as it is computed, the next one being the one that needs the
//     fewest new values, so that few values are alive at a time.
//   - Statuses and fills follow "How a body tests its values and fills its
//     outputs" above: the non-finite tests of one decision are one test of an
//     OR of exponent-carry words, a value computed later joins the same word,
//     a status is one chain of selections and every result is written once.
//   - A compile-time keyword of the Python function is one bit of an i32
//     flags operand, in the order of the table. An inlined body sees the
//     flags as a constant and keeps one side of each choice; a call chooses
//     at run time.
//   - Constants are hexadecimal literals converted to the element type by the
//     compiler, so an f32 body has no f64 arithmetic.

// The canonical quiet NaN of the type of the argument, whose value is unused.
inline f32 nw_quiet_nan(f32) {
  return taichi_union_cast<f32>(u32(0x7fc00000u));
}

inline f64 nw_quiet_nan(f64) {
  return taichi_union_cast<f64>(u64(0x7ff8000000000000ull));
}


}  // namespace nw_native
}  // extern "C++"

#define NW_DEFINE_TENSOR_OPS(T)                                                \
  void nw_tensor4_transform_full_##T(T *out, T *c, T *a) {                     \
    nw_native::tensor4_transform_full<T>(out, c, a);                           \
  }                                                                            \
  void nw_tensor4_mode2_##T(T *out, T *c, T *a, T *b) {                        \
    nw_native::tensor4_mode2<T>(out, c, a, b);                                 \
  }                                                                            \
  void nw_tensor4_transform_mandel_##T(T *out, T *c, T *a) {                   \
    nw_native::tensor4_transform_mandel<T>(out, c, a);                         \
  }                                                                            \
  void nw_tensor4_transform_mandel_acc_##T(T *out, T *acc, T *c, T *a) {       \
    nw_native::tensor4_transform_mandel_acc<T>(out, acc, c, a);                \
  }                                                                            \
  void nw_abi_probe_affine_##T(T *out, T *in, i32 n) {                         \
    nw_native::abi_probe_affine<T>(out, in, n);                                \
  }                                                                            \
  void nw_abi_probe_factor_##T(T *copy, i32 *perm, i32 *status, T *a, i32 n) { \
    nw_native::abi_probe_factor<T>(copy, perm, status, a, n);                  \
  }                                                                            \
  void nw_compensated_kahan_step_##T(T *sum_out, T *comp_out, T *sum, T *comp, \
                                     T *term) {                                \
    nw_native::compensated_kahan_step<T>(sum_out, comp_out, sum, comp, term);  \
  }                                                                            \
  void nw_compensated_neumaier_step_##T(T *sum_out, T *comp_out, T *sum,       \
                                        T *comp, T *term) {                    \
    nw_native::compensated_neumaier_step<T>(sum_out, comp_out, sum, comp,      \
                                            term);                             \
  }

NW_DEFINE_TENSOR_OPS(f32)
NW_DEFINE_TENSOR_OPS(f64)
NW_DEFINE_EQUILIBRATED_LU_OPS(f32)
NW_DEFINE_EQUILIBRATED_LU_OPS(f64)
NW_DEFINE_TRIANGULAR_SOLVE_OPS(f32)
NW_DEFINE_TRIANGULAR_SOLVE_OPS(f64)
NW_DEFINE_CHOLESKY_OPS(f32)
NW_DEFINE_CHOLESKY_OPS(f64)
NW_DEFINE_SYM_BOUNDED_OPS(f32)
NW_DEFINE_SYM_BOUNDED_OPS(f64)

#undef NW_DEFINE_TENSOR_OPS
#undef NW_DEFINE_EQUILIBRATED_LU_OPS
#undef NW_DEFINE_TRIANGULAR_SOLVE_OPS
#undef NW_DEFINE_CHOLESKY_OPS
#undef NW_DEFINE_SYM_BOUNDED_OPS

// The generated bodies and their entries nw_<op>_<f32|f64>.
#include "nw_generated/list.h"
