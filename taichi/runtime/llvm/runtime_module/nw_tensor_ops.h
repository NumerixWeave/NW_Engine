// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Native bodies of the ti.nw tensor operations (NwTensorOpStmt). Included by
// runtime.cpp inside its extern "C" block, so it is compiled into the runtime
// bitcode of every LLVM backend. The SHA-256 of this file is part of the
// offline-cache key of every kernel that calls one of these functions.
//
// Calling convention (ABI version 1, nw::kNativeAbiVersion):
//   void nw_<op>_<f32|f64>(outputs..., inputs..., static ints...)
// Every operand is a pointer to the first element of a local variable;
// tensors are stored row-major (element [i][j] of an n x m matrix at i*m+j).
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
// Floating-point semantics: the runtime bitcode is compiled without fast-math
// options, so no instruction of these bodies carries fast-math flags, and LLVM
// keeps those flags per instruction, also when a body is inlined into a
// kernel compiled with fast_math. Additions and subtractions are therefore
// neither reassociated nor simplified away. Clang's default contraction
// (-ffp-contract=on) emits a * b + c written in one expression as a
// multiply-add, which the code generator may compute as one FMA.
//
// On a CPU backend these bodies are compiled for the host, like the kernels
// that call them: TaichiLLVMContext::module_from_file removes the baseline
// target that the runtime bitcode names from them. Their multiply-adds are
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
// runtime bitcode is compiled for the host triple with errno-setting math, so
// std::sqrt would leave a call to the C library's sqrt, which does not exist
// on the device.
f32 __nv_sqrtf(f32 x);
f64 __nv_sqrt(f64 x);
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

// out[i][j][k][l] = A[i][a] A[j][b] A[k][c] A[l][d] C[a][b][c][d], applied as
// four mode products, one index at a time.
template <typename T>
inline void tensor4_transform_full(T *out, const T *c, const T *a) {
  T t0[81];
  T t1[81];
  // index (i, j, k, l) -> ((i * 3 + j) * 3 + k) * 3 + l, i.e. 27i + 9j + 3k + l
  for (int i = 0; i < 3; ++i)
    for (int r = 0; r < 27; ++r) {
      T s = 0;
      for (int q = 0; q < 3; ++q)
        s += a[i * 3 + q] * c[q * 27 + r];
      t0[i * 27 + r] = s;
    }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int r = 0; r < 9; ++r) {
        T s = 0;
        for (int q = 0; q < 3; ++q)
          s += a[j * 3 + q] * t0[i * 27 + q * 9 + r];
        t1[i * 27 + j * 9 + r] = s;
      }
  for (int ij = 0; ij < 9; ++ij)
    for (int k = 0; k < 3; ++k)
      for (int l = 0; l < 3; ++l) {
        T s = 0;
        for (int q = 0; q < 3; ++q)
          s += a[k * 3 + q] * t1[ij * 9 + q * 3 + l];
        t0[ij * 9 + k * 3 + l] = s;
      }
  for (int ijk = 0; ijk < 27; ++ijk)
    for (int l = 0; l < 3; ++l) {
      T s = 0;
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
// its number of call sites. No symmetry of C is assumed.
template <typename T>
inline void tensor4_mode2(T *out, const T *c, const T *a, const T *b) {
  T t[81];
  // index (i, j, k, l) -> 27i + 9j + 3k + l
  for (int i = 0; i < 3; ++i)
    for (int r = 0; r < 27; ++r) {
      T s = 0;
      for (int q = 0; q < 3; ++q)
        s += a[i * 3 + q] * c[q * 27 + r];
      t[i * 27 + r] = s;
    }
  for (int ij = 0; ij < 9; ++ij)
    for (int k = 0; k < 3; ++k)
      for (int l = 0; l < 3; ++l) {
        T s = 0;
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
// Every loop of the Mandel helpers asks for full unrolling. The CUDA JIT runs
// its O3 pipeline with loop unrolling off, and that pipeline unrolls only
// loops marked this way.
// Left rolled, the loops index qm and tmp with loop variables, so the arrays
// stay in per-thread local memory and every element access is a memory
// access. Fully unrolled, every index is a constant and the arrays become
// registers. Every addition in the helpers is written as a * b + c, which
// Clang already contracts, so fast_math leaves the code generator no
// multiplication to fuse into an addition inside the body. The full body is
// not unrolled this way: in f64, its two 81-element temporaries would keep
// about 290 32-bit registers live at once, more than the 255 a CUDA thread
// can use.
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

// ABI probe: out[k] = 2 in[k] + k for the n elements of a scalar or tensor.
template <typename T>
inline void abi_probe_affine(T *out, const T *in, int n) {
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
  for (int k = 0; k < n * n; ++k) {
    copy[k] = a[k];
    if (a[k] < T(0))
      ++negative;
  }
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
// The column loop stays rolled: it indexes work with the column, and fully
// unrolled the 81 elements of work (162 32-bit registers in f64) and its
// temporaries would exceed the 255 registers of a CUDA thread. Loops of a
// fixed trip count are unrolled in full, because the CUDA JIT unrolls only
// loops marked so.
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

  bool finite = nw_isfinite(tol);
#pragma clang loop unroll(full)
  for (int k = 0; k < n * n; ++k)
    finite = finite & nw_isfinite(a[k]);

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
    for (int r = 0; r < n; ++r) {
      row_scale[r] = col_scale[r] = T(1);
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
  for (int k = 0; k < n; ++k) {
    if (!success)
      break;
    int best = k;
    T best_ratio = zero;
    for (int p = k; p < n; ++p) {
      const T magnitude = nw_abs(lu[p * n + k]);
      if (!Equilibrate)
        finite &= nw_isfinite(magnitude);
      T ratio = magnitude;
      if (Equilibrate)
        ratio = eq_scale[p] <= zero ? zero : magnitude / eq_scale[p];
      if (ratio > best_ratio) {
        best_ratio = ratio;
        best = p;
      }
    }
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
      for (int r = k + 1; r < n; ++r) {
        const T f = lu[r * n + k] / pivot;
        lu[r * n + k] = f;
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
  else
    lu_factor_fixed<T, 0, Equilibrate>(lu, perm, row_scale, col_scale, status,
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
  else
    lu_solve_fixed<T, 0, Matrix, Scaled>(x, lu, perm, row_scale, col_scale,
                                     status, rhs, order, cols);
}

#define NW_DEFINE_EQUILIBRATED_LU_OPS(T)                                      \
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
// triangular bounds as conditions, and asks for full unrolling (the CUDA JIT
// unrolls only loops marked so): every index is then a constant and L, A, b
// and x stay in registers. L and A of f64 take 72 32-bit registers each at
// n = 6, well inside the 255 a CUDA thread can use. Other sizes use rolled
// loops, which keep the code short and the operands in local memory on CUDA.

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
  bool finite = nw_isfinite(tol);
  bool spd = !(tol < T(0));
#pragma clang loop unroll(full)
  for (int i = 0; i < N; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < N; ++j) {
      if (j > i) {
        l[i * N + j] = T(0);
      } else {
        finite = finite & nw_isfinite(a[i * N + j]);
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
  const i32 code = cholesky_status(finite, spd);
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
  bool finite = nw_isfinite(tol);
  bool spd = !(tol < T(0));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      finite = finite & nw_isfinite(a[i * n + j]);
      T s = a[i * n + j];
      for (int k = 0; k < j; ++k)
        s = s - l[i * n + k] * l[j * n + k];
      cholesky_store<T>(l, &spd, s, tol, n, i, j);
    }
    for (int j = i + 1; j < n; ++j)
      l[i * n + j] = T(0);
  }
  const i32 code = cholesky_status(finite, spd);
  *status = code;
  if (code != kCholeskyOk) {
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
  for (int i = 0; i < n; ++i) {
    T s = b[i];
    for (int k = 0; k < i; ++k)
      s = s - l[i * n + k] * x[k];
    x[i] = s / l[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    T s = x[i];
    for (int k = i + 1; k < n; ++k)
      s = s - l[k * n + i] * x[k];
    x[i] = s / l[i * n + i];
  }
  if (!ok) {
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
// sweeps that depends on the data, so they are not unrolled and the work
// matrices (81 elements each) stay in memory.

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
  for (int i = 0; i < k; ++i)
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
  for (int i = 0; i < k; ++i)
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
  for (int sweep = 0; sweep < kSymBoundedMaxSweeps; ++sweep) {
    int rotations = 0;
    for (int p = 0; p + 1 < k; ++p)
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
  for (int i = 0; i < k; ++i) {
    d[i] = w[i * kSymBoundedMaxN + i] * scale;
    if (!nw_isfinite(d[i])) {
      *status = 2;
      return;
    }
  }
  // Insertion sort, ascending.
  for (int i = 1; i < k; ++i) {
    const T value = d[i];
    int j = i;
    while (j > 0 && d[j - 1] > value) {
      d[j] = d[j - 1];
      --j;
    }
    d[j] = value;
  }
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
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j)
      v[i * m + j] = i == j ? T(1) : T(0);
  if (!sym_bounded_jacobi<T>(w, v, k)) {
    *status = 1;
    return;
  }
  T largest = T(0);
  for (int i = 0; i < k; ++i) {
    const T magnitude = nw_abs(w[i * m + i]);
    if (magnitude > largest)
      largest = magnitude;
  }
  const T cutoff = *rcond * largest;
  T y[kSymBoundedMaxN];
  for (int j = 0; j < k; ++j)
    y[j] = T(0);
  int kept = 0;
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
    for (int j = 0; j < k; ++j)
      dot += v[j * m + i] * b[j];
    const T coefficient =
        magnitude >= T(1) ? dot / lambda / scale : dot / scale / lambda;
    for (int j = 0; j < k; ++j)
      y[j] += coefficient * v[j * m + i];
  }
  for (int j = 0; j < k; ++j) {
    if (!nw_isfinite(y[j])) {
      *status = 2;
      return;
    }
  }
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
