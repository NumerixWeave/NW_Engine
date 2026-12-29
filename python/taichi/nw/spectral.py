# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Eigen-decomposition of a symmetric 3x3 matrix inside kernels and ``ti.func``.

Operations (inline Taichi code on every backend, f32 and f64):

* ``sym_eig3(A, *, method="closed_form_tight")`` returns a ``SymEig3``;
  ``method`` is ``"closed_form_tight"``, ``"closed_form"``, ``"jacobi"`` or
  ``"hybrid"``.
* ``sym_eigvals3(A, *, method="closed_form_tight")`` returns
  ``(evals, status)``: the eigenvalues of ``sym_eig3`` from the same code,
  without the vectors.
* ``eig3_reconstruct(r)`` returns ``sum_k evals[k] v_k v_k^T`` of a
  ``SymEig3`` as a 3x3 matrix.
* ``principal_values(A, *, method="closed_form_tight")`` returns the
  ascending eigenvalues alone, for principal strains and stresses.

Spectral functions of a ``SymEig3`` ``r`` of a symmetric ``A`` (``v_k`` the
column ``k`` of ``r.evecs``), each a symmetric 3x3 matrix
``f(A) = sum_k f(evals[k]) v_k v_k^T``:

* ``eig3_apply(r, f0, f1, f2)``: ``sum_k f_k v_k v_k^T`` for three given
  scalars, the building block of the others;
* ``spd_log(r, floor)``: ``f(a) = log(max(a, floor))``;
* ``sym_exp(r)``: ``f(a) = exp(a)``;
* ``sym_sqrt(r)``: ``f(a) = sqrt(max(a, 0))``;
* ``sym_invsqrt(r, floor)``: ``f(a) = 1 / sqrt(max(a, floor))``.

``spectral_energies(r, lam, mu)`` returns the tension and compression parts
of the isotropic elastic energy from the eigenvalues of ``r`` alone.
``positive_part(r)`` is the spectral function ``f(a) = max(a, 0)``.

Derivatives of spectral functions (Daleckii-Krein). With roots ``a_i``,
projectors ``P_i = v_i v_i^T`` and a scalar function ``f``, the derivative of
``F(A) = sum_i f(a_i) P_i`` in a symmetric direction ``H`` is
``DF(A)[H] = sum_{i,j} g_ij P_i H P_j``, with the divided difference
``g_ij = (f(a_i) - f(a_j)) / (a_i - a_j)`` for ``i != j`` and ``g_ii = f'(a_i)``.
The gaps are not scaled: one above ``2**126`` (about 8.5e37) in f32 can give a zero
``g_ij`` where the backend flushes subnormals. The operations:

* ``eig3_divided_differences(r, f0, f1, f2, d0, d1, d2)``: the symmetric 3x3
  ``g`` from values and derivatives at the roots, the building block;
* ``eig3_derivative_apply(r, g, H)``: ``sum_{i,j} g_ij P_i H P_j``, 3x3;
* ``eig3_derivative_full(r, g)``: the same operator as a ``T4`` (9x9,
  ``M[3i + j, 3k + l] = D[i, j, k, l]``);
* ``dlog_apply(r, H, floor)``, ``dlog_full(r, floor)``,
  ``dexp_apply(r, H)``, ``dexp_full(r)``, ``dsqrt_apply(r, H, floor)``,
  ``dsqrt_full(r, floor)``: the derivatives of the log, the exponential and
  the square root;
* ``positive_part_tangent_apply(r, H)`` and ``positive_part_tangent_full(r)``:
  the tangent of ``positive_part``, with the contract at zero roots stated
  in their documentation.

Near roots (log, exp, sqrt and the building block). The secant cancels
when two roots are close, so a pair with
``|a_i - a_j| <= DIVIDED_DIFFERENCE_NEAR_RTOL[dtype] * max(|a_i|, |a_j|)``
takes the limit form instead: ``f'`` at the midpoint for log, exp and sqrt,
the mean ``(d_i + d_j) / 2`` of the given derivatives for the building block,
which has no ``f'`` at the midpoint. For the exponential the scale is
``max(|a_i|, |a_j|, 1)``: ``exp(a + h) / exp(a)`` depends on the absolute gap
``h`` only, and with a purely relative test two roots of opposite sign near
zero, such as ``-1e-17`` and ``1e-17`` in f64, round to the same exponential
and their secant comes out zero instead of one. Accuracy: for a relative gap
``d`` the midpoint form has relative error about ``d**2 / 12`` (log),
``d**2 / 32`` (sqrt) and ``h**2 / 24`` with ``h`` the absolute gap (exp), the
mean of the derivatives about twice that; both of order ``near_rtol**2``. The
secant just above the threshold loses about ``eps / near_rtol`` relative to
rounding (``eps * max(1, |log a|) / near_rtol`` for the log, whose values
carry an absolute error ``eps |log a|``). f64: ``1e-6``, the value an
existing constitutive library uses for its log derivative (midpoint error
about ``1e-13``, secant error about ``2e-10``). f32: this module's choice,
``2**-7``, about ``(12 eps)**(1/3)`` rounded down to a power of two, the gap
at which the two errors of the log are equal (midpoint about ``5e-6``,
secant about ``1.5e-5``, 128 f32 epsilons). For the exponential of roots beyond one in
magnitude the absolute gap below the threshold grows with them, and with it
the midpoint error, ``(near_rtol max|a|)**2 / 24`` (in f32 about ``6e-5`` at
``|a| = 5``).

These take the decomposition, not the matrix, so one ``sym_eig3`` can serve
several of them in a kernel. They need ``r.status == STATUS_OK``, which the
caller checks; with another status they return zeros. The result does not
depend on the signs of the eigenvectors nor on the basis chosen inside a
cluster of equal roots, and is continuous in ``A``: roots that differ only by
rounding give results that differ only by rounding, so the basis chosen
inside a near-cluster does not matter beyond rounding. The one exception is
the positive-part tangent inside a cluster of roots that are zero up to
rounding, where ``max(a, 0)`` has its kink (see
``positive_part_tangent_full``).

Further operations (formulas, domains and thresholds in their documentation):

* ``sym_eigvals3_scaled_jacobi(A)`` returns ``(evals, status)`` from exactly
  eight cyclic Jacobi sweeps on the scaled matrix, a port of an existing
  eigenvalue-only solver whose gaps drive branch decisions of yield
  criteria; ``eig3_min_normalized_gap(evals)`` is the smallest relative gap
  of three eigenvalues by the same library's rule.
* ``skew_exp(W)``: the rotation ``exp(W)`` of a skew-symmetric ``W``
  (Rodrigues, with series near zero).
* ``sym_expm(A, *, method="closed_form_tight")``: ``sym_exp(sym_eig3(A))``
  with the status dropped.
* ``polar3(F, *, method="jacobi")`` returns ``(R, U, status)``, ``F = R U``:
  one-sided Jacobi by default or scaled Newton (``"newton"``). Both require
  positive orientation and a scaled minimum stretch above machine epsilon.
  Use ``"qdwh"`` for every
  finite ``F`` (singular and ``det F < 0`` included) by a fixed number of
  dynamically weighted Halley steps;
  ``polar3_rotation_jvp(R, U, H)`` the derivative of ``R`` in a direction.
* ``svd3(F, *, method="jacobi")`` returns ``(U, s, V, status)``,
  ``F = U diag(s) V^T``, by one-sided Jacobi sweeps or from polar factors
  (``"newton"``, ``"qdwh"``), including at rank loss.

``polar3`` and ``svd3`` return zeros with every status other than
``STATUS_OK``, like ``SymEig3``.
* ``dominant_projector(r, rtol)``: the projector onto the eigenspace of the
  largest root of a ``SymEig3``, ties within ``rtol`` included (a function
  of a decomposition like those above: zero unless ``r.status`` is 0).

``A`` is a 3x3 matrix of f32 or f64 and must be symmetric: the result for a
non-symmetric ``A`` is unspecified (the closed form takes its scale from all
nine entries and reads the diagonal and upper triangle; Jacobi reads the
diagonal and upper triangle). Every constant is formed in the dtype of
``A``. ``method`` is a Python string, fixed when the kernel is compiled;
the default for symmetric eigenproblems is ``"closed_form_tight"``. The four methods:

* ``"closed_form_tight"`` (default): the closed form with its isotropy guard
  at rounding level. It meets the tight bounds (those of Jacobi) on every
  input, near-isotropic ones included, at the cost of the closed form and
  with no data-dependent slow path. Use it unless one of the reasons below
  applies.
* ``"closed_form"``: the closed form with the ported guard
  ``CLOSED_FORM_ISOTROPY_RTOL`` (f64 ``1e-12``). Pick it to reproduce the
  application whose code it ports, near-isotropic results included; inside
  its guard its errors are up to that tolerance times the scale.
* ``"jacobi"``: cyclic Jacobi sweeps. Pick it to reproduce results of
  earlier versions, whose default it was, or for a diagonal or nearly
  diagonal matrix whose small roots must keep their relative accuracy
  (Jacobi does not rotate a diagonal matrix, while the closed form forms
  every root as ``q + p mu`` and gives it an absolute error). It costs
  several times the closed form. With the Jacobi branch of the hybrid it is
  the only path that can return ``STATUS_NOT_CONVERGED``.
* ``"hybrid"``: Jacobi on near-isotropic matrices and the closed form on the
  others, chosen per matrix at run time. It meets the same bounds as
  ``"closed_form_tight"``; pick it only to reproduce its earlier results:
  its run-time branch slows a whole parallel loop in which some matrices are
  near isotropy.

Result. ``evals`` is ascending, ``evals[0] <= evals[1] <= evals[2]``; column
``k`` of ``evecs`` is a unit eigenvector of ``evals[k]``, and the three
columns are orthonormal to rounding for finite input, also at repeated
roots. Sign and handedness of the columns are unspecified, and inside a
cluster of equal roots any orthonormal basis of the eigenspace may come
back: use only quantities that do not depend on that choice (residuals,
reconstruction, the projector of a whole cluster). The zero matrix gives
zero eigenvalues, the identity as ``evecs`` and ``STATUS_OK``.

Status (``status``, i32): ``STATUS_OK`` 0; ``STATUS_NOT_CONVERGED`` 1 (Jacobi
and the Jacobi branch of the hybrid only: the off-diagonal part left after
the last sweep exceeds the tolerance);
``STATUS_NONFINITE`` 2 (an entry of ``A``, read from its exponent bits, is
infinite or NaN). With a status other than 0, ``evals`` and ``evecs`` are
all zero, so a caller checks ``status`` (or ``r.ok``) before use. The
outputs themselves are not checked: an eigenvalue beyond the range of the
dtype comes back infinite with status 0. Codes 0 and 2 mean the same in every
``ti.nw`` module; 1 and ``STATUS_OUTSIDE_DOMAIN`` 3 are local to this module
(``taichi.nw._status`` lists every code).

``"closed_form"``: a port of Eberly's robust closed form ("A Robust
Eigensolver for 3x3 Symmetric Matrices") as an existing f64 constitutive
library implements it, made generic in dtype. Steps:

1. ``amax`` is the largest absolute value of the nine entries. If it is not
   positive the result is zero eigenvalues and the identity. Otherwise
   ``As = A * (1 / amax)``. Above ``2**125`` in f32 or ``2**1021`` in f64,
   multiply both A and amax by one eighth before taking the reciprocal.
   With ``fast_math`` the compiler can undo that in the inline form: entries
   above ``2**126`` (``2**1022`` in f64) can then give zeros where subnormals
   are flushed. The native form and the other methods do not have this limit.
2. ``q`` is the mean of the diagonal of ``As``, ``B = As - q I`` and ``p`` the
   root mean square of ``B`` (``p**2 = |B|_F**2 / 6``).
3. Isotropy guard: if ``p <= CLOSED_FORM_ISOTROPY_RTOL[dtype]`` (``1e-12``
   for f64) the eigenvalues are ``q * amax``
   three times and ``evecs`` the identity. An exact ``p == 0`` test misses
   isotropic tensors by about one ulp and makes the eigenvectors NaN; inside
   the band the discarded deviator has relative size up to ``sqrt(6) p``
   against ``As``. For f32 the ported code has no value; this module's
   choice is ``2**-28``: below f32 resolution, so the band discards nothing
   f32 can represent, and far above the range where ``1 / p`` or the squares
   of the normalised entries could overflow or underflow.
4. ``N = B / p``; ``half = det(N) / 2`` clamped to ``[-1, 1]``,
   ``angle = acos(half) / 3``. The extreme root best separated from the
   other two is ``beta = 2 cos(angle)`` (the largest) when ``half >= 0``,
   else ``2 cos(angle + 2 pi / 3)`` (the smallest).
5. Its eigenvector ``W``: the cross product of largest squared length ``d``
   among the three pairs of rows of ``N - beta I`` (first pair wins ties),
   divided by ``sqrt(d + g)``. The guard ``g`` keeps the result finite for a
   numerically isotropic operand: ``1e-300`` in f64 as ported; ``2**-126``,
   the smallest normal f32 number, is this module's choice for f32, since
   ``1e-300`` is zero there.
6. ``U``, ``V``: an orthonormal basis of the plane orthogonal to ``W``. The
   2x2 matrix ``T`` of ``N`` on that plane gives the two other roots
   ``mid -+ rad``; this keeps a near-degenerate pair at the rounding floor,
   where the ``acos`` roots are limited to about ``1e-9`` in f64. The vector
   of ``mid - rad`` is the null vector of ``T - (mid - rad) I`` from its row
   of larger entries (``U`` when that matrix is zero).
7. Eigenvalues ``(q + p mu) * amax``, ascending by construction. For
   ``half >= 0``: columns ``(low, W x low, W)``; otherwise
   ``(W, low, W x low)``.

The closed form computes the vectors also for ``sym_eigvals3``, since the
two roots of step 6 depend on them. It never returns
``STATUS_NOT_CONVERGED``. Limits: a matrix whose largest entry is subnormal
can overflow ``1 / amax`` and give non-finite output with status 0; a matrix
whose deviator is at rounding level just above the isotropy band gives a
valid orthonormal basis with eigenvalues correct to that level only.

``"closed_form_tight"`` (the default): the closed form above with the
isotropy guard of step 3 at ``p <= CLOSED_FORM_TIGHT_ISOTROPY_RTOL[dtype]``,
8 machine epsilons of the dtype (``2**-49`` in f64, ``2**-20`` in f32),
instead of ``CLOSED_FORM_ISOTROPY_RTOL``; every other step is that of
``"closed_form"``. It meets the tight bounds, those Jacobi meets, on every
input, near-isotropic ones included: eigenvalue errors of ``32 eps S``,
residual and reconstruction ``64 eps S``, orthonormality ``32 eps`` (``S``
the largest absolute entry). The guard can be this low for three reasons:

1. Inside the guard the mean is within those bounds. The discarded deviator
   costs at most ``2 p S <= 16 eps S`` in an eigenvalue (the roots of ``B``
   lie in ``[-2 p, 2 p]``) and ``sqrt(6) p S <= 20 eps S`` in the residual
   and the reconstruction.
2. Above the guard a small ``p`` does not enter the conditioning. Steps 4
   to 6 work on ``N = B / p``, whose root mean square is one by construction,
   because ``p`` is formed from the same rounded ``B``. The rounding of
   ``B``, an absolute ``eps S`` against entries of size ``p S``, is a
   backward error of ``A`` of size ``c0 eps S``, a perturbation of ``A``
   and not an amplified error of ``N``. ``1 / p`` is at most ``2**49``
   (f64) or ``2**20`` (f32), far from overflow.
3. Steps 4 to 6 are well conditioned on every ``N`` of unit root mean
   square. With ``angle`` in ``[0, pi / 6]`` the distances of the isolated
   root ``beta`` to the other two roots of ``N`` have the product
   ``(mu1 - beta)(mu2 - beta) = 9 - 12 sin(angle)**2 >= 6``; the row cross
   products of ``N - beta I`` are the rows of its adjugate, that product
   times ``W W^T``, so the squared length ``d`` of the longest is at least
   12: the guard ``g`` of step 5 never matters and ``W`` is a unit vector.
   The divisor of ``U`` in step 6 is at least ``1 / sqrt(2)`` (the larger
   of ``|W_0|``, ``|W_1|`` is taken), the 2x2 null vector divides by its
   largest entry, and the other columns are cross products of orthonormal
   vectors.

So the basis is orthonormal to rounding and the residual in ``A`` is
``(c0 + c1 p) eps S`` whatever ``p`` above the guard. The guard of
``"closed_form"``, ``1e-12`` in f64, is not needed for the conditioning;
inside it the ported code loses up to ``1e-12 S``.

Cost: the code of ``"closed_form"`` with another constant, so it costs what
the closed form costs. The guard chooses between the mean and steps 4 to 7,
neither of which iterates; there is no Jacobi branch or other
data-dependent slow path: the mean, taken near isotropy, is the shorter
branch, so the work per matrix does not grow as matrices approach it.

``"jacobi"``: cyclic Jacobi on the matrix divided by its largest absolute
entry (a matrix whose largest entry is below the smallest normal number is
treated as zero), ``JACOBI_SWEEPS`` sweeps of
the pairs (0, 1), (0, 2), (1, 2), unrolled when the kernel is compiled, with
the rotation of the symmetric Schur decomposition (``t = tan`` of the angle
from ``theta = (a_qq - a_pp) / (2 a_pq)``, computed as ``1 / (2 theta)`` where
``theta**2`` could overflow); an entry below the smallest normal number is
not rotated. The vectors are the product of the rotations and stay
orthonormal to rounding without a correction. The eigenvalues are the
diagonal, sorted ascending with their vectors. ``STATUS_NOT_CONVERGED`` when
the Frobenius norm of the scaled off-diagonal part after the last sweep
exceeds ``16`` machine epsilons. Eight sweeps: cyclic Jacobi converges
quadratically once the off-diagonal part is below the eigenvalue gaps, and a
3x3 matrix usually reaches rounding level within five or six sweeps; eight
leave margin for clustered and graded spectra and equal the sweep count of
the eight-sweep eigenvalue solvers in use for the same matrices.

``"hybrid"``: per matrix, at run time, the closed form unless the matrix is
near isotropy, where Jacobi is used. Both bodies are compiled into the
kernel and one of them runs. The scale and the deviator are formed once and
serve both: ``S`` is the largest absolute entry of the diagonal and upper
triangle (for symmetric ``A`` the ``amax`` of step 1 of the closed form; a
matrix with ``S`` below the smallest normal number is treated as zero, as by
Jacobi), ``As = A / S``, and ``q``, ``B = As - q I`` and ``p`` (the root mean
square of ``B``) are those of step 2. If ``p <= HYBRID_JACOBI_RTOL[dtype]``,
that is, if the root mean square of the deviator of ``A`` is at most
``HYBRID_JACOBI_RTOL[dtype] * S``, the Jacobi sweeps, tolerance and sort
above run on ``B`` and ``q`` is added to its roots (a rotation depends only
on differences of diagonal entries and on off-diagonal entries, so it is the
rotation of ``As``); otherwise steps 4 to 7 of the closed form run on ``B``
and ``p``. On the closed-form branch ``p`` is above the threshold, which is
above ``CLOSED_FORM_ISOTROPY_RTOL``, so the isotropy guard of step 3 is never
reached. Status as for Jacobi; ``STATUS_NOT_CONVERGED`` can come only from
the Jacobi branch.

Threshold. ``HYBRID_JACOBI_RTOL`` is ``2**-26`` in f64 and ``2**-11`` in
f32: ``sqrt(eps)``, rounded up to a power of two in f32. It follows from the
error of the closed form as a function of ``p``, in units of ``S``:

* Forming the deviator. A rounding of ``q`` shifts ``B`` by a multiple of
  ``I``, which step 7 adds back with the same ``q``; ``a_ii - q`` rounds
  relative to its result. With the roundings of ``As`` and of step 7 this
  gives an error ``c0 eps``, independent of ``p``.
* The trigonometric form. Steps 4 to 6 work on ``N = B / p``, of unit size,
  and lose a few eps in its units (``beta`` is a smooth function of
  ``half``, with slope at most ``1 / 3``, because the root taken is the one
  best separated from the other two); step 7 multiplies that by ``p``:
  ``c1 eps p``.

So above the guard the error is ``(c0 + c1 p) eps S`` with ``p`` at most
about 1.2: within the bound ``32 eps S`` that Jacobi meets. Against the
deviator's own scale ``p S`` the same error is ``(c0 / p + c1) eps``: as the
deviator shrinks, the relative accuracy of its spectrum falls as
``eps / p``. Inside the guard, ``p <= CLOSED_FORM_ISOTROPY_RTOL``, the
discarded deviator costs up to ``2 p S`` in an eigenvalue (the roots of ``B``
lie in ``[-2 p, 2 p]``) and ``sqrt(6) p S`` in the reconstruction, above
``32 eps S`` once ``p > 16 eps`` (f64: from about ``3.6e-15`` to ``1e-12``).
The threshold must therefore lie above the guard. Above the guard the model
allows any value; ``sqrt(eps)`` is chosen for margin: it lies far above the
guard (f64 about ``1.5e4`` times ``1e-12``, f32 ``2**17`` times
``2**-28``), so neither the rounding of ``p`` nor the unmeasured constants
``c0`` and ``c1`` can bring the closed form near the guard, and the closed
form is replaced only where it would resolve the deviator's spectrum to half
the working digits or fewer (``eps / p >= sqrt(eps)``).

Close pairs away from isotropy (``p`` large, two roots close). The
trigonometric root is the one best separated from the other two, at least
``sqrt(3) p S`` from them, so its vector ``W`` is accurate to a few eps. The
pair comes from the symmetric 2x2 problem in the plane orthogonal to ``W``
(step 6), solved by ``mid -+ rad`` and a null vector at its rounding level
whatever the pair gap; the columns ``low`` and ``W x low`` are orthonormal by
construction. Residuals, orthonormality, reconstruction and the projector of
the pair (and of each member, to a small multiple of ``eps S / gap``) stay
at the Jacobi level, so the hybrid has no second switch on the pair gap.

Accuracy to expect. Jacobi: eigenvalue errors and residuals
``||A v - lambda v||`` of a small multiple of the machine epsilon times
``amax``. Closed form: the same, except when the scaled deviator norm ``p``
is at or below ``CLOSED_FORM_ISOTROPY_RTOL[dtype]``; there the eigenvalue
and residual errors are up to that tolerance times ``amax`` (in f64 up to
about ``1e-12 * amax``, some hundred times the Jacobi bound). Tight closed
form and hybrid: the Jacobi bounds on every input, near-isotropic ones
included. All are
absolute bounds: the smallest root of an ill-conditioned positive definite
matrix carries a relative error of order eps times the condition number.
Individual vectors of roots closer than that bound are not determined;
their cluster projector is.

``SymEig3`` is a local value like the factors of ``ti.nw.solvers``: three
ordinary local variables wrapped in a Python object. Assigning it copies it,
a ``ti.func`` receives a copy and may return one, and a value made in the
serial part of a kernel can be read inside a following parallel loop.
"""

from types import MappingProxyType as _MappingProxyType

from taichi.lang import impl as _impl
from taichi.lang import ops as _ops
from taichi.lang.exception import TaichiSyntaxError as _TaichiSyntaxError
from taichi.lang.exception import TaichiTypeError as _TaichiTypeError
from taichi.lang.expr import Expr as _Expr
from taichi.lang.kernel_impl import func as _func
from taichi.lang.matrix import make_matrix as _make_matrix
from taichi.lang.util import taichi_scope as _taichi_scope
from taichi.nw import _native
from taichi.nw import solvers as _solvers
from taichi.nw import tensors as _tensors
from taichi.nw._status import STATUS_NONFINITE, STATUS_OK
from taichi.nw.tensors import _safe_ratio
from taichi.types import primitive_types as _primitive_types
from taichi.types.annotations import template as _template

# Module-local codes released in 0.1.0; 1 and 3 mean something else in
# ti.nw.solvers (see taichi.nw._status).
STATUS_NOT_CONVERGED = 1
# Finite input outside the domain of the operation (polar3 with method
# "newton" or "jacobi": det F <= 0 or a root of F^T F at or below eps**2 times the squared
# scale).
STATUS_OUTSIDE_DOMAIN = 3

# Sweeps of the "jacobi" method (see the module documentation).
JACOBI_SWEEPS = 8

# Steps of the scaled Newton iteration for the polar factor (polar3, svd3),
# unrolled, without a convergence test; the first POLAR_NEWTON_SCALED_ITERATIONS
# of them scaled. Justified for condition numbers up to 1 / eps in polar3.
POLAR_NEWTON_ITERATIONS = 10
POLAR_NEWTON_SCALED_ITERATIONS = 7

# Steps of the dynamically weighted Halley iteration (method="qdwh" of polar3
# and svd3), by dtype name; read-only. Unrolled, without a convergence test;
# the counts are justified in the documentation of polar3.
POLAR_QDWH_ITERATIONS = _MappingProxyType({"f32": 5, "f64": 6})
# A QDWH step with weight c above this value takes the QR form, at or below it
# the Cholesky form (Nakatsukasa and Higham 2013): I + c X^T X then has a
# condition number of at most 101, so its Cholesky factor loses nothing.
_QDWH_CHOLESKY_MAX_WEIGHT = 100.0
# Orthonormal completion after QDWH: a direction whose image under the final
# iterate has squared length at or below this value is completed instead of
# normalised (see _qdwh_complete).
_QDWH_COMPLETE_BELOW = 0.25

_POLAR_METHODS = ("newton", "qdwh", "jacobi")
_SVD_METHODS = _POLAR_METHODS
_DEFAULT_POLAR_METHOD = "jacobi"
_DEFAULT_SVD_METHOD = "jacobi"

# Sweeps of sym_eigvals3_scaled_jacobi: fixed, part of its contract.
_SCALED_JACOBI_SWEEPS = 8
# eig3_min_normalized_gap: a relative gap at or below this many machine
# epsilons of the dtype is reported as zero (the ported rule).
_GAP_REPEATED_EPS = 64
# skew_exp: at or below this t**2 both Rodrigues coefficients come from their
# series to t**4. The first omitted terms, t**6 / 5040 (sin t / t) and
# t**6 / 40320 ((1 - cos t) / t**2), are then below half an epsilon relative:
# f64 t <= 2**-7 gives 4.5e-17, f32 t <= 2**-3 gives 7.6e-10.
_SKEW_EXP_SERIES_T2 = {"f32": 2.0**-6, "f64": 2.0**-14}

_METHODS = ("closed_form", "jacobi", "hybrid", "closed_form_tight")
_DEFAULT_METHOD = "closed_form_tight"

# Isotropy tolerance of the closed form on the scaled deviator norm p
# (max|A_ij| = 1), by dtype name; read-only. f64: the value of the ported
# code. f32: this module's choice (see the module documentation).
CLOSED_FORM_ISOTROPY_RTOL = _MappingProxyType({"f32": 2.0**-28, "f64": 1e-12})

# Isotropy guard of method="closed_form_tight" on the scaled deviator norm p,
# by dtype name; read-only. 8 eps of the dtype: at or below it the mean of
# the diagonal is within the tight bounds (eigenvalues 2 p <= 16 eps,
# residual and reconstruction sqrt(6) p <= 20 eps, in units of max|A_ij|);
# above it the trigonometric path meets them (derivation in the module
# documentation) and 1 / p <= 2**49 (f64), 2**20 (f32), far from overflow.
CLOSED_FORM_TIGHT_ISOTROPY_RTOL = _MappingProxyType({"f32": 8 * 2.0**-23, "f64": 8 * 2.0**-52})

# method="hybrid": Jacobi when the scaled deviator norm p is at or below this
# value, the closed form above it, by dtype name; read-only. sqrt(eps), in f32
# rounded up to a power of two: far above CLOSED_FORM_ISOTROPY_RTOL, below
# which the closed form exceeds the Jacobi bound (derivation in the module
# documentation).
HYBRID_JACOBI_RTOL = _MappingProxyType({"f32": 2.0**-11, "f64": 2.0**-26})

# Relative gap below which a pair of roots takes the limit form of its
# divided difference (log, exp, sqrt and eig3_divided_differences), by dtype
# name; read-only. f64: the value of an existing log derivative. f32: this
# module's choice (see the module documentation).
DIVIDED_DIFFERENCE_NEAR_RTOL = _MappingProxyType({"f32": 2.0**-7, "f64": 1e-6})

# Relative gap below which the positive-part tangent treats two roots as
# equal, by dtype name; read-only. f64: the value of an existing spectral
# damage model. f32: this module's choice, 8 f32 epsilons (1e-8 is below the
# f32 spacing and would test exact equality only). See positive_part_tangent_full.
POSITIVE_PART_EQUAL_RTOL = _MappingProxyType({"f32": 2.0**-20, "f64": 1e-8})

# Machine epsilon (spacing at 1), smallest normal and largest finite number of
# each dtype.
_EPS = {"f32": 2.0**-23, "f64": 2.0**-52}
_MIN_NORMAL = {"f32": 2.0**-126, "f64": 2.0**-1022}
_MAX_FINITE = {"f32": 3.4028234663852886e38, "f64": 1.7976931348623157e308}
_ISO_RTOL = CLOSED_FORM_ISOTROPY_RTOL
_TIGHT_ISO_RTOL = CLOSED_FORM_TIGHT_ISOTROPY_RTOL
# Closed form, added to the squared length of the isolated eigenvector's cross
# product before the square root. f64: the ported value. f32: this module's
# choice, the smallest normal number (1e-300 is zero in f32).
_EIGVEC_GUARD = {"f32": 2.0**-126, "f64": 1e-300}
_TWO_THIRDS_PI = 2.0943951023931953
# Jacobi: tolerance on the scaled off-diagonal Frobenius norm, in epsilons.
_JACOBI_TOL_EPS = 16
# Beyond this |theta|, sqrt(theta**2 + 1) rounds to |theta| and the rotation
# tangent is 1 / (2 theta); the branch keeps theta**2 from overflowing.
_THETA_BIG = {"f32": 2.0**13, "f64": 2.0**28}
# Exponent bits of an infinite or NaN value, with the integer type to read them.
_EXPONENT = {"f32": (_primitive_types.i32, 0x7F800000), "f64": (_primitive_types.i64, 0x7FF0000000000000)}

_PAIRS = ((0, 1), (0, 2), (1, 2))


class SymEig3(_solvers._Factor):  # pylint: disable=protected-access
    """Symmetric 3x3 eigen-decomposition: ``evals``, ``evecs``, ``status``.

    Members, in order: ``evals`` (3-vector, ascending), ``evecs`` (3x3, column
    ``k`` a unit eigenvector of ``evals[k]``) and ``status`` (i32). ``ok`` is
    ``status == STATUS_OK``. ``from_tuple(values, dtype)`` builds one from its
    members and ``as_tuple()`` takes it apart, inside kernels and ``ti.func``.
    """

    _MEMBERS = (
        ("evals", "vector"),
        ("evecs", "matrix"),
        ("status", "status"),
    )

    evals = _solvers._member(0, "Eigenvalues, ascending 3-vector.")  # pylint: disable=protected-access
    evecs = _solvers._member(1, "Unit eigenvectors as columns, 3x3.")  # pylint: disable=protected-access
    status = _solvers._member(2, "Status code, i32.")  # pylint: disable=protected-access

    @classmethod
    def from_tuple(cls, values, dtype):  # pylint: disable=arguments-differ
        """A ``SymEig3`` of ``dtype`` (f32 or f64) from ``(evals, evecs, status)``.

        Each member must have exactly its shape and element type. Inside
        kernels and ``ti.func`` only.
        """
        return super().from_tuple(values, 3, dtype)

    def __repr__(self):
        return f"ti.nw.spectral.SymEig3[{self._dtype}]"


def _dtype_key(dtype):
    if dtype == _primitive_types.f32:
        return "f32"
    if dtype == _primitive_types.f64:
        return "f64"
    return None


def _operand(name, A, role="A"):
    """``A`` copied into a fresh local, its dtype and dtype key; TaichiTypeError otherwise."""
    expr = _Expr(A)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    dtype = expr.element_type()
    key = _dtype_key(dtype)
    if key is None:
        raise _TaichiTypeError(f"ti.nw.spectral.{name} supports f32 and f64, got {dtype}")
    if shape != (3, 3):
        raise _TaichiTypeError(f"ti.nw.spectral.{name}: {role} must be a (3, 3) matrix, got shape {shape}")
    return _impl.expr_init(expr), dtype, key


def _method(name, method):
    if not isinstance(method, str) or method not in _METHODS:
        raise _TaichiSyntaxError(
            f"ti.nw.spectral.{name}: method must be 'closed_form_tight', 'closed_form', 'jacobi' or 'hybrid',"
            f" got {method!r}"
        )
    # The literal of the table, so that a str subclass cannot change the name of an operation.
    return _METHODS[_METHODS.index(method)]


def _method_body(name, method):
    _method(name, method)
    return {
        "closed_form": _closed_form,
        "jacobi": _jacobi,
        "hybrid": _hybrid,
        "closed_form_tight": _closed_form_tight,
    }[method]


def _polar_method(name, method):
    if not isinstance(method, str) or method not in _POLAR_METHODS:
        raise _TaichiSyntaxError(f"ti.nw.spectral.{name}: method must be 'newton', 'qdwh' or 'jacobi', got {method!r}")
    # The literal of the table, so that a str subclass cannot change the name of an operation.
    return _POLAR_METHODS[_POLAR_METHODS.index(method)]


def _local(value):
    # Each intermediate becomes a local variable, so an expression used
    # several times is evaluated once.
    return _impl.expr_init(value)


def _at(value, *indices):
    return _impl.subscript(None, value, *indices)


def _sel(cond, a, b):
    return _ops.select(cond, a, b)


def _c(dt, value):
    return _Expr(value, dtype=dt)


def _const_of(dt, table):
    # The entry of ``table`` for the dtype ``dt``, as a constant of that dtype.
    return _Expr(table[_dtype_key(dt)], dtype=dt)


def _element_type(value):
    return _Expr(value).element_type()


def _vec3(dt, x, y, z):
    return _make_matrix([x, y, z], dt)


def _dot3(a, b):
    return _at(a, 0) * _at(b, 0) + _at(a, 1) * _at(b, 1) + _at(a, 2) * _at(b, 2)


def _cross3(a, b, dt):
    return _vec3(
        dt,
        _at(a, 1) * _at(b, 2) - _at(a, 2) * _at(b, 1),
        _at(a, 2) * _at(b, 0) - _at(a, 0) * _at(b, 2),
        _at(a, 0) * _at(b, 1) - _at(a, 1) * _at(b, 0),
    )


def _sym_matvec(dt, n00, n11, n22, n01, n02, n12, x):
    return _vec3(
        dt,
        n00 * _at(x, 0) + n01 * _at(x, 1) + n02 * _at(x, 2),
        n01 * _at(x, 0) + n11 * _at(x, 1) + n12 * _at(x, 2),
        n02 * _at(x, 0) + n12 * _at(x, 1) + n22 * _at(x, 2),
    )


def _max_abs9(A):
    amax = _ops.abs(_at(A, 0, 0))
    for i in range(3):
        for j in range(3):
            if (i, j) != (0, 0):
                amax = _ops.max(amax, _ops.abs(_at(A, i, j)))
    return amax


def _identity3(dt):
    return _make_matrix([[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)], dt)


def _columns(dt, v0, v1, v2):
    return _make_matrix([[_at(v0, i), _at(v1, i), _at(v2, i)] for i in range(3)], dt)


def _sym(s, i, j):
    return s[(i, j)] if i <= j else s[(j, i)]


def _nonfinite_status(A, key):
    """Local i32: STATUS_NONFINITE when an entry of ``A`` has all exponent bits set."""
    itype, bits = _EXPONENT[key]
    mask = _Expr(bits, dtype=itype)
    bad = None
    for i in range(3):
        for j in range(3):
            hit = _ops.bit_and(_ops.bit_cast(_at(A, i, j), itype), mask) == mask
            bad = hit if bad is None else bad | hit
    i32 = _primitive_types.i32
    return _local(_sel(bad, _Expr(STATUS_NONFINITE, dtype=i32), _Expr(STATUS_OK, dtype=i32)))


def _scaled(A, dt, key):
    """Upper triangle of ``A / amax``, the scale and the condition ``amax < min normal``."""
    a = {(i, j): _at(A, i, j) for i in range(3) for j in range(i, 3)}
    amax = None
    for value in a.values():
        amax = _ops.abs(value) if amax is None else _ops.max(amax, _ops.abs(value))
    amax = _local(amax)
    tiny = amax < _Expr(_MIN_NORMAL[key], dtype=dt)
    scale = _local(_sel(tiny, _Expr(1.0, dtype=dt), amax))
    return {ij: _local(_safe_ratio(value, scale, dt)) for ij, value in a.items()}, scale, tiny


@_func
def _cf_isolated_eigvec(n00, n11, n22, n01, n02, n12, beta):
    """Unit eigenvector of the isolated root ``beta`` of ``N``: the longest row cross product of ``N - beta I``.

    The guard added under the square root keeps the result finite for a
    numerically isotropic operand.
    """
    dt = _element_type(n00)
    r0 = _vec3(dt, n00 - beta, n01, n02)
    r1 = _vec3(dt, n01, n11 - beta, n12)
    r2 = _vec3(dt, n02, n12, n22 - beta)
    c01 = _cross3(r0, r1, dt)
    c02 = _cross3(r0, r2, dt)
    c12 = _cross3(r1, r2, dt)
    d01 = _dot3(c01, c01)
    d02 = _dot3(c02, c02)
    d12 = _dot3(c12, c12)
    c = c01
    d = d01
    if d02 > d:
        c = c02
        d = d02
    if d12 > d:
        c = c12
        d = d12
    return c / _ops.sqrt(d + _const_of(dt, _EIGVEC_GUARD))


@_func
def _cf_complement_eigenpair(n00, n11, n22, n01, n02, n12, W):
    """``(vec(mu_lo, mu_hi), v_lo)`` of the 2x2 problem of ``N`` orthogonal to ``W``.

    The ``mid -+ rad`` form keeps a near-degenerate pair at the rounding
    floor, where the ``acos`` roots are limited to about 1e-9 in f64.
    """
    dt = _element_type(n00)
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    U = _vec3(dt, zero, zero, zero)
    if _ops.abs(W[0]) > _ops.abs(W[1]):
        inv = one / _ops.sqrt(W[0] * W[0] + W[2] * W[2])
        U = _vec3(dt, -W[2] * inv, zero, W[0] * inv)
    else:
        inv = one / _ops.sqrt(W[1] * W[1] + W[2] * W[2])
        U = _vec3(dt, zero, W[2] * inv, -W[1] * inv)
    V = _cross3(W, U, dt)
    BU = _sym_matvec(dt, n00, n11, n22, n01, n02, n12, U)
    BV = _sym_matvec(dt, n00, n11, n22, n01, n02, n12, V)
    t00 = _dot3(U, BU)
    t01 = _dot3(U, BV)
    t11 = _dot3(V, BV)
    mid = _c(dt, 0.5) * (t00 + t11)
    rad = _ops.sqrt(_c(dt, 0.25) * (t00 - t11) * (t00 - t11) + t01 * t01)
    mu0 = mid - rad
    mu1 = mid + rad
    m00 = t00 - mu0
    m01 = t01
    m11 = t11 - mu0
    a00 = _ops.abs(m00)
    a01 = _ops.abs(m01)
    a11 = _ops.abs(m11)
    low = U  # kept when the 2x2 block is numerically zero
    if a00 >= a11:
        if _ops.max(a00, a01) > zero:
            if a00 >= a01:
                t = m01 / m00
                s = one / _ops.sqrt(one + t * t)
                low = (t * s) * U - s * V
            else:
                t = m00 / m01
                s = one / _ops.sqrt(one + t * t)
                low = s * U - (t * s) * V
    else:
        if _ops.max(a11, a01) > zero:
            if a11 >= a01:
                t = m01 / m11
                s = one / _ops.sqrt(one + t * t)
                low = s * U - (t * s) * V
            else:
                t = m11 / m01
                s = one / _ops.sqrt(one + t * t)
                low = (t * s) * U - s * V
    return _make_matrix([mu0, mu1], dt), low


@_func
def _cf_deviator_eig3(q, p, b00, b11, b22, b01, b02, b12):
    """``(evals, evecs)`` of ``q I + B`` by steps 4 to 7 of the closed form, in the units of ``B``.

    ``B`` is the scaled deviator (diagonal ``b00``, ``b11``, ``b22``,
    off-diagonal ``b01``, ``b02``, ``b12``) and ``p > 0`` its root mean
    square. The eigenvalues are ascending by construction.
    """
    dt = _element_type(q)
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    ip = one / p
    n00 = b00 * ip
    n11 = b11 * ip
    n22 = b22 * ip
    n01 = b01 * ip
    n02 = b02 * ip
    n12 = b12 * ip
    c00 = n11 * n22 - n12 * n12
    c01 = n01 * n22 - n12 * n02
    c02 = n01 * n12 - n11 * n02
    det = n00 * c00 - n01 * c01 + n02 * c02
    half = _ops.max(_c(dt, -1.0), _ops.min(one, _c(dt, 0.5) * det))
    angle = _ops.acos(half) / _c(dt, 3.0)
    # The sign of half picks the extreme root best separated from the other two.
    beta_ext = _c(dt, 2.0) * _ops.cos(angle)
    if half < zero:
        beta_ext = _c(dt, 2.0) * _ops.cos(angle + _c(dt, _TWO_THIRDS_PI))
    W = _cf_isolated_eigvec(n00, n11, n22, n01, n02, n12, beta_ext)
    pair, low = _cf_complement_eigenpair(n00, n11, n22, n01, n02, n12, W)
    vals = _vec3(dt, zero, zero, zero)
    v0 = _vec3(dt, zero, zero, zero)
    v1 = _vec3(dt, zero, zero, zero)
    v2 = _vec3(dt, zero, zero, zero)
    if half >= zero:
        vals = _vec3(dt, q + p * pair[0], q + p * pair[1], q + p * beta_ext)
        v0 = low
        v2 = W
        v1 = _cross3(v2, v0, dt)
    else:
        vals = _vec3(dt, q + p * beta_ext, q + p * pair[0], q + p * pair[1])
        v0 = W
        v1 = low
        v2 = _cross3(v0, v1, dt)
    return vals, _columns(dt, v0, v1, v2)


@_func
def _cf_sym_eig3(A):
    """``(evals, evecs)`` of the closed form (steps 1 to 7 of the module documentation)."""
    dt = _element_type(A)
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    amax = _max_abs9(A)
    vals = _vec3(dt, zero, zero, zero)
    vecs = _identity3(dt)
    if amax > zero:
        As = _safe_ratio(A, amax, dt, True)
        a00 = As[0, 0]
        a11 = As[1, 1]
        a22 = As[2, 2]
        a01 = As[0, 1]
        a02 = As[0, 2]
        a12 = As[1, 2]
        q = (a00 + a11 + a22) / _c(dt, 3.0)
        b00 = a00 - q
        b11 = a11 - q
        b22 = a22 - q
        p2 = (b00 * b00 + b11 * b11 + b22 * b22 + _c(dt, 2.0) * (a01 * a01 + a02 * a02 + a12 * a12)) / _c(dt, 6.0)
        p = _ops.sqrt(p2)
        if p <= _const_of(dt, _ISO_RTOL):
            # Triple eigenvalue: any orthonormal basis is correct; keep I.
            vals = _vec3(dt, q * amax, q * amax, q * amax)
        else:
            scaled_vals, scaled_vecs = _cf_deviator_eig3(q, p, b00, b11, b22, a01, a02, a12)
            vals = scaled_vals * amax
            vecs = scaled_vecs
    return vals, vecs


def _closed_form(A, dt, key, vectors):
    """``(evals, evecs or None, status)`` of the closed form, zero unless the input is finite."""
    vals, vecs = _cf_sym_eig3(A)
    vals = _local(vals)
    vecs = _local(vecs)
    status = _nonfinite_status(A, key)
    zero = _c(dt, 0.0)
    ok = status == STATUS_OK
    values = _make_matrix([_sel(ok, _at(vals, k), zero) for k in range(3)], dt)
    vectors_out = None
    if vectors:
        vectors_out = _make_matrix([[_sel(ok, _at(vecs, i, k), zero) for k in range(3)] for i in range(3)], dt)
    return values, vectors_out, status


@_func
def _cf_tight_sym_eig3(A):
    """``(evals, evecs)`` of ``method="closed_form_tight"``: steps 1 to 7 with the guard ``CLOSED_FORM_TIGHT_ISOTROPY_RTOL``."""
    dt = _element_type(A)
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    amax = _max_abs9(A)
    vals = _vec3(dt, zero, zero, zero)
    vecs = _identity3(dt)
    if amax > zero:
        As = _safe_ratio(A, amax, dt, True)
        a00 = As[0, 0]
        a11 = As[1, 1]
        a22 = As[2, 2]
        a01 = As[0, 1]
        a02 = As[0, 2]
        a12 = As[1, 2]
        q = (a00 + a11 + a22) / _c(dt, 3.0)
        b00 = a00 - q
        b11 = a11 - q
        b22 = a22 - q
        p2 = (b00 * b00 + b11 * b11 + b22 * b22 + _c(dt, 2.0) * (a01 * a01 + a02 * a02 + a12 * a12)) / _c(dt, 6.0)
        p = _ops.sqrt(p2)
        if p <= _const_of(dt, _TIGHT_ISO_RTOL):
            # Within the tight bounds (module documentation); keep I.
            vals = _vec3(dt, q * amax, q * amax, q * amax)
        else:
            scaled_vals, scaled_vecs = _cf_deviator_eig3(q, p, b00, b11, b22, a01, a02, a12)
            vals = scaled_vals * amax
            vecs = scaled_vecs
    return vals, vecs


def _closed_form_tight(A, dt, key, vectors):
    """``(evals, evecs or None, status)`` of ``method="closed_form_tight"``, zero unless the input is finite."""
    vals, vecs = _cf_tight_sym_eig3(A)
    vals = _local(vals)
    vecs = _local(vecs)
    status = _nonfinite_status(A, key)
    zero = _c(dt, 0.0)
    ok = status == STATUS_OK
    values = _make_matrix([_sel(ok, _at(vals, k), zero) for k in range(3)], dt)
    vectors_out = None
    if vectors:
        vectors_out = _make_matrix([[_sel(ok, _at(vecs, i, k), zero) for k in range(3)] for i in range(3)], dt)
    return values, vectors_out, status


def _jacobi_angle(app, aqq, apq, dt, key):
    def c(value):
        return _Expr(value, dtype=dt)

    rotate = _ops.abs(apq) >= c(_MIN_NORMAL[key])
    theta = _local((aqq - app) / (c(2.0) * _sel(rotate, apq, c(1.0))))
    big = _ops.abs(theta) > c(_THETA_BIG[key])
    tb = _local(_sel(big, c(1.0), theta))
    t_small = c(1.0) / (_ops.abs(tb) + _ops.sqrt(tb * tb + c(1.0)))
    t_small = _sel(theta >= c(0.0), t_small, -t_small)
    t_big = c(0.5) / _sel(big, theta, c(1.0))
    t = _local(_sel(rotate, _sel(big, t_big, t_small), c(0.0)))
    cs = _local(c(1.0) / _ops.sqrt(t * t + c(1.0)))
    sn = _local(t * cs)
    return t, cs, sn


def _rotate(a, v, p, q, dt, key):
    """One Jacobi rotation of the pair (p, q), applied in place to ``a`` and ``v``."""

    apq = a[(p, q)]
    t, cs, sn = _jacobi_angle(a[(p, p)], a[(q, q)], apq, dt, key)
    t_apq = _local(t * apq)
    r = 3 - p - q
    rp, rq = (min(r, p), max(r, p)), (min(r, q), max(r, q))
    arp, arq = a[rp], a[rq]
    new_pp = _local(a[(p, p)] - t_apq)
    new_qq = _local(a[(q, q)] + t_apq)
    new_rp = _local(cs * arp - sn * arq)
    new_rq = _local(sn * arp + cs * arq)
    a[(p, p)], a[(q, q)], a[(p, q)], a[rp], a[rq] = new_pp, new_qq, _Expr(0.0, dtype=dt), new_rp, new_rq
    if v is not None:
        for i in range(3):
            vip, viq = v[i][p], v[i][q]
            v[i][p], v[i][q] = _local(cs * vip - sn * viq), _local(sn * vip + cs * viq)


def _jacobi_sweeps(a, dt, key, vectors):
    """Sweeps, convergence test and ascending sort of the cyclic Jacobi method.

    ``a`` is the upper triangle of a symmetric matrix in units of its scale,
    a dict changed in place. Returns ``(evals, cols, not_converged)``: the
    three eigenvalues, the three eigenvector columns (``cols[k][i]`` is entry
    ``i`` of column ``k``; None without ``vectors``) and the condition of
    ``STATUS_NOT_CONVERGED``.
    """

    def c(value):
        return _Expr(value, dtype=dt)

    v = [[c(1.0 if i == k else 0.0) for k in range(3)] for i in range(3)] if vectors else None
    for _ in range(JACOBI_SWEEPS):
        for p, q in _PAIRS:
            _rotate(a, v, p, q, dt, key)
    off2 = a[(0, 1)] * a[(0, 1)] + a[(0, 2)] * a[(0, 2)] + a[(1, 2)] * a[(1, 2)]
    tol = _JACOBI_TOL_EPS * _EPS[key]
    # ||off||_F^2 = 2 off2.
    not_converged = off2 > c(0.5 * tol * tol)
    evals = [a[(0, 0)], a[(1, 1)], a[(2, 2)]]
    # Sorting network on (0, 1), (1, 2), (0, 1); ties keep their order.
    for i, j in ((0, 1), (1, 2), (0, 1)):
        swap = evals[i] > evals[j]
        evals[i], evals[j] = _local(_sel(swap, evals[j], evals[i])), _local(_sel(swap, evals[i], evals[j]))
        if v is not None:
            for row in range(3):
                vi, vj = v[row][i], v[row][j]
                v[row][i], v[row][j] = _local(_sel(swap, vj, vi)), _local(_sel(swap, vi, vj))
    cols = [[v[row][k] for row in range(3)] for k in range(3)] if v is not None else None
    return evals, cols, not_converged


def _jacobi(A, dt, key, vectors):
    """``(evals, evecs or None, status)`` of the cyclic Jacobi method."""
    s, scale, tiny = _scaled(A, dt, key)
    evals, cols, not_converged = _jacobi_sweeps(dict(s), dt, key, vectors)
    status = _nonfinite_status(A, key)
    i32 = _primitive_types.i32
    status = _local(
        _sel(status == STATUS_OK, _sel(not_converged, _Expr(STATUS_NOT_CONVERGED, dtype=i32), status), status)
    )
    return _assemble(dt, status, tiny, _Expr(0.0, dtype=dt), evals, cols, scale)


def _hybrid_jacobi_branch(dt, q, b00, b11, b22, b01, b02, b12, vectors):
    """``(evals, evecs, not_converged)`` of ``q I + B`` by the Jacobi method on the deviator ``B``.

    A rotation depends only on differences of diagonal entries and on
    off-diagonal entries, so the rotations are those of ``q I + B``; ``q`` is
    added to the sorted roots of ``B``. ``evecs`` is the identity without
    ``vectors``; ``not_converged`` is an i32, 1 or 0.
    """
    key = _dtype_key(dt)
    a = {(0, 0): b00, (1, 1): b11, (2, 2): b22, (0, 1): b01, (0, 2): b02, (1, 2): b12}
    evals, cols, not_converged = _jacobi_sweeps(a, dt, key, vectors)
    values = _make_matrix([q + e for e in evals], dt)
    if cols is None:
        vecs = _identity3(dt)
    else:
        vecs = _make_matrix([[cols[k][i] for k in range(3)] for i in range(3)], dt)
    i32 = _primitive_types.i32
    return values, vecs, _sel(not_converged, _Expr(1, dtype=i32), _Expr(0, dtype=i32))


@_func
def _hybrid_sym_eig3(s00, s11, s22, s01, s02, s12, vectors: _template()):
    """``(evals, evecs, not_converged)`` of the scaled matrix with upper triangle ``s``, by ``method="hybrid"``.

    The deviator and its root mean square ``p`` are formed once; Jacobi on
    the deviator when ``p <= HYBRID_JACOBI_RTOL``, steps 4 to 7 of the closed
    form otherwise, chosen at run time. Eigenvalues in the units of ``s``.
    """
    dt = _element_type(s00)
    zero = _c(dt, 0.0)
    q = (s00 + s11 + s22) / _c(dt, 3.0)
    b00 = s00 - q
    b11 = s11 - q
    b22 = s22 - q
    p2 = (b00 * b00 + b11 * b11 + b22 * b22 + _c(dt, 2.0) * (s01 * s01 + s02 * s02 + s12 * s12)) / _c(dt, 6.0)
    p = _ops.sqrt(p2)
    vals = _vec3(dt, zero, zero, zero)
    vecs = _identity3(dt)
    not_converged = _Expr(0, dtype=_primitive_types.i32)
    if p <= _const_of(dt, HYBRID_JACOBI_RTOL):
        vals, vecs, not_converged = _hybrid_jacobi_branch(dt, q, b00, b11, b22, s01, s02, s12, vectors)
    else:
        vals, vecs = _cf_deviator_eig3(q, p, b00, b11, b22, s01, s02, s12)
    return vals, vecs, not_converged


def _hybrid(A, dt, key, vectors):
    """``(evals, evecs or None, status)`` of ``method="hybrid"``: Jacobi near isotropy, the closed form elsewhere."""
    s, scale, tiny = _scaled(A, dt, key)
    vals, vecs, not_converged = _hybrid_sym_eig3(
        s[(0, 0)], s[(1, 1)], s[(2, 2)], s[(0, 1)], s[(0, 2)], s[(1, 2)], vectors
    )
    vals = _local(vals)
    vecs = _local(vecs)
    evals = [_at(vals, k) for k in range(3)]
    cols = [[_at(vecs, i, k) for i in range(3)] for k in range(3)] if vectors else None
    status = _nonfinite_status(A, key)
    i32 = _primitive_types.i32
    status = _local(
        _sel(status == STATUS_OK, _sel(not_converged != 0, _Expr(STATUS_NOT_CONVERGED, dtype=i32), status), status)
    )
    return _assemble(dt, status, tiny, _Expr(0.0, dtype=dt), evals, cols, scale)


def _assemble(dt, status, special, special_value, evals, cols, scale):
    """``(evals, evecs or None, status)``: zeros unless ok, the special case, or the computed values."""
    zero = _Expr(0.0, dtype=dt)
    one = _Expr(1.0, dtype=dt)
    ok = status == STATUS_OK
    values = _make_matrix([_sel(ok, _sel(special, special_value, evals[k] * scale), zero) for k in range(3)], dt)
    vectors = None
    if cols is not None:
        vectors = _make_matrix(
            [[_sel(ok, _sel(special, one if i == k else zero, cols[k][i]), zero) for k in range(3)] for i in range(3)],
            dt,
        )
    return values, vectors, status


def _decomposed(name, operation, A, method, native):
    """``(A as a local, dtype, key, native results or None, inline body or None)`` of an eigenvalue function.

    With ``native=False`` the checks and their order are those of the inline
    form. Otherwise the native statement ``<operation>_<method>`` is inserted
    where ``native`` asks for it, and the inline form is checked and taken
    where it does not.
    """
    method = _method(name, method)
    body = _method_body(name, method) if native is False else None
    A, dt, key = _operand(name, A)
    out = None
    if native is not False:
        out = _generated_as(name, f"{operation}_{method}", dt, native, (A,))
        if out is None:
            body = _method_body(name, method)
    return A, dt, key, out, body


@_taichi_scope
def sym_eig3(A, *, method=_DEFAULT_METHOD, native=False):
    """Eigenvalues and eigenvectors of a symmetric 3x3 f32 or f64 matrix, as a ``SymEig3``.

    ``A`` must be symmetric (the result for a non-symmetric matrix is
    unspecified). ``method`` is ``"closed_form_tight"`` (default),
    ``"closed_form"``, ``"jacobi"`` or ``"hybrid"``, a Python string.
    ``"closed_form_tight"`` meets the accuracy of Jacobi on every input at
    the cost of the closed form: below its guard
    ``CLOSED_FORM_TIGHT_ISOTROPY_RTOL[dtype]`` (8 eps) on the scaled
    deviator norm it returns the mean of the diagonal, within those bounds.
    With ``"closed_form"``, near-isotropic input, with scaled deviator norm
    at or below ``CLOSED_FORM_ISOTROPY_RTOL[dtype]``, returns the mean of
    the diagonal three times with the identity basis, with eigenvalue and
    residual errors up to that tolerance times the largest absolute entry.
    The hybrid runs Jacobi where the scaled deviator norm is at or below
    ``HYBRID_JACOBI_RTOL[dtype]`` and the closed form elsewhere, per matrix at
    run time, with the accuracy of Jacobi on every input. See the module
    documentation for when to pick each method, the algorithms, the
    threshold, the guards, the status codes and the accuracy. Wrong shapes or
    dtypes raise ``TaichiTypeError`` and an unknown method
    ``TaichiSyntaxError`` when the kernel is compiled.
    """
    A, dt, key, out, body = _decomposed("sym_eig3", "sym_eig3", A, method, native)
    if out is not None:
        return SymEig3.from_tuple((out[0], out[1], out[2]), dt)
    evals, evecs, status = body(A, dt, key, True)
    return SymEig3.from_tuple((_local(evals), _local(evecs), status), dt)


@_taichi_scope
def sym_eigvals3(A, *, method=_DEFAULT_METHOD, native=False):
    """``(evals, status)`` of ``sym_eig3(A, method=method)``, without the eigenvectors.

    Same arguments, default, arithmetic and status codes as :func:`sym_eig3`;
    the eigenvalues are those of ``sym_eig3`` up to rounding differences of
    the compiled code. With either closed form, and on the closed-form branch
    of the hybrid, the vectors are still computed and then dropped, since two of
    the roots come from the plane orthogonal to the vector of the third.
    """
    A, dt, key, out, body = _decomposed("sym_eigvals3", "sym_eigvals3", A, method, native)
    if out is not None:
        return out[0], out[1]
    evals, _, status = body(A, dt, key, False)
    return _local(evals), status


@_taichi_scope
def eig3_reconstruct(r):
    """``sum_k r.evals[k] v_k v_k^T`` of a ``SymEig3`` ``r`` (``v_k`` its column ``k``), a 3x3 matrix.

    The result is exactly symmetric (the upper triangle is mirrored). A
    ``SymEig3`` with a nonzero status reconstructs to the zero matrix.
    """
    if not isinstance(r, SymEig3):
        raise _TaichiTypeError(f"ti.nw.spectral.eig3_reconstruct needs a SymEig3, got {type(r).__name__}")
    dt = r.dtype
    e, V = r.evals, r.evecs
    upper = {}
    for i in range(3):
        for j in range(i, 3):
            terms = [_at(e, k) * _at(V, i, k) * _at(V, j, k) for k in range(3)]
            upper[(i, j)] = terms[0] + terms[1] + terms[2]
    return _make_matrix([[_sym(upper, i, j) for j in range(3)] for i in range(3)], dt)


@_taichi_scope
def principal_values(A, *, method=_DEFAULT_METHOD, native=False):
    """Ascending eigenvalues of a symmetric 3x3 f32 or f64 matrix, a 3-vector (principal values).

    The eigenvalues of :func:`sym_eigvals3` with the same ``method`` (default
    ``"closed_form_tight"``), its
    status dropped: valid only for finite symmetric input. Non-finite input
    gives zeros, and so does a Jacobi run that ends with
    ``STATUS_NOT_CONVERGED``; a caller that must tell these apart uses
    ``sym_eigvals3``. Repeated roots keep their multiplicity. Errors as for
    ``sym_eig3``.
    """
    A, dt, key, out, body = _decomposed("principal_values", "sym_eigvals3", A, method, native)
    if out is not None:
        return out[0]
    evals, _, _ = body(A, dt, key, False)
    return _local(evals)


def _decomposition(name, r):
    if not isinstance(r, SymEig3):
        raise _TaichiTypeError(f"ti.nw.spectral.{name} needs a SymEig3, got {type(r).__name__}")
    return r.dtype


def _scalar(name, role, value, dt, floor=False, nonnegative=False):
    """``value`` as a scalar of ``dt``: a Python number or a Taichi scalar of ``dt``.

    With ``floor`` a Python number must be a normal positive finite number of
    ``dt`` (smallest normal to largest finite), so the floor stays positive
    after rounding to ``dt`` and when subnormals are flushed to zero. With
    ``nonnegative`` a Python number must lie in ``[0, largest finite]``.
    """
    key = _dtype_key(dt)
    if isinstance(value, bool):
        raise _TaichiTypeError(f"ti.nw.spectral.{name}: {role} must be a number or a scalar of {dt}, got {value!r}")
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError:
            number = float("inf")
        if floor and not _MIN_NORMAL[key] <= number <= _MAX_FINITE[key]:
            raise _TaichiTypeError(
                f"ti.nw.spectral.{name}: {role} must be a positive normal finite number of {dt}, got {value!r}"
            )
        if nonnegative and not 0.0 <= number <= _MAX_FINITE[key]:
            raise _TaichiTypeError(
                f"ti.nw.spectral.{name}: {role} must be a non-negative finite number of {dt}, got {value!r}"
            )
        return _Expr(number, dtype=dt)
    expr = _Expr(value)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    if shape or expr.element_type() != dt:
        raise _TaichiTypeError(
            f"ti.nw.spectral.{name}: {role} must be a scalar of {dt}, got shape {shape} of {expr.element_type()}"
        )
    return _local(expr)


_NATIVE_NOTE = """

    ``native=True`` inserts one native statement with the same arithmetic in
    the same order instead of the straight-line code, on the x64, arm64 and
    CUDA backends only and not in differentiated kernels; ``native="auto"``
    takes the form the route table names for the backend. Without
    ``fast_math`` the two forms return the same bits; in f32 on CUDA, as with
    ``fast_math``, they agree to rounding, and where roots are close the
    vectors may be another basis."""


def _with_native_note(function):
    if function.__doc__ is not None:
        function.__doc__ = function.__doc__.rstrip() + _NATIVE_NOTE
    return function


def _with_native_note_of_newton(function):
    if function.__doc__ is not None:
        function.__doc__ = (
            function.__doc__.rstrip()
            + _NATIVE_NOTE
            + """ The
    native statement exists for the default ``method="jacobi"`` and
    for ``method="newton"``. With ``"qdwh"``, ``native=True`` raises
    ``TaichiSyntaxError`` and ``"auto"`` is the inline form. It evaluates
    every ``select`` of the method on both sides, and under ``fast_math`` the
    statuses of the two forms can differ where a tested value is within
    rounding of its test (a singular matrix)."""
        )
    return function


def _with_native_note_of_a_maximum(function):
    """The note, for a function that takes the larger of an eigenvalue and zero."""
    if function.__doc__ is not None:
        function.__doc__ = (
            function.__doc__.rstrip()
            + _NATIVE_NOTE
            + " An eigenvalue\n    that is a negative zero is the exception: the larger of two zeros of\n"
            "    opposite sign has either sign, so entries that are zero in both forms\n    may differ in sign."
        )
    return function


# The eigenvalue functions are defined above the note.
for _function in (sym_eig3, sym_eigvals3, principal_values):
    if _function.__doc__ is not None:
        _function.__doc__ = _function.__doc__.rstrip() + _NATIVE_NOTE
del _function


def _generated_as(public, name, dt, native, operands):
    # The results of the generated native body ``name`` of the function ``public`` where
    # ``native`` asks for it, else None.
    public = "ti.nw.spectral." + public
    if not _native.use_native(name, dt, native, public):
        return None
    return _native.insert(name, operands, public)


def _generated_polar(public, method, dt, native, operands):
    if method == "jacobi":
        return _generated_as(public, f"{public}_jacobi", dt, native, operands)
    # The Newton method has a generated native body. The dynamically weighted Halley iteration
    # has none: it takes a different number of steps in f32 and f64 and chooses the form of
    # each step at run time, so ``native=True`` is refused there and ``"auto"`` stays inline.
    if method != "newton":
        if native is True:
            choices = "'newton' or 'jacobi'"
            raise _TaichiSyntaxError(
                f"ti.nw.spectral.{public}: native=True is available for method={choices} only, got {method!r}"
            )
        if isinstance(native, str) and native == "auto":
            return None
        _native.use_native(f"{public}_newton", dt, native, "ti.nw.spectral." + public)
        return None
    return _generated_as(public, f"{public}_newton", dt, native, operands)


def _generated(name, dt, native, operands):
    return _generated_as(name, name, dt, native, operands)


def _generated_of(name, r, dt, native, *scalars):
    # The one result of the generated body of a function of a decomposition and scalars.
    out = _generated(name, dt, native, (r.evals, r.evecs, r.status, *scalars))
    return None if out is None else out[0]


def _apply(r, dt, fs):
    """``sum_k fs[k] v_k v_k^T`` (exactly symmetric), all zero unless ``r.status`` is ``STATUS_OK``."""
    V = r.evecs
    ok = r.status == STATUS_OK
    zero = _c(dt, 0.0)
    fs = [_local(f) for f in fs]
    upper = {}
    for i in range(3):
        for j in range(i, 3):
            terms = [fs[k] * _at(V, i, k) * _at(V, j, k) for k in range(3)]
            upper[(i, j)] = _local(_sel(ok, terms[0] + terms[1] + terms[2], zero))
    return _make_matrix([[_sym(upper, i, j) for j in range(3)] for i in range(3)], dt)


def _evals(r):
    e = r.evals
    return [_at(e, k) for k in range(3)]


@_taichi_scope
def eig3_apply(r, f0, f1, f2):
    """``sum_k f_k v_k v_k^T`` for a ``SymEig3`` ``r`` (``v_k`` its column ``k``), a symmetric 3x3 matrix.

    ``f0``, ``f1``, ``f2`` belong to ``r.evals[0]``, ``[1]``, ``[2]``; each is
    a Python number or a Taichi scalar of ``r.dtype``. The result is exactly
    symmetric (the upper triangle is mirrored). With ``f_k = f(evals[k])`` for
    one scalar function ``f`` it is the spectral function ``f(A)``: then it
    does not depend on the signs of the vectors nor on the basis inside a
    cluster of equal roots, and roots that differ only by rounding give a
    result continuous in ``A``, so the basis inside a near-cluster does not
    matter beyond rounding. For values that differ inside a cluster the
    result depends on that basis. Needs ``r.status == STATUS_OK`` (checked by
    the caller); otherwise the result is zero.
    """
    dt = _decomposition("eig3_apply", r)
    fs = [_scalar("eig3_apply", f"f{k}", f, dt) for k, f in enumerate((f0, f1, f2))]
    return _apply(r, dt, fs)


@_taichi_scope
@_with_native_note
def spd_log(r, floor, *, native=False):
    """Matrix logarithm ``sum_k log(max(evals[k], floor)) v_k v_k^T`` of a ``SymEig3`` ``r``, a symmetric 3x3 matrix.

    Domain: symmetric positive definite ``A`` with roots above ``floor``. An
    eigenvalue at or below ``floor`` contributes ``log(floor)`` on its
    eigenspace, so the result is finite also for a semidefinite or indefinite
    ``A``. ``floor`` is a Python number, a normal positive finite number of
    ``r.dtype`` (``TaichiTypeError`` otherwise), or a Taichi scalar of
    ``r.dtype``, which must be positive (not checked; a non-positive value
    gives a non-finite or unspecified result). Independent of the vector
    signs and of the basis inside a cluster of equal roots; roots that differ
    only by rounding give a result continuous in ``A``, so the basis inside a
    near-cluster does not matter beyond rounding. Needs
    ``r.status == STATUS_OK``; otherwise the result is zero.
    """
    dt = _decomposition("spd_log", r)
    fl = _scalar("spd_log", "floor", floor, dt, floor=True)
    out = _generated_of("spd_log", r, dt, native, fl)
    if out is not None:
        return out
    return _apply(r, dt, [_ops.log(_ops.max(e, fl)) for e in _evals(r)])


@_taichi_scope
@_with_native_note
def sym_exp(r, *, native=False):
    """Matrix exponential ``sum_k exp(evals[k]) v_k v_k^T`` of a ``SymEig3`` ``r``, a symmetric 3x3 matrix.

    Domain: every symmetric ``A``. Overflow follows the dtype: an eigenvalue
    whose exponential exceeds the largest finite number gives infinite
    entries (and NaN where an infinity meets a zero vector component).
    Independent of the vector signs and of the basis inside a cluster of
    equal roots; roots that differ only by rounding give a result continuous
    in ``A``, so the basis inside a near-cluster does not matter beyond
    rounding. Needs ``r.status == STATUS_OK``; otherwise the result is zero.
    """
    dt = _decomposition("sym_exp", r)
    out = _generated_of("sym_exp", r, dt, native)
    if out is not None:
        return out
    return _apply(r, dt, [_ops.exp(e) for e in _evals(r)])


@_taichi_scope
def sym_sqrt(r):
    """Positive semidefinite square root ``sum_k sqrt(max(evals[k], 0)) v_k v_k^T`` of a ``SymEig3`` ``r``.

    A symmetric 3x3 matrix. Domain: symmetric positive semidefinite ``A``. An
    eigenvalue that is negative by rounding is treated as zero; for a
    genuinely indefinite ``A``, which is outside the domain, the result is the
    square root of the positive part of ``A``, not a square root of ``A``.
    Independent of the vector signs and of the basis inside a cluster of
    equal roots; roots that differ only by rounding give a result continuous
    in ``A``, so the basis inside a near-cluster does not matter beyond
    rounding. Needs ``r.status == STATUS_OK``; otherwise the result is zero.
    """
    dt = _decomposition("sym_sqrt", r)
    zero = _c(dt, 0.0)
    return _apply(r, dt, [_ops.sqrt(_ops.max(e, zero)) for e in _evals(r)])


@_taichi_scope
@_with_native_note
def sym_invsqrt(r, floor, *, native=False):
    """Inverse square root ``sum_k (1 / sqrt(max(evals[k], floor))) v_k v_k^T`` of a ``SymEig3`` ``r``.

    A symmetric 3x3 matrix. Domain: symmetric positive definite ``A`` with
    roots above ``floor``; an eigenvalue at or below ``floor`` contributes
    ``1 / sqrt(floor)`` on its eigenspace (the regularised inverse square
    root). ``floor`` as for :func:`spd_log`: a Python number that is a normal
    positive finite number of ``r.dtype``, or a Taichi scalar of ``r.dtype``
    that must be positive (not checked). Independent of the vector signs and
    of the basis inside a cluster of equal roots; roots that differ only by
    rounding give a result continuous in ``A``, so the basis inside a
    near-cluster does not matter beyond rounding. Needs
    ``r.status == STATUS_OK``; otherwise the result is zero.
    """
    dt = _decomposition("sym_invsqrt", r)
    fl = _scalar("sym_invsqrt", "floor", floor, dt, floor=True)
    out = _generated_of("sym_invsqrt", r, dt, native, fl)
    if out is not None:
        return out
    one = _c(dt, 1.0)
    return _apply(r, dt, [one / _ops.sqrt(_ops.max(e, fl)) for e in _evals(r)])


@_taichi_scope
def spectral_energies(r, lam, mu):
    """``(psi_pos, psi_neg)``: the tension-compression split of the isotropic elastic energy by principal strains.

    ``r`` is the ``SymEig3`` of a symmetric strain; only ``r.evals`` (the
    principal strains ``e_k``) is read. With ``tr = e_0 + e_1 + e_2``,
    ``<x>_+ = max(x, 0)`` and ``<x>_- = min(x, 0)``::

        psi_pos = 0.5 lam <tr>_+**2 + mu sum_k <e_k>_+**2
        psi_neg = 0.5 lam <tr>_-**2 + mu sum_k <e_k>_-**2

    Their sum is the isotropic energy ``0.5 lam tr**2 + mu sum_k e_k**2``.
    ``lam`` and ``mu`` (Lame constants) are Python numbers or Taichi scalars
    of ``r.dtype``; their sign is not checked. Repeated roots count with
    their multiplicity and a zero root contributes zero to both. Needs
    ``r.status == STATUS_OK``; otherwise both values are zero.
    """
    dt = _decomposition("spectral_energies", r)
    lam = _scalar("spectral_energies", "lam", lam, dt)
    mu = _scalar("spectral_energies", "mu", mu, dt)
    zero = _c(dt, 0.0)
    half = _c(dt, 0.5)
    e = [_local(v) for v in _evals(r)]
    tr = _local(e[0] + e[1] + e[2])
    tr_pos = _ops.max(tr, zero)
    tr_neg = _ops.min(tr, zero)
    pos = [_ops.max(v, zero) for v in e]
    neg = [_ops.min(v, zero) for v in e]
    psi_pos = half * lam * tr_pos * tr_pos + mu * (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2])
    psi_neg = half * lam * tr_neg * tr_neg + mu * (neg[0] * neg[0] + neg[1] * neg[1] + neg[2] * neg[2])
    ok = r.status == STATUS_OK
    return _local(_sel(ok, psi_pos, zero)), _local(_sel(ok, psi_neg, zero))


@_taichi_scope
@_with_native_note_of_a_maximum
def positive_part(r, *, native=False):
    """Positive part ``sum_k max(evals[k], 0) v_k v_k^T`` of a ``SymEig3`` ``r``, a symmetric 3x3 matrix.

    Domain: every symmetric ``A``. Independent of the vector signs and of the
    basis inside a cluster of equal roots; roots that differ only by
    rounding give a result continuous in ``A``. Needs
    ``r.status == STATUS_OK``; otherwise the result is zero.
    """
    dt = _decomposition("positive_part", r)
    out = _generated_of("positive_part", r, dt, native)
    if out is not None:
        return out
    zero = _c(dt, 0.0)
    return _apply(r, dt, [_ops.max(e, zero) for e in _evals(r)])


def _matrix3(name, role, value, dt):
    """``value`` copied into a fresh local: a 3x3 matrix of ``dt``; TaichiTypeError otherwise."""
    expr = _Expr(value)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    if shape != (3, 3) or expr.element_type() != dt:
        raise _TaichiTypeError(
            f"ti.nw.spectral.{name}: {role} must be a (3, 3) matrix of {dt}, got shape {shape} of {expr.element_type()}"
        )
    return _local(expr)


def _divided_differences(dt, x, fs, ds, near_value, rtol, unit_scale=False):
    """Upper triangle ``{(i, j): g_ij}`` of the divided differences of ``fs`` at the roots ``x``.

    ``g_ii = ds[i]``. For ``i < j``: the secant ``(fs[i] - fs[j]) / (x[i] - x[j])``,
    or ``near_value(i, j, mid)`` with ``mid`` the midpoint of the pair when
    ``|x[i] - x[j]| <= rtol[dtype] * scale``, ``scale = max(|x[i]|, |x[j]|)``
    (and at least 1 with ``unit_scale``). An exactly equal pair always takes
    the limit form, since its gap is zero. A gap above ``2**126`` in f32 can give
    a zero secant where the backend flushes subnormals; the terms are not scaled,
    because that slowed ordinary inputs by up to 5 %. Both forms are evaluated and one
    is selected, so the secant's denominator is replaced by one on the pairs
    it does not serve, which keeps the discarded value finite.
    """
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    half = _c(dt, 0.5)
    tol = _const_of(dt, rtol)
    x = [_local(v) for v in x]
    fs = [_local(v) for v in fs]
    g = {}
    for i in range(3):
        g[(i, i)] = _local(ds[i])
        for j in range(i + 1, 3):
            gap = _local(x[i] - x[j])
            scale = _ops.max(_ops.abs(x[i]), _ops.abs(x[j]))
            if unit_scale:
                scale = _ops.max(scale, one)
            near = _ops.abs(gap) <= tol * scale
            secant = (fs[i] - fs[j]) / (gap + _sel(near, one, zero))
            # x[i] - gap / 2 rather than (x[i] + x[j]) / 2: no overflow of the
            # sum and no underflow of halved roots near the smallest normal.
            mid = _local(x[i] - half * gap)
            g[(i, j)] = _local(_sel(near, near_value(i, j, mid), secant))
    return g


def _g_matrix(dt, g):
    return _make_matrix([[_sym(g, i, j) for j in range(3)] for i in range(3)], dt)


def _evecs(r):
    # v[i][k]: component i of the eigenvector of evals[k].
    V = r.evecs
    return [[_at(V, i, k) for k in range(3)] for i in range(3)]


def _derivative_apply(r, dt, g, H):
    """``V (G o (V^T H V)) V^T = sum_{a,b} g_ab P_a H P_b`` (``o`` entrywise), zero unless ``r`` is ok.

    ``g`` maps ``(a, b)`` to ``g_ab`` for all nine pairs.
    """
    ok = r.status == STATUS_OK
    zero = _c(dt, 0.0)
    v = _evecs(r)
    h = [[_at(H, i, l) for l in range(3)] for i in range(3)]
    # HV[i][b] = sum_l H[i, l] V[l, b]
    HV = [[_local(h[i][0] * v[0][b] + h[i][1] * v[1][b] + h[i][2] * v[2][b]) for b in range(3)] for i in range(3)]
    # T[a][b] = g_ab (V^T H V)[a, b]
    T = [
        [_local(g[(a, b)] * (v[0][a] * HV[0][b] + v[1][a] * HV[1][b] + v[2][a] * HV[2][b])) for b in range(3)]
        for a in range(3)
    ]
    # TV[a][j] = (T V^T)[a, j]
    TV = [[_local(T[a][0] * v[j][0] + T[a][1] * v[j][1] + T[a][2] * v[j][2]) for j in range(3)] for a in range(3)]
    rows = [
        [_sel(ok, v[i][0] * TV[0][j] + v[i][1] * TV[1][j] + v[i][2] * TV[2][j], zero) for j in range(3)]
        for i in range(3)
    ]
    return _make_matrix(rows, dt)


def _derivative_full(r, dt, g):
    """9x9 ``M[3i + j, 3k + l] = sum_{a,b} g_ab (v_a)_i (v_b)_j (v_a)_k (v_b)_l``, zero unless ``r`` is ok.

    With ``W_ab[3i + j] = (v_a)_i (v_b)_j`` the entry is
    ``sum_{a,b} g_ab W_ab[p] W_ab[q]``, symmetric in ``(p, q)`` whatever ``g``
    is: the upper triangle is computed and mirrored.
    """
    ok = r.status == STATUS_OK
    zero = _c(dt, 0.0)
    v = _evecs(r)
    pairs = [(a, b) for a in range(3) for b in range(3)]
    W = {ab: [_local(v[i][ab[0]] * v[j][ab[1]]) for i in range(3) for j in range(3)] for ab in pairs}
    GW = {ab: [_local(g[ab] * w) for w in W[ab]] for ab in pairs}
    upper = {}
    for p in range(9):
        for q in range(p, 9):
            total = GW[pairs[0]][p] * W[pairs[0]][q]
            for ab in pairs[1:]:
                total = total + GW[ab][p] * W[ab][q]
            upper[(p, q)] = _local(_sel(ok, total, zero))
    return _make_matrix([[upper[(min(p, q), max(p, q))] for q in range(9)] for p in range(9)], dt)


def _all_pairs(g):
    # The nine (a, b) of an upper-triangle dict.
    return {(a, b): _sym(g, a, b) for a in range(3) for b in range(3)}


def _matrix_pairs(G):
    return {(a, b): _local(_at(G, a, b)) for a in range(3) for b in range(3)}


@_taichi_scope
def eig3_divided_differences(r, f0, f1, f2, d0, d1, d2):
    """Divided differences ``g`` (symmetric 3x3) of a scalar function at the roots of a ``SymEig3`` ``r``.

    ``f_k`` and ``d_k`` are the value and the derivative of ``f`` at
    ``r.evals[k]``, each a Python number or a Taichi scalar of ``r.dtype``.
    ``g_kk = d_k``; for ``i != j``, ``g_ij = (f_i - f_j) / (a_i - a_j)``, except
    when ``|a_i - a_j| <= DIVIDED_DIFFERENCE_NEAR_RTOL[dtype] * max(|a_i|, |a_j|)``,
    where the secant would cancel: then ``g_ij = (d_i + d_j) / 2``, the limit
    of the divided difference to an error of order ``near_rtol**2`` (``f'``
    at the midpoint is not available from the arguments). With ``g`` from one
    function ``f``, ``eig3_derivative_apply(r, g, H)`` is the derivative of
    ``f(A)`` in the direction ``H``; equal roots get equal ``g`` entries, so
    the result does not depend on the basis inside a cluster. Accuracy and
    threshold: see the module documentation. A function that is not
    continuously differentiable at a root (a kink) needs its own rule there
    (see ``positive_part_tangent_full``). Needs ``r.status == STATUS_OK``;
    otherwise the result is zero.
    """
    dt = _decomposition("eig3_divided_differences", r)
    fs = [_scalar("eig3_divided_differences", f"f{k}", f, dt) for k, f in enumerate((f0, f1, f2))]
    ds = [_scalar("eig3_divided_differences", f"d{k}", d, dt) for k, d in enumerate((d0, d1, d2))]
    half = _c(dt, 0.5)
    zero = _c(dt, 0.0)
    g = _divided_differences(
        dt, _evals(r), fs, ds, lambda i, j, mid: half * (ds[i] + ds[j]), DIVIDED_DIFFERENCE_NEAR_RTOL
    )
    ok = r.status == STATUS_OK
    g = {ij: _local(_sel(ok, value, zero)) for ij, value in g.items()}
    return _g_matrix(dt, g)


@_taichi_scope
@_with_native_note
def eig3_derivative_apply(r, g, H, *, native=False):
    """``sum_{i,j} g_ij P_i H P_j`` for a ``SymEig3`` ``r`` (``P_i = v_i v_i^T``), a 3x3 matrix.

    ``g`` is a 3x3 matrix of ``r.dtype``, normally from
    :func:`eig3_divided_differences`; ``H`` a 3x3 matrix of ``r.dtype``. For
    symmetric ``H`` and the ``g`` of a function ``f`` this is the directional
    derivative ``DF(A)[H]`` of ``F(A) = f(A)``, symmetric to rounding.
    Symmetric ``H`` is the contract; for a general ``H`` the same formula is
    evaluated, ``V (G o (V^T H V)) V^T`` with ``o`` the entrywise product,
    which is generally not symmetric. Needs ``r.status == STATUS_OK``;
    otherwise the result is zero.
    """
    dt = _decomposition("eig3_derivative_apply", r)
    G = _matrix3("eig3_derivative_apply", "g", g, dt)
    H = _matrix3("eig3_derivative_apply", "H", H, dt)
    out = _generated_of("eig3_derivative_apply", r, dt, native, G, H)
    if out is not None:
        return out
    return _derivative_apply(r, dt, _matrix_pairs(G), H)


@_taichi_scope
@_with_native_note
def eig3_derivative_full(r, g, *, native=False):
    """The derivative operator ``D[i,j,k,l] = sum_{a,b} g_ab (v_a)_i (v_b)_j (v_a)_k (v_b)_l`` as a ``T4``.

    A 9x9 matrix ``M[3i + j, 3k + l] = D[i, j, k, l]``, the storage of
    ``ti.nw.tensors.T4``; ``g`` is a 3x3 matrix of ``r.dtype``, normally from
    :func:`eig3_divided_differences`. ``tensors.tensor4_apply(M, H)`` equals
    ``eig3_derivative_apply(r, g, H)`` for every 3x3 ``H``: on symmetric
    ``H`` it is the derivative, on a skew ``H`` it is generally not zero.
    This is the full, unsymmetrised operator; it has the major symmetry
    ``D[i,j,k,l] = D[k,l,i,j]`` exactly (the upper triangle is mirrored) but
    not the minor symmetries. The projection onto symmetric tensors is a
    different interface (``ti.nw.tensors.t4_minor_projection_to_mandel``,
    ``sym_projector_t4``) and is not applied here. Needs
    ``r.status == STATUS_OK``; otherwise the result is zero.
    """
    dt = _decomposition("eig3_derivative_full", r)
    G = _matrix3("eig3_derivative_full", "g", g, dt)
    out = _generated_of("eig3_derivative_full", r, dt, native, G)
    if out is not None:
        return out
    return _derivative_full(r, dt, _matrix_pairs(G))


def _floored_roots(r, fl):
    return [_local(_ops.max(e, fl)) for e in _evals(r)]


def _dlog_g(r, dt, fl):
    one = _c(dt, 1.0)
    x = _floored_roots(r, fl)
    fs = [_ops.log(v) for v in x]
    ds = [one / v for v in x]
    g = _divided_differences(dt, x, fs, ds, lambda i, j, mid: one / mid, DIVIDED_DIFFERENCE_NEAR_RTOL)
    return _all_pairs(g)


def _dexp_g(r, dt):
    x = [_local(e) for e in _evals(r)]
    fs = [_local(_ops.exp(v)) for v in x]
    g = _divided_differences(
        dt, x, fs, fs, lambda i, j, mid: _ops.exp(mid), DIVIDED_DIFFERENCE_NEAR_RTOL, unit_scale=True
    )
    return _all_pairs(g)


def _dsqrt_g(r, dt, fl):
    half = _c(dt, 0.5)
    x = _floored_roots(r, fl)
    fs = [_local(_ops.sqrt(v)) for v in x]
    ds = [half / s for s in fs]
    g = _divided_differences(dt, x, fs, ds, lambda i, j, mid: half / _ops.sqrt(mid), DIVIDED_DIFFERENCE_NEAR_RTOL)
    return _all_pairs(g)


def _positive_g(r, dt):
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    x = [_local(e) for e in _evals(r)]
    fs = [_ops.max(v, zero) for v in x]
    ds = [_sel(v > zero, one, zero) for v in x]
    g = _divided_differences(dt, x, fs, ds, lambda i, j, mid: _sel(mid > zero, one, zero), POSITIVE_PART_EQUAL_RTOL)
    return _all_pairs(g)


_DLOG_DOC = """

    ``f(a) = log(max(a, floor))``, ``f'(a) = 1 / max(a, floor)``: the divided
    differences are those of ``log`` at the roots raised to ``floor``,
    ``x_k = max(evals[k], floor)``, with ``1 / mid`` at the midpoint of a pair
    closer than ``DIVIDED_DIFFERENCE_NEAR_RTOL`` (see the module
    documentation for the threshold and the accuracy). Domain of an exact
    derivative of :func:`spd_log`: symmetric positive definite ``A`` with
    every root above ``floor``. Below the floor ``spd_log`` is constant on
    that eigenspace, so its true derivative there is zero; this operation
    instead continues ``1 / floor`` (the regularised tangent), so inputs with
    a root below the floor are outside the contract of an exact derivative.
    ``floor`` as for :func:`spd_log`. Needs ``r.status == STATUS_OK``;
    otherwise the result is zero."""


@_taichi_scope
def dlog_apply(r, H, floor, *, native=False):
    dt = _decomposition("dlog_apply", r)
    H = _matrix3("dlog_apply", "H", H, dt)
    fl = _scalar("dlog_apply", "floor", floor, dt, floor=True)
    out = _generated_of("dlog_apply", r, dt, native, H, fl)
    if out is not None:
        return out
    return _derivative_apply(r, dt, _dlog_g(r, dt, fl), H)


@_taichi_scope
def dlog_full(r, floor, *, native=False):
    dt = _decomposition("dlog_full", r)
    fl = _scalar("dlog_full", "floor", floor, dt, floor=True)
    out = _generated_of("dlog_full", r, dt, native, fl)
    if out is not None:
        return out
    return _derivative_full(r, dt, _dlog_g(r, dt, fl))


dlog_apply.__doc__ = (
    """Derivative of :func:`spd_log` of a ``SymEig3`` ``r`` in the direction ``H`` (3x3 of ``r.dtype``), 3x3.

    ``eig3_derivative_apply`` with the divided differences below."""
    + _DLOG_DOC
    + _NATIVE_NOTE
)
dlog_full.__doc__ = (
    """Derivative of :func:`spd_log` of a ``SymEig3`` ``r`` as a ``T4`` (9x9, see :func:`eig3_derivative_full`).

    ``eig3_derivative_full`` with the divided differences below."""
    + _DLOG_DOC
    + _NATIVE_NOTE
)

_DEXP_DOC = """

    ``f = f' = exp``, with ``exp`` at the midpoint of a pair closer than
    ``DIVIDED_DIFFERENCE_NEAR_RTOL`` times ``max(|a_i|, |a_j|, 1)`` (the
    scale is at least one: see the module documentation for why and for the
    accuracy). Domain: every symmetric ``A`` whose exponential is finite; an
    overflowing ``exp`` gives non-finite entries. Needs
    ``r.status == STATUS_OK``; otherwise the result is zero."""


@_taichi_scope
def dexp_apply(r, H, *, native=False):
    dt = _decomposition("dexp_apply", r)
    H = _matrix3("dexp_apply", "H", H, dt)
    out = _generated_of("dexp_apply", r, dt, native, H)
    if out is not None:
        return out
    return _derivative_apply(r, dt, _dexp_g(r, dt), H)


@_taichi_scope
def dexp_full(r, *, native=False):
    dt = _decomposition("dexp_full", r)
    out = _generated_of("dexp_full", r, dt, native)
    if out is not None:
        return out
    return _derivative_full(r, dt, _dexp_g(r, dt))


dexp_apply.__doc__ = (
    """Derivative of :func:`sym_exp` of a ``SymEig3`` ``r`` in the direction ``H`` (3x3 of ``r.dtype``), 3x3.

    ``eig3_derivative_apply`` with the divided differences below."""
    + _DEXP_DOC
    + _NATIVE_NOTE
)
dexp_full.__doc__ = (
    """Derivative of :func:`sym_exp` of a ``SymEig3`` ``r`` as a ``T4`` (9x9, see :func:`eig3_derivative_full`).

    ``eig3_derivative_full`` with the divided differences below."""
    + _DEXP_DOC
    + _NATIVE_NOTE
)

_DSQRT_DOC = """

    ``f(a) = sqrt(max(a, floor))``, ``f'(a) = 0.5 / sqrt(max(a, floor))``:
    the divided differences of ``sqrt`` at ``x_k = max(evals[k], floor)``,
    with ``0.5 / sqrt(mid)`` at the midpoint of a pair closer than
    ``DIVIDED_DIFFERENCE_NEAR_RTOL`` (see the module documentation). ``floor``
    is positive, as for :func:`spd_log`; the derivative of ``sqrt`` is
    unbounded at zero, and the floor bounds it by ``0.5 / sqrt(floor)``.
    Domain of an exact derivative: symmetric positive definite ``A`` with
    every root above ``floor``, where ``max(a, floor) = a`` and the result is
    the derivative of :func:`sym_sqrt`; below the floor the operation
    continues ``0.5 / sqrt(floor)``, which is not the derivative of either
    function there. Needs ``r.status == STATUS_OK``; otherwise the result is
    zero."""


@_taichi_scope
def dsqrt_apply(r, H, floor, *, native=False):
    dt = _decomposition("dsqrt_apply", r)
    H = _matrix3("dsqrt_apply", "H", H, dt)
    fl = _scalar("dsqrt_apply", "floor", floor, dt, floor=True)
    out = _generated_of("dsqrt_apply", r, dt, native, H, fl)
    if out is not None:
        return out
    return _derivative_apply(r, dt, _dsqrt_g(r, dt, fl), H)


@_taichi_scope
def dsqrt_full(r, floor, *, native=False):
    dt = _decomposition("dsqrt_full", r)
    fl = _scalar("dsqrt_full", "floor", floor, dt, floor=True)
    out = _generated_of("dsqrt_full", r, dt, native, fl)
    if out is not None:
        return out
    return _derivative_full(r, dt, _dsqrt_g(r, dt, fl))


dsqrt_apply.__doc__ = (
    """Derivative of the square root of a ``SymEig3`` ``r`` in the direction ``H`` (3x3 of ``r.dtype``), 3x3.

    ``eig3_derivative_apply`` with the divided differences below."""
    + _DSQRT_DOC
    + _NATIVE_NOTE
)
dsqrt_full.__doc__ = (
    """Derivative of the square root of a ``SymEig3`` ``r`` as a ``T4`` (9x9, see :func:`eig3_derivative_full`).

    ``eig3_derivative_full`` with the divided differences below."""
    + _DSQRT_DOC
    + _NATIVE_NOTE
)

_POSITIVE_DOC = """

    Divided differences of ``f(a) = max(a, 0)``, with ``f'(a) = 1`` for
    ``a > 0`` and ``0`` for ``a <= 0``. A pair is treated as equal when
    ``|a_i - a_j| <= POSITIVE_PART_EQUAL_RTOL[dtype] * max(|a_i|, |a_j|)``
    (relative, with no absolute floor; f64 ``1e-8``, the value of an existing
    spectral damage model; f32 ``2**-20``, this module's choice), and then
    takes the coefficient 1 if its midpoint is positive, 0 if it is negative
    or exactly zero; other pairs take the secant
    ``(max(a_i, 0) - max(a_j, 0)) / (a_i - a_j)``. The threshold decides the
    branch but changes no coefficient beyond rounding: a pair of the same
    sign gives 0 or 1 under either rule, and a pair of opposite signs, or
    with one root zero, has relative gap at least 1 and always takes the
    secant, which lies in [0, 1].

    CONTRACT AT ZERO ROOTS. ``f`` has a kink at zero. Inside a cluster of
    roots that are zero up to rounding the coefficients are NOT determined:
    computed roots such as ``-d`` and ``2 d`` with ``d`` at rounding level
    are resolved by the relative test and give the secant ``2/3``, while an
    exactly zero pair gives 0. This operation guarantees only that every
    coefficient lies in [0, 1], and that coefficients between roots separated
    by a resolved gap are the exact divided differences. Callers must not rely
    on the tangent being independent of the basis inside a zero cluster, and a
    finite-difference check must not be centred on such a state. Away from
    zero clusters the result is the derivative of :func:`positive_part`. Needs
    ``r.status == STATUS_OK``; otherwise the result is zero."""


@_taichi_scope
def positive_part_tangent_apply(r, H, *, native=False):
    dt = _decomposition("positive_part_tangent_apply", r)
    H = _matrix3("positive_part_tangent_apply", "H", H, dt)
    out = _generated_of("positive_part_tangent_apply", r, dt, native, H)
    if out is not None:
        return out
    return _derivative_apply(r, dt, _positive_g(r, dt), H)


@_taichi_scope
def positive_part_tangent_full(r, *, native=False):
    dt = _decomposition("positive_part_tangent_full", r)
    out = _generated_of("positive_part_tangent_full", r, dt, native)
    if out is not None:
        return out
    return _derivative_full(r, dt, _positive_g(r, dt))


positive_part_tangent_apply.__doc__ = (
    """Tangent of :func:`positive_part` of a ``SymEig3`` ``r`` in the direction ``H`` (3x3 of ``r.dtype``), 3x3.

    ``eig3_derivative_apply`` with the coefficients below."""
    + _POSITIVE_DOC
    + _NATIVE_NOTE
)
positive_part_tangent_full.__doc__ = (
    """Tangent of :func:`positive_part` of a ``SymEig3`` ``r`` as a ``T4`` (9x9, see :func:`eig3_derivative_full`).

    ``eig3_derivative_full`` with the coefficients below."""
    + _POSITIVE_DOC
    + _NATIVE_NOTE
)

def _scaled_jacobi_rotate(a, p, q, dt):
    """One rotation of the pair (p, q) of ``sym_eigvals3_scaled_jacobi``, in place on ``a``.

    With ``d = a_qq - a_pp`` and ``root = sqrt(d**2 + 4 a_pq**2)``, the
    tangent is ``t = 2 a_pq / (d + root)`` for ``d >= 0`` and
    ``2 a_pq / (d - root)`` for ``d < 0`` (the root of smaller magnitude);
    ``t = 0`` when ``a_pq`` or that denominator is zero. Then
    ``c = 1 / sqrt(1 + t**2)``, ``s = t c``, ``a_pp -= t a_pq``,
    ``a_qq += t a_pq``, ``a_pq = 0`` and the third row and column rotate.
    """
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    apq = a[(p, q)]
    diff = _local(a[(q, q)] - a[(p, p)])
    root = _local(_ops.sqrt(diff * diff + _c(dt, 4.0) * apq * apq))
    denom = _local(_sel(diff < zero, diff - root, diff + root))
    rotate = (apq != zero) & (denom != zero)
    t = _local(_sel(rotate, _c(dt, 2.0) * apq / _sel(rotate, denom, one), zero))
    cs = _local(one / _ops.sqrt(one + t * t))
    sn = _local(t * cs)
    t_apq = _local(t * apq)
    r = 3 - p - q
    rp, rq = (min(r, p), max(r, p)), (min(r, q), max(r, q))
    arp, arq = a[rp], a[rq]
    new_pp = _local(a[(p, p)] - t_apq)
    new_qq = _local(a[(q, q)] + t_apq)
    new_rp = _local(cs * arp - sn * arq)
    new_rq = _local(sn * arp + cs * arq)
    a[(p, p)], a[(q, q)], a[(p, q)], a[rp], a[rq] = new_pp, new_qq, zero, new_rp, new_rq


@_taichi_scope
@_with_native_note
def sym_eigvals3_scaled_jacobi(A, *, native=False):
    """``(evals, status)``: eigenvalues of a symmetric 3x3 by eight scaled cyclic Jacobi sweeps.

    A port of the eigenvalue-only solver of an existing yield-criterion
    library, generic in dtype (f32 and f64), with the same scaling, sweep
    order, rotation formula, sort and thresholds:

    1. ``scale`` is the largest absolute value of the diagonal and the upper
       triangle. If it is not positive the eigenvalues are zero.
    2. The working matrix is ``A / scale`` (a division per entry). The ported
       code reads the diagonal, ``A[0, 1]``, ``A[2, 0]`` and ``A[2, 1]`` for
       the off-diagonal entries; the result for a non-symmetric ``A`` is
       unspecified.
    3. Exactly eight sweeps of the pairs (0, 1), (0, 2), (1, 2), whatever the
       off-diagonal part after each sweep, with the rotation
       ``t = 2 a_pq / (d + sign(d) sqrt(d**2 + 4 a_pq**2))``,
       ``d = a_qq - a_pp`` (``sign(0) = +1``); a pair with ``a_pq == 0``, or a
       zero denominator, is not rotated. No eigenvectors are formed.
    4. The diagonal, sorted ascending by the compare-and-swap steps (0, 1),
       (1, 2), (0, 1), times ``scale``.

    The fixed sweep count is part of the contract: there is no convergence
    test and no ``STATUS_NOT_CONVERGED``. The purpose is a drop-in for
    criteria whose branch decisions depend on this algorithm's eigenvalue
    gaps (see :func:`eig3_min_normalized_gap`); its results may differ from
    :func:`sym_eigvals3` in the last bits. Status ``STATUS_NONFINITE`` (an
    entry of ``A`` infinite or NaN, read from its exponent bits) with zero
    eigenvalues; ``STATUS_OK`` otherwise. As in the ported code there is no
    guard for a subnormal ``scale``: on a backend that flushes subnormal
    numbers to zero such a matrix gives zeros.
    """
    A, dt, key = _operand("sym_eigvals3_scaled_jacobi", A)
    out = _generated("sym_eigvals3_scaled_jacobi", dt, native, (A,))
    if out is not None:
        return out[0], out[1]
    zero = _c(dt, 0.0)
    scale = _ops.abs(_at(A, 0, 0))
    for i, j in ((1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        scale = _ops.max(scale, _ops.abs(_at(A, i, j)))
    scale = _local(scale)
    positive = scale > zero
    divisor = _local(_sel(positive, scale, _c(dt, 1.0)))
    read = {(0, 0): (0, 0), (1, 1): (1, 1), (2, 2): (2, 2), (0, 1): (0, 1), (0, 2): (2, 0), (1, 2): (2, 1)}
    a = {ij: _local(_safe_ratio(_at(A, *src), divisor, dt)) for ij, src in read.items()}
    for _ in range(_SCALED_JACOBI_SWEEPS):
        for p, q in _PAIRS:
            _scaled_jacobi_rotate(a, p, q, dt)
    evals = [a[(0, 0)], a[(1, 1)], a[(2, 2)]]
    for i, j in ((0, 1), (1, 2), (0, 1)):
        swap = evals[i] > evals[j]
        evals[i], evals[j] = _local(_sel(swap, evals[j], evals[i])), _local(_sel(swap, evals[i], evals[j]))
    status = _nonfinite_status(A, key)
    ok = (status == STATUS_OK) & positive
    values = _make_matrix([_sel(ok, evals[k] * scale, zero) for k in range(3)], dt)
    return _local(values), status


def _vector3(name, role, value):
    """``value`` copied into a fresh local: a 3-vector of f32 or f64, its dtype and key."""
    expr = _Expr(value)
    shape = tuple(expr.get_shape()) if expr.is_tensor() else ()
    dtype = expr.element_type()
    key = _dtype_key(dtype)
    if key is None:
        raise _TaichiTypeError(f"ti.nw.spectral.{name} supports f32 and f64, got {dtype}")
    if shape != (3,):
        raise _TaichiTypeError(f"ti.nw.spectral.{name}: {role} must be a 3-vector, got shape {shape}")
    return _local(expr), dtype, key


@_taichi_scope
def eig3_min_normalized_gap(evals):
    """Smallest gap between three eigenvalues divided by the largest absolute eigenvalue, a scalar in [0, 1].

    A port of the gap rule of an existing yield-criterion library. With
    ``scale = max_k |evals[k]|``: zero when ``scale`` is not positive;
    otherwise ``g = min(|e1 - e0|, |e2 - e0|, |e2 - e1|) / scale`` clamped to
    ``[0, 1]``, and zero when ``g <= 64 eps`` (``eps`` the machine epsilon of
    the dtype, ``2**-23`` or ``2**-52``): gaps at that level are rounding of
    a repeated root, not a separation. For ascending input the smallest of
    the three gaps is the smallest adjacent gap; the order of ``evals`` does
    not matter. ``evals`` is a 3-vector of f32 or f64, usually from
    :func:`sym_eigvals3_scaled_jacobi`. NaN input is not checked: it gives
    an unspecified value, as in the ported code.
    """
    e, dt, key = _vector3("eig3_min_normalized_gap", "evals", evals)
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    x = [_local(_at(e, k)) for k in range(3)]
    scale = _local(_ops.max(_ops.abs(x[0]), _ops.max(_ops.abs(x[1]), _ops.abs(x[2]))))
    positive = scale > zero
    smallest = _ops.min(_ops.abs(x[1] - x[0]), _ops.min(_ops.abs(x[2] - x[0]), _ops.abs(x[2] - x[1])))
    gap = _local(_ops.max(zero, _ops.min(one, _safe_ratio(smallest, _sel(positive, scale, one), dt))))
    tol = _c(dt, _GAP_REPEATED_EPS * _EPS[key])
    return _local(_sel(positive, _sel(gap <= tol, zero, gap), zero))


@_taichi_scope
@_with_native_note
def skew_exp(W, *, native=False):
    """``exp(W)`` of a skew-symmetric 3x3 ``W`` by Rodrigues' formula, a 3x3 rotation.

    Only the entries above the diagonal are read: ``W`` stands for the skew
    matrix with ``W[0, 1] = w01``, ``W[0, 2] = w02``, ``W[1, 2] = w12`` and
    ``W[j, i] = -W[i, j]``. With ``t**2 = w01**2 + w02**2 + w12**2``::

        exp(W) = I + a W + b W**2,  a = sin(t) / t,  b = (1 - cos t) / t**2

    with ``W**2`` formed from the three entries: its diagonal entries are
    minus sums of two squares (``(W**2)[0, 0] = -(w01**2 + w02**2)``) and its
    off-diagonal entries products of two entries, so the diagonal of the
    result is ``1 - b`` times a sum of two squares. ``b`` is evaluated
    as ``0.5 (sin(t/2) / (t/2))**2``, the same value without the cancellation
    of ``1 - cos t``. For ``t**2`` at or below a threshold (f64 ``2**-14``,
    f32 ``2**-6``) both coefficients come from their series,
    ``a = 1 - t**2/6 + t**4/120`` and ``b = 1/2 - t**2/24 + t**4/720``,
    whose truncation is below half an epsilon there; so the result is
    accurate to rounding for every ``t``, including ``W = 0`` (the identity).
    Entries whose squares overflow the dtype, or non-finite entries, give
    non-finite output; there is no status.
    """
    W, dt, _ = _operand("skew_exp", W, "W")
    out = _generated("skew_exp", dt, native, (W,))
    if out is not None:
        return out[0]
    return _make_matrix(_rodrigues(dt, _local(_at(W, 0, 1)), _local(_at(W, 0, 2)), _local(_at(W, 1, 2))), dt)


def _rodrigues(dt, w01, w02, w12):
    """Rows of ``exp(W)`` for the skew ``W`` with entries ``w01``, ``w02``, ``w12`` above the diagonal (see skew_exp)."""
    one = _c(dt, 1.0)
    half = _c(dt, 0.5)
    s01 = _local(w01 * w01)
    s02 = _local(w02 * w02)
    s12 = _local(w12 * w12)
    t2 = _local(s01 + s02 + s12)
    small = t2 <= _const_of(dt, _SKEW_EXP_SERIES_T2)
    # The direct form is evaluated at t = 1 where the series serves, so it
    # stays finite at t = 0.
    t = _local(_ops.sqrt(_sel(small, one, t2)))
    h = _local(half * t)
    sh = _local(_ops.sin(h) / h)
    a_direct = _ops.sin(t) / t
    b_direct = half * sh * sh
    a_series = one + t2 * (_c(dt, -1.0 / 6.0) + t2 * _c(dt, 1.0 / 120.0))
    b_series = half + t2 * (_c(dt, -1.0 / 24.0) + t2 * _c(dt, 1.0 / 720.0))
    a = _local(_sel(small, a_series, a_direct))
    b = _local(_sel(small, b_series, b_direct))
    p0 = _local(b * w02 * w12)
    p1 = _local(b * w01 * w12)
    p2 = _local(b * w01 * w02)
    aw01 = _local(a * w01)
    aw02 = _local(a * w02)
    aw12 = _local(a * w12)
    rows = [
        [one - b * (s01 + s02), aw01 - p0, aw02 + p1],
        [-aw01 - p0, one - b * (s01 + s12), aw12 - p2],
        [-aw02 + p1, -aw12 - p2, one - b * (s02 + s12)],
    ]
    return rows


@_taichi_scope
@_with_native_note
def sym_expm(A, *, method=_DEFAULT_METHOD, native=False):
    """Exponential of a symmetric 3x3 f32 or f64 matrix, ``sym_exp(sym_eig3(A, method=method))``.

    A symmetric 3x3 matrix ``sum_k exp(evals[k]) v_k v_k^T`` with the
    decomposition's status dropped: valid for finite symmetric input; a
    non-finite entry (and a Jacobi run that ends with
    ``STATUS_NOT_CONVERGED``) gives the zero matrix, and a caller that must
    tell these apart uses ``sym_eig3`` and ``sym_exp``. This is the spectral
    form, exact for symmetric input; a general (non-symmetric) matrix
    exponential is a different operation. Overflow as for :func:`sym_exp`.
    ``method``, its default (``"closed_form_tight"``) and the shape, dtype
    and ``method`` errors are those of :func:`sym_eig3`.
    """
    A, dt, key, out, body = _decomposed("sym_expm", "sym_expm", A, method, native)
    if out is not None:
        return out[0]
    evals, evecs, status = body(A, dt, key, True)
    r = SymEig3.from_tuple((_local(evals), _local(evecs), status), dt)
    return _apply(r, dt, [_ops.exp(e) for e in _evals(r)])


def _scaled_entries(F, dt):
    """``(amax, f)``: the largest absolute entry of ``F`` and ``F / amax`` as nested lists (``F`` if zero)."""
    amax = _local(_max_abs9(F))
    divisor = _local(_sel(amax > _c(dt, 0.0), amax, _c(dt, 1.0)))
    return amax, [[_local(_safe_ratio(_at(F, i, j), divisor, dt)) for j in range(3)] for i in range(3)]


def _gram(dt, f):
    """``f^T f`` as a local 3x3 matrix, exactly symmetric (the upper triangle is mirrored)."""
    upper = {}
    for i in range(3):
        for j in range(i, 3):
            upper[(i, j)] = _local(f[0][i] * f[0][j] + f[1][i] * f[1][j] + f[2][i] * f[2][j])
    return _local(_make_matrix([[_sym(upper, i, j) for j in range(3)] for i in range(3)], dt))


def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _dot_list(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross_list(a, b):
    return [
        _local(a[1] * b[2] - a[2] * b[1]),
        _local(a[2] * b[0] - a[0] * b[2]),
        _local(a[0] * b[1] - a[1] * b[0]),
    ]


def _unit_perpendicular(dt, u):
    """A unit vector orthogonal to the unit vector ``u``, from its two larger components."""
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    x, y, z = u
    first = _ops.abs(x) > _ops.abs(y)
    na = _local(x * x + z * z)
    nb = _local(y * y + z * z)
    # Denominators of the branch not taken are replaced by one, so both stay finite.
    ia = _local(one / _ops.sqrt(_sel(na > zero, na, one)))
    ib = _local(one / _ops.sqrt(_sel(nb > zero, nb, one)))
    return [
        _local(_sel(first, -z * ia, zero)),
        _local(_sel(first, zero, z * ib)),
        _local(_sel(first, x * ia, -y * ib)),
    ]


def _cofactors(dt, x):
    """Cofactor matrix of the nested-list 3x3 ``x``: ``x^{-T} = cof / det``, ``det = sum_j x[0][j] cof[0][j]``.

    Delegates to :func:`taichi.nw.tensors.cofactor`, which forms the same entries in the same term order.
    """
    cof = _local(_tensors.cofactor(_make_matrix(x, dt)))
    return [[_local(_impl.subscript(None, cof, i, j)) for j in range(3)] for i in range(3)]


def _polar_newton(dt, f):
    """``(R, det_f)``: orthogonal polar factor of the nested-list 3x3 ``f`` by scaled Newton, and ``det f``.

    ``X_0 = f``; ``X_{k+1} = (g_k X_k + X_k^{-T} / g_k) / 2`` with
    ``X^{-T} = cof(X) / det X`` and, for the first
    ``POLAR_NEWTON_SCALED_ITERATIONS`` steps, the Frobenius scaling
    ``g_k = (|X_k^{-1}|_F / |X_k|_F)**(1/2)``; ``g_k = 1`` afterwards. A zero
    determinant is replaced by one so that the discarded values stay
    defined where possible; the caller tests the domain.
    """
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    half = _c(dt, 0.5)
    x = f
    det_f = None
    for k in range(POLAR_NEWTON_ITERATIONS):
        cof = _cofactors(dt, x)
        det = _local(x[0][0] * cof[0][0] + x[0][1] * cof[0][1] + x[0][2] * cof[0][2])
        if det_f is None:
            det_f = det
        inv_det = _local(one / _sel(det != zero, det, one))
        if k < POLAR_NEWTON_SCALED_ITERATIONS:
            # Summed from the first square, not from a zero: zero plus a square is that square,
            # bit for bit, since a square is never a negative zero.
            nx = _local(_sum_terms(x[i][j] * x[i][j] for i in range(3) for j in range(3)))
            nc = _local(_sum_terms(cof[i][j] * cof[i][j] for i in range(3) for j in range(3)))
            ratio = _sel(nx > zero, nc / _sel(nx > zero, nx, one), one)
            # |X^{-1}|_F / |X|_F = (|cof|_F / |X|_F) / |det|.
            g = _local(_ops.sqrt(_ops.sqrt(ratio) * _ops.abs(inv_det)))
            g = _local(_sel(g > zero, g, one))
            gi = _local(inv_det / g)
            x = [[_local(half * (g * x[i][j] + gi * cof[i][j])) for j in range(3)] for i in range(3)]
        else:
            x = [[_local(half * (x[i][j] + inv_det * cof[i][j])) for j in range(3)] for i in range(3)]
    # Refinement. The iterate is orthogonal to rounding, but each step forms
    # X^{-T} from cofactors with absolute errors of order eps (|X| = 1 after
    # prescaling), which in the directions of the small singular values is
    # an error of order eps times the condition number. That error tilts the
    # iterate by a rotation that is not the image of a perturbation of F of
    # size eps |F|, so R^T F keeps a skew part that grows with the condition
    # number (measured: about 135 eps s_max at cond 1e9, 4500 at 1e12, f64),
    # and R U = F with U = sym(R^T F) would hold only to that level. One
    # closed-form step removes it: with M = R^T F = Q S, S symmetric
    # positive definite and Q = exp(Omega) close to I, to first order
    # M - M^T = Omega S + S Omega, solved by _skew_sylvester with S = sym(M);
    # then R <- R exp(Omega) (Rodrigues). The neglected terms are of order
    # |Omega|**2, the square of the forward error of the iterate, below
    # rounding wherever that error is below sqrt(eps); what remains in the
    # skew part of R^T F is the rounding of forming M and the product, a few
    # eps |F|.
    mm = [[_local(x[0][i] * f[0][j] + x[1][i] * f[1][j] + x[2][i] * f[2][j]) for j in range(3)] for i in range(3)]
    s_up = {(i, j): _local(half * (mm[i][j] + mm[j][i])) for i in range(3) for j in range(i, 3)}
    axial = [_local(mm[2][1] - mm[1][2]), _local(mm[0][2] - mm[2][0]), _local(mm[1][0] - mm[0][1])]
    w = _skew_sylvester(dt, s_up, axial)
    # skew(w) has w01 = -w2, w02 = w1, w12 = -w0.
    q = _rodrigues(dt, _local(-w[2]), w[1], _local(-w[0]))
    q = [[_local(q[i][j]) for j in range(3)] for i in range(3)]
    x = [[_local(x[i][0] * q[0][j] + x[i][1] * q[1][j] + x[i][2] * q[2][j]) for j in range(3)] for i in range(3)]
    return x, det_f


def _polar_stretch(dt, R, f):
    """``(R^T f + f^T R) / 2`` as a local 3x3 matrix, exactly symmetric (the upper triangle is mirrored)."""
    half = _c(dt, 0.5)
    upper = {}
    for i in range(3):
        for j in range(i, 3):
            rf = R[0][i] * f[0][j] + R[1][i] * f[1][j] + R[2][i] * f[2][j]
            fr = f[0][i] * R[0][j] + f[1][i] * R[1][j] + f[2][i] * R[2][j]
            upper[(i, j)] = _local(half * (rf + fr))
    return _local(_make_matrix([[_sym(upper, i, j) for j in range(3)] for i in range(3)], dt))


def _sum_terms(terms):
    """Sum of a non-empty sequence of expressions, without a Python ``0`` start value."""
    terms = list(terms)
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def _qdwh_weights(dt, ell):
    """``(a, b, c)``: the dynamical weights of QDWH for singular values in ``[l, 1]``, ``l = ell``, ``0 < l <= 1``.

    ``d = (4 (1 - l**2) / l**4)**(1/3)``,
    ``a = sqrt(1 + d) + sqrt(8 - 4 d + 8 (2 - l**2) / (l**2 sqrt(1 + d))) / 2``,
    ``b = (a - 1)**2 / 4``, ``c = a + b - 1`` (Nakatsukasa, Bai and Gygi
    2010, section 3). At ``l = 1``: ``d = 0`` and
    ``(a, b, c) = (3, 1, 3)``, Halley's iteration.
    """
    one = _c(dt, 1.0)
    l2 = _local(ell * ell)
    d = _local(_ops.pow(_c(dt, 4.0) * (one - l2) / (l2 * l2), _c(dt, 1.0 / 3.0)))
    sd = _local(_ops.sqrt(one + d))
    root = _ops.sqrt(_c(dt, 8.0) - _c(dt, 4.0) * d + _c(dt, 8.0) * (_c(dt, 2.0) - l2) / (l2 * sd))
    a = _local(sd + _c(dt, 0.5) * root)
    b = _local(_c(dt, 0.25) * (a - one) * (a - one))
    c = _local(a + b - one)
    return a, b, c


def _qdwh_qr_update(dt, X, a, b, c):
    """QR form of a QDWH step: ``(b/c) X + (a - b/c) / sqrt(c) Q1 Q2^T`` with ``[sqrt(c) X; I] = [Q1; Q2] R``.

    The 6x3 matrix is reduced by three Householder reflections
    ``H_j = I - v_j v_j^T / (n_j (n_j + |x_j|))`` (``x`` the part of column
    ``j`` from row ``j`` down, ``n_j = |x|``, ``v_j = x + sign(x_0) n_j e_0``
    with ``sign(0) = +1``, so ``v_j^T v_j = 2 n_j (n_j + |x_0|)``), and
    ``Q = H_0 H_1 H_2 [I; 0]`` is accumulated backwards. ``R^T R = I + c X^T X``
    is at least ``I``, so every ``|r_jj| = n_j >= 1`` and no denominator
    vanishes, also for ``X = 0``. ``Q1 Q2^T = sqrt(c) X (I + c X^T X)^{-1}``
    is formed without that inverse, whose condition number reaches ``c``
    (about ``1e21`` in the first f64 step).
    """
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    sc = _local(_ops.sqrt(c))
    m = [[_local(sc * _at(X, i, j)) for j in range(3)] for i in range(3)]
    m += [[one if i == j else zero for j in range(3)] for i in range(3)]
    reflectors = []
    for j in range(3):
        x0 = m[j][j]
        norm = _local(_ops.sqrt(_sum_terms(m[r][j] * m[r][j] for r in range(j, 6))))
        v = {j: _local(_sel(x0 < zero, x0 - norm, x0 + norm))}
        for r in range(j + 1, 6):
            v[r] = m[r][j]
        inv = _local(one / (norm * (norm + _ops.abs(x0))))
        for k in range(j + 1, 3):
            g = _local(_sum_terms(v[r] * m[r][k] for r in range(j, 6)) * inv)
            for r in range(j, 6):
                m[r][k] = _local(m[r][k] - g * v[r])
        reflectors.append((v, inv))
    q = [[one if r == k else zero for k in range(3)] for r in range(6)]
    for j in (2, 1, 0):
        v, inv = reflectors[j]
        for k in range(3):
            g = _local(_sum_terms(v[r] * q[r][k] for r in range(j, 6)) * inv)
            for r in range(j, 6):
                q[r][k] = _local(q[r][k] - g * v[r])
    bc = _local(b / c)
    e = _local((a - bc) / sc)
    rows = [
        [bc * _at(X, i, j) + e * _sum_terms(q[i][k] * q[3 + j][k] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]
    return _make_matrix(rows, dt)


def _qdwh_cholesky_update(dt, X, a, b, c):
    """Cholesky form of a QDWH step: ``(b/c) X + (a - b/c) (X W^{-1}) W^{-T}`` with ``I + c X^T X = W^T W``.

    ``W`` upper triangular; ``X W^{-1}`` by forward substitution on each row,
    then ``(.) W^{-T}`` by back substitution. Used for ``c <= 100``, where
    ``I + c X^T X`` has a condition number of at most ``1 + c``; its pivots
    are at least one.
    """
    one = _c(dt, 1.0)
    x = [[_local(_at(X, i, j)) for j in range(3)] for i in range(3)]
    z = {}
    for i in range(3):
        for j in range(i, 3):
            gram = x[0][i] * x[0][j] + x[1][i] * x[1][j] + x[2][i] * x[2][j]
            z[(i, j)] = _local(c * gram + one) if i == j else _local(c * gram)
    w00 = _local(_ops.sqrt(z[(0, 0)]))
    i00 = _local(one / w00)
    w01 = _local(z[(0, 1)] * i00)
    w02 = _local(z[(0, 2)] * i00)
    w11 = _local(_ops.sqrt(z[(1, 1)] - w01 * w01))
    i11 = _local(one / w11)
    w12 = _local((z[(1, 2)] - w01 * w02) * i11)
    w22 = _local(_ops.sqrt(z[(2, 2)] - w02 * w02 - w12 * w12))
    i22 = _local(one / w22)
    bc = _local(b / c)
    e = _local(a - bc)
    rows = []
    for i in range(3):
        y0 = _local(x[i][0] * i00)
        y1 = _local((x[i][1] - y0 * w01) * i11)
        y2 = _local((x[i][2] - y0 * w02 - y1 * w12) * i22)
        t2 = _local(y2 * i22)
        t1 = _local((y1 - w12 * t2) * i11)
        t0 = _local((y0 - w01 * t1 - w02 * t2) * i00)
        rows.append([bc * x[i][0] + e * t0, bc * x[i][1] + e * t1, bc * x[i][2] + e * t2])
    return _make_matrix(rows, dt)


@_func
def _qdwh_step(X, a, b, c):
    """One QDWH step on the 3x3 ``X``: the QR form when ``c > 100``, else the Cholesky form (a run-time branch)."""
    dt = _element_type(X)
    Y = X
    if c > _c(dt, _QDWH_CHOLESKY_MAX_WEIGHT):
        Y = _qdwh_qr_update(dt, X, a, b, c)
    else:
        Y = _qdwh_cholesky_update(dt, X, a, b, c)
    return Y


def _qdwh_complete(dt, key, X):
    """Orthogonal matrix from the final QDWH iterate ``X``, completed where ``X`` is rank deficient (nested list).

    ``Z``: eigenvectors of ``X^T X`` by ``JACOBI_SWEEPS`` cyclic Jacobi sweeps
    (the product of the rotations, orthonormal to rounding whatever the
    off-diagonal part left). ``y_k = X z_k``, ordered by descending
    ``|y_k|``. ``w_0 = y_0 / |y_0|``; ``w_1`` the normalised part of ``y_1``
    orthogonal to ``w_0``; ``w_2 = +-(w_0 x w_1)`` with ``w_2 . y_2 >= 0``. A
    vector whose squared length is at or below ``1/4`` (singular value of
    ``X`` at or below ``1/2``) is completed instead: ``w_0 = e_0``, ``w_1`` a
    unit vector orthogonal to ``w_0``. ``R = sum_k w_k z_k^T``, then one
    Newton-Schulz step ``R <- R + R (I - R^T R) / 2``.

    Where ``X`` has converged (all singular values ``1`` to rounding) this is
    ``X`` itself to rounding. A singular value of ``X`` below one comes from
    a singular value of ``F`` below the floor of ``l0`` (eps of the dtype
    times ``alpha``), whose direction the iteration does not lift to one; it
    is normalised (above ``1/2``) or completed (below), and either choice
    changes ``R U`` by at most that singular value of ``F``, a backward error
    of order ``eps |F|``.
    """
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    x = [[_local(_at(X, i, j)) for j in range(3)] for i in range(3)]
    s, _, _ = _scaled(_gram(dt, x), dt, key)
    a = dict(s)
    v = [[_c(dt, 1.0 if i == k else 0.0) for k in range(3)] for i in range(3)]
    for _ in range(JACOBI_SWEEPS):
        for p, q in _PAIRS:
            _rotate(a, v, p, q, dt, key)
    z = [[v[i][k] for i in range(3)] for k in range(3)]
    y = [[_local(x[i][0] * z[k][0] + x[i][1] * z[k][1] + x[i][2] * z[k][2]) for i in range(3)] for k in range(3)]
    n = [_local(_dot_list(yk, yk)) for yk in y]
    for i, j in ((0, 1), (1, 2), (0, 1)):
        swap = n[i] < n[j]
        n[i], n[j] = _local(_sel(swap, n[j], n[i])), _local(_sel(swap, n[i], n[j]))
        for col in range(3):
            yi, yj = y[i][col], y[j][col]
            y[i][col], y[j][col] = _local(_sel(swap, yj, yi)), _local(_sel(swap, yi, yj))
            zi, zj = z[i][col], z[j][col]
            z[i][col], z[j][col] = _local(_sel(swap, zj, zi)), _local(_sel(swap, zi, zj))
    small = _c(dt, _QDWH_COMPLETE_BELOW)
    big0 = n[0] > small
    inv0 = _local(one / _ops.sqrt(_sel(big0, n[0], one)))
    e0 = [one, zero, zero]
    w0 = [_local(_sel(big0, y[0][i] * inv0, e0[i])) for i in range(3)]
    d1 = _local(_dot_list(w0, y[1]))
    r1 = [_local(y[1][i] - d1 * w0[i]) for i in range(3)]
    m1 = _local(_dot_list(r1, r1))
    big1 = m1 > small
    inv1 = _local(one / _ops.sqrt(_sel(big1, m1, one)))
    perp = _unit_perpendicular(dt, w0)
    w1 = [_local(_sel(big1, r1[i] * inv1, perp[i])) for i in range(3)]
    cross = _cross_list(w0, w1)
    negative = _dot_list(cross, y[2]) < zero
    w2 = [_local(_sel(negative, -cross[i], cross[i])) for i in range(3)]
    w = (w0, w1, w2)
    r = [[_local(w[0][i] * z[0][j] + w[1][i] * z[1][j] + w[2][i] * z[2][j]) for j in range(3)] for i in range(3)]
    # One Newton-Schulz step, R <- R + R (I - R^T R) / 2 (= 1.5 R - 0.5 R R^T R).
    # Z is a product of 3 JACOBI_SWEEPS rotations whose angles are not small
    # here: X^T X is the identity to rounding, so each angle comes from
    # rounding-level entries, and each rotation adds about one eps to the
    # orthogonality error of Z (measured up to about 18 eps for R). The step
    # maps an error delta to about 1.5 delta**2 plus the rounding of the
    # correction; written as R plus a small correction, that rounding is a
    # few eps.
    half = _c(dt, 0.5)
    e = {}
    for i in range(3):
        for j in range(i, 3):
            rtr = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j]
            e[(i, j)] = _local((one - rtr) if i == j else -rtr)
    return [
        [_local(r[i][j] + half * (r[i][0] * _sym(e, 0, j) + r[i][1] * _sym(e, 1, j) + r[i][2] * _sym(e, 2, j))) for j in range(3)]
        for i in range(3)
    ]


def _polar_qdwh(dt, key, f):
    """Orthogonal polar factor of the nested-list 3x3 ``f`` (``max |f_ij| <= 1``) by QDWH, as a nested list.

    ``alpha = |f|_F >= |f|_2``; ``X_0 = f / alpha``; ``l_0 = |det X_0| / |cof X_0|_F``
    raised to ``eps`` and capped at one; ``POLAR_QDWH_ITERATIONS[dtype]``
    steps of :func:`_qdwh_step` with the weights of ``l_k``, then
    ``l_{k+1} = l_k (a + b l_k**2) / (1 + c l_k**2)``; then
    :func:`_qdwh_complete`. See :func:`polar3`.
    """
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    alpha = _local(_ops.sqrt(_sum_terms(f[i][j] * f[i][j] for i in range(3) for j in range(3))))
    inv_alpha = _local(one / _sel(alpha > zero, alpha, one))
    x = [[_local(f[i][j] * inv_alpha) for j in range(3)] for i in range(3)]
    cof = _cofactors(dt, x)
    det = _local(x[0][0] * cof[0][0] + x[0][1] * cof[0][1] + x[0][2] * cof[0][2])
    ncof = _local(_ops.sqrt(_sum_terms(cof[i][j] * cof[i][j] for i in range(3) for j in range(3))))
    ell = _local(_ops.abs(det) / _sel(ncof > zero, ncof, one))
    ell = _local(_ops.min(one, _ops.max(_c(dt, _EPS[key]), ell)))
    X = _local(_make_matrix(x, dt))
    for _ in range(POLAR_QDWH_ITERATIONS[key]):
        a, b, c = _qdwh_weights(dt, ell)
        X = _local(_qdwh_step(X, a, b, c))
        l2 = _local(ell * ell)
        ell = _local(_ops.min(one, ell * (a + b * l2) / (one + c * l2)))
    return _qdwh_complete(dt, key, X)


@_taichi_scope
@_with_native_note_of_newton
def polar3(F, *, method=_DEFAULT_POLAR_METHOD, native=False):
    """``(R, U, status)``: right polar decomposition ``F = R U`` of a 3x3 f32 or f64 ``F``.

    ``method`` is a Python string fixed when the kernel is compiled:
    ``"jacobi"`` (the default) and ``"newton"`` require ``det F > 0`` and
    reject near-singular inputs as described below. ``"qdwh"`` accepts every
    finite ``F``. Other values raise ``TaichiSyntaxError``. All three use
    ``Fs = F / amax``, where ``amax`` is the largest absolute entry.

    ``method="jacobi"`` uses the one-sided SVD of ``Fs = L diag(s) V^T``.
    It returns ``R = L V^T`` and the mirrored upper triangle of
    ``amax V diag(s) V^T``. Nonfinite input gives ``STATUS_NONFINITE``.
    A nonpositive determinant of R or a scaled smallest singular value at
    or below machine epsilon gives ``STATUS_OUTSIDE_DOMAIN``, as does a
    nonfinite scaled stretch. Both failures return zero matrices.
    Otherwise the status is ``STATUS_OK``. The fixed sweeps have no
    convergence test and never return ``STATUS_NOT_CONVERGED``. Near rank loss the rotation is
    sensitive to rounding even when reconstruction is accurate.

    Newton and QDWH form ``U = amax (R^T Fs + Fs^T R) / 2`` and mirror the upper triangle.

    ``method="newton"``. ``R`` is proper orthogonal and ``U`` symmetric
    positive definite; ``R`` is unique on this domain. Algorithm (the
    scaling keeps the cofactors and determinants in range):

    1. ``R`` by the scaled Newton iteration on ``Fs`` itself,
       ``X_{k+1} = (g X_k + X_k^{-T} / g) / 2``, ``X_0 = Fs``, with the
       inverse transpose from the closed-form cofactor matrix,
       ``X^{-T} = cof(X) / det X``. The first
       ``POLAR_NEWTON_SCALED_ITERATIONS`` (7) steps use the Frobenius scaling
       ``g = (|X^{-1}|_F / |X|_F)**(1/2)``, the rest ``g = 1``; in total
       ``POLAR_NEWTON_ITERATIONS`` (10) steps, unrolled when the kernel is
       compiled, with no convergence test.
    2. One refinement: with ``M = R^T Fs`` and ``S = (M + M^T) / 2``, the
       skew ``Omega`` solving ``S Omega + Omega S = M - M^T`` in closed form
       (as in :func:`polar3_rotation_jvp`), then ``R <- R exp(Omega)`` by
       Rodrigues. The cofactor inverses leave the iterate tilted by a
       rotation of order ``eps`` times the condition number, which would
       make ``R U = F`` hold only to that level; the step brings the skew
       part of ``R^T Fs`` down to rounding (neglected terms of order
       ``|Omega|**2``).
    3. ``U = amax (R^T Fs + Fs^T R) / 2``.
    4. The domain test reads the singular values as the eigenvalues of the
       scaled stretch (Jacobi of :func:`sym_eigvals3`): their condition number
       is that of ``F``, not its square.

    Iteration count (Newton). Scaled Newton maps the singular values of ``X``, of
    condition number ``k``, to those of condition number about
    ``(k**(1/2) + k**(-1/2)) / 2``; once they lie within ``1 + d`` of one an
    unscaled step leaves ``1 + d**2 / 2``. From ``k = 1e12`` the scaled
    steps give about ``5e5, 350, 9.4, 1.7, 1.04, 1 + 1.5e-4``, and from
    ``k = 1 / eps`` of f64, the edge of the domain, ``3e7, 3e3, 27, 2.7,
    1.13, 1 + 7e-3, 1 + 2.5e-5``. The seventh scaled step is a margin for the
    Frobenius scaling, which is near but not at the optimum; the three
    unscaled steps take ``d = 7e-3`` to ``2.5e-5, 3e-10, 5e-20``, below
    rounding in f64 and f32. Scaling stops there because the factor ``g``
    is then one up to rounding. Accuracy: ``R`` orthogonal to rounding and
    ``R U = F`` to a small multiple of ``eps s_max`` whatever the condition
    number (the rounding of each Newton step and of forming ``U`` adds a few
    ``eps s_max``); the forward error of ``R``
    is of order ``eps`` times ``2 s_max / (s_min + s_mid)``, at most the
    condition number of ``F``.

    Condition of that accuracy: the two smaller singular values are not both
    small. The determinant ``s_0 s_1 s_2`` is computed from cofactors with an
    error of order ``eps s_0**2`` (``eps s_0 s_1`` at best), so with
    ``s_1 s_2`` near or below ``eps s_0**2`` its sign and the inverse of the
    first step are rounding noise. Measured in f64 with singular values
    ``(1, d, d)``: at ``d = 1e-9`` some matrices are refused with
    ``STATUS_OUTSIDE_DOMAIN`` and at ``d = 1e-10`` about half; of those
    accepted, ``R U - F`` reaches about ``3e3 eps`` at ``d = 1e-11`` and
    ``5e5 eps`` at ``d = 1e-12``, with ``STATUS_OK``. With one small singular
    value, ``(1, 1, d)``, the statements above hold at every ``d``. In f32
    the same holds with its ``eps``. This applies to the native statement as
    to the inline form.

    Status (Newton): ``STATUS_OK``; ``STATUS_NONFINITE`` for an infinite or NaN entry;
    ``STATUS_NOT_CONVERGED`` if the Jacobi solve of the stretch reports it;
    ``STATUS_OUTSIDE_DOMAIN`` when any of these computed tests holds: the
    determinant of ``Fs`` (first-row cofactor expansion) is ``<= 0``; the
    smallest eigenvalue of the computed scaled stretch
    ``(R^T Fs + Fs^T R) / 2`` is ``<= eps`` (``eps`` the machine epsilon of
    the dtype, ``2**-52`` or ``2**-23``), that is ``s_min <= eps amax``; or
    that eigenvalue solve meets a non-finite stretch. ``amax`` lies between
    ``s_max / 3`` and ``s_max``, so in terms of the singular values the
    test reads ``s_min / s_max <= eps`` up to that factor of three.

    The tests use computed values, which carry absolute errors of a small
    multiple of ``eps`` (relative to ``amax``), so the boundary is a band,
    not a line: ``F`` with ``det F > 0`` and ``s_min / amax`` above a few
    dozen ``eps`` returns ``STATUS_OK``; ``s_min / amax`` at or below
    ``eps`` (a reflection, a singular matrix, or a stretch below rounding
    level) returns ``STATUS_OUTSIDE_DOMAIN``; in between, either status may
    come back. In condition numbers ``s_max / s_min``: certainly inside up to
    about ``1e13`` in f64 and ``4e4`` in f32 (``1 / (3 * 64 eps)``),
    certainly outside from ``3 / eps``. With every status other than
    ``STATUS_OK``, ``R`` and ``U`` are zero, as for ``SymEig3``: the caller
    checks ``status``.

    ``method="qdwh"``: the QR-based dynamically weighted Halley iteration
    (Nakatsukasa, Bai and Gygi, SIAM J. Matrix Anal. Appl. 31, 2010), with
    the Cholesky form of a step once its weight ``c`` is at or below 100
    (Nakatsukasa and Higham, SIAM J. Sci. Comput. 35, 2013). It forms no
    inverse of ``F``, so singular ``F`` and ``det F < 0`` are in its domain.

    1. ``alpha = |Fs|_F``, an upper bound of the 2-norm, and
       ``X_0 = Fs / alpha``, so the singular values of ``X_0`` lie in
       ``[0, 1]``.
    2. ``l_0 = |det X_0| / |cof X_0|_F``, raised to ``eps`` (the machine
       epsilon of the dtype) and capped at one. A lower bound of
       ``s_min(X_0)``: ``cof X_0`` has the singular values ``s_2 s_3``,
       ``s_1 s_3``, ``s_1 s_2``, so ``|cof X_0|_F >= s_1 s_2`` and
       ``|det X_0| / |cof X_0|_F <= s_1 s_2 s_3 / (s_1 s_2) = s_3``; it is
       also at least ``s_3 / sqrt(3)``. The floor keeps the weights finite
       (``l**4`` stays a normal number: about ``2e-28`` in f32, ``2e-63``
       in f64) and applies where ``F`` is singular to rounding.
    3. Fixed ``POLAR_QDWH_ITERATIONS[dtype]`` steps (6 in f64, 5 in f32),
       unrolled when the kernel is compiled, without a convergence test.
       Step ``k`` has the weights ``a = h(l)``, ``b = (a - 1)**2 / 4``,
       ``c = a + b - 1`` with
       ``h(l) = sqrt(1 + d) + sqrt(8 - 4 d + 8 (2 - l**2) / (l**2 sqrt(1 + d))) / 2``,
       ``d = (4 (1 - l**2) / l**4)**(1/3)``, and maps
       ``X -> X (a I + b X^T X) (I + c X^T X)^{-1}``, evaluated for
       ``c > 100`` in the QR form
       ``[sqrt(c) X; I] = [Q1; Q2] R``,
       ``X <- (b/c) X + (a - b/c) / sqrt(c) Q1 Q2^T`` (6x3 Householder QR
       written out), and otherwise in the Cholesky form
       ``I + c X^T X = W^T W``, ``X <- (b/c) X + (a - b/c) (X W^{-1}) W^{-T}``.
       The choice is a run-time branch on ``c``. Then
       ``l <- l (a + b l**2) / (1 + c l**2)``, capped at one: the image of
       ``[l, 1]`` lies in ``[l_new, 1]``.
    4. ``R`` from the last iterate by an orthonormal completion: the
       eigenvectors ``z_k`` of ``X^T X`` by Jacobi, ``w_k`` from ``X z_k`` by
       Gram-Schmidt and a cross product, a vector of squared length at or
       below ``1/4`` replaced by a completing unit vector, and
       ``R = sum_k w_k z_k^T``, then one Newton-Schulz step
       ``R <- R + R (I - R^T R) / 2``, which removes the orthogonality error
       of the 24 Jacobi rotations (quadratic). On converged directions this is ``X`` to
       rounding; it makes ``R`` orthogonal also where ``F`` is rank
       deficient, where the iterate keeps singular values below one.

    Step count. Starting from the floor, the worst case, ``l_k`` runs in
    f64 through ``2.2e-16, 1.5e-5, 0.062, 0.80, 1 - 1.6e-4`` after four
    steps. The weights maximise ``l_new`` over the rational maps of this
    form, which include Halley's ``(a, b, c) = (3, 1, 3)``, so
    ``1 - l_new <= (1 - l)**3 / (1 + 3 l**2)``, about ``(1 - l)**3 / 4``
    near one; the fifth step leaves about
    ``1e-12`` and the sixth is below rounding: 6 steps, the count given by
    Nakatsukasa, Bai and Gygi for condition numbers up to ``1e16``. In f32
    from ``1.2e-7``: ``0.0124, 0.54, 1 - 3.6e-3`` and below ``1.2e-8``
    after the fourth step, under the f32 epsilon; the fifth step is a margin
    for an ``l_0`` that overestimates ``s_min`` (the determinant and
    cofactors of ``X_0`` carry absolute errors of a few ``eps``, so near the
    floor ``l_0`` may exceed ``s_min`` by a factor of a few) and for the
    rounding of the weights in f32. The first steps use the QR form (``c``
    about ``1e21`` and ``4e6`` in f64), the later ones Cholesky.

    Accuracy: ``R`` orthogonal to a small multiple of ``eps`` and
    ``R U = F`` to a small multiple of ``eps s_max`` at every condition
    number, singular ``F`` included, unless the two smaller singular values
    are both small: measured in f64 with singular values ``(1, d, d)``,
    ``R U - F`` reaches about ``4e5 eps`` at ``d = 1e-10`` with
    ``STATUS_OK``. Nakatsukasa and Higham (SIAM J. Matrix
    Anal. Appl. 33, 2012) prove QDWH backward stable with a QR factorisation
    that uses column pivoting and row sorting; this QR does not pivot, and
    the bound rests on that analysis and on the tests. The forward error of
    ``R`` is of order ``eps`` times ``2 s_max / (s_min + s_mid)`` as for
    Newton, where ``s_min`` is above the backward error (below it a
    perturbation of that size can reverse the smallest direction).
    ``R`` is orthogonal, with ``det R = -1`` for nonsingular ``F`` with
    ``det F < 0``; for exactly rank-deficient ``F``
    it is not unique in the null directions, and the contract is
    ``R^T R = I``, ``U`` symmetric positive semidefinite equal to
    ``sqrt(F^T F)`` and ``R U = F``, all to rounding. Status
    ``STATUS_NONFINITE`` for an infinite or NaN entry, with ``R`` and ``U``
    zero; ``STATUS_OK`` otherwise.
    """
    method = _polar_method("polar3", method)
    F, dt, key = _operand("polar3", F, "F")
    out = _generated_polar("polar3", method, dt, native, (F,))
    if out is not None:
        return out[0], out[1], out[2]
    i32 = _primitive_types.i32
    zero = _c(dt, 0.0)
    amax, f = _scaled_entries(F, dt)
    if method == "qdwh":
        R = _polar_qdwh(dt, key, f)
        Us = _polar_stretch(dt, R, f)
        status = _nonfinite_status(F, key)
        ok = status == STATUS_OK
        R_out = _make_matrix([[_sel(ok, R[i][j], zero) for j in range(3)] for i in range(3)], dt)
        u_out = {(i, j): _local(_sel(ok, amax * _at(Us, i, j), zero)) for i in range(3) for j in range(i, 3)}
        U_out = _make_matrix([[_sym(u_out, i, j) for j in range(3)] for i in range(3)], dt)
        return R_out, U_out, status
    if method == "jacobi":
        u, s, v = _jacobi_factors(dt, key, f, zero, _c(dt, 1.0))
        R = [[_local(_sum_terms([u[k][i] * v[k][j] for k in range(3)])) for j in range(3)] for i in range(3)]
        upper = {(i, j): _local(_sum_terms([v[k][i] * s[k] * v[k][j] for k in range(3)]))
                 for i in range(3) for j in range(i, 3)}
        Us = _make_matrix([[_sym(upper, i, j) for j in range(3)] for i in range(3)], dt)
        det = _det3(R)
        smin = s[2]
        eig_status = _nonfinite_status(Us, key)
    else:
        R, det = _polar_newton(dt, f)
        Us = _polar_stretch(dt, R, f)
        evals, _, eig_status = _jacobi(Us, dt, key, False)
        smin = _at(_local(evals), 0)
    nonfinite = _nonfinite_status(F, key)
    outside = (det <= zero) | (eig_status == STATUS_NONFINITE) | (smin <= _c(dt, _EPS[key]))
    status = _local(
        _sel(
            nonfinite != STATUS_OK,
            nonfinite,
            _sel(outside, _Expr(STATUS_OUTSIDE_DOMAIN, dtype=i32), eig_status),
        )
    )
    ok = status == STATUS_OK
    R_out = _make_matrix([[_sel(ok, R[i][j], zero) for j in range(3)] for i in range(3)], dt)
    u_out = {(i, j): _local(_sel(ok, amax * _at(Us, i, j), zero)) for i in range(3) for j in range(i, 3)}
    U_out = _make_matrix([[_sym(u_out, i, j) for j in range(3)] for i in range(3)], dt)
    return R_out, U_out, status


@_taichi_scope
@_with_native_note
def polar3_rotation_jvp(R, U, H, *, native=False):
    """Derivative ``dR`` of the polar rotation of :func:`polar3` in the direction ``H``, a 3x3 matrix.

    ``R`` and ``U`` are the factors of ``F = R U`` (``R`` proper orthogonal,
    ``U`` symmetric positive definite, as :func:`polar3` returns them with
    status 0) and ``H`` the direction of ``F``, all 3x3 of one dtype.
    Differentiating ``F = R U`` with ``Omega = R^T dR`` skew and ``dU``
    symmetric gives ``U Omega + Omega U = R^T H - H^T R``, and
    ``dR = R Omega``.

    Closed form. Axial-vector convention: a skew ``S`` has the axial vector
    ``axial(S) = (S[2, 1], S[0, 2], S[1, 0])``, so that ``S x = axial(S) x x``
    (cross product), and ``skew(w)`` is its inverse. For symmetric ``U``,
    ``U skew(w) + skew(w) U = skew(Y w)`` with ``Y = (tr U) I - U``, whose
    eigenvalues are the sums ``u_i + u_j`` of two eigenvalues of ``U``, so
    ``Y`` is positive definite for SPD ``U``. Hence ``omega = Y^{-1} m`` with
    ``m = axial(R^T H - H^T R)`` and ``Omega = skew(omega)``; row ``i`` of
    ``dR`` is ``R[i, :] x omega``. ``Y`` is divided by ``tr U`` and solved by
    its adjugate. ``U`` is read from its diagonal and upper triangle; ``R``
    and ``H`` in full. The solve satisfies the equation for any ``R``, ``H``
    and SPD ``U``; the result is the derivative of the polar rotation when
    ``R`` and ``U`` are the polar factors of ``F``. Accuracy: relative error of
    order ``eps`` times the condition number of ``Y``,
    ``(u_max + u_mid) / (u_min + u_mid)``, at most that of ``U``.

    Range: on backends that flush subnormals the result is zero where ``tr U`` is
    above ``2**126`` in f32, about 8.5e37, because its reciprocal is flushed.

    Outside the domain: when ``tr U <= 0`` or the determinant of the scaled
    ``Y`` is not positive the result is zero, so the payload of
    :func:`polar3` with a nonzero status (``U = 0``) gives zero.
    """
    R, dt, _ = _operand("polar3_rotation_jvp", R, "R")
    U = _matrix3("polar3_rotation_jvp", "U", U, dt)
    H = _matrix3("polar3_rotation_jvp", "H", H, dt)
    out = _generated("polar3_rotation_jvp", dt, native, (R, U, H))
    if out is not None:
        return out[0]
    r =[[_local(_at(R, i, j)) for j in range(3)] for i in range(3)]
    h = [[_at(H, i, j) for j in range(3)] for i in range(3)]
    # K = R^T H; m = axial(K - K^T).
    K = [[_local(r[0][i] * h[0][j] + r[1][i] * h[1][j] + r[2][i] * h[2][j]) for j in range(3)] for i in range(3)]
    m = [_local(K[2][1] - K[1][2]), _local(K[0][2] - K[2][0]), _local(K[1][0] - K[0][1])]
    u = {(i, j): _at(U, i, j) for i in range(3) for j in range(i, 3)}
    w = _skew_sylvester(dt, u, m)
    rows = [
        [
            r[i][1] * w[2] - r[i][2] * w[1],
            r[i][2] * w[0] - r[i][0] * w[2],
            r[i][0] * w[1] - r[i][1] * w[0],
        ]
        for i in range(3)
    ]
    return _make_matrix(rows, dt)


def _skew_sylvester(dt, u, m):
    """``omega`` with ``U skew(omega) + skew(omega) U = skew(m)``: ``omega = ((tr U) I - U)^{-1} m``.

    ``u`` is the upper triangle ``{(i, j): U_ij}`` of a symmetric ``U``.
    ``Y = (tr U) I - U`` is divided by ``tr U`` and solved by its adjugate;
    zero when ``tr U <= 0`` or the scaled determinant is not positive.
    """
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    u00, u11, u22 = u[(0, 0)], u[(1, 1)], u[(2, 2)]
    tau = _local(u00 + u11 + u22)
    positive = tau > zero
    inv_tau = _local(one / _sel(positive, tau, one))
    # Y / tr U: diagonal tr U - u_ii as the sum of the other two entries.
    y00 = _local((u11 + u22) * inv_tau)
    y11 = _local((u00 + u22) * inv_tau)
    y22 = _local((u00 + u11) * inv_tau)
    y01 = _local(-u[(0, 1)] * inv_tau)
    y02 = _local(-u[(0, 2)] * inv_tau)
    y12 = _local(-u[(1, 2)] * inv_tau)
    a00 = _local(y11 * y22 - y12 * y12)
    a11 = _local(y00 * y22 - y02 * y02)
    a22 = _local(y00 * y11 - y01 * y01)
    a01 = _local(y02 * y12 - y01 * y22)
    a02 = _local(y01 * y12 - y02 * y11)
    a12 = _local(y01 * y02 - y00 * y12)
    det = _local(y00 * a00 + y01 * a01 + y02 * a02)
    solvable = positive & (det > zero)
    scale = _local(_sel(solvable, inv_tau / _sel(solvable, det, one), zero))
    return [
        _local((a00 * m[0] + a01 * m[1] + a02 * m[2]) * scale),
        _local((a01 * m[0] + a11 * m[1] + a12 * m[2]) * scale),
        _local((a02 * m[0] + a12 * m[1] + a22 * m[2]) * scale),
    ]


def _complete_svd(dt, key, v, y, zero, one, *, swept=False):
    n = [_local(_dot_list(yk, yk)) for yk in y]
    for i, j in ((0, 1), (1, 2), (0, 1)):
        swap = n[i] < n[j]
        n[i], n[j] = _local(_sel(swap, n[j], n[i])), _local(_sel(swap, n[i], n[j]))
        for c in range(3):
            yi, yj = y[i][c], y[j][c]
            y[i][c], y[j][c] = _local(_sel(swap, yj, yi)), _local(_sel(swap, yi, yj))
            vi, vj = v[i][c], v[j][c]
            v[i][c], v[j][c] = _local(_sel(swap, vj, vi)), _local(_sel(swap, vi, vj))
    s0 = _local(_ops.sqrt(n[0]))
    tol = _local(_c(dt, _EPS[key]) * s0)
    k0 = s0 > zero
    inv0 = _local(one / _sel(k0, s0, one))
    e0 = [one, zero, zero]
    u0 = [_local(_sel(k0, y[0][c] * inv0, e0[c])) for c in range(3)]
    d1 = _local(_dot_list(u0, y[1]))
    z1 = [_local(y[1][c] - d1 * u0[c]) for c in range(3)]
    s1 = _local(_ops.min(_ops.sqrt(_dot_list(z1, z1)), s0))
    k1 = s1 > tol
    inv1 = _local(one / _sel(k1, s1, one))
    perp = _unit_perpendicular(dt, u0)
    u1 = [_local(_sel(k1, z1[c] * inv1, perp[c])) for c in range(3)]
    w = _cross_list(u0, u1)
    p2 = _local(_dot_list(w, y[2]))
    s2 = _local(_ops.min(_ops.abs(p2), s1))
    if swept:
        # A completed second column can point along y[2]. Its cross
        # product then loses the third value even for a diagonal input.
        s2 = _local(_sel(k1, s2, _ops.min(_ops.sqrt(n[2]), s1)))
    negative = p2 < zero
    u2 = [_local(_sel(negative, -w[c], w[c])) for c in range(3)]
    return (u0, u1, u2), (s0, s1, s2)


def _jacobi_factors(dt, key, f, zero, one):
    gram = _gram(dt, f)
    # v[k]: unit vector of the k-th largest root of Fs^T Fs.
    _, evecs = _cf_tight_sym_eig3(gram)
    evecs = _local(evecs)
    v = [[_local(_at(evecs, i, 2 - k)) for i in range(3)] for k in range(3)]
    y = [[_local(f[i][0] * v[k][0] + f[i][1] * v[k][1] + f[i][2] * v[k][2]) for i in range(3)] for k in range(3)]
    # Recompute pivots from F V because rounding the Gram matrix
    # can erase the distinction between the two smaller directions.
    for _ in range(2):
        for p, q in _PAIRS:
            _, cs, sn = _jacobi_angle(
                _local(_dot_list(y[p], y[p])), _local(_dot_list(y[q], y[q])), _local(_dot_list(y[p], y[q])), dt, key
            )
            for columns in (v, y):
                for i in range(3):
                    x, z = columns[p][i], columns[q][i]
                    columns[p][i] = _local(cs * x - sn * z)
                    columns[q][i] = _local(sn * x + cs * z)
    u, s = _complete_svd(dt, key, v, y, zero, one, swept=True)
    return u, s, v


def _one_sided_svd(F, dt, key, amax, f, zero, one):
    (u0, u1, u2), (s0, s1, s2), v = _jacobi_factors(dt, key, f, zero, one)
    status = _nonfinite_status(F, key)
    ok = status == STATUS_OK
    U = _make_matrix(
        [[_sel(ok, uk[i], zero) for k, uk in enumerate((u0, u1, u2))] for i in range(3)],
        dt,
    )
    s = _make_matrix(
        [_sel(ok, amax * sk, zero) for k, sk in enumerate((s0, s1, s2))], dt
    )
    V = _make_matrix([[_sel(ok, v[k][i], zero) for k in range(3)] for i in range(3)], dt)
    return U, s, V, status


@_taichi_scope
@_with_native_note_of_newton
def svd3(F, *, method=_DEFAULT_SVD_METHOD, native=False):
    """``(U, s, V, status)``: singular value decomposition ``F = U diag(s) V^T`` of a 3x3 f32 or f64 ``F``.

    ``method`` is a string fixed when the kernel is compiled: ``"jacobi"``
    (the default), ``"newton"`` or ``"qdwh"``. The last two use the corresponding
    iteration of :func:`polar3` on the polar route.

    ``"jacobi"`` starts from closed-form eigenvectors of the scaled Gram
    matrix and applies two one-sided Jacobi sweeps directly to the scaled
    input times those vectors. It uses the rank-loss completion below,
    except that when the second left column is completed, the third singular
    value comes from the length of the third rotated column, capped at the
    second value. It keeps its accuracy for graded spectra, where the polar
    methods lose theirs. With two sweeps, measured absolute singular value
    errors were at most 16 eps times the largest singular value on the tested
    inputs without overflow or flushing. Tiny singular values need not be
    relatively accurate.

    Only nonfinite input gives a failure status for ``"jacobi"``. A singular
    value can overflow to infinity with ``STATUS_OK`` even for finite input,
    for example when all nine f32 entries are 3.4e38. Backends that flush
    subnormals to zero can lose the entire input at tiny scales.

    ``s`` is a 3-vector, descending and non-negative; ``U`` and ``V`` are
    orthogonal. Signs of the columns, and so ``det U`` and ``det V``, are
    unspecified, and inside a cluster of equal singular values any
    orthonormal basis may come back: use quantities that do not depend on
    that choice (reconstruction, ``U^T U``, ``V^T V``, ``s``, cluster
    projectors, ``U V^T`` for nonsingular ``F``).

    Polar methods, on ``Fs = F / amax`` (``amax`` the largest absolute entry),
    with ``sigma = -1`` when ``det Fs < 0`` and ``+1`` otherwise, so that
    ``G = sigma Fs`` has a non-negative determinant:

    * Polar route, for ``G`` in the domain of :func:`polar3` with
      ``method="newton"`` (whatever ``method`` is), by the same
      computed tests and the same band (``det G > 0``, smallest eigenvalue
      of the scaled stretch above ``eps``, the iteration finite): the
      factors ``G = R S`` by the iteration of ``method`` (the
      determinant test then reads ``det G`` by cofactor expansion); ``s`` and
      ``V`` from the Jacobi method of :func:`sym_eig3` on the stretch ``S``
      (whose condition number is that of ``F``, not its square), the
      eigenvalues raised to zero and reversed so ``s`` is descending, the
      vectors in the same order; the left factor ``sigma R V``. It is
      orthogonal because ``R`` and ``V`` are, so no completion is needed.
    * Rank-loss route, for every other finite ``F`` (numerically singular):
      ``V`` from Jacobi on ``Fs^T Fs``, columns in descending order of its
      roots; ``y_k = Fs v_k``, reordered (with ``v_k``) by descending
      ``|y_k|``. Then ``s_0 = |y_0|``, ``u_0 = y_0 / s_0``;
      ``z_1 = y_1 - (u_0 . y_1) u_0``, ``s_1 = |z_1|``, ``u_1 = z_1 / s_1``;
      ``u_2 = +-(u_0 x u_1)``, the sign chosen so that ``u_2 . y_2 >= 0``,
      and ``s_2 = u_2 . y_2``; ``s_1`` and ``s_2`` clamped to the preceding
      value. Where a singular value is at or below ``eps s_0`` its column of
      ``U`` is completed: ``u_0 = e_0`` when ``s_0 = 0``, ``u_1`` a unit
      vector orthogonal to ``u_0`` from its two larger components,
      ``u_2 = u_0 x u_1``; the singular value itself is kept. Taking ``s_k``
      as ``|F v_k|`` keeps a zero singular value at the rounding level of
      ``F`` instead of the square root of that of ``F^T F``.

    Both routes are evaluated and one is selected. Finally ``s`` is
    multiplied by ``amax``. ``F = U diag(s) V^T`` holds to a small multiple
    of ``eps amax`` and ``U``, ``V`` are orthogonal to rounding, on one
    condition, as for :func:`polar3` with Newton or QDWH: the two smaller singular values are
    not both small. With ``method="newton"`` the determinant test then rests
    on rounding noise and may send the matrix to the rank-loss route; measured
    in f64, singular values ``(1, 1e-6, 1e-12)`` and ``(1, 1e-7, 1e-14)``
    leave ``U diag(s) V^T - F`` at up to ``2e5`` and ``2e6 eps`` with
    ``STATUS_OK``, where ``"qdwh"`` is accurate; with ``(1, d, d)`` both
    methods lose accuracy as stated for :func:`polar3`. Accuracy of
    ``s``: absolute errors of order ``eps s_max`` on the polar route; on the
    rank-loss route the same unless the nonzero part is strongly graded,
    where a singular value much smaller than the next larger one, ``s_j``,
    carries about ``eps s_max**2 / s_j``.

    Status: ``STATUS_OK``; ``STATUS_NONFINITE`` for an infinite or NaN
    entry; ``STATUS_NOT_CONVERGED`` if the Jacobi solve of the rank-loss
    route reports it. With every status other than ``STATUS_OK`` all three
    outputs are zero, as for ``SymEig3``: the caller checks ``status``.
    """
    if not isinstance(method, str) or method not in _SVD_METHODS:
        raise _TaichiSyntaxError(f"ti.nw.spectral.svd3: method must be 'newton', 'qdwh' or 'jacobi', got {method!r}")
    method = _SVD_METHODS[_SVD_METHODS.index(method)]
    F, dt, key = _operand("svd3", F, "F")
    out = _generated_polar("svd3", method, dt, native, (F,))
    if out is not None:
        return out[0], out[1], out[2], out[3]
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    amax, f = _scaled_entries(F, dt)
    if method == "jacobi":
        return _one_sided_svd(F, dt, key, amax, f, zero, one)
    # Polar route.
    sigma = _local(_sel(_det3(f) < zero, -one, one))
    g = [[_local(sigma * f[i][j]) for j in range(3)] for i in range(3)]
    if method == "qdwh":
        R = _polar_qdwh(dt, key, g)
        det_g = _local(_det3(g))
    else:
        R, det_g = _polar_newton(dt, g)
    p_evals, p_evecs, p_status = _jacobi(_polar_stretch(dt, R, g), dt, key, True)
    p_evals = _local(p_evals)
    p_evecs = _local(p_evecs)
    polar_ok = (
        (det_g > zero) & (p_status == STATUS_OK) & (_at(p_evals, 0) > _c(dt, _EPS[key]))
    )
    pv = [[_local(_at(p_evecs, i, 2 - k)) for i in range(3)] for k in range(3)]
    ps = [_local(_ops.max(_at(p_evals, 2 - k), zero)) for k in range(3)]
    pu = [
        [_local(sigma * (R[i][0] * pv[k][0] + R[i][1] * pv[k][1] + R[i][2] * pv[k][2])) for i in range(3)]
        for k in range(3)
    ]
    # Rank-loss route.
    _, evecs, eig_status = _jacobi(_gram(dt, f), dt, key, True)
    evecs = _local(evecs)
    # v[k]: unit vector of the k-th largest root of Fs^T Fs.
    v = [[_local(_at(evecs, i, 2 - k)) for i in range(3)] for k in range(3)]
    y = [[_local(f[i][0] * v[k][0] + f[i][1] * v[k][1] + f[i][2] * v[k][2]) for i in range(3)] for k in range(3)]
    (u0, u1, u2), (s0, s1, s2) = _complete_svd(dt, key, v, y, zero, one)
    status = _nonfinite_status(F, key)
    i32 = _primitive_types.i32
    status = _local(
        _sel(status != STATUS_OK, status, _sel(polar_ok, _Expr(STATUS_OK, dtype=i32), eig_status))
    )
    ok = status == STATUS_OK
    U = _make_matrix(
        [[_sel(ok, _sel(polar_ok, pu[k][i], uk[i]), zero) for k, uk in enumerate((u0, u1, u2))] for i in range(3)],
        dt,
    )
    s = _make_matrix(
        [_sel(ok, amax * _sel(polar_ok, ps[k], sk), zero) for k, sk in enumerate((s0, s1, s2))], dt
    )
    V = _make_matrix([[_sel(ok, _sel(polar_ok, pv[k][i], v[k][i]), zero) for k in range(3)] for i in range(3)], dt)
    return U, s, V, status


@_taichi_scope
def dominant_projector(r, rtol):
    """Orthogonal projector onto the eigenspace of the largest root of a ``SymEig3`` ``r``, a symmetric 3x3 matrix.

    ``sum_k [a_max - a_k <= rtol * max(|a_max|, |a_min|)] v_k v_k^T`` with
    ``a_max`` and ``a_min`` the largest and smallest of ``r.evals``: every
    root within ``rtol`` (relative to the largest magnitude of the spectrum)
    of the largest belongs to its eigenspace, so a tie gives the projector of
    the whole tied space and an all-equal spectrum (also all zero) the
    identity, to rounding. The largest root always belongs. The result does
    not depend on the vector signs nor on the basis inside the selected
    space; it does depend on ``rtol`` for roots near the threshold, where it
    jumps. ``rtol`` is required: a Python number in ``[0, largest finite]``
    of ``r.dtype`` (``TaichiTypeError`` otherwise) or a Taichi scalar of
    ``r.dtype``, which must be non-negative (not checked). Choose it above
    the relative accuracy of the roots (a small multiple of eps for
    ``sym_eig3``) to merge roots that are equal up to rounding. Exactly
    symmetric (the upper triangle is mirrored). Needs
    ``r.status == STATUS_OK``; otherwise the result is zero.
    """
    dt = _decomposition("dominant_projector", r)
    tol = _scalar("dominant_projector", "rtol", rtol, dt, nonnegative=True)
    zero = _c(dt, 0.0)
    one = _c(dt, 1.0)
    x = [_local(e) for e in _evals(r)]
    amax = _local(_ops.max(x[0], _ops.max(x[1], x[2])))
    amin = _local(_ops.min(x[0], _ops.min(x[1], x[2])))
    bound = _local(tol * _ops.max(_ops.abs(amax), _ops.abs(amin)))
    return _apply(r, dt, [_sel(amax - xk <= bound, one, zero) for xk in x])


# Operations of this section, one capability entry each.
_DERIVATIVE_OPERATIONS = (
    "positive_part",
    "eig3_divided_differences",
    "eig3_derivative_apply",
    "eig3_derivative_full",
    "dlog_apply",
    "dlog_full",
    "dexp_apply",
    "dexp_full",
    "dsqrt_apply",
    "dsqrt_full",
    "positive_part_tangent_apply",
    "positive_part_tangent_full",
)

# Eigenvalue-only solver, gap rule, rotations and decompositions without a
# method keyword, one capability entry each (sym_expm, which has one, is
# described with the methods of sym_eig3).
_DECOMPOSITION_OPERATIONS = (
    "sym_eigvals3_scaled_jacobi",
    "eig3_min_normalized_gap",
    "skew_exp",
    "polar3_rotation_jvp",
    "dominant_projector",
)

# Both decompositions accept one-sided Jacobi, Newton and QDWH.
_POLAR_METHOD_OPERATIONS = ("polar3", "svd3")


__all__ = [
    "CLOSED_FORM_ISOTROPY_RTOL",
    "CLOSED_FORM_TIGHT_ISOTROPY_RTOL",
    "DIVIDED_DIFFERENCE_NEAR_RTOL",
    "HYBRID_JACOBI_RTOL",
    "JACOBI_SWEEPS",
    "POLAR_NEWTON_ITERATIONS",
    "POLAR_NEWTON_SCALED_ITERATIONS",
    "POLAR_QDWH_ITERATIONS",
    "POSITIVE_PART_EQUAL_RTOL",
    "STATUS_NONFINITE",
    "STATUS_NOT_CONVERGED",
    "STATUS_OK",
    "STATUS_OUTSIDE_DOMAIN",
    "SymEig3",
    "dexp_apply",
    "dexp_full",
    "dlog_apply",
    "dlog_full",
    "dominant_projector",
    "dsqrt_apply",
    "dsqrt_full",
    "eig3_apply",
    "eig3_derivative_apply",
    "eig3_derivative_full",
    "eig3_divided_differences",
    "eig3_min_normalized_gap",
    "eig3_reconstruct",
    "polar3",
    "polar3_rotation_jvp",
    "positive_part",
    "positive_part_tangent_apply",
    "positive_part_tangent_full",
    "principal_values",
    "skew_exp",
    "spd_log",
    "spectral_energies",
    "svd3",
    "sym_eig3",
    "sym_eigvals3",
    "sym_eigvals3_scaled_jacobi",
    "sym_exp",
    "sym_expm",
    "sym_invsqrt",
    "sym_sqrt",
]
