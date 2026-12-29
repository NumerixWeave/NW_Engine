# Native bodies from Python formulas

`nwgen.py` writes the C++ body of every operation listed in `python/taichi/nw/_native_table.py` from the operation's own Python function, so that the inline Taichi form and the native body are one definition.

    python3 nwgen.py            # exit status 1 if a committed output differs or a stray file exists
    python3 nwgen.py --write    # rewrite the outputs
    python3 nwgen.py --body pk1_to_pk2_pullback   # print one body, its size and its register estimate
    python3 nwgen.py --evaluate OP in.npz out.npz # evaluate the recorded formula with NumPy; repeat the three for more operations

It needs only the Python standard library (3.10 or later; NumPy for `--evaluate`) and must run in a process that has not imported Taichi.

## What it does

The function a row names is executed with `native=False` on symbolic operands. The modules of `taichi.nw` are the real source files; the few names of `taichi.lang` that a formula written with the helpers of `taichi.nw.tensors` uses (`expr_init`, `subscript`, `select`, `bit_cast`, `bit_and`, `Expr`, `make_matrix`, the primitive types) are recorders. The result is an expression graph in which equal operations on equal operands are one node. It is written as a template on the element type with one operation per statement, in an order that holds few values at once.

- **Compile-time keywords.** Every combination of the keywords of a row is recorded. The graphs are merged: what agrees is shared, what differs becomes a choice by one bit of an i32 flags operand.
- **One row per value of a keyword.** A keyword listed in `fixed` has one value in the row. Use it where the values differ in their arithmetic or their operands (the storage of a tangent, an optional operand): each value gets a body of its own, equal to the inline form for that value. Put into one body as flags, all the values would be computed by a call before one is chosen.
- **The row and its function.** Operands are passed by name. The generator also calls the function with `native=True` and refuses a row whose function inserts another operation, or other operands, than the row names.
- **Statuses and fills.** Tests for non-finite values that the formula ORs become one test of all their values, written as the OR of their exponent-carry words. A status or a condition is evaluated over its independent tests (at most six) and written as the smallest chain of selections over all orders of the tests; a non-finite test on a path joins the values already tested on it, so a value computed later (a reciprocal) extends the same word. A quiet-NaN fill is `nw_quiet_nan`.
- **Types.** The formula is recorded in f32 and in f64, and the two texts must be equal except for constants that differ by type (below). Constants are hexadecimal literals converted to the element type.
- **Branches.** An `if` on a run-time value in a `ti.func` is written as `if (test) {...} else {...}` when one side holds at least `BRANCH_WORK` operations that nothing else needs (a division or a root counts as 8). A value belongs to the innermost side that holds all its uses, so what both sides or the code after them need is computed before the branch. The names the `if` assigns are declared before it and assigned on both sides. A status is written after the branches; a comparison it reads from inside a side is `false` where the other side runs, and the status does not depend on it there. An `if` with less work stays a selection, and so does every `select` of the formula. The compiler may still flatten a small branch; read the PTX.
- **Order.** The results are computed one after the other, each completely, unless another order holds at most `WORTHWHILE` of the values. The others are the order of the formula, the order that takes next the result with the fewest values still to compute, and for each of the three the order that computes next, among the values whose operands are ready, the one that leaves the fewest held. They are compared by the sum of two counts, without the operands and with all operands loaded first, since a device compiler moves some loads to their uses and not others. An operation that computes whole intermediate matrices needs the order of the formula or close to it: result by result, the terms of every intermediate stay held until the last result that reads them. All results are stored at the end. The order never changes the operations or their operands.
- **Choices.** A status over several tests is one selection per statement. A nested choice would be control flow until the compiler folds it, and before that the compiler moves chains of values computed earlier behind it.
- **Registers.** Each body states the largest number of element-type values held at once in the order written, a result counting until it is stored; `--body` prints it as registers (an f64 value counts as two; a CUDA thread has 255). In that count an operand entry is loaded at its first use. A caller that has loaded its operands before the operation holds more, so `--body` prints a second count with every operand entry the body reads loaded first. Neither is a compiler's allocation: for that read the spill size `ptxas -v` or `cuobjdump` reports. The headers give the first count only, because their text is part of the identity of the native bodies in the kernel cache.

`--evaluate` reads the operands of an operation from an `.npz` file (arrays named as in the row, first axis the points, plus one integer array per keyword) and writes, per result `r`, `r/value` computed in the operand type in the order of the formula and `r/magnitude`, the sum of the magnitudes of the terms of each entry in f64. The differential test bounds the fast-math difference of the two forms by the magnitude. For a status it also writes `r/folded`, the status after the simplifications Taichi makes to the inline form under `fast_math` (`x - x` and a product with a literal zero are zero). Where it differs from `r/value`, a non-finite operand, or a product of finite operands that overflows, reaches the test of the status only through such a term. The row names those operands under `folds`; the test then requires `r/folded` of the inline form and `r/value` of the body, and it fails for a row without the key.

## Files

Written by hand, one place per author:

- `python/taichi/nw/_native_rows_<module>.py`: the rows of one module of `taichi.nw` (`ROWS`). The keys are described in `_native_table.py`.
- `python/taichi/nw/_native_order.py`: every name once, one per line. The position is the operation id, so a name is only ever appended. The file merges by union (`.gitattributes`): two branches that each append names merge without a conflict, and the ids of the branch merged second move behind the first, which is settled before either is released.

Written by `nwgen.py --write`, all committed:

- `taichi/runtime/llvm/runtime_module/nw_generated/<name>.h`: the body of one operation and its `extern "C"` entries.
- `taichi/runtime/llvm/runtime_module/nw_generated/list.h`: the includes, in id order.
- `taichi/inc/nw_generated_ops.inc.h`: one row per operation with the signatures of its operands and results and whether it is a call on the CPU. The operation ids and the type check of the engine are made from it.

After a merge of two branches run `nwgen.py --write` once: the two lists are rewritten from the order file. `tests/python/test_nw_native_gen.py` runs the check and the refusals, and `tests/python/test_nw_native_generated.py` compares every body with its inline form in a kernel.

## How the two forms are compared

A body and its inline form do the same arithmetic in the same order. Without `fast_math` they are held to the same bits on the CPU backends and in f64 on CUDA. In f32 on CUDA for a target from sm_100 on (a GB10) they are held to 16 units of rounding of the sum of the magnitudes of the terms of each entry: the vectorizer joins pairs of f32 operations into packed instructions, differently in a body, an inlined body and the inline form, and packed products and sums do not always give the last bits of separate ones. With `TI_NW_CUDA_SLP=0` nothing is packed; one test compares four bodies in that setting bit for bit. Statuses and failure fills are equal in every setting. The bound still finds a wrong body: `test_nw_native_gen.py` changes one operation or one operand entry of four formulas at a time, and every change that alters a result is refused, while products fused into sums are accepted. An iterative operation with `"fast_reference": "operands"` has a wider bound; the CPU comparison holds the text of its body to the bit.

The comparison (`tests/python/nw_native_compare.py`) needs no Taichi. By default `test_nw_native_generated.py` runs each body under each type, math setting and backend in one form, inlined or as a call, alternating so that both forms are compared in each type on each backend. Set `TI_NW_GENERATED_FULL=1` for every form under every setting after a change to the generator, to the code generation of native statements, to the CUDA pipeline or to LLVM, and `TI_NW_GENERATED_ROWS=fbar_*,cofactor` for some rows only.

## What a recording cannot follow

The generator refuses, with the reason:

- a branch or any truth test on an operand value, the matrix product operator and matrix methods;
- a call of a `ti.func` (it would run as plain Python in double precision);
- a Python float beside an operand, a float literal given an integer type or the reverse, an integer outside its type or not exact in f32, a non-finite literal, a cast between types of different width;
- the addition or subtraction of a literal zero (Taichi removes it from the inline form, which changes the sign of a zero result); the difference `0 - x` is recorded, because Taichi keeps it;
- arithmetic on integers that are not bit patterns, and an operation it has no writing rule for. The rules today are `+ - * /`, negation, comparison, selection, the non-finite test, the quiet NaN and the functions below;
- a matrix with rows of unequal length, a result with other than the number of entries of its signature, another number of results than the row's outputs (one result need not be a tuple), and a row whose signatures, names, keywords, `cpu` or `filled` are malformed.

A product with a literal zero is recorded as written. Taichi removes it from the inline form under `fast_math` only, so a formula that has one (the starting value of a matrix product) differs between the forms under `fast_math` when the other factor is not finite; say so in the docstring of the operation.

- Write the formula as a `taichi_scope` function with the helpers of `tensors.py` (`_operand`, `_at`, `_sum`, `_local`, `_make_matrix`, `select`), as `taichi/nw/_tensor_pullback.py` does; use `select` for a run-time choice there.
- A `ti.func` that the formula calls is recorded from its source. A function it calls may not change its arguments: a call written as a statement inside an `if` is refused, since the change of a list on the side Taichi does not execute would be recorded. Every `if` on a run-time value is converted: both sides are recorded and each name either side assigns becomes a selection by the test, written as a branch or as selections (see Branches), which gives the values of the side Taichi executes (a division by zero or a NaN on the other side is not computed, or dropped). An `if` on a compile-time value runs as written, and a name first assigned inside a side is local to it. Refused: a `return`, a loop exit or an assignment to an entry inside an `if`, a `while`, a float literal that is not an argument of a call (in the function it would be a local of the default float type), and a Python float as an argument. The source of the function is not changed, so its inline form is what it was. A recorded tensor takes `+`, `-`, `*`, `/` entry by entry with a tensor of its shape or a scalar, and an index.
- A formula that iterates on its data (pivoting, sweeps to a tolerance) keeps a hand-written body.
- A math function needs a writing rule, as described under Functions.

## Operands that are not of the element type, and constants per type

- The signature `i` of an operand is an i32 scalar with the test data `status`: a status the formula compares, as the status of a decomposition. A function that takes a `SymEig3` keeps its public type; its row names a function of the members (`taichi/nw/_spectral_native.py` builds the `SymEig3` and calls the public function), and the public function passes `r.evals, r.evecs, r.status` to the native statement.
- A constant may differ between f32 and f64 (a tolerance in units of the rounding of the type). The two recordings must then be equal except for such constants, and the body takes `nw_by_type(T(0), f32 value, f64 value)`.
- The test data `positive` is for a floor or a weight: 0.5 plus the magnitude of a normal number. `fraction` is between 0.02 and 0.1, for a volume fraction or a vector that must stay small.
- `"points"` of a row are further test points, `{parameter: entries}` each, for what the random data does not reach: the rows of `spd_log`, `dlog_full` and `sym_invsqrt` have roots above the floor with a pair at relative distances 2^-21, 2^-12 and 2^-6, on both sides of the distance at which a divided difference takes its midpoint form in each type. `"precise_points"` are compared without `fast_math` only (zeros, subnormal and negative arguments of the functions), and `"zero_sign"` names the results whose zero may have either sign.
- A status or a condition over at most six independent tests is written as the smallest tree of selections over them. One over more tests keeps the operations of the formula, each a statement. Write a chain of tests as selections, not as a conjunction, where a later test may compare a value that is infinite when an earlier one fails: with `fast_math` such a comparison has no defined result in the inline form.
- The test data `symmetric` is the symmetric part of a normal square matrix. `"fast_free"` names the results compared only where the same bits are asked for: the eigenvectors of `sym_eig3`, which are another basis of the plane of two close roots, or of the other sign, once a sum is reordered.
- `"fast_invariant"` goes with `"fast_free"`: `(kind, {"f32": bound, "f64": bound})`. Under `fast_math`, and in f32 on CUDA where operations are packed, each form is held, at every point with finite operands and a zero status, to what defines the result, in units of rounding: `"eigen"` to `A V - V L` and `V^T V - I`, `"singular"` to `U S V^T - F` and the orthogonality of `U` and `V`, `"exponential"` to the exponential of the operand computed in f64.
- `"fast_reference": "operands"` holds the fast-math difference of the two forms to the largest operand entry instead of the term magnitudes. It is for an operation that iterates (`sym_eigvals3_scaled_jacobi`: 24 rotations), where the terms cancel again in every step and their magnitudes overflow while the error stays a few units of the rounding of the matrix.
- `"fast_unit"` names, under `"fast_reference": "operands"`, the results of unit size whatever the operands are (the rotation of `polar3`): their bound is relative to one.

The modules of `taichi.nw` are imported in the order of the package. A name of Taichi that has no recorder can be imported, used as a decorator and called while a module is imported; a formula that calls it, tests it, compares it or looks it up is refused with its name. NumPy is treated the same way while recording.

## Bit patterns

A formula may scale by powers of two through the exponent bits of its values. An integer made by `ops.bit_cast` from a value, or from such an integer, is a bit pattern: `+`, `-`, `ops.bit_and`, `>>` by a literal, `ops.max`, `ops.min` and comparisons of it are recorded, and `ops.bit_cast` back to the element type. The body uses signed integers of the width of the type (`nw_bits`, `nw_from_bits`); a constant that differs between the widths, such as the exponent mask, is written `nw_int_by_type(T(0), i32 value, i64 value)`, and so is -2^31, whose decimal literal is 64 bits wide in C++. A comparison of a bit pattern is a test of its own in a status or a condition. The formula must not overflow the signed integer for any operand, infinities and NaNs included: Taichi wraps and C++ leaves it undefined. In the magnitude of the terms a power of two made this way counts as itself.

## Functions

A formula calls a function through `taichi.lang.ops` on a value of the element type. A body calls a helper of `nw_tensor_ops.h` that is, on each backend, the function the Taichi code generator emits for the inline form:

| `ops` | helper | CPU, inline form | CUDA, inline form | same bits for the same argument without `fast_math` |
|---|---|---|---|---|
| `sqrt` | `nw_sqrt` | `llvm.sqrt` (the helper: `std::sqrt`) | `__nv_sqrtf`, `__nv_sqrt` | always: correctly rounded on the CPU, one function on CUDA |
| `abs` | `nw_fabs` | `abs_f32`, `abs_f64` of the runtime | `__nv_fabsf`, `__nv_fabs` | always; a NaN stays a NaN |
| `max`, `min` | `nw_fmax`, `nw_fmin` | `llvm.maxnum`, `llvm.minnum` | the same | always, except the sign of a zero from zeros of opposite sign; a NaN operand gives the other operand |
| `log` | `nw_log` | `log_f32`, `log_f64` of the runtime | `__nv_logf`, `__nv_log` | always |
| `exp` | `nw_exp` | `exp_f32`, `exp_f64` of the runtime | `__nv_expf`, `__nv_exp` | always |
| `sin`, `cos` | `nw_sin`, `nw_cos` | `sin_f32`, `cos_f32` and the f64 ones of the runtime | `__nv_sinf`, `__nv_cosf`, `__nv_sin`, `__nv_cos` | always |
| `acos` | `nw_acos` | `acos_f32`, `acos_f64` of the runtime | `__nv_acosf`, `__nv_acos` | always |
| `pow` | `nw_pow` | `pow_f32`, `pow_f64` of the runtime | `__nv_powf`, `__nv_pow` | always; a constant exponent of 0, 1, 1/2 or a whole number is refused, since Taichi rewrites such a power |

With `fast_math` the inline form carries the flags `reassoc ninf nsz afn` and a body none, so the forms agree to rounding of the terms. One case is two different functions: `log` in f32 on CUDA is `__nv_fast_logf` inline and `__nv_logf` in a body; the difference is an absolute error of the order of one unit of f32 rounding at 1. The comparison holds it because the magnitude of a logarithm counts the result and the terms of the argument over the argument, which is at least 1. `sin` and `cos` in f32 on CUDA are `__nv_fast_sinf` and `__nv_fast_cosf` inline and `__nv_sinf`, `__nv_cosf` in a body; their magnitude is 1 plus the terms of the argument, which holds a bounded absolute error and, for a large argument, any result. The magnitude of `exp` is the result times 1 plus the terms of the argument, that of `acos` the result and the terms of the argument over sqrt(1 - x^2), without bound at -1 and 1. For a square root the magnitude is the result and the terms of the argument over the root; for `abs` that of the argument; for `max` and `min` the larger of the two. Nothing is bit for bit between backends or between f32 and f64: the C library and libdevice round a logarithm differently, each within about a unit in the last place.

`max` and `min` take two or more values and fold from the left, as Taichi does. A Python float as an argument is refused, an int is converted exactly. The row `native_math_probe` (`taichi/nw/_native_probe.py`) calls every function, so the comparison of the two forms covers each on every backend, type and math setting, with a fixture of 40-digit values.

To add a function: a helper of both types in `nw_tensor_ops.h` that calls what the code generator calls (`codegen_llvm.cpp`, `codegen_cuda.cpp`), its line in the comment there, the entry in `FUNCTIONS` of `nwgen.py` with its recorder, its value and its magnitude in `evaluate_arrays`, an output in the probe and its fixture, and a line in this table.

## Adding an operation

1. Write the formula as described above, with `if t._native.use_native(name, dtype, native, public_name): return t._native.insert(...)` before the arithmetic.
2. Add its row to `ROWS` of the module's `_native_rows_<module>.py` and append its name to `_native_order.py`.
3. Run `nwgen.py --write` and commit the outputs. Read the line `--body NAME` prints: above 200 arithmetic operations the body is a call on the CPU unless the row says `"cpu": "inline"`; read the registers and the stack the device compiler reports for it (`ptxcount.py` of `native-route-bench`). A body that calls `nw_sin` or `nw_cos` has the stack array of the device library's argument reduction (28 bytes in f32, 40 in f64) and may have nothing beyond it; the PTX test reads the calls from the generated body and allows exactly that.
4. Give the row a fixture with answers that do not come from the formula, and a `fast_bound`.

The tests and the benchmark row `gen:<name>` follow from the row.
