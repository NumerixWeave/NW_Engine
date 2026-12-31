# Changelog

## Unreleased

### Added

- `ti.lang.source_builder.SourceBuilder` accepts `arch=ti.arm64` on Linux and
  macOS, for bitcode, LLVM IR, C and C++ sources and shared libraries.

- **Experimental:** `ti.nw.external.load_pack(folder)` loads an operation whose
  body is LLVM bitcode for x64, arm64 or cuda. A manifest in the folder gives the
  types and shapes, the SHA-256 of every file and test cases; the engine checks
  them and the rules for bodies. It is no sandbox, so load only packs that you
  trust. The names and the manifest may change in a later release.
  `ti.nw.CAPABILITIES_VERSION` is 87. The docstring of `ti.nw.external` describes
  how to make a pack.

  ```python
  affine = ti.nw.external.load_pack("demo_affine").operation

  @ti.kernel
  def run(x: ti.f64) -> ti.f64:
      return affine(2.0, x, 1.0)
  ```

### Fixed: wrong values

- **Wrong values:** a kernel that calls external code through
  `ti.lang.source_builder.SourceBuilder` could return an old or a wrong result:
  with bitcode, after the file had changed under the same name, in the same or
  in a new process; with a shared library, when a kernel of the same form had
  called another function before. The cache now goes by the content of the
  bitcode and the address of the function. The bitcode is read once, when the
  `SourceBuilder` is made, and a missing file or a failed compiler run is
  reported then. Kernels that call a shared library are no longer stored on
  disk; those that call bitcode are compiled again once. NW Engine 0.2.0 and
  earlier have the fault.

- **Wrong values:** when a local variable was passed to external code through
  `SourceBuilder` and a later parallel loop of the kernel also used it, the
  compiler could miss that the external function writes it. A load after the
  call could then give the value from before the call.

- **Wrong values:** on x86-64, a function of a shared library that is called
  through `SourceBuilder` with an integer of 8 or 16 bits or a bool could read
  wrong upper bits, if Clang had compiled it with optimization. The kernel now
  extends these integers.

- Two kernels that differ only in the bodies or the order of the `ti.real_func`
  functions they call no longer share a cache entry.

### Fixed: errors

- On an ARM64 host, `SourceBuilder` with `arch=ti.cuda` uses `clang++` if there is
  no `clang++-10`, as with `arch=ti.arm64`. When no compiler is found, the error
  says so on every host; it was a `TypeError`.

- A whole local vector or matrix can now be passed to external bitcode. With
  the default `real_matrix_scalarize=True` such a kernel failed to compile with
  "IR broken: stmt ExternalFuncCallStmt cannot have operand AllocaStmt". The
  function receives the elements contiguous and in row-major order.

- These wrong uses of external bitcode through `SourceBuilder` are now Python
  errors that name the file: a wrong number of arguments, which crashed the
  process; two bodies with one symbol in one parallel loop, which ended it; an
  argument of the wrong type, which could give wrong values; and a global
  variable that is initialised by code at program start, which stayed zero. A
  type is checked only where the bitcode shows it. The docstring of
  `SourceBuilder` lists what is not checked; a faulty function can still end the
  process.

- **Changed:** bitcode for the processor of the host is no longer accepted with
  `arch=ti.cuda`. Compile it for `nvptx64-nvidia-cuda`.

- Bitcode that Clang made from CUDA source (`.cu`) now compiles.

### Fixed: speed

- Kernels that fill a local matrix in a loop that is not `ti.static` and pass it
  to `ti.func`s that read it by constant indices could be slower in 0.2.0: a
  phase-field kernel of this form (explicit time steps) took up to 1.4 times as
  long as without the removal of matrix copies that 0.2.0 introduced. The reads
  went to the original matrix, which has to stay in memory, and the compiler
  repeated operations on its entries. A copy is now kept when exactly
  one of the copy and the original can be split into scalars and that one is
  read by constant indices. A matrix can be split if all its indices are
  constants and no native `ti.nw` operation takes it. Reading it whole or
  through a swizzle and updating it with `+=` or another atomic operation count
  as such reads; a plain store does not. All other copies that 0.2.0 removes are
  still removed. Results do not change, except that with `fast_math` the last
  digits can differ.

## 0.2.0 (2026-12-30)

Changes since 0.1.0. The first part lists faults that gave wrong values without
an error. An entry says that 0.1.0 has a fault only where that was checked or
is on record; an entry without this statement does not mean that 0.1.0 is free
of it. Kernels cached by 0.1.0 are compiled again once.

### Fixed: wrong values

- **Wrong values:** a store to a whole local vector or matrix could be deleted
  when only its entries were read afterwards and entries had also been read
  before an `if` or a loop ahead of the store. The entries then kept their old
  values, without an error. Example: `t = s[0] + s[1]`, then `if t > 1: ...`,
  then `s = s - c`, then `s[0]`. Stock Taichi 1.7.4 and NW Engine 0.1.0 have
  the fault too.

- **Wrong values:** in a loop that runs serially, with an `if` or an inner loop
  between the accesses, the compiler took `x[i]` of one iteration for the same
  place as `x[i]` of the next one. A load of `x[0]` could give an older value,
  and a store to `x[1]` that a later iteration reads could be deleted. Parallel
  loops at the top level of a kernel are not affected. Stock Taichi 1.7.4 and
  NW Engine 0.1.0 have the fault too.

- **Wrong values:** in a vector or matrix field, a store to `x[i][k]` with a
  run-time `k` could be deleted when a store to `x[i][0]` followed. Stock
  Taichi 1.7.4 and NW Engine 0.1.0 have the fault too.

- **Wrong values:** when one array was passed as two arguments of a kernel, the
  compiler took the two for separate memory. A load through one argument could
  give the value from before a store through the other, and a store read only
  through the other could be deleted. Example: `a[0] = 3; b[0] = 4;
  out[0] = a[0]` gave 3 for `run(x, x, out)`. Two array arguments now count as
  possibly the same memory. This covers one ndarray passed twice and, on the
  CPU, one C-contiguous NumPy array or overlapping C-contiguous views of it.
  On CUDA each NumPy argument is a copy of its own. Not covered: a parallel
  loop that updates two different views of one buffer, such as `x[:-1]` and
  `x[1:]`, can still lose updates. Stock Taichi 1.7.4 and NW Engine 0.1.0 have
  the fault too.

- **Wrong values:** a value stored to a quantised field and loaded after an
  `if` or a loop could come back without its conversion: storing 233333 to a
  4-bit signed integer field gave 233333 instead of 5. Stock Taichi 1.7.4 and
  NW Engine 0.1.0 have the fault too.

- **Wrong values:** sparse fields whose cells a kernel activates or deactivates
  (pointer and dynamic SNodes). After `ti.deactivate`, a load could still give
  the old value and a store could be lost, also when a `ti.real_func` or a
  struct-for deactivated the cell. A load after the store or `append` that
  activated a cell could repeat a load from before: `y = x[k]`, then
  `if c: x[k] = 3`, then `z = x[k]` gave 0 for `z`. Such kernels now look the
  cell up again where it may have changed, which can cost time. Cells deactivated in a real function are now
  recycled. Stock Taichi 1.7.4 and NW Engine 0.1.0 have these faults too.

- **Wrong values:** kernels that access a whole matrix and its components
  through different pointers could read an old value, lose a store or an atomic
  update, or end the process. The fault comes from Taichi 1.7.4. It affected
  fields, ndarrays and local matrices, for example
  `x = a[i][0, 0]; a[i] = a[i] + m; y = a[i][0, 0]`. The optimisation passes
  now treat a matrix and its components as overlapping memory. On CUDA, a task
  that writes a matrix field only through components no longer reads the field
  as constant memory. Reductions that add to a 0-D matrix and to one of its
  components in the same loop keep both sums, and an atomic update of one
  component activates its sparse cell. Gradients of SOA matrix fields with
  run-time indices follow the same rules. Affected kernels may keep loads,
  stores and atomics that were removed before.

- **Wrong values:** a store that only a called real function (`ti.real_func`)
  reads could be removed when the kernel overwrites it later in another block,
  and so could a store before a call that may or may not write the same place.
  Atomic updates now also stay atomic when a real function called in the same
  loop may store to the same field or ndarray.

- **Wrong values:** `ti.bit_cast` of a constant to a wider type, such as f32 to
  i64, read undefined bytes on the LLVM backends, so its result could differ
  between runs. A bit cast between types of different size now raises
  `TaichiTypeError` when the kernel is compiled, as the documentation already
  required. Vectors are checked by their component type and quantized fields by
  their compute type. A cast between `ti.u1` and another type raises the same
  error.

- **Wrong values:** `ti.bit_cast` of an f16 constant to u16 or i16, or of such
  a constant to f16, gave wrong bits. The compiler copied those of the f32
  value in which it keeps an f16 constant.

- **Wrong values:** in f32 on CUDA, operations of `ti.nw.spectral` could return
  zeros with status 0 for a matrix whose largest entry is above 2^126 (about
  8.5e37), because the reciprocal used for scaling was flushed to zero. The
  scaling now holds in the symmetric eigensolvers, SVD, polar decomposition,
  the normalized eigengap and the Lode angle. Three cases keep the limit, and
  their documentation states it: the spectral derivatives,
  `polar3_rotation_jvp`, and the closed-form eigensolvers in their inline form
  with `fast_math` on. The last case is `sym_eig3` with all default options;
  `method="jacobi"` or `native=True` avoids it.

- **Inaccurate results with status 0:** `ti.nw.spectral.svd3` and `polar3` lost
  accuracy for a matrix whose two smaller singular values are both small: when
  their product is near or below machine epsilon times the square of the
  largest one (about 2e-16 in f64, 1e-7 in f32). `polar3` could also refuse
  such a matrix with status 3 although `det F > 0`. NW Engine 0.1.0 has the
  fault with its default method and with `"qdwh"`, while its documentation
  promised a few epsilons. Measured in f64 with the same algorithm run in
  NumPy, with the largest singular value 1:

  | Operation, method | Other singular values | Error of the reconstructed matrix, in epsilons |
  |---|---|---:|
  | `svd3`, `"newton"` | 1e-6, 1e-12 | up to 1.8e5 |
  | `svd3`, `"newton"` | 1e-7, 1e-14 | up to 1.7e6 |
  | `polar3`, `"newton"` | 1e-12, 1e-12 | up to 5.5e5 |
  | `polar3`, `"qdwh"` | 1e-10, 1e-10 | up to 3.9e5 |

  With 1e-9 twice, `polar3` refused 17 of 200 matrices, with 1e-10 twice 90 of
  200. The new default method `"jacobi"` corrects both operations. `"newton"`
  and `"qdwh"` keep the limit, and their documentation now states it.

- **Wrong values:** `ti.nw.linalg` field operations on a reordered mesh
  attribute (`place(..., reorder=True)`) with contiguous storage read and wrote
  it in storage order. They now apply its index map.

- **Wrong values:** with `real_matrix_scalarize=False` (not the default), a
  component of a matrix field with a constant index other than the first was
  read and written at the wrong address on the CPU, and stopped with a
  misaligned address on CUDA.

### Fixed: errors and crashes

- A `ti.func` with an `if`, a loop, a subscript or a local matrix can be called
  in a `ti.real_func`. Its statements were put into the kernel being compiled
  instead of the real function, which gave a compiler error, ended the process
  at the first launch or, in some cases, happened to work. Stock Taichi 1.7.4
  has the fault too. In 0.1.0 a real function that calls
  `ti.nw.spectral.sym_eig3` with its default method ends the process. Every
  `method` of `sym_eig3`, `sym_eigvals3`, `principal_values` and `sym_expm` now
  works inside a real function.

- With `real_matrix_scalarize=False` (not the default) a kernel that reads or
  writes a whole matrix of a field or ndarray could end the process on x86-64
  or stop with a misaligned address on CUDA. The generated code assumed the
  alignment of the whole matrix, while fields and arrays give that of one
  component.

- The CPU, CUDA and AMDGPU backends raise an error when a program creates more
  than 512 live SNode trees. Before, the 513th tree wrote past an array of the
  runtime and could end the process later. The error states the number of
  trees, the limit and the remedies. The refused fields stay pending: destroy a
  tree and use or finalize them again. A tree whose creation fails, for example
  for lack of memory, no longer uses up the place of a destroyed one.

- Compiling a second kernel that calls the same real function no longer reads
  freed compiler data, and a bit struct with a member that is not accessed
  uniquely in a loop no longer risks a crash during compilation.

- An error found while a kernel is compiled in a worker thread is raised as a
  Python exception from the kernel call. Before, it ended the process
  (`terminate called`). Other kernels still compile and run afterwards. A real
  function that failed to compile reports the same error on every later call,
  from any kernel, as does one compiled inside it; before, a later call could
  generate code from its unfinished body.

- CPU: on x86-64 processors with AVX-512 (checked for Skylake-SP, Cascade
  Lake, Ice Lake server, Sapphire Rapids, Zen 4 and Zen 5; not Haswell or
  Zen 3), some kernels, among them ordinary FEM kernels, failed to compile with
  `LLVM Module broken` ("Instruction does not dominate all uses!"). The SLP
  vectorizer of LLVM 22.1.8 returned code that uses a value before defining
  it. Such a kernel is now optimised again without SLP vectorization, which a
  debug-level log line records. Kernels that compiled before get the same
  code. NW Engine 0.1.0 has the fault too.

- `ti.math.isnan` and `ti.math.isinf` support `default_fp=ti.f16`. They cast
  the f16 value to u32, which is not a valid bit cast.

- Offline cache: a kernel compiled with `debug=True` or
  `check_out_of_bound=True` no longer reports the name or source line of
  another kernel. The messages of the run-time checks are part of the compiled
  code, but the cache key held neither the kernel name nor the source
  positions, so two kernels with equal bodies shared one entry and the second
  reported the first. With either option on, the key now holds the kernel name
  and the source trace of every statement and expression, including those in
  inlined and real functions. Such a kernel is therefore compiled again when
  its file is moved, when its lines shift, or when a different number of
  kernels was declared before it (the kernel name holds that count). Running an
  unchanged program again still loads its kernels from the cache. Without these
  options the keys do not change.

- Offline cache: a cache directory that cannot be created, examined or listed
  no longer raises an error when the program is finalized (for example in
  `ti.reset()`). If it cannot be created, the engine warns and the compiled
  kernels are not written. If it cannot be listed, the engine warns and skips
  the cleaning.

- Offline cache: an index (`ticache.tcb`) that exists but cannot be read is no
  longer replaced by one without the entries of earlier runs. The engine warns,
  writes nothing and leaves the cache as it is; the cleaner does the same.
  Before, an I/O error while reading the index counted as damage, and the
  cleaner could remove the whole cache. A missing or damaged index is still
  rebuilt. If an index stays unreadable, correct its permissions or delete it.

- A kernel call frees its launch context and the temporary copies of array
  arguments when it returns or raises. Each call used to leave a reference
  cycle that held them until Python's garbage collector ran.

- A data type read from a field, such as `x.dtype`, works wherever `ti.f64` and
  the others do: as an annotation of a kernel or function argument or result,
  as the `dtype` of `ti.types.ndarray`, in `ti.types.argpack` and as a cast
  `x.dtype(1)` in a kernel. It is another Python object than `ti.f64`, and
  these places compared objects, so they raised `Invalid type annotation` or a
  similar error, as in Taichi 1.7.4.

- LLVM AOT modules: getting a kernel from a module compiled for another
  architecture (for example a CUDA module directory opened by a CPU runtime)
  raises an error that names both. Before, the loader checked the metadata
  version, the kernel name and the task functions, and labelled the code with
  the architecture of the running program. The target triple stored in the
  kernel's LLVM module is compared; a module without one is accepted as before.

- `ti.loop_config(block_dim=...)` raises an error for a negative value on every
  backend. CUDA, AMDGPU and Vulkan accepted negative multiples of 32.

- CUDA: after a launch, the C++ `LaunchContextBuilder` points at its own host
  argument and result buffers again, not at freed device buffers.

### Deprecated

- For 3x3 matrices, `ti.sym_eig`, `ti.svd` and `ti.polar_decompose` now emit a
  DeprecationWarning during compilation. Results and 2x2 calls are unchanged.
  `ti.sym_eig` can return wrong eigenvectors, in f64 too, for example for a
  sheared matrix or close eigenvalues; the other two are accurate to about 1e-9
  in f64. The replacements in `ti.nw.spectral` also report status. `sym_eig3`
  returns a struct with ascending eigenvalues, `svd3` returns descending
  non-negative singular values as a vector, and the default `polar3` requires
  det(F) > 0.

### Changed

- `ti.nw.spectral.svd3` and `polar3` use `method="jacobi"`, one-sided Jacobi
  rotations, by default instead of `"newton"` (capability versions 82 to 85).
  This corrects the loss of accuracy described under "Fixed: wrong values".
  Pass `method="newton"` for the previous results, with that fault.
  - `svd3` keeps its accuracy when the singular values differ hugely in size,
    and it is faster: for 262,144 matrices on a GB10 1.84 instead of 8.01 ms on
    CUDA and 14.9 instead of 62.5 ms on the ARM64 CPU in f64, 0.18 instead of
    0.30 and 12.1 instead of 46.5 ms in f32. The signs of the columns of `U`
    and `V` and the last digits can differ from before; for the matrices with
    two small singular values more than the last digits differ. A finite matrix
    always has status 0, also when a singular value is too large for the type
    and comes back infinite.
  - `polar3` still requires `det F > 0`, but no longer refuses valid matrices
    with two small singular values. It returns status 3 when the smallest
    singular value is at or below machine epsilon times the largest entry.

- A matrix argument of a `ti.func`, and a matrix assigned to a new name, is no
  longer copied where the copy is only read and the original does not change
  before the last read. This holds for indexed reads, also with run-time
  indices, in kernels and real functions. Such kernels compile and can run
  faster; a few run slightly slower (3.7 % in one large kernel on a GB10). The
  operations are the same; with `fast_math` the last digits can differ. The
  copy is kept in the gradient kernels of `ti.ad`, for a variable declared
  outside a parallel loop and copied inside it, and where a copy is read
  through a swizzle or a slice.

- CUDA: the LLVM optimisation pipeline unrolls loops again (`LoopUnrolling` on,
  as in stock Taichi 1.7.4; nw-engine 0.1.0 had it off). Loops that are not
  `ti.static` over small local vectors and matrices, indexed by the loop
  variable, stayed rolled in 0.1.0, which kept those values in per-thread local
  memory (see `BUILD.md`). Explicit KKS, 400^3, f64, one A100, ms per step in
  two passes:

  | Engine | ms per step |
  |---|---:|
  | stock Taichi 1.7.4 | 61.8 / 61.5 |
  | nw-engine 0.1.0 | 116.5 / 116.2 |
  | this change | 64.4 / 64.3 |
  | this change, `TI_NW_CUDA_LOOP_UNROLL=0` | 116.5 / 116.4 |

  On a GB10 at 224^3 the step went from 126 to 95 ms. The first step, which
  includes compilation, is unchanged (14.8 s).

- New diagnostic switches `TI_NW_CUDA_LOOP_UNROLL` and `TI_NW_CUDA_SLP`
  override loop unrolling and SLP vectorisation in the CUDA pipeline: `0` or
  `1`; unset or empty selects the default (on); any other value raises an error
  naming the variable when CUDA is initialized, before the CUDA context is
  retained. SLP on or off made no difference on the KKS case above.
  `ti._lib.core.nw_cuda_pipeline()` reports the settings in use (see
  `BUILD.md`). Both settings are part of the offline-cache key and of the
  cached-PTX stamp, so CUDA kernels cached by 0.1.0 are compiled again.

- CUDA: every loop of the native bodies of `ti.nw` is marked either for full
  unrolling or to stay rolled, so neither the unrolling switch nor the
  unroller's size thresholds change their code. The full and mode-2 four-leg
  transforms, the elimination of the LU factorization and the forms for a
  run-time order of Cholesky and of the bounded symmetric eigenvalues and least
  squares stay rolled, as in 0.1.0.

- CUDA: a parallel `range` loop whose bounds are known only at launch is
  launched on as many blocks as its length needs, as a loop with constant
  bounds already was, instead of on the full grid. This shortens short loops,
  reductions above all, since every launched thread adds its partial result to
  the total. It applies when each bound is a constant, an `i32` scalar argument
  or one axis of the shape of an array argument (NumPy array, ndarray, tensor
  or field view); a loop over a 1-D array argument is included. Any other bound
  (a product of axes, as in a loop over an array of two or more dimensions, an
  expression, `ti.ndrange` of a run-time length, a value read from a field, a
  scalar member of an argument pack) keeps the full grid, and so do kernels of
  LLVM AOT modules, whose file layout is unchanged. The choice does not depend
  on `advanced_optimization`. The bounds are stored with the cached kernel; the
  offline-cache metadata format stays 2. A CPU, CUDA or AMDGPU kernel file
  without them is rejected when it is read, and that kernel is compiled again.
  Measured on a GB10 (CUDA, plain Taichi reduction over 1,000 entries,
  microseconds per call, before / after): f64 with a run-time bound 399.5 /
  21.8 (25.7 with a constant bound), array views with a run-time bound 399.6 /
  25.8.

- CUDA: sums, minima and maxima of a parallel loop in `f64`, `i64` and `u64`
  combine the partial results of the 32 threads of a warp before the atomic
  operation on the result, as `f32` and `i32` already did, instead of doing one
  atomic operation per thread. It applies to scalar results that Taichi reduces
  per thread (a local variable or a 0-D field). Integer results and all minima
  and maxima are unchanged; the order of the additions of an `f64` sum differs,
  and was not fixed before. Where fewer than 32 threads of a warp are active,
  as with a `block_dim` below 32, every thread still does its own atomic
  operation. Reductions into vectors and matrices are not combined, in any
  type. Before this change, dot product in a plain Taichi kernel: 1,000,000
  entries, 0.09 ms in `f32` and 2.0 ms in `f64` on an A100, 0.19 and 0.60 ms on
  a GB10; 262,144 entries, 18 and 355 microseconds on a GB10. Plain kernels
  over 1,000,000 entries on a GB10, microseconds before / after: `f64` dot
  399.5 / 22.8, `f64` norm 397.8 / 21.8, dot of `f64` 3-vectors 512.4 / 190.8,
  of `f64` 6-vectors 601.8 / 586.8; `f32` dot unchanged at 20.8. Not measured
  on the A100 with the change.

- On CUDA, `i32` minima and maxima that Taichi reduces per thread (a local
  variable or a 0-D field) end with one hardware atomic instruction per warp,
  as in `i64`, not with a compare-and-swap loop. `ti.nw.linalg.max_abs_into`
  and `status_stats_into` use them for `f32` data. Results do not change. The
  speed was not measured with the change.

- CUDA: kernel launches keep one device buffer for their arguments and results.
  Each launch took them from the CUDA memory pool that also holds the fields.
  When the fields filled the pool and it held more than 128 MiB, every launch
  followed by a synchronization made the driver map and release memory: on an
  A100, kernels over 128 MiB to 1.8 GiB of fields took 1.2 to 5 milliseconds
  longer per call. The time was not measured with the change. A launch that is
  given a host array still takes its device copy from the pool.

- CUDA: a kernel launch no longer asks the driver for the function of each of
  its tasks. Repeated launches use the handle kept from the first lookup. On an
  A100 the lookups took 1.6 of the 19.4 microseconds of a two-task launch; the
  time was not measured with the change. Results do not change. The profiler
  scope `cuda_module_get_function` now counts first lookups only, not one per
  task of every launch.

- Ordinary kernel calls and `ti.sync()` run the checks of newly declared fields
  only on the first call after `ti.init()` and when a field, an SNode under
  `ti.root` or an unfinalized `ti.FieldsBuilder` is pending. Before, each of
  them ran the checks. The errors are the same, and a check that failed is
  still reported by each later call until its cause is removed. The time was
  not measured.

- CPU and CUDA: launching a kernel no longer copies the launcher's record of it
  (parameter list and task list). Only the CPU and CUDA launchers changed; the
  AMDGPU launcher still makes the copy.

- LLVM kernels can reuse ndarray data and gradient pointers and shape
  dimensions across element stores within a launch.

- `ti.nw.linalg` field operations (and the field drivers of the local solvers
  and `matvec`, which use the same helpers): the layout description and the
  field view of an operand are formed on its first use and kept on the field
  object, instead of being rebuilt from every component's SNodes on every call.
  Before each launch the generation of every SNode tree that holds a component
  is still compared with the recorded one, so a field of a destroyed tree or of
  a program ended by `ti.reset()` raises the same error as before. Results,
  errors and signatures are unchanged. Microseconds per call including a sync,
  fields of 1,000 elements, one A100 and one x86 CPU, medians over nine
  operations and f32/f64 (`misc/nw_tools/field-call-cost`), before / after / a
  plain Taichi kernel:

  | Field | CUDA | CPU |
  |---|---:|---:|
  | scalar | 175 / 103 / 36 | 290 / 251 / 197 |
  | 3-vector | 234 / 104 / 36 | 323 / 224 / 173 |
  | 3x3 matrix | 379 / 105 / 36 | 408 / 219 / 168 |
  | 9x9 matrix | 2027 / 107 / 37 | 1444 / 231 / 175 |

  The Python preparation of a call takes 6 microseconds (60 to 1,240 before);
  the rest is the kernel launch.

- `ti.nw.linalg` field operations: an operand that a call does not have (mask,
  validity flag, device coefficient, unused `ys` of `multi_dot_into`) is no
  longer passed to the kernel as a second view of another operand, and a
  squared norm passes its field once. `copy` launches with 2 array arguments
  instead of 6, `fill` and `scale` with 1 instead of 6, `dot_into` with 3 and
  `norm_into` and `max_abs_into` with 2 instead of 4, 4 and 3. Each set of
  absent operands has its own kernel instance; a norm no longer shares the
  instance of `dot_into`. These figures count arguments; the table above was
  measured without this change. With it, on an A100 (1,000 elements, medians
  over shapes and f32/f64, microseconds including a sync; first engine build /
  with both changes / plain kernel): `copy` 304 / 80 / 26, `fill` and `scale`
  226 / 73 / 35, `axpy` and `axpby` 307 / 82 / 37, `dot_into` 1998 / 1053 / 37,
  `norm_into` and `norm_sq_into` 1658 / 1042 / 37, `max_abs_into` 989 / 880 /
  35.

- `ti.nw.linalg` reductions in the default `"atomic"` mode on CUDA (`dot_into`,
  `norm_sq_into`, `norm_into`, `max_abs_into`, `check_finite_into`,
  `multi_dot_into` and the fused operations): a field that does not fill the
  largest grid of the device no longer launches it. Every launched thread adds
  a partial result to the total, also without an element, so a field of 1,000
  elements paid for several hundred thousand atomic operations. The grid now
  follows the length of the field (see the entry on CUDA `range` loops above),
  with one kernel instance for fields of every length. The terms added are the
  same; the order of the additions is not fixed, as before. The updates no
  longer pass coefficients they do not read. Measured on a GB10 (CUDA, 1,000
  entries, microseconds per call, before / after / a plain kernel), with the
  reductions compiled for a constant loop end of 1,024 instead of the grid
  sized at launch: copy 152 / 30 / 13, f64 dot 407 / 36 / 19, f64 norm 407 / 33
  / 19.

- `ti.nw.linalg` field operations called again on the same fields launch the
  kernel instance of the earlier call without repeating the operand checks and
  the instance lookup. Each call still checks that every operand has its
  recorded components, that their SNode trees are live and that no `ti.ad.Tape`
  or forward-mode context records; pending fields are materialized as before.
  Results and signatures are unchanged. Coefficients and factors given as
  numbers are now converted before the operands are checked (also in `matvec`),
  so a call with both a bad number and a bad operand reports the number.
  Microseconds per call, before / after / a plain kernel: 72 to 82 / 41 to 50 /
  26 to 38 on an A100; on a GB10, after / a plain kernel: 16 to 20 / 10 to 15.

- `ti.nw.linalg` field operations called again on the same fields launch
  through a launch context that already holds the field views and set only the
  numbers that changed. The cost of a call grew with the number of its
  arguments: at 1,048,576 entries on an A100 `lincomb` with three operands took
  22 to 31 microseconds more than a plain kernel in both f32 and f64. Results
  do not change. The new cost was not measured with the engine.

- `ti.nw.solvers.lu_factor` and `lu_solve` of orders 2 to 5: the solves
  (vector, matrix and unit-scale) on every backend, and the factorizations
  (equilibrated and unscaled) on CUDA except order 5 in f32, run a fully
  unrolled native body that chooses the pivot row by selects instead of
  indexing with it, so that once inlined its operands are addressed at constant
  indices only. The CUDA tests look for local memory in kernels holding only a
  scaled vector solve of order 3 or 5, or, where the unrolled factor is used,
  an equilibrated factor or the combined factor and solve of those orders (not
  checked: matrix and unit-scale solves, larger callers, spills in the machine
  code). Time of the unrolled over the general body on a GB10, CUDA, 1,048,576
  points: factor of order 3 0.97 (f64) and 0.82 (f32), of order 5 1.02 (f64)
  and 1.11 (f32); solves of orders 3 and 5 0.92 to 1.01. Order 5 in f32
  therefore keeps the general factor (1.703 against 1.897 ns per point), and so
  do all orders on the CPU backends, where the unrolled factor was slower (f64,
  order 5: 12.8 against 8.4 ns per point). Orders 2 and 4 were not timed. The
  unrolled body performs the same operations in the same order as the general
  one: with the same arithmetic (backend, `fast_math`, no operand known at
  compile time) factors, statuses and solutions are the same bits. `LUFactor`
  and its fields are unchanged. Orders 1 and 6 to 9 keep their bodies.

- The native bodies of `ti.nw` are in a bitcode file of their own,
  `runtime_nw_<arch>.bc`, next to `runtime_<arch>.bc`. The engine reads it when
  a kernel that calls a native body is compiled, so a program without one, or
  with all such kernels in the offline cache, starts without parsing the
  bodies. Results do not change. A missing, damaged or foreign file raises an
  error that names it. Loading an AOT module does not need the file.

- The wheels are on PyPI as `nw-engine` (`pip install nw-engine`), as well as
  on the GitHub release of their tag.

- The wheel metadata requires Python 3.12 or newer and lists CPython 3.12 as
  its only Python classifier. The metadata of 0.1.0 said Python 3.9 or newer,
  although only CPython 3.12 wheels exist.

- macOS performance: performance work currently targets Linux (x86-64, ARM64
  and NVIDIA GPUs). The macOS ARM64 wheel is supported for correctness, but it
  is not tuned, and some operations may run slower than in earlier releases.
  Please report wrong results on macOS as bugs. Once the Linux wheels have
  measured per-device defaults, macOS will get the same performance work.

- `misc/check_env.py` reads CUDA library names and their search order from the
  engine environment definition.

### Added

Unless stated otherwise the new `ti.nw` operations are provisional: their names
and arguments may still change. `ti.nw.CAPABILITIES_VERSION` is 86 (20 in
0.1.0); the number in brackets is the version that added an entry.

#### General

- Every operation of `ti.nw.capabilities()` has a `tier`, `"stable"` or
  `"provisional"` (no stability promise); all earlier operations are
  `"stable"`. `supports()` is unchanged (`ti.nw.CAPABILITIES_VERSION` 21).

- Capability entries (kind `"local"`, f32 and f64, every backend,
  `derivative: False`, tier `"stable"`) for the `ti.nw.tensors` functions of
  0.1.0 `identity_t4`, `sym_projector_t4`, `t4_minor_projection_to_mandel`,
  `mandel_to_t4`, `sym_part_to_mandel`, `mandel_to_matrix` and
  `matrix_to_mandel`, so `ti.nw.supports("tensors.<name>")` is True for them;
  the functions are unchanged (`ti.nw.CAPABILITIES_VERSION` 22).

- One list of status codes for every `ti.nw` module. -1
  (`STATUS_UNINITIALIZED`), 0 (`STATUS_OK`) and 2 (`STATUS_NONFINITE`) mean the
  same in every module. Every new code is unique across modules, from 16 on:
  `ti.nw.solvers.STATUS_ITERATION_LIMIT` (16), `STATUS_LINE_SEARCH_FAILED` (17)
  and `STATUS_OUTSIDE_BOUNDS` (18); `ti.nw.elements.STATUS_SINGULAR` (19) and
  `STATUS_INVERTED` (20); `ti.nw.grid.STATUS_BAD_SPACING` (21). Later ones are
  `STATUS_INVALID_SPARSE_PLAN` (22) and `STATUS_INACCURATE` (23) of
  `ti.nw.sparse`. The 0.1.0 codes are unchanged: 1 and 3 keep their
  module-local meanings (`solvers`: `STATUS_ZERO_PIVOT`, `STATUS_NOT_SPD`;
  `spectral`: `STATUS_NOT_CONVERGED`, `STATUS_OUTSIDE_DOMAIN`), so a caller
  that combines statuses from several operations keeps a 1 or 3 with the module
  that returned it.

- The keyword `native` of the `ti.nw` operations written in Taichi (versions 63
  to 85): `False` (the default) is the inline form; `native=True` inserts a
  generated native body with the same arithmetic in the same order on x64,
  arm64 and CUDA, in f32 and f64; `native="auto"` takes the form named by the
  route table of the backend, which is the inline form for every operation in
  this release. On other backends and in kernels compiled for differentiation
  `native=True` raises an error at compile time.
  - Operations: in `ti.nw.tensors` `inverse3_det`, `tensor4_apply`,
    `tensor4_apply_left`, `tensor4_compose`, `tensor4_mode`, `acoustic`,
    `voigt_to_mandel`, `mandel_to_voigt`, `congruence`, `cofactor`,
    `sym_outer`, the two `two_point_tangent_apply` forms and
    `low_rank_update_apply` (1 to 6 columns); in `ti.nw.spectral` the
    eigen-solvers, `principal_values`, `sym_expm`, `polar3` and `svd3` (not
    with `method="qdwh"`), and the matrix functions and derivatives whose
    capability entries list it; the operations of `ti.nw.kinematics`; the
    point, face and stiffness operations of `ti.nw.elements`; and in
    `ti.nw.grid` `diffusion_row` and the Fourier-bin operations except
    `derivative_symbol`. The capability entries give the values (`"native"`),
    the backends (`"native_archs"`) and, where they are limited, the node
    counts (`"native_nodes"`: 4, 8, 10 or 20; faces TRI3, TRI6, QUAD4 and
    QUAD8). For another size `native=True` raises and `"auto"` is the inline
    form.
  - `ti.nw.kinematics.pk1_to_pk2_pullback` treats `native=True` as a request:
    where no native body can be used it takes the inline form without an error.
  - Without `fast_math` the two forms return the same bits on the CPU backends
    and in f64 on CUDA. In f32 on CUDA devices from sm_100 on (a GB10) they
    agree to rounding, because the compiler joins pairs of f32 operations into
    packed instructions differently in the two forms; `TI_NW_CUDA_SLP=0` turns
    that off. Statuses and failure fills are the same; a determinant with
    `STATUS_NONFINITE` may be NaN in one form and infinite in the other. With
    `fast_math` the forms agree to rounding; eigenvectors may be another basis
    where roots are close, and on CUDA in f32 the inline `skew_exp` calls the
    fast sine of the device and the native body the accurate one.
  - The bodies are written by `misc/nw_tools/native-gen/nwgen.py` from the
    Python formula of each operation.

- `ti.nw.device_buffer(x)` gives the address and byte strides of a primitive
  ndarray or a contiguous dense field on CPU and CUDA, as a writable borrowed
  array interface. `ti.nw.cuda_device()` gives the identity of the first
  visible GPU and the CUDA driver version. `require_default_cuda_stream` checks
  that kernels launch on the default stream (38, 39, 41).

- `taichi/nw/env_definition.json` in the wheel states the build identity,
  Python dependencies, CUDA library requirements and the optional cuDSS and
  multi-GPU (NCCL) groups. `taichi/nw/env_check.sh` verifies an installed
  environment against it and records its build identity as JSON.

- `misc/nw_tools/` holds the benchmarks and test helpers used for the fork,
  each with a README. They are part of the source, not of the wheel.

#### `ti.nw.tensors`

- `inverse3_det(A, *, require_positive=False, on_failure="zero")`: inverse,
  determinant and status of a 3x3 matrix together. `require_positive=True`
  rejects negative determinants as well as zero. A nonfinite reciprocal of an
  accepted determinant gives `STATUS_NONFINITE`. With `on_failure="nan"` every
  entry of a failed inverse is the canonical quiet NaN, also under fast math
  (43, 45).

- `sym_outer`, `jump_basis`, `axial`, `hat`, `cofactor`, `congruence`,
  `voigt_average_bulk_modulus` and `low_rank_update_apply` (33).

- `ti.nw.tensors.two_point_tangent_apply(F, S, C, grad_v)`: `(dP, status)` with
  `dP = grad_v S + F (C : sym(F^T grad_v))` for a 6x6 Mandel or 9x9 `C`,
  without forming the 9x9 two-point tangent; with it `ti.nw.tensors.STATUS_OK`
  and `STATUS_NONFINITE` (the shared codes 0 and 2) (23).

- `ti.nw.tensors.two_point_tangent_apply_isotropic(F, S, lam, mu, grad_v)`: the
  same for the isotropic tangent given by its Lame constants (23).

#### `ti.nw.kinematics`

- `green_strain`, the Hughes-Winget increments `hw_increment` and
  `hw_increment_velocity`, `hw_pk1_jvp` (the PK1 stress and its variation
  together as `(P, dP)`), the pull-backs `spatial_to_pk2`,
  `spatial_pullback_jvp` and `pk1_to_pk2_pullback`, and `admissible_rank1_jump`
  (37). In f32 `spatial_pullback_jvp` multiplies the tangent by `det F` first:
  a product `det(F) C` above 3.4e38 gives a tangent that is not finite, with
  `STATUS_OK`.

- `ti.nw.kinematics.hw_pk1_tangent` (78): the whole derivative of the end PK1
  stress of a Hughes-Winget step with respect to `F`, with the stress, from the
  operands of `hw_pk1_jvp` without a direction. It returns what nine calls of
  `hw_pk1_jvp` with the unit directions return, to rounding, with 2,685
  arithmetic operations instead of about 11,000. An operand that is not finite
  need not make every entry NaN, as it does there. The result is a flat81
  vector (the default) or a t4 matrix, as the PK1 stiffness forms of
  `ti.nw.elements` take it. The stresses need not be symmetric. Both Jacobians
  are Mandel matrices; convert tensorial Voigt ones.

- `ti.nw.kinematics.pk2_to_pk1_tangent` (80): the whole derivative dP/dF of
  `P = F S(E)` from `F`, the second Piola-Kirchhoff stress and the material
  tangent `dS/dE`. The tangent is a 6x6 Mandel matrix, a 9x9 t4 matrix or an
  81-vector, and needs no major symmetry; in its last two indices only the
  symmetric part enters, because the strain is symmetric. The result is a
  flat81 vector (the default) or a t4 matrix, as the PK1 stiffness forms of
  `ti.nw.elements` take it. It takes 729 arithmetic operations for a 6x6
  tangent and 756 for a full one.

#### `ti.nw.elements`

- `isoparametric_map`: `detJ` and `dN/dX` of a 3-D element at one point from
  one cofactor pass, with a scale-free singular test (`STATUS_SINGULAR`, 19)
  and an inverted status (`STATUS_INVERTED`, 20). `element_gather`,
  `element_gather_grad`, `element_force_accumulate` and
  `element_force_scatter`: nodal values read once through the connectivity,
  their gradient at a point, and nodal forces summed over the points of an
  element before one atomic add per node and component (24).

- `element_pullback_map`, `element_pullback_grad` and `element_pullback_force`:
  the same pass on coordinates relative to the element, which is more accurate
  far from the origin (31). On a GB10 with CUDA it ran from 13 % slower (HEX20
  f32) to 13 % faster (HEX20 f64) than the pass above.

- Stiffness contributions of a node pair, one 3x3 block at a time:
  `stiffness_block`, `stiffness_block_accumulate` and
  `geometric_stiffness_block` for a symmetric-strain tangent in Mandel,
  tensorial Voigt or engineering Voigt storage (44); `pk1_stiffness_block` and
  `pk1_stiffness_block_accumulate` for a full dP/dF tangent without assumed
  symmetry, stored as `"flat81"` (default) or `"t4"` (46). `stiffness_column`
  and `pk1_stiffness_column` compute the part shared by all row nodes once, for
  the `*_from_column` forms (46, 47). Pass `F` to both stages for the total
  Lagrangian material tangent.

- `fbar_dilatation`, `surface_frame`, `face_local_jump`, `face_tangent_action`,
  the face mass products and `corner_dilatational_length` (35).
  `fbar_dilatation` reports the status of the failing point with the lowest
  index and takes at most 33,554,431 points. `corner_dilatational_length` uses
  the corner positions and a static `quadratic` flag; a volume that overflows
  gives length 0 and `STATUS_SINGULAR`.

- `element_cfl_length`: a bound of the explicit time step from the mapped
  geometry (48). Supply the stiffness quadrature and positive lumped mass
  fractions; curved elements are covered. Default equal fractions are heuristic
  for quadratic elements. Use the current c_d. The bound excludes
  hourglass-control stiffness, contact, penalty terms and nonlinear tangent
  effects beyond that speed. Map validity is checked only at quadrature points.

- `scalar_mass_block` and `scalar_diffusion_block` return the symmetric element
  blocks `w N N^T` and `w G G^T` of a scalar unknown at one point (51);
  `scalar_mass_row` and `scalar_diffusion_row` one row of them, for loops with
  one thread per element row (77). The weight of the diffusion row can also be
  a matrix. For the 20-node element, mass plus diffusion of 262,144 points,
  with one gradient table shared by all elements, took 0.29 ms in f32 and 5.3
  ms in f64 on a GB10, against 2.9 and 11.8 ms with the blocks. With 8 and 10
  nodes the rows were about three times faster in f32 and up to 1.4 times
  slower in f64.

- `element_matrix_apply` multiplies the gathered nodal values of one element by
  its stored dense matrix, so a matrix-vector product reads each node once per
  element (52).

#### `ti.nw.solvers`

- `local_newton`: damped Newton iteration for a local system of 1 to 9
  unknowns, the law passed as `ti.func` callables, with backtracking, optional
  bounds, one full Newton update after convergence (`polish=True`) and, with
  `return_factor=True`, the LU factor of the Jacobian at the converged iterate.
  It returns `STATUS_ITERATION_LIMIT` (16), `STATUS_LINE_SEARCH_FAILED` (17),
  `STATUS_OUTSIDE_BOUNDS` (18) or `STATUS_SINGULAR` (19) (25). The keyword
  `linear_solve` selects the solve of the step (27, 79):
  - `"pivoted"` (default): scaled partial pivoting as in `lu_factor`;
  - `"direct"`: the adjugate, for 1 to 3 unknowns and well-scaled,
    well-conditioned Jacobians. A Jacobian outside the documented range is
    refused with `STATUS_SINGULAR` even if it is regular (in f32, `2^50 I`). A
    passed singular test does not imply an accurate step: near the threshold an
    f32 step of 2 unknowns can be 14 percent off with `STATUS_OK`. The
    documentation of the function gives the ranges and the error bound;
  - `"row_scaled"`: the pivots and the singular test of the default in exact
    arithmetic with fewer divisions (14 against 175 for seven unknowns). A row
    whose largest entry is outside [2^-126, 2^126] in f32 or [2^-1022, 2^1022]
    in f64 gives `STATUS_SINGULAR`.

- `condense_tangent` and `condense_tangent_apply`: the tangent `A - B J^{-1} D`
  of an implicitly defined local state, and its product with a vector, from the
  LU factor of `J` (25). `local_newton_tangent` returns the tangent with the
  solution, from one elimination after the iteration, for up to 9 unknowns and
  9 inputs (79). For a J2 law with seven unknowns (f64, 100,000 points) it
  takes 2.6 ms on a GB10 with CUDA against 8.4 ms for `return_factor=True` with
  `condense_tangent`, and 12.2 against 19.0 ms on its ARM64 CPU.

- `local_trust_minimize` for 1 to 9 unknowns (53). It minimizes a local energy
  given as two `ti.func` callables, one returning gradient, Hessian and a
  further stopping measure and one returning the energy change of a trial step.
  With no active unknown it returns the seed with status 0. A non-finite energy
  change or tolerance gives status 2 and the last accepted iterate.

- `weighted_simplex_project`, the weighted projection of a small vector on the
  simplex, solved directly for three phases or fewer (34).

- `min_curvature_dir`, the direction of the smallest eigenvalue of a small
  symmetric matrix, from its tridiagonal form (34, 81). `tol` sets the width of
  the eigenvalue interval relative to the largest absolute active entry, with a
  floor of four machine epsilons; `max_iter` limits the Laguerre steps: pass
  64. For 262,144 matrices of order 6 on a GB10 it takes 1.82 ms on CUDA and
  13.2 ms on the ARM64 CPU in f64, 0.30 and 10.6 ms in f32.

#### `ti.nw.grid`

- `diffusion_row`: conservative variable-coefficient diffusion row
  `div(D grad u)` at one cell of a 1-D, 2-D or 3-D grid from its 3^d patch,
  compact or isotropic (2-D nine-point, 3-D nineteen-point) scheme, returning
  the value and a status (26). A Python spacing that is infinite, zero or below
  the smallest normal number in the dtype of the patches raises
  `TaichiTypeError` when the kernel is compiled.

- Operations at one bin of a 2-D or 3-D Fourier grid: `derivative_symbol`, the
  symbol of a gradient for the exact derivative and the central, forward and
  rotated differences, with three conventions for the Nyquist bin (55);
  `gradient_mode` (56) and its adjoint `gradient_adjoint_mode` (57);
  `project_gradient_mode` and `project_sym_gradient_mode`, the orthogonal
  projectors on gradients and symmetric gradients (58, 59); and
  `isotropic_green_mode`, the Green operator of an isotropic elastic medium in
  closed form, so no inverse is stored per bin (60). No mode is dropped by
  `derivative_symbol`: apply a floor on |d|^2 yourself.

- `compact_diffusion_into`, called from Python: a mass term plus a
  variable-coefficient diffusion operator on the active cells of a 2-D or 3-D
  grid, whose unknowns are numbered compactly, in one kernel launch. Faces to
  inactive cells carry no flux (61).

#### `ti.nw.linalg`

- The updates `elementwise_max`, `clamp_upper`, `add_abs` and `lincomb` for
  dense fields and Taichi ndarrays (36).

- `reduce_lanes_into`, reductions of many packed lanes in one call, with
  `lane_identity`, the start values (40). Minima and maxima report unmasked
  NaNs and keep infinities; an empty or fully masked lane gives +inf for a
  floating minimum, -inf for a floating maximum and INT_MIN for an integer
  maximum. f64 sums on a GB10 with CUDA, microseconds per call, against the
  same number of separate `dot_into` calls:

  | Entries | Lanes | reduce_lanes_into | Separate dot_into calls |
  | ---: | ---: | ---: | ---: |
  | 100,000 | 101 | 371 | 2,307 |
  | 1,000,000 | 8 | 338 | 332 |
  | 1,000,000 | 32 | 1,230 | 1,362 |
  | 1,000,000 | 101 | 3,913 | 4,975 |

- `fold_ranks_into` folds gathered lanes in rank order on CPU and CUDA (42).
  Sums match the host rank fold bit for bit except for subnormal flushing. CUDA
  flushes f32 subnormal inputs and results to zero. For f32 and f64, arm64 CPUs
  on Linux flush subnormal inputs, partial sums and results to zero, x64 CPUs
  flush subnormal results, and macOS keeps them. A flushed input keeps its sign; a flushed sum has the sign
  of the sum of the flushed terms, which can differ from the sign of the
  unflushed result.

- `status_stats_into` (54). One kernel call with one loop over the field counts
  the entries of an i32 status field that satisfy up to four caller-given
  comparisons and takes the largest magnitude of up to four f32 or f64 residual
  fields. A NaN is reported. An optional mask selects entries and is how an
  unused tail of the storage is left out.

- `box_natural_map_into` (62): the maximum and the sum of squares of the
  natural map `x - clip(x - scale r, lo, hi)`, with the number of entries that
  read or give an infinite or NaN value, optionally also without a proximal
  term in the same pass. If an entry is invalid, the maximum and the sum are
  NaN; clipping alone would hide a NaN residual.

#### `ti.nw.sparse`

- `DirectSolver` solves fixed-pattern f64 CSR systems, general or fully stored
  symmetric indefinite (32): on x64 and arm64 with Eigen SparseLU, on CUDA with
  NVIDIA cuDSS 1.0.x, which the user installs together with cuBLAS 13 and NVRTC
  13. A checked solve reports `STATUS_INACCURATE` (23) when the backward error
  exceeds the tolerance; a row of explicit zeros gives `STATUS_SINGULAR` (19)
  in the analysis and the factorisation. Values, right-hand sides and solutions
  can be scalar ndarrays or contiguous dense scalar or AoS vector and matrix
  fields; CUDA uses their storage directly (49).

- `DirectSolver(..., host_threads=k)` requests `k` host threads for the host
  part of the cuDSS analysis on CUDA, through NVIDIA's threading layer
  `libcudss_mtlayer_gomp.so.1` (capability 86). In one measurement on a GB10,
  8 threads took the analysis of 331,776 unknowns from 4.0 to 1.7 s;
  factorisation and solve did not change measurably. The default sets no
  threading layer. The layer is found beside `libcudss.so.1` or through
  `TI_CUDSS_THREADING_LIBRARY`; a missing layer raises. The CPU backend and
  solves on several processes reject the keyword.

- `DirectSolver` on several MPI processes with one CUDA GPU each, through the
  distributed mode of cuDSS, with a global backward-error check (50).

- Fills of a fixed sparse pattern on CPU and CUDA: `spgemm_values_into` (28),
  `csr_to_bsr_values_into` and `assemble_csr_values_into` (29), and
  `symmetric_average_into`, which averages transpose pairs (30). Operands are
  ndarrays or contiguous dense scalar and AoS fields, without copying; keep the
  owning SNode trees alive until the device finishes. An invalid sparse plan
  detected on the device sets `STATUS_INVALID_SPARSE_PLAN` (22); `chain=True`
  skips a fill after such an error. Oversized descriptors raise `OverflowError`
  before the launch and leave the outputs untouched.

- The f64 and f32 `EigenSparseMatrix` bindings have `set_value_map(offsets)`,
  which stores a checked copy of each source element's position in a compressed
  matrix's value array, and `scatter_values(prog, values)`, which writes a live
  CPU ndarray of `prog` through that map in one call without changing the
  pattern. `DirectSolver` binds the map at its first refresh and uses
  `scatter_values` for later ones. It falls back to per-entry writes on a
  binary without these bindings.

#### Meshes (`ti.Mesh`)

- Experimental: a mesh-for accepts meshes whose cells are not tetrahedra, such
  as hexahedra with eight vertices. The number of entries of a relation from a
  higher to a lower order is taken from the length of its table in the mesh
  metadata, and must be the same for every element. Meshes of triangles and
  tetrahedra are meant to keep their generated code and offline cache keys. The
  package has no loader for such meshes.

- `ti.mesh_local` on CUDA reports an error that names the attribute when a
  vector or matrix attribute would be cached (before: a failed assertion in a
  later pass). The experimental automatic cache no longer selects vector
  attributes.

- On CUDA, a mesh-for whose patch-local cache exceeds 48 KB of shared memory
  for the largest patch is an error that gives the sizes. The cache holds the
  attributes named in `ti.mesh_local` and, also without that hint, the index
  maps of the elements reached through relations.

- Mesh metadata whose high-to-low relation table does not hold the same number
  of entries for every element is rejected with a ValueError.

## 0.1.0 (2026-12-09)

### Added

- `ti.nw.tensors` inline tensor helpers (capability kind `"local"`, f32 and f64, every backend;
  `ti.nw.CAPABILITIES_VERSION` 10): `tensor4_apply`, `tensor4_apply_left`, `tensor4_compose`,
  `tensor4_mode`, `tensor4_mode2`, `dyad`, `dyad_mandel`, `vol_projector_mandel`,
  `dev_projector_mandel`, `acoustic`, the 6x6 conversions between `voigt` (tensorial strain),
  `voigt_gamma` (engineering strain) and `mandel`, the 6-vector conversions between `tensorial`, `engineering` and Mandel, and
  `flat81_to_t4` / `t4_to_flat81`.

- `ti.nw.tensors.tensor4_mode2(C, A, B, native=True)` calls a native body with rolled loops on
  the x64, arm64 and CUDA backends (other backends and differentiated kernels raise an error).
  The default, `native=False`, is the inline form on every backend, unchanged. Measured on CUDA,
  the native form runs slower than the inline form and does not shorten the first launch; it is
  kept for callers that need a call boundary. The capability entry stays kind `"local"` and gains
  `"native": (False, True)` and `"native_archs"` (`ti.nw.CAPABILITIES_VERSION` 11).

- `ti.nw.spectral` (capability kind `"local"`, f32 and f64, every backend; `ti.nw.CAPABILITIES_VERSION` 12): `sym_eig3(A, method="jacobi" (default) | "closed_form")` returns the local value `SymEig3` (ascending `evals`, orthonormal `evecs` columns, i32 `status`, zeros unless status 0), `sym_eigvals3` its eigenvalues and status, `eig3_reconstruct` the matrix from a `SymEig3`. The closed form returns the mean of the diagonal when the scaled deviator is within `CLOSED_FORM_ISOTROPY_RTOL` (f64 `1e-12`), with errors up to that tolerance times the scale there.

- `ti.nw.spectral` spectral functions of a `SymEig3` (capability kind `"local"`, f32 and f64, every backend; `ti.nw.CAPABILITIES_VERSION` 13): `eig3_apply(r, f0, f1, f2)` (`sum_k f_k v_k v_k^T`), `spd_log(r, floor)` (`log(max(a, floor))`), `sym_exp(r)`, `sym_sqrt(r)` (`sqrt(max(a, 0))`), `sym_invsqrt(r, floor)` (`1 / sqrt(max(a, floor))`), each a symmetric 3x3 matrix, zero unless `r.status` is 0; `spectral_energies(r, lam, mu)`, the tension-compression split `(psi_pos, psi_neg)` of the isotropic energy by principal strains; `principal_values(A, method=)`, the ascending eigenvalues without status. One decomposition can serve several functions in a kernel.

- `ti.nw.spectral` derivatives of spectral functions of a `SymEig3` (capability kind `"local"`, f32 and f64, every backend, `derivative: False`; `ti.nw.CAPABILITIES_VERSION` 14): `eig3_divided_differences(r, f0, f1, f2, d0, d1, d2)` (the symmetric 3x3 divided differences `g`), `eig3_derivative_apply(r, g, H)` (`sum g_ij P_i H P_j`) and `eig3_derivative_full(r, g)` (the same operator as a 9x9 `T4`, unsymmetrised); `dlog_apply/dlog_full(r, [H,] floor)`, `dexp_apply/dexp_full`, `dsqrt_apply/dsqrt_full(r, [H,] floor)`; `positive_part(r)` (`max(a, 0)`) and `positive_part_tangent_apply/positive_part_tangent_full`. Near-equal roots take the limit form below `DIVIDED_DIFFERENCE_NEAR_RTOL` (f64 `1e-6`, f32 `2**-7`; for exp the scale is at least 1); the positive-part tangent treats roots as equal below `POSITIVE_PART_EQUAL_RTOL` (f64 `1e-8`, f32 `2**-20`). Inside a cluster of roots that are zero up to rounding the positive-part tangent coefficients are only guaranteed to lie in [0, 1] and may depend on the basis. Below the floor `dlog` and `dsqrt` continue `1/floor` and `0.5/sqrt(floor)`, a regularised tangent rather than the exact derivative.

- `ti.nw.spectral` decompositions and related operations (capability kind `"local"`, f32 and f64, every backend, `derivative: False`; `ti.nw.CAPABILITIES_VERSION` 15): `sym_eigvals3_scaled_jacobi(A)` (eigenvalues only, exactly eight cyclic Jacobi sweeps on the matrix scaled by its largest entry, for criteria whose branches depend on that algorithm's gaps; may differ from `sym_eigvals3` in the last bits) and `eig3_min_normalized_gap(evals)` (smallest gap over the largest magnitude, zero at or below 64 epsilons); `skew_exp(W)` (Rodrigues rotation of the skew part above the diagonal, series for small angles); `sym_expm(A, method=)` (`sym_exp(sym_eig3(A))`, zeros on non-finite input); `polar3(F)` returning `(R, U, status)` by a fixed ten-step scaled Newton iteration on `F` (`POLAR_NEWTON_ITERATIONS`, `POLAR_NEWTON_SCALED_ITERATIONS`), with the new `STATUS_OUTSIDE_DOMAIN` (3) for `det F <= 0` or a stretch below rounding level; `polar3_rotation_jvp(R, U, H)` (`dR = R Omega`, `U Omega + Omega U = R^T H - H^T R`, solved in closed form); `svd3(F)` returning `(U, s, V, status)` from the polar factors, with descending non-negative `s` and orthogonal `U` also at rank loss (column signs unspecified); `polar3` and `svd3` return zeros with every non-zero status; `dominant_projector(r, rtol)` (projector onto the eigenspace of the largest root, ties within `rtol` included).

- `ti.nw.spectral.polar3(F, method=)` and `svd3(F, method=)` (`ti.nw.CAPABILITIES_VERSION` 16; their capability entries gain `"methods": ("newton", "qdwh")` and `"default_method": "newton"`): `method="qdwh"` computes the polar factor by the dynamically weighted Halley iteration (Nakatsukasa, Bai and Gygi 2010; QR form of a step while its weight exceeds 100, Cholesky form after, Nakatsukasa and Higham 2013), a fixed `POLAR_QDWH_ITERATIONS` steps (6 in f64, 5 in f32) from `X0 = F / |F|_F` with the lower bound `l0 = |det X0| / |cof X0|_F` (at least eps), then an orthonormal completion. Its domain is every finite `F`, singular and `det F < 0` included (`det R = -1` there); status 0, or 2 with zeros for non-finite input. `svd3` uses the method for its polar route; its routing is unchanged. `"newton"` stays the default, with its domain and statuses unchanged.

- `ti.nw.spectral.sym_eig3(A, method="hybrid")`, also for `sym_eigvals3`, `principal_values` and `sym_expm` (`ti.nw.CAPABILITIES_VERSION` 17; their capability entries list `"methods": ("closed_form", "jacobi", "hybrid")`, `"default_method"` stays `"jacobi"`): per matrix, at run time, cyclic Jacobi when the root mean square `p` of the deviator of `A / max|A_ij|` is at or below the new read-only constant `HYBRID_JACOBI_RTOL` (f64 `2**-26`, f32 `2**-11`, about `sqrt(eps)`, far above `CLOSED_FORM_ISOTROPY_RTOL`), the closed form otherwise; the scale and the deviator are formed once for both branches. It meets the accuracy of Jacobi on every input, near-isotropic ones included; status as Jacobi (status 1 only from its Jacobi branch). Close pairs away from isotropy stay on the closed form, whose 2x2 step keeps them at the rounding level. The default method is unchanged.

- `ti.nw.spectral.sym_eig3(A, method="closed_form_tight")`, also for `sym_eigvals3`, `principal_values` and `sym_expm`, is the new default of all four, replacing `"jacobi"` (`ti.nw.CAPABILITIES_VERSION` 18; their capability entries list `"methods": ("closed_form", "jacobi", "hybrid", "closed_form_tight")` and `"default_method": "closed_form_tight"`). It is the closed form with its isotropy guard at 8 machine epsilons, the new read-only constant `CLOSED_FORM_TIGHT_ISOTROPY_RTOL` (f64 `2**-49`, f32 `2**-20`), instead of `CLOSED_FORM_ISOTROPY_RTOL`. It meets the tight bounds of Jacobi on every input, near-isotropic ones included, at the cost of the closed form. Why the default changed: Jacobi is 3.5 to 4.5 times slower on CUDA in f64; the hybrid's run-time branch slows a whole field when some of its points are near isotropy; and the ported closed form is inaccurate only inside its `1e-12` guard, which the lower guard removes. Code that needs the previous results passes `method="jacobi"`. `"closed_form"`, `"jacobi"` and `"hybrid"` are unchanged.

- `ti.nw.tensors` invariants and mixed 6x9/9x6 layouts (capability kind `"local"`, f32 and f64,
  every backend, `derivative: False`; `ti.nw.CAPABILITIES_VERSION` 19). Invariants of a symmetric
  3x3 matrix (upper triangle read): `principal_invariants(A)` (`I1, I2, I3`),
  `deviatoric_invariants(A)` (`J2, J3` of the deviator; exactly zero for a multiple of the
  identity) and `lode_angle(A)` (radians in `[0, pi/3]`, from `cos(3 theta) = (3 sqrt(3)/2) J3 /
  J2^(3/2)`; exactly 0 for a zero deviator, where the angle is undefined; NaN for NaN, infinite or
  overflowing input). Mixed layouts in Mandel coordinates: the types `T4_6x9` (`mandel_full`,
  `M[a, 3k+l]`) and `T4_9x6` (`full_mandel`, `M[3i+j, b]`); the constant maps
  `mandel_to_full_map(dtype)` (9x6) and `full_to_mandel_map(dtype)` (6x9); the conversions
  `t4_to_mandel_full`, `mandel_full_to_t4`, `t4_to_full_mandel`, `full_mandel_to_t4`,
  `mandel_to_mandel_full`, `mandel_full_to_mandel`, `mandel_to_full_mandel` and
  `full_mandel_to_mandel`. `tensor4_apply` also accepts the two mixed layouts: a `T4_6x9` with a
  3x3 matrix gives a `SymT2`, a `T4_9x6` with a `SymT2` gives a 3x3 matrix.

- `ti.nw.solvers.lu_solve(factor, rhs, scaled=False)` skips both scale divisions for unit-scale factors.

- CUDA offline-cache entries retain verified PTX beside LLVM IR. Eligible warm
  launches skip LLVM optimization and PTX emission. An incompatible image is
  regenerated from IR.

- Native CUDA `sm_121` code generation for NVIDIA GB10 on Linux ARM64.
- LLVM 22 build and runtime compatibility for the native target, including
  PTX 8.8 emission and an AArch64 runtime bitcode build that avoids outlined
  atomics.
- Recursive source-build and clean-install smoke-test instructions, plus
  citation metadata and source attribution.
- Source files modified by the fork carry a modification notice.
- CMake option `TI_WITH_X11` (default `ON`). With `OFF`, a Linux build does
  not compile the X11 window of `ti.GUI` and does not link libX11;
  `ti.GUI(...)` then raises an error that names the option, and
  `ti.GUI(..., show_gui=False)` keeps working. NW Engine wheels are built
  with it off.
- Repaired wheels carry the licence texts of their third-party components,
  with an index, under `dist-info/licenses/third_party/`.
- The `ti.nw` namespace for fork additions; upstream `ti.math` and
  `ti.linalg` are unchanged. `ti.nw.CAPABILITIES_VERSION`,
  `ti.nw.capabilities()` and `ti.nw.supports()` describe the available
  operations, dtypes, backends, representations, layouts and reduction modes;
  `ti.nw.native_identity()` names the native calling-convention version, the
  native body hash and the source commit. `ti.nw.CAPABILITIES_VERSION` is 20 (versions 10
  to 20 are named in the entries above and under Changed):
  version 2 added the compensated summation steps, the reduction modes of
  `dot_into` with the backends of each mode, and the `reduction_mode=`
  keyword of `ti.nw.supports()` (check for version 2 before passing that
  keyword); version 3 added `tensors.tensor4_transform_add`; version 4 the
  `ti.nw.linalg` operations after `axpy` and `dot_into` and the `mask=`
  keyword; version 5 `linalg.csr_matvec` and `linalg.bsr3_matvec`; version
  6 the local solvers under `solvers.` (kind `"native"`, and `"local"` for
  `solvers.givens_rotation`) and their field drivers under `linalg.`. Version 7 extends LU to orders
  1 through 9, unscaled partial pivoting and matrix right-hand sides.
  Version 8 adds the static capability `runtime.cuda_stream`. On CUDA,
  `ti.nw.cuda_stream()` reads the kernel launch handle. Check for zero before
  relying on same-thread stream ordering with external libraries. A C API
  caller can change the launch handle while copies and waits still use zero.
- `ti.nw.tensors`: fourth-order tensor types `T4` and `T4_9` (one 9x9
  paired-index storage, `M[3i+j, 3k+l] = C[i,j,k,l]`), `T4_6` (6x6 Mandel
  operator on Sym(3), order xx, yy, zz, xy, xz, yz, shear scaled by
  `sqrt(2)`) and `SymT2`; explicit checked or projecting conversions between
  them; identity and symmetric-projector constructors.
- `ti.nw.tensors.tensor4_transform(C, A, representation="full"|"mandel")`,
  the four-leg transform of a fourth-order tensor, compiled as one native
  operation on the x64, arm64 and CUDA backends. Inside the compiler it is a
  new typed statement whose native body lives in the LLVM runtime module, so
  the body is not expanded into the calling kernel's IR. It is f32/f64 only,
  has no derivative (differentiated kernels raise an error) and raises an
  error on other backends. The offline-cache key of a kernel that calls it
  includes the native identity, so a kernel compiled against other native
  bodies is never reused.
- `ti.nw.tensors.tensor4_transform_add(acc, C, A, representation="mandel")`,
  `acc + Q C Q^T` for a 6x6 accumulator, the Mandel operator `C` and the 3x3
  `A` of `tensor4_transform`, compiled as one native operation like it. Each
  output element starts its sum from the element of `acc`, so a kernel that
  sums several transforms (`acc = tensor4_transform_add(acc, C, A_k)`) needs
  no separate addition per transform. The result equals
  `acc + tensor4_transform(C, A, representation="mandel")` up to rounding,
  not bit for bit. Mandel representation only (`"full"` raises an error),
  f32/f64, x64, arm64 and CUDA, no derivative.
- Native compensated summation steps (Kahan and Neumaier) for use inside
  kernels, reached through the internal module `taichi.nw._compensated`
  (`kahan_step`, `neumaier_step`; the total is `s + c` for both). They run
  as native code compiled without fast-math flags, so that
  `fast_math=True`, Taichi's default, cannot reassociate their additions and
  drop the compensation, as it can when the same steps are written as Taichi
  code. f32/f64 scalars on x64, arm64 and CUDA, no derivative; other
  backends raise an error when the kernel is compiled. `ti.nw.capabilities()`
  lists them.
- `ti.nw.solvers.LUFactor` and `CholeskyFactor`: local factor values inside
  kernels and `ti.func`, each a fixed tuple of local variables (no struct
  type). `LUFactor`: `lu` (n x n, L unit-lower and U packed), `perm` (i32),
  `row_scale`, `col_scale`, `status` (i32), `min_scaled_pivot`;
  `CholeskyFactor`: `l` (lower), `status`. Built with
  `from_tuple(values, n, dtype)` (f32/f64, any `n >= 1`, member shapes and
  types checked) and taken apart with `as_tuple()`; `fac.ok` is
  `status == STATUS_OK`. Assignment copies, reassignment requires the same
  kind, `n` and dtype, and a `ti.func` receives a copy. Status codes
  `STATUS_OK` 0, `STATUS_ZERO_PIVOT` 1, `STATUS_NONFINITE` 2,
  `STATUS_NOT_SPD` 3, and `STATUS_UNINITIALIZED` -1 (a factor never
  written, for which `ok` is false); other negative codes are reserved.
- `ti.nw.solvers.LUFactorFields(n, dtype, shape, offset=None)` and
  `CholeskyFactorFields(...)`: one dense field per factor member (no struct
  field), all of one shape and offset, keeping a factor per element across
  kernels. `fields.load(*idx)` and `fields.store(factor, *idx)` work inside
  kernels and `ti.func`, with unpacked indices or one `ti.grouped` index.
  `status` starts at `STATUS_UNINITIALIZED`, so a slot never stored loads
  with `ok` false. Nothing tracks the matrix a stored factor came from.
- `ti.nw.linalg.describe`, `axpy` and `dot_into`: whole-field operations on
  existing dense scalar, vector and matrix fields (AoS or SoA, any offset),
  with coefficients and results in 0-D fields so that a reduction can feed a
  later update without a host read. Sparse SNodes, quantized types, struct
  fields and ndarrays raise `ti.nw.linalg.FieldLayoutError`.
- `ti.nw.linalg.dot_into(..., reduction_mode=...)`: `"atomic"` (default)
  is the plain atomic sum and runs on every backend; `"kahan"` and
  `"neumaier"` are compensated sums on the device. Products are added into
  up to 4096 partial sums, which one thread then adds with the native Kahan
  or Neumaier (improved Kahan-Babuska) steps above, so the error bound grows
  with the size of a partial (about 1024 elements) rather than with the
  field size. Neumaier also stays exact when large partials cancel. The
  compensated modes run on x64, arm64 and CUDA only; on other backends
  `dot_into` raises an error at the call. `ti.nw.capabilities()` lists the
  modes under `"reduction_modes"` and their backends under
  `"reduction_mode_archs"`, and `ti.nw.supports(..., reduction_mode=,
  arch=)` answers for one mode on one backend.
- `ti.nw.linalg.axpy` and `dot_into` share compiled kernels between fields.
  On x64, arm64 and CUDA, a field that is the only content of one `dense`
  SNode directly under the root (scalar, or vector/matrix in AoS layout, any
  shape and offset) or a 0-D field under the root is passed to the kernel as
  its own storage, a field view, so one kernel instance per operation,
  element type and reduction mode serves every such field, and its
  offline-cache key does not depend on the field or its SNode tree. Nothing
  is copied and no transfer or wait is added. SoA components, blocked
  layouts, a `dense` cell shared with other fields, components of different
  dtypes, other backends and calls
  made while a `ti.ad.Tape` is recording use the per-field kernels as
  before. Both routes evaluate the same expression for each element;
  `dot_into` adds the same products, in an order that neither route fixes.
- `ti.nw.linalg.copy`, `fill`, `scale` and `axpby` (`y <- (scale_y *
  beta) * y + (scale_x * alpha) * x`) update fields in place, with
  coefficients given as Python numbers or 0-D float fields read on the
  device, formed in f64 and rounded to the field dtype once.
  `norm_sq_into` and `norm_into` write the squared and the plain Frobenius
  norm into a 0-D field, with the reduction modes of `dot_into` and its
  partial-sum bank. In the compensated modes of all three, an infinite or
  NaN term or a sum that overflows gives the result of the plain sum (+inf,
  -inf or NaN); `dot_into` returned NaN there before. `max_abs_into` writes the largest magnitude (0 when no
  element is active, NaN when one is NaN) and `check_finite_into` writes 1
  into a 0-D i32 field when every element is finite, else 0; both compare
  bit patterns as integers, so the result is exact and holds under fast
  math; an f32 subnormal widened into an f64 result is kept exactly. All take the field-view route of `axpy`.
- Every `ti.nw.linalg` operation takes `mask=`, a dense i32, i8 or u1
  scalar field with the operands' shape and offset. Elements whose mask
  entry is 0 are never written and never contribute to a result, so NaNs
  there do not reach a reduction. An i32 or i8 mask stored like a viewable field is passed as a
  view; a u1 mask or one without such storage uses the per-field kernels.
  Updates take `valid=` as `axpy` does.
- `ti.nw.linalg.multi_dot_into(outs, x, ys)` writes `x . ys[k]` into
  element k of a 1-D float field, up to 8 products per pass over `x` (more
  take further passes), with the reduction modes of `dot_into`; each result
  equals `dot_into` up to the order of additions.
- `ti.nw.linalg.update_x_r_and_norm_sq_into(r2, x, r, alpha, p, Ap)` does
  `x += alpha p`, `r -= alpha Ap` and `r2 <- r . r` in one pass, and
  `mul_and_dot_into(out, z, diag, r)` does `z <- diag * r` and
  `out <- r . z` in one pass. The updated fields are bit-identical to the
  unfused `axpy` calls or product; the sums equal the unfused reductions up
  to the order of additions. With `valid` holding 0 nothing is written,
  the result included.
- `ti.nw.linalg.CSRMatrix(indptr, indices, values, shape)` and
  `BSR3Matrix(indptr, indices, values, block_shape)` describe a sparse
  matrix held in existing fields (i32 row pointers and column indices; f32
  or f64 values, for BSR3 as a `Matrix.field(3, 3)` or a
  `(nnz_blocks, 3, 3)` field of row-major blocks), and
  `ti.nw.linalg.matvec(op, x, y, alpha=, beta=, valid=)` computes
  `y <- beta y + alpha A x` on the device, one parallel iteration per row
  or block row with a plain serial row sum, without a host read. BSR3 takes
  `Vector.field(3)` or flat vectors. The structure is checked once at
  construction (one read of the index fields, `check_structure=False` to
  skip it), and the index fields must not be modified afterwards;
  `update_values` takes new numeric values. Indices are formed in i32, so
  `9 * nnz_blocks` and three times the block rows and columns (for CSR the
  rows, columns and entries) must fit in i32. A literal `beta=0.0`
  overwrites `y` without reading it; a 0-D field holding 0 multiplies the
  old `y`. Viewable fields share one compiled kernel per format and element
  type across matrices of any size, for each way of passing the
  coefficients (number or 0-D field, literal zero beta) and the `valid`
  flag. Taichi kernels only; upstream `ti.linalg` sparse matrices are not
  used.
- `ti.nw.linalg.describe` rejects a vector or matrix field whose components
  were placed separately with different shapes or offsets; the operations
  indexed every component with the first one's.
- Every `ti.nw.linalg` operation has an
  entry in `ti.nw.capabilities()`, the sums with their reduction modes and
  the backends of each mode, and `matvec` one entry per format
  (`linalg.csr_matvec`, `linalg.bsr3_matvec`).
- Local solvers in `ti.nw.solvers`, each one native operation (one IR
  statement per call site) on x64, arm64 and CUDA, f32/f64, no derivative;
  finiteness is tested on bit patterns, so results do not depend on
  `fast_math`:
  - `lu_factor(A, pivot_tol=None)` and `lu_solve(factor, b)`: LU of orders 1 through 9 with
    one pass of row-then-column equilibration and scaled partial pivoting
    (lowest row on ties); fails when a scaled pivot is not above `pivot_tol`
    (default 16 machine epsilons; a negative Python tolerance raises
    `TaichiTypeError`, a negative kernel value fails). `lu_solve` gives the
    zero vector or matrix when the factor's status is not `STATUS_OK` or its `perm`
    holds an out-of-range row index; an infinite or NaN right-hand side
    reaches its own result column. Matrix RHS supports 1 through 9 columns.
    With `equilibrate=False` partial pivoting uses absolute magnitudes and
    the default tolerance is zero.
  - `triangular_solve(A, b, lower=, trans=, unit_diagonal=, diag_tol=0.0)`
    for orders 1 to 16, returning `(x, status)`: status 1 for a pivot `p`
    with `p == 0` or `|p| <= diag_tol` or a negative kernel value of
    `diag_tol` (a negative Python number raises `TaichiTypeError`), 2 for an
    infinite or NaN value, and then `x` is zero.
  - `cholesky_factor(A, diag_tol=0.0)` and `cholesky_solve(factor, b)` for
    orders 1 to 32, reading only the lower triangle of `A`; status
    `STATUS_NOT_SPD` or `STATUS_NONFINITE` leaves `l` all zero, and the
    solve gives the zero vector for such a factor; with a valid factor an
    infinite or NaN right-hand side reaches the result, as in `lu_solve`.
  - `sym_eigvals(A, active_n=None)` and `sym_lstsq(A, b, active_n=None,
    rcond=None)`: eigenvalues (ascending) and the minimum-norm least-squares
    solution with its rank, on the leading `active_n x active_n` block of a
    symmetric matrix of order 1 to 9, `active_n` read at run time; cyclic
    Jacobi rotations, no `A^T A`. `rcond` defaults to `eps * active_n`, as
    `numpy.linalg.lstsq(rcond=None)`. On failure every output is zero.
  - `givens_rotation(a, b)`: `(c, s, r)` of a real plane rotation, Taichi
    code on every backend.
- Field drivers `ti.nw.linalg.triangular_solve_field`, `sym_eigvals_field`
  and `sym_lstsq_field`: one solve on dense scalar fields in a kernel of one
  thread, with `active_n=` and `valid=` read on the device and no host read.
  Viewable fields share one compiled kernel per dtype and triangle mode
  across sizes for the triangular driver, and per order and dtype for the
  symmetric ones. The symmetric
  drivers run on x64, arm64 and CUDA, the triangular one on every backend.
- Diagnostic environment variable `TI_NW_CUDA_TARGET` (for example
  `sm_86`) to emit CUDA code for a target below the device's own, for
  measurements; see BUILD.md. It is not a supported interface. The emitted
  CUDA target is now part of a kernel's offline-cache key, so a kernel
  compiled for one target is never reused for another, also when GPUs of
  different capability share a cache directory.
- Shared offline-cache writers and cleaners use an OS file lock. Writers
  wait up to 30 seconds. Cleaners and Windows metadata readers wait up to
  200 ms. Set `TI_OFFLINE_CACHE_LOCK_TIMEOUT_MS` to a nonnegative number
  of milliseconds to override both deadlines.
- Kernel files and cache metadata are published by atomic replacement.
  POSIX readers can load the previous complete file during a write.
  Writers and cleaners remove temporary files older than 24 hours for
  their cache lock.
- `misc/check_env.py --for build|test [--arch cpu,cuda] [--strict]` checks
  the environment against `requirements_dev.txt` (build) or
  `requirements_test.txt` (tests) and, with `--arch cuda`, looks for the
  CUDA driver, cuSPARSE, cuSOLVER and cuBLAS under the names the CUDA
  backend opens. `tests/run_tests.py` and the pytest configuration of
  `tests/python` print its table at the start of a session;
  `TI_TEST_ENV_STRICT=1` stops the session when something is missing (see
  BUILD.md).
- Scoped-profiler scopes (`ti.profiler.print_scoped_profiler_info()`) on
  the LLVM compile path, the offline cache and the CUDA first launch: cache
  key, cache lookup and `.tic` reading, parsing and verification, task
  linking and module clones, cache writing at finalize with its lock waits,
  runtime bitcode loading and patching, and, on CUDA, the stages of PTX
  generation, the driver's module load, the runtime and kernel modules
  separately, and the first launch of each kernel. Diagnostic environment
  variable `TI_NW_CUDA_JIT_STATS=1` prints one line of process counters
  (modules JIT-compiled, PTX bytes, driver loads, cache hits and misses,
  `.tic` files read and written) at the end of every program; see BUILD.md.
  It is not a supported interface.
- Local value protocol: a Python object that defines `_ti_expr_init()` (make
  a local copy) and `_assign(other)` (copy into an existing local) can be
  assigned to a local variable in a kernel or `ti.func`, reassigned, passed
  by value to a `ti.func` and returned from one. Objects matched by an
  earlier case of local initialization (scalars, vectors, matrices, structs,
  lists, tuples, dicts, `data_oriented` objects) are unchanged. Internal;
  not a supported interface.

### Compatibility

- The wheel is distributed as `nw-engine` `0.1.0` instead of `taichi`.
  Read the fork version with `importlib.metadata.version("nw-engine")`.
- The fork includes the upstream Taichi v1.7.4 changes and keeps
  `import taichi`. `taichi.__version__` still reports `1.7.4`, which
  identifies the upstream interface; it is not the fork's release version.
- `nw-engine` and upstream `taichi` both provide `import taichi` and must
  not be installed in the same environment.
- The upstream Taichi version check, which contacts the upstream version
  server, is off by default. Set `TI_ENABLE_VERSION_CHECK=ON` to enable it;
  `TI_SKIP_VERSION_CHECK=ON` still disables it and takes precedence.
- The wheel does not include the `.git` pointer file that upstream's wheel
  carries in `taichi/assets/`; the other bundled assets are unchanged.
- Direct field cuFFT and native NCCL halo exchange are NumerixWeave
  features. They are not additional FFT or collective APIs in this fork.
- `dir(taichi)` has the additional name `nw`.
- `taichi` and `taichi.math` also export `erf` and `erfc` (the error function
  and its complement, elementwise, on the LLVM CPU and CUDA backends), which
  Taichi 1.7.4 does not have. A kernel that uses them does not run on
  upstream Taichi 1.7.4.

### Changed

- First launch of kernels with many inlined call sites is shorter. In `cfg_optimization`, the
  value replacements made by store-to-load forwarding, redundant-load removal and dead-store
  elimination now find the statements to edit through an operand-use index kept for one
  optimisation run, where each replacement rescanned the enclosing block before. Which loads
  are forwarded and which stores are removed is unchanged, and so is the compiled code.
  Measured on a GB10, cold first launch of one kernel with eight `ti.nw` spectral and tensor
  call sites went from 32.5 s to 20.4 s on the CPU and from 31.3 s to 19.4 s on CUDA; kernels
  with few call sites change little, and the time still grows faster than the number of call
  sites. Two diagnostic environment variables, read once per process: `TI_NW_CFG_USE_INDEX=0`
  restores the rescanning form, and `TI_NW_CFG_VERIFY_USE_INDEX=1` compares both before every
  replacement, aborts on a difference and prints one counter line per optimisation run.

- `ti.nw.solvers.lu_factor` and `lu_solve` (orders 1 through 9, equilibrated and unscaled factors,
  vector and matrix right-hand sides, `scaled=True` and `scaled=False`) are inlined into the
  calling kernel by default on the x64, arm64 and CUDA backends, where they were calls before
  (`ti.nw.CAPABILITIES_VERSION` 20; capability entries unchanged). Measured on the GB10 on
  isolated factor and solve kernels of orders 6, 7 and 9, the inlined form was faster on CUDA and
  on the CPU, with the same first-launch time. Each call site now holds a copy of the body, so a
  kernel with many LU call sites compiles longer; that was not measured. Results agree with the
  previous form within rounding and can differ in the last bits; kernels cached by an earlier
  engine are compiled again. `ti.nw._native.set_inline_policy("outline")` keeps the previous
  called form, for every native operation.

- Declaration and warning tracebacks reuse cached source lines. Editing a
  file during the process can leave its previous line text in a traceback.
  Log messages read their caller location directly from the frame.
- Kernel and function decorators reuse cached source lines for class detection.

- LLVM kernel compilation reads required runtime function bodies from a
  shared bitcode buffer when linking each kernel.
  This replaces a full copy of the runtime module per kernel. The struct
  types of a kernel's linked module now carry a numeric suffix that depends
  on how many kernels were linked before it (`%struct.RuntimeContext.126`),
  so the bytes of an offline-cache file are no longer the same from run to
  run. Cache keys, cache hits and the generated code are unchanged.

- Whole-kernel common subexpression elimination finds the uses of an
  eliminated statement in an index of users built once per round, erases the
  eliminated statements of a round together, and looks up visible candidates
  by statement kind and operands. This draws on Quadrants pull requests 577
  by Alexis Duburcq and 1013 by Zhaofeng Luo and Hugh Perkins (see
  PROVENANCE.md). Equal candidates in one scope are chosen in a fixed order:
  a pointer that activates first, otherwise the earliest. Uses in sibling
  blocks of the same offload now receive the replacement when a statement
  directly in one block is erased; previously they were left pointing to the
  erased statement.
- Lowering of the frontend AST no longer searches the enclosing block for
  uses of each frontend statement it replaces. Frontend statements have no
  such uses, so the lowered IR is unchanged; the search made lowering time
  grow with the square of the number of statements in a block.
- Constant folding finds the uses of a folded statement in a list of users
  built once per round, instead of searching the statement's block and the
  enclosing blocks for each statement it folds. It rewrites the same uses as
  the search did, so the folded IR is unchanged; the search made the time of
  the pass grow with the square of the number of statements in a block.
- Each kernel and `ti.func` keeps the source text it was read from and the
  position-info strings built from it, instead of reading the source and
  building the strings again on every transform (after each `ti.init`, for
  each template instance and at each call site of an inlined function).
  The source is read again when the function object or the size or
  modification time of its file changes. Inlined calls share the file stamp
  during one kernel transform. Compile errors, debug messages and
  the frontend IR are unchanged; global and closure values are still read
  at every transform.
- `requirements_dev.txt` lists the packages the wheel build needs
  (setuptools 60 or later, wheel, scikit-build, pybind11, numpy, ninja) and
  no longer the lint and release tools. `requirements_test.txt` takes
  pytest-xdist 3.2 or later from PyPI instead of a git fork, adds
  setuptools, and no longer lists matplotlib, setproctitle, marko, pyevtk
  and wget, which no test imports. Without the fork of pytest-xdist, a
  worker is not restarted after a failing test.

### Fixed

- CUDA kernels could fail with `CUDA_ERROR_MISALIGNED_ADDRESS` when a tensor
  crossed offloaded tasks, for example an f64 LU factor used in a parallel loop.
  The inherited upstream allocator packed tensor temporaries without aligning
  their elements. Each tensor now starts at its element alignment.

- `ti.nw.linalg.describe`, `axpy` and `dot_into` raise `FieldLayoutError`
  for fields from a destroyed SNode tree, including after its id is reused.
  Field descriptors expose the tree generation as `snode_tree_generation`.

- Store-to-load forwarding in `cfg_optimization` could replace a load with
  a value that an intervening store through another index had overwritten.
  When a field (or ndarray) element was stored before a branch or loop, then
  stored again through other indices, the check for stores between the
  definition and the load could skip a store that a later store through the
  same index overwrites, for example `x[i] = 4` in `x[k] = 3; if c: ...;
  x[i] = 4; x[j] = 3; y = x[k]; x[i] = 5`. With `i == k` and `j != k`, `y`
  became 3 instead of 4. Identical store elimination used the same check and
  could remove a store such as a second `x[k] = 3` that restores the
  element. The defect is present in Taichi 1.7.4. Every store of the basic
  block that precedes the access and may write its address is now checked.
  Kernels compiled with `cfg_optimization` on, the default, are affected;
  the results of an affected kernel change where the indices coincide at run
  time, and loads that were removed before may now be kept. Setting
  `TI_NW_FWD_AUDIT` lists the affected loads and stores while kernels
  compile (see `BUILD.md`).

- Collecting a scalar ndarray or sparse matrix builder after a runtime reset
  no longer asks the new Program to delete the old allocation.

- `ti example` imports the `rich` submodules it uses (`rich.table`,
  `rich.box`, `rich.syntax`) instead of relying on other imports to load
  them; with rich 15 it stopped with an `AttributeError`.
- Looking for `clang++-10` (`taichi.lang.util.get_clangpp`, used by
  `ti.lang.source_builder` and `tests/python/test_external_func.py`) uses
  `shutil.which` instead of `distutils`, which Python 3.12 no longer has.

- The C++ test of the LLVM offline cache (`tests/cpp/llvm/llvm_offline_cache_test.cpp`)
  compiles with LLVM 22: it uses the headers and target-machine options of
  current LLVM and no longer switches off opaque pointers.
- On CPU backends, the native bodies of `ti.nw` operations are now compiled
  for the host, like the kernels that call them, instead of for the baseline
  CPU that the runtime bitcode names. Where that baseline lacks FMA
  instructions and the host has them (x86_64), the multiply-adds of the
  tensor transforms are now fused, so their results change in the last bits,
  and whether a body stays a call (the CPU default) or is inlined into the
  kernel no longer changes them. On arm64, whose baseline already fuses,
  results do not change.
- Store-to-load forwarding no longer assumes that every store to a local
  tensor has an IR value. A statement that writes a whole local tensor
  without one (a native tensor operation, a bitcode call) followed by a load
  of one element could make it dereference a null pointer.
- A missing or damaged JIT cache entry is recompiled and replaced atomically.
  Kernel cache metadata format 2 adds a SHA-256 checksum. The kernel file
  digest covers its build, kernel key, architecture and metadata boundary.
  Existing JIT caches are rebuilt on first use.
- The offline cache no longer reuses kernels compiled by another build.
  Every NW Engine build reports Taichi version 1.7.4, which was the only
  thing the cache metadata recorded. The kernel offline-cache metadata
  (`ticache.tcb`) now carries a fork stamp and the source commit of the
  build that wrote it, and a cache from another build is ignored and,
  under the default cleaning policy, deleted when the program ends. Caches
  written by upstream Taichi or by earlier fork builds are treated the same
  way, and upstream Taichi treats caches written by the fork as another
  version. Two builds from the same commit, including one with uncommitted
  changes, still share a cache. LLVM AOT modules are unchanged: their
  metadata keeps the Taichi 1.7.4 layout and version check.

The first release is tagged `v0.1.0`. No DOI has been assigned.
See [source provenance](PROVENANCE.md) for revision details.
