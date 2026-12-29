# Fixed CSR product benchmark

Use an environment with the built wheel, NumPy and SciPy. Run each cold
comparison in a fresh process.

```sh
python bench.py 2 12 24 --arch cpu
python bench.py 2 12 33 --arch cuda --double --masked
python bench.py 24 60 --arch cuda --double --variant binary
python bench.py 24 60 --arch cuda --double --variant cursor
```

Each size is the number of nodes per side. The 2³ grid has 24 displacement
unknowns. Unit HEX8 cubes use full integration and isotropic elasticity.
Each group of up to 3³ nodes has three translations and three rotations.
One damped Jacobi step smooths these modes. Structural zeros remain stored.
This synthetic free grid measures numeric fills only. Host setup can use
much more RAM than the resident matrices. Start small.

The script reports Boolean symbolic time separately. AP and R·AP share
the device AP buffer rounded to the requested precision. Masked runs select
alternating rows and use complete operands. Each stage checks the result
against SciPy in f64 on the supplied pattern using a bound of
γ(2d) times the sum of absolute products for left row length d, with
γ(k) = kε/(1−kε). The second comparison uses the rounded AP.
Cancellation counts cover results below one percent of the absolute sum.

First call and warm median and range (100 calls by default, adjustable with
`--repeats`) include host checks, launches and synchronization. Offline cache
is disabled. `first_compile` includes a new kernel specialization. `first_cached` reuses one.
Products/s counts scalar multiply-add terms. One worker handles a whole row.
The default `cursor` probes the next slot and searches the remaining suffix
on a gap. In a separate process, `binary` substitutes a full-row binary
search before compilation. Both use the same operand checks and loads.
Compare mean and maximum products per selected
row alongside throughput. Long coarse rows can leave workers idle.

Each “copy of the bytes moved” reads half the printed byte count and
writes half. GB/s counts both directions. The copy reuses a pair of 64 MiB
buffers for full chunks and uses i16 for a final chunk if its byte count
is not divisible by four. Cache reuse can raise bandwidth.

Counts model logical buffer accesses on a successful call. Each index,
label, flag and status costs four bytes. Each value costs four or eight.
Every fill writes status once. These counts exclude launch metadata,
compiler optimizations, cache effects and hardware transaction overhead.
Host counting, transfers, reference checks and status consumption are
outside the timed calls.

- **Products** read status once, each C pointer and its predecessor where
  present, and each supplied mask flag. Each selected row reads both A and
  C interval endpoints, checks each C column and clears each C value.
  Each A entry reads its column, two B pointers and, for nonempty B rows,
  its value. Each term reads a B column and value, reads and writes the C
  value, and reads every C column probed by the chosen lookup, including
  the final equality check in binary search.
- **Pack and assembly** read every destination and held index. Each selected
  output gets one clear and one final read. Each active term reads its
  value and reads and writes its destination. Each selected held index
  adds one identity write. Masked calls scan the mask and read a label
  and flag for every clear and scan candidate, nonnegative destination
  and held index.
- **Average** reads the whole transpose map, both values of each pair
  with a selected member and each selected diagonal once. It writes each
  selected slot once. Masked calls scan the mask and read a label and flag
  for every slot plus one more of each per off-diagonal pair.

The same grid supplies a scalar CSR to 3×3 BSR pack and a separate constrained
assembly. The latter maps 576 row-major terms per HEX8 into a fixed CSR pattern,
skips pairs touching the x=0 face and writes one on each held diagonal.
The pack compares every component with sorted SciPy BSR. Assembly compares
against independent SciPy sums on the supplied pattern, allowing γ(8) times
the absolute sum for up to eight incident elements. Both report active terms
per second.
Map construction, transfer and checking are outside the timed calls.

The symmetric average adds 0.001 to the strict upper triangle of the HEX8
pattern, including stored zeros. It compares selected slots with SciPy
`(A + A.T) / 2`, checks untouched slots and checks bitwise symmetry on full
runs.

Use `python bench.py 24 --arch cuda --fields --masked` to run averaging, pack and assembly
with dense fields for every operand. The tangent is a scalar [element,24,24]
field and pack writes a 3×3 AoS matrix field. The CSR products still use
ndarrays. Run large sizes in separate processes because field storage lives
until its SNode tree is destroyed.
