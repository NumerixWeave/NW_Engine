# Lane reduction benchmark

From public with a matching built wheel run
`python3 misc/nw_tools/lane-reduce-bench/bench.py --arch cpu` or use
`--arch cuda` on a CUDA machine. The default runs both without fallback.
Set `--gib 4` to cap estimated array payload across host and device.
Allow extra space for runtime pools, compilation and temporary transfers.
Skipped shapes are printed. Each case starts a fresh program.

The basis is a (101, N) scalar or 3-vector field with a shared (N,) field.
K selects 2, 8, 32 or 101 active leading lanes. D counts components.

Times are warm microseconds per batch averaged over `--repeats 20` calls
with synchronization at batch boundaries. A batch is one packed K-way dot,
K separate default dot_into calls, or one copy reading and writing (K+1)ND
scalars, the unique input payload including the shared vector once.
The copy also writes that full payload. No bandwidth ratio is assumed.

The dot baseline uses the unordered atomic reduction. The masked-f64-norm
rows use f32 3-vectors, f64 outputs, a shared 0/1 ownership mask and
y_norm=True. The baseline includes one extra masked y dot y. The copy
covers basis and shared vector bytes only. Shapes above the index limit
are skipped even when memory permits them.

Outside timing, compare 100 results bytewise with the first. Random signs
of magnitude 0.5 give exactly representable products of magnitude 0.25.
Every admitted row has fewer than 2^24 products per lane, so all partial
sums are exact even in f32. Require equality with math.fsum of float64
products. A single missing active contribution changes the answer by 0.25.
These inputs test coverage. They do not measure general rounding error.

Scalar cases also print min and max rows over the same packed basis.
Only lanes_us applies. Each timed fold includes the NaN check and signed
integer ordering of floating-point bits, even on these finite inputs.
The result is checked against NumPy outside timing.
