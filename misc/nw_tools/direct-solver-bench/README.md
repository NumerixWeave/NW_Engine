# Direct solver timings

Use a built NW Engine with NumPy and SciPy. From this directory run

```sh
TI_CUDSS_LIBRARY=/path/to/libcudss.so.1 python bench.py --repeats 20
python bench.py --grids 5x5x5 --repeats 3
```

Leave `TI_CUDSS_LIBRARY` unset for CPU only. CUDA requires cuDSS 1.0.x,
cuBLAS 13 and NVRTC 13. An invalid explicit path fails the run. Use an idle
device for comparisons and record competing workloads.

The default grids have 4,356 and 41,472 unknowns. Each node has three
coupled displacements. A diagonal shift creates six negative modes.
These synthetic matrices have different sparsity and fill from application
matrices. Repeated CPU analyses on the large grid can be expensive.

Each CSV row covers one size, backend, matrix type and check setting.
Ignore Taichi startup messages. Times are wall-clock medians in milliseconds
with `ti.sync()` before and after each sample. Setup and warm-up are excluded.
Analysis includes dropping the previous analysis. Numeric phases reuse
unchanged values. A nonzero status stops the run. `bitwise_equal` compares
the bytes from two consecutive solves on the same factor and RHS outside
the timing windows. `eta` is blank with checking disabled.

`solve` measures the ordinary path. A separate pass uses private Python hooks
and waits at each boundary. These medians include hook and synchronization
costs and need not sum to `solve`.

| Column | Work |
| --- | --- |
| validate | State, program, thread, stream, context, layout and overlap checks |
| descriptors | CUDA dense descriptor updates, blank on CPU |
| library | Eigen solve or cuDSS execution including configured refinement |
| residual | Device residual and norm reductions, only the x finite check when unchecked |
| read_finish | Three f64 results, host wait, error and status calculation, final bookkeeping |

`solve_numpy` is a separate end-to-end control using the same solver with
only norm readback switched to `to_numpy()`. Compare it with `solve` to
estimate the cost of external-array staging. A large `library` time can
include device contention. Repeat with the GPU idle before attributing
latency to the library.
