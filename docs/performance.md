# Local performance measurements

The benchmark script measures implementation overhead on fixed synthetic inputs.
These measurements do not evaluate model recovery, statistical selection, or the
provisional numerical defaults.

From a checkout, run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python benchmarks/performance.py --cuda
```

Omit `--cuda` on a CPU-only host. Timings use a warm-up followed by the median of
five runs. CUDA is synchronized around each measurement. Run without other
compute-intensive tasks; power settings, matrix sizes, and hardware affect the
results. The script prints JSON containing the timings and software versions.

## Measured on 5 September 2026

Environment: NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), NVIDIA driver 595.84,
PyTorch 2.13.0+cu130, NumPy 2.4.6, Linux, one PyTorch and BLAS CPU thread.

For an 800-by-500 product represented by rank-8 factors, the dense-product SVD
baseline took **53.81 ms**. Complete compact canonicalization, including sign
fixing and diagnostics, took **0.153 ms**. The maximum absolute product error
was **2.7e-14**. The compact implementation avoids constructing the dense
sample-by-feature product.

Binary validation used one million entries. The baseline below measures
`torch.unique` alone, which the previous validator used in addition to its other
checks. The current column measures complete binary validation.

| Device / dtype | Unique-value baseline | Current validation |
| --- | ---: | ---: |
| CPU / float32 | 20.22 ms | 3.67 ms |
| CPU / float64 | 26.23 ms | 2.26 ms |
| RTX 4070 / float32 | 0.452 ms | 0.106 ms |
| RTX 4070 / float64 | 1.050 ms | 0.241 ms |

The following fits used 256-by-128 matrices, 8 components, analytic gradients,
Adam, `alpha=0`, and exactly 100 iterations. The measured path provides a
`History(every=1000)` callback, requiring a post-step likelihood each iteration
but storing only the final row. The unobserved path has no callbacks and can
skip those intermediate likelihoods. Both paths still check numerical failures.

| Device / dtype | With iteration measurements | Without iteration measurements |
| --- | ---: | ---: |
| CPU / float32 | 28.60 ms | 18.34 ms |
| CPU / float64 | 45.83 ms | 24.43 ms |
| RTX 4070 / float32 | 36.94 ms | 31.01 ms |
| RTX 4070 / float64 | 89.74 ms | 66.27 ms |

The CPU was faster for these small fits. This example does not establish the
matrix size where GPU execution becomes faster. Regularized objective stopping
and callbacks still require iteration measurements, so the unobserved speedup
does not apply to every fit. The public estimator attaches history by default;
unobserved fits occur in selection sweeps.
