# batched-eigensolver

One small eigensolve is cheap. A band-structure calculation may need thousands of them, one for each momentum point. This repository solves that batch problem for symmetric real matrices of size 32 to 128: their eigenvalues give energy levels and their eigenvectors describe the corresponding states.

The library contains a dependency-free FP64 CPU implementation and two CUDA paths. The subspace-iteration CUDA path stops individual matrices when they converge instead of making the whole batch wait for the slowest problem. Every result is checked against the CPU solver.

## Measured against cuSOLVER

The subspace-iteration CUDA path won all nine measured matrix-size and batch-size combinations against `cusolverDnXsyevBatched`, from **1.20x to 1.67x faster**. Timings below are wall-clock medians in milliseconds on an RTX 5060 Laptop GPU with CUDA 13.2. Each case passed the numerical checks before timing.

| Matrix size | Batch | Subspace CUDA | cuSOLVER batched | Speedup |
|--:|--:|--:|--:|--:|
| 32 | 64 | 1.9 ms | 2.3 ms | 1.20x |
| 64 | 1024 | 89.2 ms | 149.2 ms | 1.67x |
| 128 | 1024 | 529.7 ms | 793.6 ms | 1.50x |

The [full nine-cell table and repetition data](docs/RUNGS.md) include the other sizes. Raw timings and machine metadata are in [`data/eig_gpu_bench.json`](data/eig_gpu_bench.json).

The straightforward block-per-matrix CUDA port lost to cuSOLVER at every measured point. The win comes from the subspace algorithm and per-matrix convergence exit, not from moving an unchanged algorithm to the GPU. These measurements do not establish a crossover on other GPUs or against other eigensolver algorithms.

## Numerical checks

- Worst GPU-versus-CPU eigenvalue disagreement: `2.3e-15`, against a tolerance of `1e-12 * max(1, ||H||_F)`.
- Worst measured eigenvalue, residual, and orthonormality errors: `1.4e-15`, `9.1e-16`, and `1.8e-15`, relative where stated.
- Repeated runs are bitwise deterministic for each path.
- A zigzag graphene ribbon test recovers the exact spectrum at `k=pi`, including edge modes and chiral pairing.

The implementation is header-only. Eigen is used by the tests as an independent reference, not by the solver itself.

## Build and test

Requires CMake, a CUDA toolchain, and Eigen3.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/bench_eig
```

The benchmark writes `data/eig_gpu_bench.json`.

## Code and documentation

- `include/beig/hermitian_eig.hpp`: CPU and batch API.
- `include/beig/hermitian_eig_gpu.cuh`: CUDA solvers; `solve_batch_gpu2` selects the subspace variant.
- `tests/`: CPU, GPU, determinism, and graphene checks.
- [docs/RUNGS.md](docs/RUNGS.md): derivation, oracle ensembles, all timing tables, phase measurements, and rejected designs.
