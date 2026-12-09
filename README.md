# batched-eigensolver

Batched diagonalization of many small (32-128) Hermitian matrices, one
per k-point of a tight-binding or Bogoliubov-de Gennes Hamiltonian: the
workhorse under every BdG calculation, including topological, moiré, and
twisted-cuprate band structures and Majorana local-DOS calculations.
Direct extension of the tight-binding spine in
[kpm-tightbinding](https://github.com/FireHorseAutumn/kpm-tightbinding).

## Vendor gap

cuSOLVER's batched eigensolver is generic: host overhead per batch
element and no early termination for converged problems. MAGMA's 2025
masked early-exit result showed a 2.5x factor over cuSOLVER is
available. The subspace-iteration variant here beats the vendor batched
call at all nine measured cells, with per-matrix convergence exit
supplying the early termination the vendor lacks. The 2.5x factor is
not reached; the headroom claim is now partially measured rather than
hypothetical.

## Status

- CTest 3/3, both GPU paths gated against the CPU reference on every
  ensemble, run-to-run bitwise deterministic.
- Headline table recorded governor-pinned on an idle machine: NVIDIA
  RTX 5060 Laptop GPU (sm_120, 26 SMs), nvcc 13.2.51 (g++-15 host).

## Headline: subspace variant vs cusolverDnXsyevBatched

Wall medians (ms), GUE ensembles, median of 11 reps, every case gated
GPU-vs-CPU at 1e-12*||H||_F before timing:

| n | batch | per-vector | subspace | vendor batched | subs vs vendor |
|--:|--:|--:|--:|--:|--:|
| 32 | 64 | 5.1 | 1.9 | 2.3 | 1.20x |
| 32 | 256 | 13.7 | 5.3 | 7.2 | 1.38x |
| 32 | 1024 | 54.4 | 20.4 | 28.6 | 1.40x |
| 64 | 64 | 21.6 | 7.8 | 10.0 | 1.28x |
| 64 | 256 | 58.4 | 23.1 | 37.4 | 1.62x |
| 64 | 1024 | 231.6 | 89.2 | 149.2 | 1.67x |
| 128 | 64 | 100.3 | 41.5 | 53.0 | 1.28x |
| 128 | 256 | 278.5 | 140.8 | 198.9 | 1.41x |
| 128 | 1024 | 1094.9 | 529.7 | 793.6 | 1.50x |

All nine cells won, every spread disjoint. The convergence exit across
k-points contributes the final 22-24%.

## Key numbers

- Worst-case gate measurements: eigenvalues 1.4e-15, residuals 9.1e-16,
  orthonormality 1.8e-15 (relative where stated), about 100x inside
  tolerance.
- GPU-vs-CPU agreement at worst 2.3e-15 against a 1e-12*max(1, ||H||_F)
  gate; benchmark runs gated at 1e-12*||H||_F, worst observed 3.4e-16.
- Zigzag graphene ribbon physics check: the exact k = pi spectrum is
  recovered, edge modes at 2e-24, dimer levels at 9e-16, chiral pairing
  at 9e-16.

## Honest limits

- The straightforward block-per-matrix port loses to the vendor batched
  call at every measured point (0.41-0.69x). Only the subspace-iteration
  variant with per-matrix convergence exit wins.
- MAGMA's 2.5x factor remains unreached.
- Consumer laptop GPU, FP64-starved. The headline table is a
  governor-pinned idle-machine rerun; the unpinned table it replaced
  differed only within drift (ratios moved <= 0.03x).
- The remaining losses are measured phase costs with named attacks
  (blocked Householder, warp-parallel pivoted tridiagonal solve).

## Build and test

```bash
cmake -B build && cmake --build build -j && ctest --test-dir build
```

Benchmark: `./build/bench_eig` (writes `data/eig_gpu_bench.json`).

## Repository layout

- `include/beig/hermitian_eig.hpp`: header-only, dependency-free FP64
  solver; batch API `solve_batch`, bitwise reproducible per item.
- `include/beig/hermitian_eig_gpu.cuh`: one thread block per matrix;
  `eig2_batch_kernel` / `solve_batch_gpu2` is the subspace variant.
- `tests/`: Eigen oracle harness, graphene-ribbon physics checks, GPU
  gate; `benchmarks/bench_phases.cu` is the stop-after-phase probe.
- `data/eig_gpu_bench.json`: raw per-repetition timings and full
  device/toolchain metadata.

## Future directions / restart

- **Activation:** owner review must select a concrete reuse need or explicitly
  charter an experiment; the named phase-cost attacks are not an active queue.
- **Next action:** decide whether to reuse the solver and its gates or scope
  one of those attacks as a separate measured study.
- **First gate:** CTest 3/3 with the CPU/GPU correctness and determinism
  checks, then reproduction of the selected recorded baseline before new
  timing claims.

## Deeper reading

- `docs/RUNGS.md`: the full record: solver design, oracle ensembles,
  every attack round with its table, phase probes, caveats.
