# wmmse-class-optimum-code

Reproducibility package for a study of the linear-precoding class optimum for
the MISO downlink: exact SINR-feasibility characterisation, boundary-scan and
restart estimators, solver cross-checks, and the recorded result files that
back every reported number.

## Requirements

- Python 3.10+
- PyTorch (CPU is sufficient; the runs were done on torch 2.14, CUDA optional)
- numpy
- cvxpy >= 1.6 with CLARABEL and SCS solvers

## Layout

```
baselines.py            WMMSE solver, zero-forcing warm start (shared module)
data_generator.py       Rayleigh channel datasets with fixed seeds
linear_opt/
  sinr_sdp.py           power-minimisation SDP for SINR feasibility (cvxpy)
  best_linear.py        boundary scans for K = 2, 3, 4 (grid + bisection +
                        pattern search), the core estimator
  rank_one_certificate.py   explicit rank-one realisation of optimal covariances
  convexity_probe.py    radial-function and midpoint convexity tests
  run_sweep.py          first sweep (K = 2 cells)
  run_sweep2.py         second sweep (remaining cells)
  run_sweep_extra.py    extra seeds for the cheap cells
  run_k3.py             K = 3 boundary scans
  run_exhaustive_k4.py  K = 4 three-dimensional scans with a resolution study
  run_strengthened.py   the strengthened estimator per instance:
                        max(deep WMMSE 2000 iters from the ZF warm start,
                            best of 20 random-restart WMMSE runs (500 iters),
                            boundary scans seeded at those points)
  run_low_noise_census.py / _v2.py   sigma^2 = 0.01 census on independent draws
  run_snr_robustness.py sigma^2 in {0.01, 1.0} sweep over the cheap cells
  run_solver_crosscheck.py  re-solves sampled boundary points with SCS
  run_convexity.py      records the non-convexity statistics
  run_mech_all.py       recomputes the four headroom instances, records the
                        per-user SINR vectors of the deep run and of the
                        certified optimum, sanity-gated against recorded rates
  results_*.json        recorded outputs of every runner above
  tests_*.py            self-tests of the algorithms (no network needed)
```

## Protocol constants that matter

- Deep WMMSE reference: 2000 iterations from the zero-forcing warm start.
- Random restarts: 20 per instance, 500 iterations each, drawn from
  `torch.Generator` seeds `104729 * seed + channel`.
- Channel datasets are drawn per cell with `generate_channel_dataset(N, M, K,
  seed)`. `N` differs per cell (`run_strengthened.N_MAP`); the CPU random
  stream depends on the tensor size, so re-deriving a cell's channels with a
  different `N` does **not** reproduce the same draws. Use the recorded
  `N_MAP` values.
- Rank test on returned covariances: threshold `1e-6` relative to the largest
  eigenvalue.
- `optimal_inaccurate` solver outputs are rejected: achieved SINRs are
  recomputed from the returned covariances and any target violation marks the
  target unattainable.

## Running

```
python linear_opt/run_strengthened.py     # ~1 min per instance, GPU optional
python linear_opt/run_solver_crosscheck.py
python linear_opt/run_mech_all.py         # sanity-gated recomputation
python linear_opt/tests_best_linear.py    # algorithm self-tests
python linear_opt/tests_sinr_sdp.py
```

Result files are committed; every runner resumes around existing keys, so a
re-run only fills gaps.

## Notes

- Boundary scans are skipped at M = 16 (about 10 minutes per channel); the
  restart terms still provide certified lower bounds there.
- Recorded runtimes: about 50 s per instance for the strengthened estimator
  on a single GPU, a few minutes per cell for the K = 4 scans on CPU.
