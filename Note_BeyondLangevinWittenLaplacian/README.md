# PT-MAKLA-BCSS-2 and transition path informed sampling

This comparison uses the 2D Gaussian mixture, 2D modified quartic, 20D
Gaussian mixture, 50D Gaussian mixture and planar seven-atom Lennard–Jones
targets from [Beyond Langevin](https://arxiv.org/abs/2612.00996).

## Run and plot

Use Python 3.12. This directory includes the sampler implementations and the
released initial positions and tangent vectors. The run commands generate
fresh samples. The plotting command takes the output of that run.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -u benchmark.py --burnin 3000 --sampling 5000 --output results/fresh-run
python plot_results.py results/fresh-run
```

Use a new output directory for each benchmark. The benchmark runs all five
targets by default. Pass `--target 2d-mixture`, `--target quartic`,
`--target 20d`, `--target 50d` or `--target lj7` to run a subset. The flag can
be repeated. A smoke run is available with `--repeats 1 --sampling 1000`.
Plotting requires the per-target CSV, metadata JSON and
final-draw archive from the corresponding run.

The output contains separate burn-in and sampling times, total times,
scores and iteration counts in `runs.csv`, setup and starting indices in
`metadata.json`,
and the 1,000 evaluated draws per method and repetition at the last
checkpoint in `final_draws.npz`. The plotting command generates
`summary.json`, `report.md` and the runtime, 2D sample and Lennard–Jones
figures. [Fresh 3,000/5,000 benchmark report](REPORT.md)

## Experimental protocol

- Each target uses 30 paired repetitions. TPIS-E and TPIS-FK use all 1,000
  released positions and tangent vectors. Both PT-MAKLA variants use the same
  10 positions drawn without replacement from each of those populations.
  The 20D and 50D mixtures use the released covariance construction realized
  in NumPy with seeds 20261202 and 2026, respectively.
- PT-MAKLA uses one chain per temperature and starts with an identity
  preconditioner. The 3,000 burn-in sweeps include a final 600-sweep
  settling phase. Warmup tunes a shared preconditioner, a shared nominal
  randomized step size and the ladder. One variant fixes the hottest
  relative inverse temperature at 0.05 and the other tunes it. Each variant
  freezes the fitted parameters for sampling and records one cold position
  per sweep. Local proposals and swaps use Metropolis acceptance.
- TPIS ports the two-stage MATLAB routines, including target-specific update
  order and systematic resampling. Hot exploration runs for 2,499, 299,
  299, 399 and 299 steps in the target order listed above. Cold unadjusted
  Langevin fills the rest of the 3,000 burn-in iterations and continues for
  all 5,000 sampling iterations. On Lennard–Jones, at physical cold inverse
  temperature 20, TPIS applies the released coordinate clamp and PT-MAKLA
  rejects proposals that land outside the chart.
- Sampling is evaluated at 1,000, 2,500 and 5,000 post-burn-in iterations.
  The timer measures burn-in and sampling separately on the same CPU, with
  device synchronization. Compilation, diagnostics and file output are
  outside the timed blocks. The quality curves use actual elapsed CPU wall
  time on the horizontal axis.
- TPIS scores the current population of 1,000 at each checkpoint. PT-MAKLA
  scores 1,000 equally spaced positions from its post-warmup cold trajectory
  up to that checkpoint. The synthetic metrics use 64 common random
  projections and an iid or gridded target reference. The reference region
  masses use the same classifier as the samples. Error bars resample whole
  repetitions. Lennard–Jones energies and connectivity summarize the finite
  run under the unconfined pair potential.

The earlier matched-runtime protocol is available through
`benchmark.py --matched-runtime --output results/fresh-time-matched`. Its
PT-MAKLA burn-in defaults to 10,000 sweeps, while TPIS burn-in ends after hot
exploration. Its first runtime budget is 1.15 times the slowest method's
median pilot time, with two later budgets at 1.5 and 2 times the first.

See [data provenance](data/README.md) and the upstream
[MAKLA implementation](https://github.com/paulindani/MAKLA_JAX) for the
BCSS-2 coefficients and related samplers.
