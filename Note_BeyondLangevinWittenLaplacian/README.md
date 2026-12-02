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
python -u benchmark.py --case-study --output results/case-studies
python plot_results.py results/case-studies
```

Use a new output directory for each benchmark. The benchmark runs all five
targets by default. Pass `--target 2d-mixture`, `--target quartic`,
`--target 20d`, `--target 50d` or `--target lj7` to run a subset. The flag can
be repeated. For a smoke run, add `--repeats 1 --sampling 1000`.
Plotting requires the per-target CSV, metadata JSON and
final-draw archive from the corresponding run.

The output contains separate burn-in and sampling times, total times,
scores and iteration counts in `runs.csv`, setup and starting indices in
`metadata.json`,
and the 1,000 evaluated draws per method and repetition at the last
checkpoint in `final_draws.npz`. The plotting command generates
`summary.json`, `report.md` and the runtime, checkpoint, 2D sample and
Lennard–Jones figures.

## Case-study protocol

- Both PT-MAKLA variants run 10,000 burn-in sweeps with ten chains, one at each
  temperature. Burn-in adapts one shared preconditioner, one shared nominal
  step size and the ladder. The hottest inverse temperature either stays
  at 0.05 or is tuned from 0.05. The final 1,000 burn-in sweeps settle using
  the fitted settings. PT-MAKLA keeps the Metropolis moves and exchanges
  active for 20,000 sampling sweeps with the fitted parameters frozen.
- TPIS-E and TPIS-FK each run 1,000 hot steps on 1,000 particles. Each hot
  phase supplies the same starting positions to both of its cold branches.
  ULA uses the target-specific Euler step at the cold temperature. MAKLA
  starts with fresh Gaussian momenta, uses identity preconditioning and
  uses the fixed step `sqrt(2 * tpis_step)`. Both run 20,000 sampling sweeps
  on all 1,000 particles.
- The 30 paired repetitions use the released starting ensembles. For each
  ensemble, the PT variants use the same ten positions drawn without
  replacement from the TPIS population. Every 1,000 sampling sweeps,
  the score uses the 1,000 current TPIS positions or 1,000 evenly spaced
  positions from the PT cold trajectory accumulated since burn-in.
- For Lennard–Jones, the cold inverse temperature is 20 in unscaled
  potential units. TPIS and ULA use the released coordinate clamp. All
  MAKLA variants reject proposals that leave the chart. The energy
  histograms and connectivity statistics describe the finite-run behavior
  under the unconfined pair potential.
- Burn-in and sampling wall time are recorded separately. Each TPIS
  pipeline is charged the full cost of its shared burn-in. Phase times
  exclude compilation, scoring and file output.

## Earlier benchmark protocol

Run `benchmark.py --burnin 3000 --sampling 5000 --output results/fresh-run`
to reproduce the [earlier 3,000/5,000 benchmark](REPORT.md).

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

## Cold MAKLA handoff

```sh
python -u benchmark.py --makla-handoff --burnin 1000 --sampling 5000 \
    --output results/makla-handoff-1000-5000
python plot_results.py results/makla-handoff-1000-5000
```

Both TPIS variants use hot TPIS for all 1,000 burn-in iterations. At the
handoff, all 1,000 particles start independent cold BCSS-2 MAKLA chains
with identity preconditioning. The fixed step is `sqrt(2 * tpis_step)`
in the implementation's cold-potential units. This matches the scale of a
ballistic proposal to the released ULA noise scale without fitting a step.

Each PT-MAKLA variant adapts its ten replicas during the first 800 burn-in
sweeps and uses the fitted settings for the last 200. At the handoff, all
ten positions start independent cold BCSS-2 MAKLA chains with the fitted
preconditioner and nominal step size. Both pipelines use fresh Gaussian
momenta at the handoff, friction 0.1, and a fixed step during sampling.

At each 1,000-iteration checkpoint, TPIS supplies its 1,000 current cold
positions. PT-MAKLA supplies 1,000 evenly spaced positions from the
post-handoff trajectory that started in the coldest slot. The release's
Lennard–Jones chart clamp applies during TPIS exploration. The common
cold Metropolis kernel rejects proposals outside that chart.

The CSV records the phase times and cumulative cold acceptance. The
report and sampling-checkpoint plot show scores at each checkpoint.

## Matched populations on the two 2D targets

```sh
for n in 50 100 500 1000; do
    python -u benchmark.py --makla-handoff --population "$n" \
        --target 2d-mixture --target quartic --burnin 1000 --sampling 5000 \
        --output "results/matched-population-2d/n$n" || exit
done
python population_report.py results/matched-population-2d
```

The four methods start from the same positions in each run. A seeded
permutation makes the smaller starting populations subsets of the larger
ones. PT-MAKLA uses 5, 10, 50, or 100 chains per temperature on a shared
ten-temperature ladder. Swaps operate within each ladder copy and
adaptation pools information across all copies. All states switch to
cold MAKLA after burn-in. Each checkpoint scores one current draw per
chain for every method, and the synthetic scores use a common reference
of 1,000 points across population sizes. The report includes the iid
reference distance for each score count.

For the 20D mixture, use `--target 20d` with both scripts and a separate
output directory for the population sweep.

Add `--pt-identity only` to run the fixed- and tuned-ladder PT-MAKLA
burn-ins followed by unpreconditioned cold MAKLA. Add
`--pt-identity include` to include those two arms in the full comparison.
The PT identity arms use the same fixed sampling step as the TPIS handoff.
Fitted and identity arms with the same ladder setting share the burn-in
seed and starting positions.

See [data provenance](data/README.md) and the upstream
[MAKLA implementation](https://github.com/paulindani/MAKLA_JAX) for the
BCSS-2 coefficients and related samplers.
