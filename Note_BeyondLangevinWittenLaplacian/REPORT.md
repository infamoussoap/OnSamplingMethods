# Benchmark report

TPIS burn-in includes hot exploration and any remaining burn-in at the cold temperature. PT-MAKLA burn-in includes adaptation and settling. Compilation, diagnostics and file output are outside the timed blocks.

## 2D Gaussian mixture

30 paired runs, 3,000 burn-in iterations and 5,000 sampling iterations per method.
Times are median CPU wall-clock seconds over repetitions. Total is the median of the per-run totals.

| Method | Burn-in (s) | Sampling (s) | Total (s) | Finite |
| --- | ---: | ---: | ---: | ---: |
| PT-MAKLA fixed | 0.064 | 0.100 | 0.165 | 30/30 |
| PT-MAKLA tuned | 0.065 | 0.100 | 0.164 | 30/30 |
| TPIS-E | 0.853 | 0.773 | 1.625 | 30/30 |
| TPIS-FK | 0.672 | 0.774 | 1.447 | 30/30 |

| Method | Mean sliced W₁ | Mean mass TV |
| --- | ---: | ---: |
| PT-MAKLA fixed | 0.236 | 0.043 |
| PT-MAKLA tuned | 0.238 | 0.046 |
| TPIS-E | 0.657 | 0.169 |
| TPIS-FK | 0.660 | 0.116 |


## 2D modified quartic

30 paired runs, 3,000 burn-in iterations and 5,000 sampling iterations per method.
Times are median CPU wall-clock seconds over repetitions. Total is the median of the per-run totals.

| Method | Burn-in (s) | Sampling (s) | Total (s) | Finite |
| --- | ---: | ---: | ---: | ---: |
| PT-MAKLA fixed | 0.056 | 0.088 | 0.143 | 30/30 |
| PT-MAKLA tuned | 0.055 | 0.088 | 0.144 | 30/30 |
| TPIS-E | 0.375 | 0.588 | 0.963 | 30/30 |
| TPIS-FK | 0.369 | 0.587 | 0.956 | 30/30 |

| Method | Mean sliced W₁ | Mean mass TV |
| --- | ---: | ---: |
| PT-MAKLA fixed | 0.153 | 0.067 |
| PT-MAKLA tuned | 0.151 | 0.063 |
| TPIS-E | 0.091 | 0.023 |
| TPIS-FK | 0.197 | 0.142 |


## 20D Gaussian mixture

30 paired runs, 3,000 burn-in iterations and 5,000 sampling iterations per method.
Times are median CPU wall-clock seconds over repetitions. Total is the median of the per-run totals.

| Method | Burn-in (s) | Sampling (s) | Total (s) | Finite |
| --- | ---: | ---: | ---: | ---: |
| PT-MAKLA fixed | 0.115 | 0.186 | 0.302 | 30/30 |
| PT-MAKLA tuned | 0.114 | 0.187 | 0.301 | 30/30 |
| TPIS-E | 1.665 | 2.455 | 4.131 | 30/30 |
| TPIS-FK | 1.498 | 2.458 | 3.981 | 30/30 |

| Method | Mean sliced W₁ | Mean mass TV |
| --- | ---: | ---: |
| PT-MAKLA fixed | 0.258 | 0.090 |
| PT-MAKLA tuned | 0.252 | 0.090 |
| TPIS-E | 0.339 | 0.184 |
| TPIS-FK | 0.759 | 0.369 |


## 50D Gaussian mixture

30 paired runs, 3,000 burn-in iterations and 5,000 sampling iterations per method.
Times are median CPU wall-clock seconds over repetitions. Total is the median of the per-run totals.

| Method | Burn-in (s) | Sampling (s) | Total (s) | Finite |
| --- | ---: | ---: | ---: | ---: |
| PT-MAKLA fixed | 0.240 | 0.389 | 0.629 | 30/30 |
| PT-MAKLA tuned | 0.236 | 0.386 | 0.621 | 30/30 |
| TPIS-E | 3.865 | 5.314 | 9.206 | 30/30 |
| TPIS-FK | 3.382 | 5.308 | 8.733 | 30/30 |

| Method | Mean sliced W₁ | Mean mass TV |
| --- | ---: | ---: |
| PT-MAKLA fixed | 0.271 | 0.139 |
| PT-MAKLA tuned | 0.290 | 0.155 |
| TPIS-E | 0.486 | 0.276 |
| TPIS-FK | 0.194 | 0.145 |


## Seven-atom Lennard–Jones

30 paired runs, 3,000 burn-in iterations and 5,000 sampling iterations per method.
Times are median CPU wall-clock seconds over repetitions. Total is the median of the per-run totals.

| Method | Burn-in (s) | Sampling (s) | Total (s) | Finite |
| --- | ---: | ---: | ---: | ---: |
| PT-MAKLA fixed | 0.091 | 0.143 | 0.234 | 30/30 |
| PT-MAKLA tuned | 0.090 | 0.142 | 0.232 | 30/30 |
| TPIS-E | 1.494 | 2.395 | 3.899 | 30/30 |
| TPIS-FK | 1.491 | 2.405 | 3.937 | 30/30 |

| Method | Mean run median energy | Below −12 | Disconnected |
| --- | ---: | ---: | ---: |
| PT-MAKLA fixed | -9.255 | 0.00% | 80.91% |
| PT-MAKLA tuned | -9.047 | 0.00% | 83.53% |
| TPIS-E | -11.258 | 48.81% | 29.47% |
| TPIS-FK | -9.112 | 0.24% | 99.56% |
