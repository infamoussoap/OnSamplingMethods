# Minnesota radon: full hierarchical-scale benchmark

The centred model is

\[
\begin{aligned}
\mu,a,b &\sim \mathcal N(0,1),\\
\log\tau &\sim \mathcal N(0,1),\\
\log\sigma &\sim \mathcal N(0,1),\\
m_c\mid\mu,a,\tau &\sim \mathcal N(\mu+a u_c,\tau),\\
y_i=\log(r_i+0.1)\mid m,b,\sigma
&\sim \mathcal N(m_{c[i]}+b x_i,\sigma).
\end{aligned}
\]

The one scale `tau` controls all 85 county effects. The Python and Stan state
order is

```
(log_tau, log_sigma, mu, a, b, m[1], ..., m[85])
```

The included `data/` files are the public `srrs2.dat` and `cty.dat` files used
by the automatic-reparameterisation benchmark. The loader reproduces its
Minnesota preprocessing and checks for 919 observations and 85 counties.

## MAKLA

```bash
python makla.py \
  --n-chains 10 \
  --n-adapt 5000 \
  --settling-steps 1000 \
  --n-samples 10000 \
  --output radon_full_scale_makla.npz
```

## NUTS

```bash
python export_radon_nuts.py --output-dir radon_stan_data
Rscript run_radon_nuts.R \
  --input-dir radon_stan_data \
  --output-dir radon_nuts_dense \
  --metric dense_e \
  --chains 10 --parallel-chains 4 \
  --warmup 5000 --samples 10000 \
  --adapt-delta 0.9 --max-treedepth 10
```

Load the result in Python with

```python
from makla import RadonConfig, RadonPosterior, load_radon
from load_radon_nuts import load_radon_nuts

target = RadonPosterior(load_radon(), RadonConfig())
result = load_radon_nuts("radon_nuts_dense", target)
```

`run_radon_nuts.R` fixes thinning at 1 so every transition is available for
phase-specific gradient accounting.
