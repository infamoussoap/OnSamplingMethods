library(cmdstanr)
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
metric <- if (length(args)) args[1] else "unit_e"
stopifnot(metric %in% c("unit_e", "diag_e", "dense_e"))

D <- 10
chains <- 10
warmup <- 5000
draws <- 10000
out <- paste0("funnel_", metric)
dir.create(out, showWarnings = FALSE, recursive = TRUE)

code <- "
data {
  int<lower=2> D;
}
parameters {
  real v;
  vector[D - 1] x;
}
model {
  v ~ normal(0, 3);
  x ~ normal(0, exp(v / 2));
}
"

stan_file <- write_stan_file(code)
model <- cmdstan_model(stan_file)

fit <- model$sample(
  data = list(D = D),
  metric = metric,
  chains = chains,
  parallel_chains = 4,
  iter_warmup = warmup,
  iter_sampling = draws,
  adapt_delta = 0.9,
  seed = 1,
  init = function() list(v = 0, x = rep(0, D - 1))
)

fit$save_object(file.path(out, "fit.rds"))

write.csv(
  fit$draws(variables = c("v", "x"), format = "df"),
  gzfile(file.path(out, "draws.csv.gz")),
  row.names = FALSE
)

write.csv(
  fit$sampler_diagnostics(format = "df"),
  gzfile(file.path(out, "diagnostics.csv.gz")),
  row.names = FALSE
)

write_json(
  list(D = D, chains = chains, draws = draws, metric = metric),
  file.path(out, "metadata.json"),
  auto_unbox = TRUE,
  pretty = TRUE
)

print(fit$summary())
