#!/usr/bin/env Rscript

# Run NUTS for the non-centred full hierarchical-scale Minnesota radon model.
# Every warm-up and sampling transition is retained so the Python loader can
# recover phase-specific gradient counts and energy diagnostics.

required <- c("cmdstanr", "jsonlite")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  stop("Missing R package(s): ", paste(missing, collapse = ", "))
}

parse_args <- function(args) {
  out <- list()
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--")) stop("Expected --name, got: ", key)
    key <- substring(key, 3L)
    if (i == length(args) || startsWith(args[[i + 1L]], "--")) {
      out[[key]] <- TRUE
      i <- i + 1L
    } else {
      out[[key]] <- args[[i + 1L]]
      i <- i + 2L
    }
  }
  out
}

get_arg <- function(x, name, default = NULL, cast = identity) {
  if (is.null(x[[name]])) return(default)
  cast(x[[name]])
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
input_dir <- normalizePath(
  get_arg(args, "input-dir", "radon_noncentred_stan_data"),
  mustWork = TRUE
)
output_dir <- get_arg(args, "output-dir", "radon_noncentred_nuts_result")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
output_dir <- normalizePath(output_dir, mustWork = TRUE)

metric_requested <- tolower(get_arg(args, "metric", "dense"))
metric_map <- c(
  identity = "unit_e", unit = "unit_e", unit_e = "unit_e",
  diagonal = "diag_e", diag = "diag_e", diag_e = "diag_e",
  dense = "dense_e", dense_e = "dense_e"
)
if (!metric_requested %in% names(metric_map)) {
  stop("--metric must be one of identity, diagonal, dense, unit_e, diag_e, dense_e")
}
metric <- unname(metric_map[[metric_requested]])

chains <- get_arg(args, "chains", 4L, as.integer)
parallel_chains <- get_arg(args, "parallel-chains", chains, as.integer)
iter_warmup <- get_arg(args, "warmup", 5000L, as.integer)
iter_sampling <- get_arg(args, "samples", 10000L, as.integer)
seed <- get_arg(args, "seed", 20260730L, as.integer)
adapt_delta <- get_arg(args, "adapt-delta", 0.9, as.numeric)
max_treedepth <- get_arg(args, "max-treedepth", 10L, as.integer)
refresh <- get_arg(args, "refresh", 100L, as.integer)

if (chains < 1L || parallel_chains < 1L) stop("chains must be positive")
if (iter_warmup < 1L || iter_sampling < 1L) stop("warmup and samples must be positive")
if (!(adapt_delta > 0 && adapt_delta < 1)) stop("adapt-delta must lie in (0, 1)")

stan_file <- file.path(input_dir, "radon_noncentred.stan")
data_file <- file.path(input_dir, "radon_data.json")
init_file <- file.path(input_dir, "radon_noncentred_init.json")
source_metadata_file <- file.path(input_dir, "radon_noncentred_metadata.json")

for (path in c(stan_file, data_file, init_file, source_metadata_file)) {
  if (!file.exists(path)) stop("Required input file not found: ", path)
}

base_init <- jsonlite::read_json(init_file, simplifyVector = TRUE)

# Deterministic chain offsets give distinct initial positions while keeping
# every chain close to the stable Python start.
init_fun <- function(chain_id) {
  offset <- if (chains == 1L) 0 else -0.20 + 0.40 * (chain_id - 1) / (chains - 1)

  list(
    log_tau = as.numeric(base_init$log_tau + offset),
    log_sigma = as.numeric(base_init$log_sigma + 0.25 * offset),
    mu = as.numeric(base_init$mu),
    a = as.numeric(base_init$a),
    b = as.numeric(base_init$b),
    z_m = as.numeric(base_init$z_m + 0.05 * offset)
  )
}

model <- cmdstanr::cmdstan_model(stan_file)

fit <- model$sample(
  data = data_file,
  init = init_fun,
  seed = seed,
  chains = chains,
  parallel_chains = parallel_chains,
  iter_warmup = iter_warmup,
  iter_sampling = iter_sampling,
  thin = 1L,
  save_warmup = TRUE,
  metric = metric,
  adapt_engaged = TRUE,
  adapt_delta = adapt_delta,
  max_treedepth = max_treedepth,
  save_metric = TRUE,
  output_dir = output_dir,
  output_basename = paste0("radon_noncentred_nuts_", metric),
  sig_figs = 18L,
  refresh = refresh
)

csv_files <- fit$output_files()
parsed <- cmdstanr::read_cmdstan_csv(csv_files, format = "draws_array")

extract_diagnostic <- function(x, variable) {
  if (is.null(x)) stop("Sampler diagnostics were not saved.")
  vars <- dimnames(x)[[3L]]
  if (is.null(vars) || !variable %in% vars) {
    stop(variable, " was not found in sampler diagnostics.")
  }
  values <- as.matrix(x[, , variable, drop = TRUE])
  if (ncol(values) != chains) values <- matrix(values, ncol = chains)
  values
}

warmup_leapfrog <- extract_diagnostic(
  parsed$warmup_sampler_diagnostics,
  "n_leapfrog__"
)
sampling_leapfrog <- extract_diagnostic(
  parsed$post_warmup_sampler_diagnostics,
  "n_leapfrog__"
)

burnin_grad_per_chain <- as.numeric(colSums(warmup_leapfrog))
sampling_grad_per_chain <- as.numeric(colSums(sampling_leapfrog))

timing <- fit$time()
chain_timing <- timing$chains
burnin_chain_seconds <- as.numeric(chain_timing$warmup)
sampling_chain_seconds <- as.numeric(chain_timing$sampling)

source_metadata <- jsonlite::read_json(
  source_metadata_file,
  simplifyVector = FALSE
)

metadata <- list(
  schema_version = 1L,
  model = "noncentred_full_hierarchical_scale_radon",
  parameterisation = "noncentred",
  source_metadata = source_metadata,
  cmdstan = list(
    cmdstanr_version = as.character(utils::packageVersion("cmdstanr")),
    cmdstan_version = as.character(cmdstanr::cmdstan_version()),
    metric_requested = metric_requested,
    metric = metric,
    metric_adapted = metric %in% c("diag_e", "dense_e"),
    metric_coordinate_system = "log_tau, log_sigma, mu, a, b, z_m",
    adapt_engaged = TRUE,
    adapt_delta = adapt_delta,
    max_treedepth = max_treedepth,
    seed = seed,
    chains = chains,
    parallel_chains = parallel_chains,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    thin = 1L,
    save_warmup = TRUE
  ),
  output = list(
    csv_files = basename(csv_files),
    summary_file = "summary.csv"
  ),
  timing = list(
    definition = paste(
      "Per-phase aggregate seconds are sums of CmdStan per-chain phase times.",
      "Wall approximations are maxima across chains."
    ),
    total_wall_seconds = as.numeric(timing$total),
    burnin_per_chain_seconds = burnin_chain_seconds,
    sampling_per_chain_seconds = sampling_chain_seconds,
    burnin_chain_sum_seconds = sum(burnin_chain_seconds),
    sampling_chain_sum_seconds = sum(sampling_chain_seconds),
    burnin_wall_approx_seconds = max(burnin_chain_seconds),
    sampling_wall_approx_seconds = max(sampling_chain_seconds)
  ),
  gradient_evaluations = list(
    definition = paste(
      "Sum of n_leapfrog__ in each phase.",
      "This excludes unrecorded initialization and step-size-search evaluations."
    ),
    burnin_per_chain = burnin_grad_per_chain,
    sampling_per_chain = sampling_grad_per_chain,
    burnin_total = sum(burnin_grad_per_chain),
    sampling_total = sum(sampling_grad_per_chain)
  )
)

jsonlite::write_json(
  metadata,
  file.path(output_dir, "run_metadata.json"),
  auto_unbox = TRUE,
  pretty = TRUE,
  digits = 17,
  null = "null"
)

utils::write.csv(
  fit$summary(),
  file.path(output_dir, "summary.csv"),
  row.names = FALSE
)

cat("\nSaved CmdStan CSV files and metadata to:\n", output_dir, "\n", sep = "")
cat("Metric: ", metric, "\n", sep = "")
cat("Burn-in gradient evaluations: ", sum(burnin_grad_per_chain), "\n", sep = "")
cat("Sampling gradient evaluations: ", sum(sampling_grad_per_chain), "\n", sep = "")
cat("Burn-in chain-sum seconds: ", sum(burnin_chain_seconds), "\n", sep = "")
cat("Sampling chain-sum seconds: ", sum(sampling_chain_seconds), "\n", sep = "")
