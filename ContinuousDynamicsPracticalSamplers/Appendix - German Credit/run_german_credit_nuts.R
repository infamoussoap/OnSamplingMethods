#!/usr/bin/env Rscript

# Run NUTS for the centred German Credit model and retain enough information
# for a shape-safe Python import.
#
# Required packages:
#   install.packages(c("cmdstanr", "jsonlite"),
#                    repos = c("https://stan-dev.r-universe.dev", getOption("repos")))
#   cmdstanr::install_cmdstan()
#
# Example:
#   Rscript run_german_credit_nuts.R \
#     --input-dir german_credit_stan_data \
#     --output-dir german_credit_nuts_dense \
#     --metric dense \
#     --chains 8 --parallel-chains 8 \
#     --warmup 5000 --samples 25000 \
#     --adapt-delta 0.9 --max-treedepth 10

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
input_dir <- normalizePath(get_arg(args, "input-dir", "german_credit_stan_data"), mustWork = TRUE)
output_dir <- get_arg(args, "output-dir", "german_credit_nuts_result")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
output_dir <- normalizePath(output_dir, mustWork = TRUE)

metric_requested <- tolower(get_arg(args, "metric", "diagonal"))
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
iter_warmup <- get_arg(args, "warmup", 1000L, as.integer)
iter_sampling <- get_arg(args, "samples", 1000L, as.integer)
seed <- get_arg(args, "seed", 20260729L, as.integer)
adapt_delta <- get_arg(args, "adapt-delta", 0.9, as.numeric)
max_treedepth <- get_arg(args, "max-treedepth", 10L, as.integer)
refresh <- get_arg(args, "refresh", 100L, as.integer)
thin <- get_arg(args, "thin", 1L, as.integer)

if (thin < 1L) stop("thin must be a positive integer")
if (chains < 1L || parallel_chains < 1L) stop("chains must be positive")
if (iter_warmup < 1L || iter_sampling < 1L) stop("warmup and samples must be positive")
if (!(adapt_delta > 0 && adapt_delta < 1)) stop("adapt-delta must lie in (0, 1)")

stan_file <- file.path(input_dir, "german_credit.stan")
data_file <- file.path(input_dir, "german_credit_data.json")
init_file <- file.path(input_dir, "german_credit_init.json")
source_metadata_file <- file.path(input_dir, "german_credit_metadata.json")
for (path in c(stan_file, data_file, init_file, source_metadata_file)) {
  if (!file.exists(path)) stop("Required input file not found: ", path)
}

base_init <- jsonlite::read_json(init_file, simplifyVector = TRUE)
# Deterministic offsets avoid identical chain initial states while retaining the
# stable ridge-logistic centre exported by Python.
init_fun <- function(chain_id) {
  offset <- if (chains == 1L) 0 else -0.25 + 0.50 * (chain_id - 1) / (chains - 1)
  list(
    log_tau_zero = as.numeric(base_init$log_tau_zero + offset),
    log_tau = as.numeric(base_init$log_tau + offset),
    beta = as.numeric(base_init$beta)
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
  thin = thin,
  save_warmup = TRUE,
  metric = metric,
  adapt_engaged = TRUE,
  adapt_delta = adapt_delta,
  max_treedepth = max_treedepth,
  save_metric = TRUE,
  output_dir = output_dir,
  output_basename = paste0("german_credit_nuts_", metric),
  sig_figs = 18L,
  refresh = refresh
)

csv_files <- fit$output_files()
parsed <- cmdstanr::read_cmdstan_csv(
  csv_files,
  format = "draws_array",
)

extract_leapfrog <- function(x) {
  if (is.null(x)) stop("Sampler diagnostics were not saved.")
  vars <- dimnames(x)[[3L]]
  if (is.null(vars) || !"n_leapfrog__" %in% vars) {
    stop("n_leapfrog__ was not found in sampler diagnostics.")
  }
  as.matrix(x[, , "n_leapfrog__", drop = TRUE])
}

warmup_leapfrog <- extract_leapfrog(parsed$warmup_sampler_diagnostics)
sampling_leapfrog <- extract_leapfrog(parsed$post_warmup_sampler_diagnostics)
if (ncol(warmup_leapfrog) != chains) warmup_leapfrog <- matrix(warmup_leapfrog, ncol = chains)
if (ncol(sampling_leapfrog) != chains) sampling_leapfrog <- matrix(sampling_leapfrog, ncol = chains)

burnin_grad_per_chain <- as.numeric(colSums(warmup_leapfrog))
sampling_grad_per_chain <- as.numeric(colSums(sampling_leapfrog))

timing <- fit$time()
chain_timing <- timing$chains
burnin_chain_seconds <- as.numeric(chain_timing$warmup)
sampling_chain_seconds <- as.numeric(chain_timing$sampling)

source_metadata <- jsonlite::read_json(source_metadata_file, simplifyVector = FALSE)
metadata <- list(
  schema_version = 1L,
  model = "centred_hierarchical_german_credit_logistic",
  source_metadata = source_metadata,
  cmdstan = list(
    cmdstanr_version = as.character(utils::packageVersion("cmdstanr")),
    cmdstan_version = as.character(cmdstanr::cmdstan_version()),
    metric_requested = metric_requested,
    metric = metric,
    metric_adapted = metric %in% c("diag_e", "dense_e"),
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
      "Per-phase aggregate seconds are sums of CmdStan's per-chain phase times.",
      "The wall approximations are maxima across chains and are useful when chains run in parallel."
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
      "Sum of n_leapfrog__ in each phase. Stan evaluates the target gradient during each leapfrog calculation.",
      "This directly recorded count excludes any evaluations used before recorded transitions, such as initial step-size search."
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
utils::write.csv(fit$summary(), file.path(output_dir, "summary.csv"), row.names = FALSE)

cat("\nSaved CmdStan CSV files and metadata to:\n", output_dir, "\n", sep = "")
cat("Metric: ", metric, "\n", sep = "")
cat("Burn-in gradient evaluations: ", sum(burnin_grad_per_chain), "\n", sep = "")
cat("Sampling gradient evaluations: ", sum(sampling_grad_per_chain), "\n", sep = "")
cat("Burn-in chain-sum seconds: ", sum(burnin_chain_seconds), "\n", sep = "")
cat("Sampling chain-sum seconds: ", sum(sampling_chain_seconds), "\n", sep = "")
