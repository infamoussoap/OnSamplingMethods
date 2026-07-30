data {
  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P] X;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> global_log_scale_sd;
  real<lower=0> local_log_scale_sd;
}

parameters {
  real log_tau_zero;
  vector[P] log_tau;
  vector[P] beta;
}

model {
  log_tau_zero ~ normal(0, global_log_scale_sd);
  log_tau ~ normal(log_tau_zero, local_log_scale_sd);
  beta ~ normal(0, exp(log_tau));
  y ~ bernoulli_logit(X * beta);
}
