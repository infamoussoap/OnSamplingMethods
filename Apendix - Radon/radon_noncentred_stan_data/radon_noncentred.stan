data {
  int<lower=1> N;
  int<lower=1> C;
  array[N] int<lower=1, upper=C> county;
  vector[C] u;
  vector[N] x;
  vector[N] y;
  real<lower=0> coefficient_prior_sd;
  real<lower=0> log_tau_prior_sd;
  real<lower=0> log_sigma_prior_sd;
}

parameters {
  real log_tau;
  real log_sigma;
  real mu;
  real a;
  real b;
  vector[C] z_m;
}

transformed parameters {
  real<lower=0> tau = exp(log_tau);
  real<lower=0> sigma = exp(log_sigma);
  vector[C] m = mu + a * u + tau * z_m;
}

model {
  log_tau ~ normal(0, log_tau_prior_sd);
  log_sigma ~ normal(0, log_sigma_prior_sd);
  mu ~ normal(0, coefficient_prior_sd);
  a ~ normal(0, coefficient_prior_sd);
  b ~ normal(0, coefficient_prior_sd);

  z_m ~ std_normal();
  y ~ normal(m[county] + b * x, sigma);
}
