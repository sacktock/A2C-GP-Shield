"""Moment matching in `MGPR.predict_at_noisy_input` checked against Monte Carlo.

For x ~ N(mu, cov) and independent GP outputs with posterior means m(x) and
variances s^2(x), the exact moments of the prediction f(x) are

    E[f(x)]       = E[m(x)]
    Cov[f(x)]     = E[diag s^2(x)] + Cov[m(x)]
    Cov[x, f(x)]  = Cov[x, m(x)]

`predict_at_noisy_input` returns the first two and cov^-1 Cov[x, f(x)]. The
Monte Carlo reference evaluates m and s^2 from the same factorisation that the
moment matching uses, so only the integrals over x are under test.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

NUM_MC_SAMPLES = 100_000
MAX_STANDARD_ERRORS = 4.0


@pytest.fixture
def enable_x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _mgpr_with_hyperparameters(X, Y, lengthscales, variances, obs_noise):
    import gpjax as gpx

    from gpshield.gp import MGPR

    mgpr = MGPR(jr.key(0), X, Y, obs_noise=obs_noise)
    for model, lengthscale, variance in zip(mgpr.models, lengthscales, variances):
        kernel = gpx.kernels.RBF(
            lengthscale=jnp.asarray(lengthscale), variance=jnp.asarray(variance)
        )
        prior = gpx.gps.Prior(
            mean_function=gpx.mean_functions.Zero(), kernel=kernel, jitter=1e-6
        )
        model.posterior = prior * gpx.likelihoods.Gaussian(obs_stddev=model.noise)
    return mgpr


def _assert_within_standard_errors(name, predicted, samples):
    predicted = np.asarray(predicted)
    estimate = samples.mean(axis=0)
    standard_error = samples.std(axis=0) / np.sqrt(samples.shape[0])
    z = np.abs(predicted - estimate) / standard_error
    assert np.all(z <= MAX_STANDARD_ERRORS), (
        f"{name} is {z.max():.1f} standard errors from Monte Carlo\n"
        f"moment matching:\n{predicted}\nMonte Carlo:\n{estimate}"
    )


def test_predict_at_noisy_input_matches_monte_carlo(enable_x64):
    data_key, noise_key, mc_key = jr.split(jr.key(0), 3)
    X = jr.uniform(data_key, (40, 2), minval=-2.0, maxval=2.0)
    Y = jnp.stack(
        [
            jnp.sin(2.0 * X[:, 0]) + 0.3 * X[:, 1],
            jnp.cos(X[:, 1]) - 0.2 * X[:, 0] ** 2,
        ],
        axis=1,
    )
    Y = Y + 0.05 * jr.normal(noise_key, Y.shape)
    # Lengthscales sit on both sides of 1 so that a misplaced lengthscale
    # factor cannot cancel out.
    mgpr = _mgpr_with_hyperparameters(
        X,
        Y,
        lengthscales=[[0.4, 1.5], [2.0, 0.6]],
        variances=[1.0, 0.5],
        obs_noise=0.05,
    )

    mu = jnp.array([0.3, -0.2])
    cov = jnp.array([[0.3, 0.1], [0.1, 0.5]])
    mean, output_cov, cross_cov = mgpr.predict_at_noisy_input(mu, cov)

    x = jr.multivariate_normal(mc_key, mu, cov, (NUM_MC_SAMPLES,))
    iK, beta = mgpr.calculate_factorization()
    k = mgpr.K(x, mgpr.X)
    m = np.asarray(jnp.einsum("asn,an->sa", k, beta))
    s2 = np.asarray(mgpr.variance - jnp.einsum("asn,anm,asm->sa", k, iK, k))
    x = np.asarray(x)

    _assert_within_standard_errors("mean", mean, m)

    dm = m - m.mean(axis=0)
    _assert_within_standard_errors(
        "covariance",
        output_cov,
        dm[:, :, None] * dm[:, None, :] + s2[:, :, None] * np.eye(m.shape[1]),
    )

    _assert_within_standard_errors(
        "input-output covariance",
        cov @ cross_cov,
        (x - np.asarray(mu))[:, :, None] * m[:, None, :],
    )
