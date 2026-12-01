"""Mardia skewness and kurtosis tests."""

import jax.numpy as jnp
from jax.scipy.stats import chi2, norm


def mardia_skewness_kurtosis(X, alpha=0.05):
    """Mardia's tests for X of shape (M, D). Requires M > D. Covariance uses 1/M."""
    X = jnp.asarray(X)
    M, D = X.shape
    if M <= D:
        raise ValueError(f"Mardia's test needs M > D, got M={M}, D={D}")

    centered = X - jnp.mean(X, axis=0)
    covariance = (centered.T @ centered) / M
    delta = centered @ jnp.linalg.solve(covariance, centered.T)

    b2_d = jnp.mean(jnp.diag(delta) ** 2)
    b1_d = jnp.mean(delta**3)

    skew_stat = M * b1_d / 6
    skew_df = (D * (D + 1) * (D + 2)) // 6
    p_skew = 1 - chi2.cdf(skew_stat, df=skew_df)

    expected_kurt = D * (D + 2)
    kurt_std = jnp.sqrt((8 * D * (D + 2)) / M)
    kurt_stat = (b2_d - expected_kurt) / kurt_std
    p_kurt = 2 * (1 - norm.cdf(jnp.abs(kurt_stat)))

    return {
        "mardia_skewness": float(b1_d),
        "mardia_kurtosis": float(b2_d),
        "skew_test_stat": float(skew_stat),
        "skew_df": int(skew_df),
        "skew_p_value": float(p_skew),
        "skew_pass": bool(p_skew > alpha),
        "kurt_test_stat": float(kurt_stat),
        "kurt_p_value": float(p_kurt),
        "kurt_pass": bool(p_kurt > alpha),
        "overall_pass": bool(p_skew > alpha and p_kurt > alpha),
    }
