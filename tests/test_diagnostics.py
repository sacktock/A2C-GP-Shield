"""Tail calibration, table formatting, posterior rollouts, and Mardia's test."""

from types import SimpleNamespace

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.stats import norm


def test_projected_tail_matches_a_unit_gaussian():
    from diagnostics.tails import projected_tail_rows

    rng = np.random.default_rng(0)
    samples = rng.standard_normal((20_000, 2, 2))
    rows = projected_tail_rows(
        np.zeros((2, 2)),
        np.stack([np.eye(2), np.eye(2)]),
        {"consistent": samples},
        {"boundaries": [np.array([[-np.inf, 0.0], [-np.inf, np.inf]])]},
        np.array([0, 1]),
        np.array([[-np.inf, np.inf], [-np.inf, np.inf]]),
        np.array([0, 1]),
    )
    matched = [row for row in rows if row["z"] == 1.64]
    assert len(matched) == 1
    assert abs(matched[0]["worst_rate"] - norm.sf(1.64)) < 0.01
    assert matched[0]["upper_bound"] >= matched[0]["worst_rate"]
    assert matched[0]["constraint"].startswith("boundaries[0]")


def test_projected_tail_skips_infinite_bounds():
    from diagnostics.tails import projected_tail_rows

    rows = projected_tail_rows(
        np.zeros((1, 1)),
        np.ones((1, 1, 1)),
        {"consistent": np.zeros((4, 1, 1))},
        {"boundaries": [np.array([[-np.inf, np.inf]])]},
        np.array([0]),
        np.array([[-np.inf, np.inf]]),
        np.array([0]),
    )
    assert rows == []


def test_tables_render_markdown_and_latex():
    from diagnostics.tables import format_table

    headers, rows = ["z", "rate"], [[1.64, "1.000e-02"]]
    markdown = format_table(headers, rows, "md")
    assert markdown.splitlines()[0] == "| z | rate |"
    assert "1.64" in markdown
    latex = format_table(headers, rows, "latex")
    assert latex.startswith("\\begin{tabular}{ll}")
    assert "1.64 & 1.000e-02 \\\\" in latex


def test_consistent_draws_are_reused_and_redraws_are_not():
    from diagnostics.common import rollout_trajectories

    calls = []

    class Dynamics:
        def sample_approx(self, key, num_samples=1, jitted=True):
            calls.append(int(num_samples))

            def transition(x):
                batch = x.shape[0]
                return jnp.zeros((batch, batch, 2))

            return transition

    safe_agent = SimpleNamespace(act_dim=lambda states: jnp.zeros((states.shape[0], 1)))
    trajectories = rollout_trajectories(
        Dynamics(),
        jr.key(0),
        np.zeros(2),
        np.zeros(1),
        safe_agent,
        horizon=3,
        num_samples=5,
        batch_size=3,
        redraw=False,
    )
    assert trajectories.shape == (5, 4, 2)
    assert calls == [3, 2]
    calls.clear()
    rollout_trajectories(
        Dynamics(),
        jr.key(0),
        np.zeros(2),
        np.zeros(1),
        safe_agent,
        horizon=3,
        num_samples=3,
        batch_size=3,
        redraw=True,
    )
    assert calls == [3, 3, 3, 3]


def test_mardia_requires_more_samples_than_dimensions():
    from diagnostics.mardia import mardia_skewness_kurtosis

    with pytest.raises(ValueError, match="M > D"):
        mardia_skewness_kurtosis(jnp.ones((3, 3)))
    result = mardia_skewness_kurtosis(jr.normal(jr.key(0), (40, 2)))
    assert set(result) >= {"overall_pass", "mardia_skewness", "mardia_kurtosis"}
