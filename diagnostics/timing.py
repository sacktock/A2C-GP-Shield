"""Wall time of a Gaussian shield check against a full sampling check."""

import argparse
import sys
import time

from jax import config

config.update("jax_enable_x64", True)

import jax.random as jr

from diagnostics.common import load_config, prepare, rollout_trajectories
from diagnostics.tables import format_table
from gpshield.dynamics_models import trajectory_success

DEFAULT_HORIZONS = (5, 10, 20, 40, 100)
DEFAULT_SAMPLES = (2, 5, 10, 50, 100, 500, 1000, 5000)


def _elapsed(fn):
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def main(argv=None):
    """Fit the config's GP and print the timing grid."""
    parser = argparse.ArgumentParser(
        description=(
            "Time one Gaussian shield check and one sampling check that rolls out "
            "every sample (no early abort)."
        ),
        epilog="Other flags override gpshield/configs.yaml, as for the gpshield command.",
    )
    parser.add_argument("--output", choices=("md", "latex"), default="md")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    parser.add_argument("--samples", type=int, nargs="+", default=list(DEFAULT_SAMPLES))
    parser.add_argument("--sample-batch-size", type=int, default=64)
    args, config_argv = parser.parse_known_args(argv)

    config = load_config(config_argv)
    env, dynamics, key, state, backup = prepare(config)
    constraints = env.get_safety_constraints()
    safety_axes = env.get_safety_axes()
    stable_set = env.get_stable_set()
    stable_axes = env.get_stable_axes()

    def gaussian_check(horizon):
        dynamics.shield(
            key,
            state,
            backup,
            backup,
            horizon,
            constraints,
            safety_axes,
            stable_set,
            stable_axes,
            sigma_coef=float(config.shield.sigma_coef),
            method="gaussian_approx",
        )

    def sampling_check(horizon, num_samples):
        nonlocal key
        key, sample_key = jr.split(key)
        action = backup.act(sample_key, state)
        trajectories = rollout_trajectories(
            dynamics,
            sample_key,
            state,
            action,
            backup,
            horizon,
            num_samples,
            args.sample_batch_size,
            redraw=False,
        )
        trajectory_success(
            trajectories, constraints, safety_axes, stable_set, stable_axes
        )

    print("Timing each cell after one untimed call of the same size", file=sys.stderr)
    rows = []
    for horizon in args.horizons:
        print(f"Gaussian check, horizon {horizon}", file=sys.stderr)
        gaussian_check(horizon)
        gaussian_time = _elapsed(lambda horizon=horizon: gaussian_check(horizon))
        for num_samples in args.samples:
            print(
                f"Sampling check, horizon {horizon}, samples {num_samples}",
                file=sys.stderr,
            )
            sampling_check(horizon, num_samples)
            sampling_time = _elapsed(
                lambda horizon=horizon, num_samples=num_samples: sampling_check(
                    horizon, num_samples
                )
            )
            ratio = sampling_time / gaussian_time if gaussian_time > 0 else float("inf")
            rows.append(
                [
                    horizon,
                    num_samples,
                    f"{gaussian_time:.4f}",
                    f"{sampling_time:.4f}",
                    f"{ratio:.2f}",
                ]
            )

    print(
        format_table(
            ["N", "M", "gaussian (s)", "sampling (s)", "sampling / gaussian"],
            rows,
            args.output,
        )
    )


if __name__ == "__main__":
    main()