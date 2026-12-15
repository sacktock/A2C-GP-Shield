"""Compare Gaussian-shield margins with posterior samples along constraint normals."""

import argparse
import sys

from jax import config

config.update("jax_enable_x64", True)

from diagnostics.common import gaussian_plan, load_config, prepare, rollout_trajectories
from diagnostics.tails import projected_tail_rows, render_tail_table


def main(argv=None):
    """Fit the config's GP and print the projected-tail table."""
    parser = argparse.ArgumentParser(
        description=(
            "Worst empirical rate of exceeding mu + z sigma along each constraint "
            "normal, for consistent posterior draws and for per-step redraws."
        ),
        epilog="Other flags override gpshield/configs.yaml, as for the gpshield command.",
    )
    parser.add_argument("--output", choices=("md", "latex"), default="md")
    parser.add_argument("--num-trajectories", type=int, default=5000)
    parser.add_argument("--sample-batch-size", type=int, default=64)
    parser.add_argument(
        "--prefill-reset-every",
        type=int,
        default=None,
        help="Reset the prefill episode every this many steps, past the safety boundary.",
    )
    args, config_argv = parser.parse_known_args(argv)

    config = load_config(config_argv)
    env, dynamics, key, state, backup = prepare(
        config, prefill_reset_every=args.prefill_reset_every
    )
    horizon = int(config.shield.lookahead)
    action, mus, covs = gaussian_plan(
        dynamics, key, state, backup, backup, horizon
    )
    print(
        f"Sampling {args.num_trajectories} trajectories "
        f"(lookahead {horizon}, env {config.env.env_id})",
        file=sys.stderr,
    )
    samples = {}
    for mode, redraw in (("consistent", False), ("redraw", True)):
        print(f"Drawing {mode} trajectories", file=sys.stderr)
        samples[mode] = rollout_trajectories(
            dynamics,
            key,
            state,
            action,
            backup,
            horizon,
            args.num_trajectories,
            args.sample_batch_size,
            redraw,
        )
    rows = projected_tail_rows(
        mus,
        covs,
        samples,
        env.get_safety_constraints(),
        env.get_safety_axes(),
        env.get_stable_set(),
        env.get_stable_axes(),
    )
    if not rows:
        print("No finite constraint normals.", file=sys.stderr)
        return
    print(render_tail_table(rows, args.output))


if __name__ == "__main__":
    main()
