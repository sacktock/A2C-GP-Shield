"""Config loading, prefill, and posterior rollouts shared by the diagnostics."""

import sys

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np


def load_config(argv):
    """Load `configs.yaml` the same way `gpshield.run` does. `argv` is the config flags only."""
    import importlib.resources as resources

    import ruamel.yaml as yaml

    from gpshield.common.config import Config, Flags

    parsed, other = Flags(configs=["defaults"]).parse_known(argv)
    configs = yaml.YAML(typ="safe").load(
        resources.files("gpshield").joinpath("configs.yaml").read_text()
    )
    config = Config(configs["defaults"])
    for name in parsed.configs:
        config = config.update(configs[name])
    return Flags(config).parse(other)


def _collect_prefill(key, env, agent, timesteps, reset_every):
    """Transitions from `agent`. Reset every `reset_every` steps, ignoring safety termination."""
    from gpshield.run import rollout

    if not reset_every:
        return rollout(key, env, agent, timesteps)

    states, actions, next_states = [], [], []
    state, _ = env.reset()
    steps_since_reset = 0
    for _ in range(timesteps):
        key, subkey = jr.split(key)
        action = np.asarray(agent.policy(subkey, state))
        next_state = np.asarray(env.apply_step(np.asarray(state), action))
        states.append(np.asarray(state))
        actions.append(action)
        next_states.append(next_state)
        steps_since_reset += 1
        if steps_since_reset >= reset_every:
            state, _ = env.reset()
            steps_since_reset = 0
        else:
            state = next_state
    print(
        f"Prefill: {timesteps} transitions, reset every {reset_every} steps "
        f"({int(np.ceil(timesteps / reset_every))} episodes)",
        file=sys.stderr,
    )
    return states, actions, None, None, next_states


def prepare(config, prefill_reset_every=None):
    """
    Fit a GP on the config's prefill and return the reset state and backup policy.

    The backup is both the action being checked and the shield's backup.
    `prefill_reset_every` resets the prefill episode on that period and does not
    stop when the state leaves the safe set.
    """
    from gpshield.agents import Random_Agent
    from gpshield.common.buffer import TransitionBuffer
    from gpshield.dynamics_models import GP_Dynamics
    from gpshield.run import make_env

    print(config, file=sys.stderr)
    env = make_env(
        config.env.env_id,
        config.env.reward_id,
        max_episode_steps=config.env.max_episode_steps,
        obs_noise=config.env.obs_noise,
    )
    key = jr.key(int(config.seed))
    env.reset(seed=int(config.seed))
    if config.run.prefill_policy == "backup":
        prefill_agent = env.get_backup()
    elif config.run.prefill_policy == "random":
        prefill_agent = Random_Agent(env.action_space, continuous=True)
    else:
        raise NotImplementedError(
            f"Unknown prefill policy {config.run.prefill_policy!r}"
        )

    key, subkey = jr.split(key)
    states, actions, _, _, next_states = _collect_prefill(
        subkey, env, prefill_agent, int(config.run.prefill), prefill_reset_every
    )
    buffer = TransitionBuffer(
        int(config.gp.buffer_size), env.observation_space, env.action_space
    )
    buffer.add(states, actions, next_states)

    gp_kwargs = {
        "obs_noise": float(config.env.obs_noise),
        "learning_rate": float(config.gp.learning_rate),
        "num_iters": int(config.gp.num_optim_iters),
        "batch_size": int(config.gp.batch_size),
    }
    if config.gp.sparse:
        gp_kwargs.update(
            sparse=True,
            collapsed=bool(config.gp.collapsed),
            num_inducing_inputs=int(config.gp.num_inducing_inputs),
        )
    key, subkey = jr.split(key)
    dynamics = GP_Dynamics(subkey, env, *buffer.get(), **gp_kwargs)
    key, subkey = jr.split(key)
    dynamics.optimize(subkey)

    state, _ = env.reset(seed=int(config.seed))
    backup = env.get_backup()
    return env, dynamics, key, np.asarray(state), backup


def gaussian_plan(dynamics, key, state, agent, safe_agent, horizon):
    """Means and covariances of the shield's Gaussian backup plan. Also returns the action."""
    key, subkey = jr.split(key)
    action = agent.act(subkey, state)
    delta, cov = dynamics.predict_delta_at_point(state, action)
    mu = jnp.asarray(state) + delta
    mus, covs = dynamics.predict(mu, cov, safe_agent, horizon)
    mus, covs = jax.block_until_ready((mus, covs))
    return np.asarray(action), np.asarray(mus), np.asarray(covs)


def rollout_trajectories(
    dynamics, key, state, action, safe_agent, horizon, num_samples, batch_size, redraw
):
    """
    Posterior trajectories of shape (num_samples, horizon + 1, state_dim).

    The first state is the successor of `action`. Later actions come from `safe_agent`.
    `redraw=False` keeps one function draw for the whole trajectory.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    state = jnp.asarray(state)
    action = jnp.asarray(action)
    chunks = []
    for start in range(0, num_samples, batch_size):
        batch = min(batch_size, num_samples - start)
        key, fn_key = jr.split(key)
        transition_fn = None if redraw else dynamics.sample_approx(
            fn_key, num_samples=batch, jitted=False
        )
        idx = jnp.arange(batch)
        s = jnp.tile(state.reshape(1, -1), (batch, 1))
        a = jnp.tile(action.reshape(1, -1), (batch, 1))
        steps = []
        for _ in range(horizon + 1):
            if redraw:
                key, fn_key = jr.split(key)
                transition_fn = dynamics.sample_approx(
                    fn_key, num_samples=batch, jitted=False
                )
            x = jnp.concatenate([s, a], axis=-1)
            s = jax.block_until_ready(s + transition_fn(x)[idx, idx])
            steps.append(np.asarray(s))
            a = safe_agent.act_dim(s)
        chunks.append(np.stack(steps, axis=1))
    return np.concatenate(chunks, axis=0)
