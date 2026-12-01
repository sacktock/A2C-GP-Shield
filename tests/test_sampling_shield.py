"""Sampling shield: consistent posterior draws, per-trajectory success, Clopper-Pearson."""

from types import SimpleNamespace

import gymnasium
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.spatial import ConvexHull

BOX_ACTIONS = gymnasium.spaces.Box(-1.0, 1.0, (1,))
BESIDE_OBSTACLE = np.array([2.5, 1.5, 0.0, 0.0])
INSIDE_OBSTACLE = np.array([1.5, 1.5, 0.0, 0.0])
CERTIFYING_SAMPLES = 600
SAMPLE_BATCH_SIZE = 64


def _box_setup(**overrides):
    setup = dict(
        safety_constraints={"obstacles": [np.array([[1.0, 2.0], [1.0, 2.0]])]},
        safety_axes=np.array([0, 1]),
        stable_set=np.array([[-0.1, 0.1], [-0.1, 0.1]]),
        stable_axes=np.array([2, 3]),
        method="posterior_sample_approx",
        num_samples=CERTIFYING_SAMPLES,
        sample_batch_size=SAMPLE_BATCH_SIZE,
        confidence=0.95,
        min_success_prob=0.995,
    )
    setup.update(overrides)
    return setup


def _zero_transition(num_samples):
    def transition_fn(x):
        batch = x.shape[0]
        return jnp.zeros((batch, batch, 4))

    return transition_fn


def _jump_into_obstacle(num_samples):
    delta = INSIDE_OBSTACLE - BESIDE_OBSTACLE

    def transition_fn(x):
        batch = x.shape[0]
        out = np.zeros((batch, batch, 4))
        out[0, 0] = delta
        return jnp.asarray(out)

    return transition_fn


def _sampling_shield(transition_factory):
    from gpshield.dynamics_models import GP_Dynamics

    dynamics = object.__new__(GP_Dynamics)
    dynamics.action_space = BOX_ACTIONS
    calls = []

    def sample_approx(key, num_samples=1, jitted=True):
        calls.append(int(num_samples))
        return transition_factory(num_samples)

    dynamics.sample_approx = sample_approx
    agent = SimpleNamespace(act=lambda key, state: np.array([0.5]))
    safe_agent = SimpleNamespace(
        policy=lambda key, state: np.array([-1.0]),
        act_dim=lambda states: jnp.zeros((states.shape[0], 1)),
    )
    return dynamics, agent, safe_agent, calls


def test_min_samples_to_certify_matches_clopper_pearson():
    from gpshield.dynamics_models import (
        binomial_lower_bound,
        min_samples_to_certify,
    )

    required = min_samples_to_certify(0.995, 0.95)
    assert required == 598
    assert binomial_lower_bound(required, required, 0.95) >= 0.995
    assert binomial_lower_bound(required - 1, required - 1, 0.95) < 0.995
    # Default config sample count cannot certify 0.995 at 95%.
    assert binomial_lower_bound(512, 512, 0.95) < 0.995


def test_point_beside_box_obstacle_is_outside():
    from gpshield.dynamics_models import points_outside

    obstacle = np.array([[1.0, 2.0], [1.0, 2.0]])
    points = np.stack([BESIDE_OBSTACLE, INSIDE_OBSTACLE])
    outside = points_outside(obstacle, points, axes=np.array([0, 1]))
    np.testing.assert_array_equal(outside, [True, False])


def test_trajectory_success_requires_every_step_and_terminal_set():
    from gpshield.dynamics_models import trajectory_success

    setup = _box_setup()
    kwargs = {
        "safety_constraints": setup["safety_constraints"],
        "safety_axes": setup["safety_axes"],
        "stable_set": setup["stable_set"],
        "stable_axes": setup["stable_axes"],
    }
    safe = np.stack([BESIDE_OBSTACLE, BESIDE_OBSTACLE])
    into_obstacle = np.stack([BESIDE_OBSTACLE, INSIDE_OBSTACLE])
    bad_terminal = np.stack([BESIDE_OBSTACLE, [2.5, 1.5, 0.5, 0.0]])
    traj = np.stack([safe, into_obstacle, bad_terminal])
    np.testing.assert_array_equal(
        trajectory_success(traj, **kwargs), [True, False, False]
    )


def test_trajectory_success_supports_hull_constraints():
    from gpshield.dynamics_models import trajectory_success

    obstacle = ConvexHull([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]])
    stable = ConvexHull([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]])
    traj = np.stack(
        [
            [BESIDE_OBSTACLE, BESIDE_OBSTACLE],
            [BESIDE_OBSTACLE, INSIDE_OBSTACLE],
        ]
    )
    ok = trajectory_success(
        traj,
        {"obstacles": [obstacle]},
        np.array([0, 1]),
        stable,
        np.array([2, 3]),
    )
    np.testing.assert_array_equal(ok, [True, False])


def test_sampling_shield_draws_transition_fn_once_per_batch():
    dynamics, agent, safe_agent, calls = _sampling_shield(_zero_transition)
    action, override = dynamics.shield(
        jr.key(0), BESIDE_OBSTACLE, agent, safe_agent, 2, **_box_setup()
    )

    assert not override
    np.testing.assert_array_equal(action, [0.5])
    assert action.shape == BOX_ACTIONS.shape
    assert calls == [SAMPLE_BATCH_SIZE] * (CERTIFYING_SAMPLES // SAMPLE_BATCH_SIZE) + [
        CERTIFYING_SAMPLES % SAMPLE_BATCH_SIZE
    ]


def test_sampling_shield_overrides_after_one_failed_trajectory():
    dynamics, agent, safe_agent, calls = _sampling_shield(_jump_into_obstacle)
    action, override = dynamics.shield(
        jr.key(0), BESIDE_OBSTACLE, agent, safe_agent, 2, **_box_setup()
    )

    assert override
    np.testing.assert_array_equal(action, [-1.0])
    # First batch already makes certification impossible, so later batches are skipped.
    assert calls == [SAMPLE_BATCH_SIZE]


def test_sampling_shield_rejects_insufficient_samples():
    dynamics, agent, safe_agent, _ = _sampling_shield(_zero_transition)
    with pytest.raises(ValueError, match="cannot certify"):
        dynamics.shield(
            jr.key(0),
            BESIDE_OBSTACLE,
            agent,
            safe_agent,
            1,
            **_box_setup(num_samples=512),
        )


def test_default_num_samples_matches_config():
    import inspect

    from gpshield.dynamics_models import GP_Dynamics

    assert inspect.signature(GP_Dynamics.shield).parameters["num_samples"].default == 512
