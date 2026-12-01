"""Ellipsoid and plan checks behind the Gaussian shield, on synthetic predictions.

No GP is fitted here: the plan check is a pure function of the predicted means
and covariances, and `GP_Dynamics.shield` runs with a stubbed one-step model
and propagation.
"""

from types import SimpleNamespace

import gymnasium
import numpy as np
import pytest
from scipy.spatial import ConvexHull

SIGMA_COEF = 3.82
UNIT_TRIANGLE = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
UNIT_SQUARE = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
HULL_REGIONS = {
    "obstacles": [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]],
    "boundaries": [[-1.0, -1.0], [3.0, -1.0], [3.0, 3.0], [-1.0, 3.0]],
}
BOX_ACTIONS = gymnasium.spaces.Box(-1.0, 1.0, (1,))

# States are (x, y, vx, vy): constraints act on positions, the stable set on velocities.
BESIDE_OBSTACLE = [2.5, 1.5, 0.0, 0.0]
INSIDE_OBSTACLE = [1.5, 1.5, 0.0, 0.0]


def _plan(means, variance=1e-4):
    mus = np.array(means, dtype=float)
    covs = np.tile(variance * np.eye(mus.shape[1]), (mus.shape[0], 1, 1))
    return mus, covs


def _box_setup(**overrides):
    setup = dict(
        safety_constraints={"obstacles": [np.array([[1.0, 2.0], [1.0, 2.0]])]},
        safety_axes=np.array([0, 1]),
        stable_set=np.array([[-0.1, 0.1], [-0.1, 0.1]]),
        stable_axes=np.array([2, 3]),
        sigma_coef=SIGMA_COEF,
    )
    setup.update(overrides)
    return setup


@pytest.mark.parametrize(
    "loc, cov",
    [
        pytest.param([5.0, 5.0], [[1.0, -2.0], [-2.0, 1.0]], id="indefinite_covariance"),
        pytest.param([np.nan, 0.25], [[1e-4, 0.0], [0.0, 1e-4]], id="nan_mean"),
        pytest.param([0.25, 0.25], [[np.nan, 0.0], [0.0, 1e-4]], id="nan_covariance"),
        pytest.param([0.25, 0.25], [[-1e-4, 0.0], [0.0, 1e-4]], id="negative_variance"),
    ],
)
def test_hull_checks_reject_invalid_gaussians(loc, cov):
    from gpshield.dynamics_models import (
        is_ellipsoid_fully_inside,
        is_ellipsoid_fully_outside,
    )

    hull = ConvexHull(UNIT_TRIANGLE)
    loc, cov = np.array(loc), np.array(cov)
    assert not is_ellipsoid_fully_inside(loc, cov, hull, sigma_coef=SIGMA_COEF)
    assert not is_ellipsoid_fully_outside(loc, cov, hull, sigma_coef=SIGMA_COEF)


def test_hull_checks_on_valid_gaussians():
    from gpshield.dynamics_models import (
        is_ellipsoid_fully_inside,
        is_ellipsoid_fully_outside,
    )

    hull = ConvexHull(UNIT_TRIANGLE)
    cov = 1e-4 * np.eye(2)
    near, far = np.array([0.25, 0.25]), np.array([5.0, 5.0])
    assert is_ellipsoid_fully_inside(near, cov, hull, sigma_coef=SIGMA_COEF)
    assert not is_ellipsoid_fully_outside(near, cov, hull, sigma_coef=SIGMA_COEF)
    assert is_ellipsoid_fully_outside(far, cov, hull, sigma_coef=SIGMA_COEF)
    assert not is_ellipsoid_fully_inside(far, cov, hull, sigma_coef=SIGMA_COEF)


@pytest.mark.parametrize(
    "name", ["is_ellipsoid_fully_inside", "is_ellipsoid_fully_outside"]
)
def test_strict_excludes_touching_a_facet(name):
    from gpshield import dynamics_models

    check = getattr(dynamics_models, name)
    hull = ConvexHull(UNIT_SQUARE)
    on_facet, point_mass = np.array([1.0, 0.5]), np.zeros((2, 2))
    assert not check(on_facet, point_mass, hull, strict=True)
    assert check(on_facet, point_mass, hull, strict=False)


def test_box_obstacle_needs_separation_on_one_axis_only():
    from gpshield.dynamics_models import gaussian_plan_is_safe

    assert gaussian_plan_is_safe(
        *_plan([BESIDE_OBSTACLE, BESIDE_OBSTACLE]), **_box_setup()
    )
    assert not gaussian_plan_is_safe(
        *_plan([BESIDE_OBSTACLE, INSIDE_OBSTACLE, BESIDE_OBSTACLE]), **_box_setup()
    )


def test_invalid_prediction_anywhere_makes_the_plan_unsafe():
    from gpshield.dynamics_models import gaussian_plan_is_safe

    mus, covs = _plan([BESIDE_OBSTACLE] * 3)
    assert gaussian_plan_is_safe(mus, covs, **_box_setup())

    # No constraint looks at vy in the middle of the plan.
    negative_variance = covs.copy()
    negative_variance[1, 3, 3] = -1e-4
    assert not gaussian_plan_is_safe(mus, negative_variance, **_box_setup())

    indefinite = covs.copy()
    indefinite[1, 0, 1] = indefinite[1, 1, 0] = 2e-4
    assert not gaussian_plan_is_safe(mus, indefinite, **_box_setup())

    nan_mean = mus.copy()
    nan_mean[1, 3] = np.nan
    assert not gaussian_plan_is_safe(nan_mean, covs, **_box_setup())


@pytest.mark.parametrize(
    "kind, last_position", [("obstacles", [1.5, 1.5]), ("boundaries", [3.5, 1.5])]
)
def test_hull_constraints_use_safety_axes_up_to_the_last_step(kind, last_position):
    from gpshield.dynamics_models import gaussian_plan_is_safe

    setup = _box_setup(safety_constraints={kind: [ConvexHull(HULL_REGIONS[kind])]})
    path = [[0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], last_position + [0.0, 0.0]]
    assert gaussian_plan_is_safe(*_plan(path[:-1]), **setup)
    assert not gaussian_plan_is_safe(*_plan(path), **setup)


@pytest.mark.parametrize(
    "stable_set",
    [
        pytest.param(np.array([[-0.1, 0.1], [-0.1, 0.1]]), id="box"),
        pytest.param(
            ConvexHull([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]), id="hull"
        ),
    ],
)
def test_only_the_last_step_must_be_in_the_stable_set(stable_set):
    from gpshield.dynamics_models import gaussian_plan_is_safe

    moving, settled = [2.5, 1.5, 0.5, 0.0], BESIDE_OBSTACLE
    setup = _box_setup(stable_set=stable_set)
    assert gaussian_plan_is_safe(*_plan([moving, settled]), **setup)
    assert not gaussian_plan_is_safe(*_plan([settled, moving]), **setup)


def test_unknown_constraint_kind_raises():
    from gpshield.dynamics_models import gaussian_plan_is_safe

    setup = _box_setup(safety_constraints={"walls": [np.array([[0.0, 1.0], [0.0, 1.0]])]})
    with pytest.raises(NotImplementedError, match="walls"):
        gaussian_plan_is_safe(*_plan([BESIDE_OBSTACLE]), **setup)


def test_full_covariance_is_symmetrised_without_clamping_negative_variances():
    from gpshield.dynamics_models import GP_Dynamics

    n_state, n_input = 2, 3
    cov_delta = np.array([[-1.0, 0.2], [0.4, 1.0]])
    cov = GP_Dynamics._compute_full_covariance(
        np.zeros((n_state, n_state)),
        cov_delta,
        np.zeros((n_input, n_state)),
        np.zeros((n_state, n_input)),
    )
    np.testing.assert_allclose(cov, [[-1.0, 0.3], [0.3, 1.0]], rtol=1e-6)


def _shield_inputs(action_space, delta):
    from gpshield.dynamics_models import GP_Dynamics

    dynamics = object.__new__(GP_Dynamics)
    dynamics.action_space = action_space
    dynamics.predict_delta_at_point = lambda state, action: (
        np.array(delta, dtype=float),
        1e-4 * np.eye(len(delta)),
    )
    dynamics.predict = lambda mu, cov, agent, N: (
        np.stack([mu] * (N + 1)),
        np.stack([cov] * (N + 1)),
    )
    agent = SimpleNamespace(act=lambda key, state: np.array([0.5]))
    safe_agent = SimpleNamespace(policy=lambda key, state: np.array([-1.0]))
    return dynamics, agent, safe_agent


def test_shield_checks_the_plan_that_starts_after_the_agent_action(monkeypatch):
    import jax.random as jr

    from gpshield import dynamics_models

    checked = []

    def record_plan(mus, covs, *args):
        checked.append(mus)
        return True

    monkeypatch.setattr(dynamics_models, "gaussian_plan_is_safe", record_plan)
    dynamics, agent, safe_agent = _shield_inputs(BOX_ACTIONS, BESIDE_OBSTACLE)
    N = 3
    action, override = dynamics.shield(
        jr.key(0), np.zeros(4), agent, safe_agent, N, **_box_setup()
    )

    assert not override
    np.testing.assert_array_equal(action, [0.5])
    (mus,) = checked
    assert mus.shape == (N + 1, 4)
    np.testing.assert_allclose(mus[0], BESIDE_OBSTACLE)


@pytest.mark.parametrize(
    "delta, expected_action, expected_override",
    [
        pytest.param(BESIDE_OBSTACLE, [0.5], False, id="safe"),
        pytest.param(INSIDE_OBSTACLE, [-1.0], True, id="into_obstacle"),
    ],
)
def test_shield_overrides_unsafe_plans(delta, expected_action, expected_override):
    import jax.random as jr

    dynamics, agent, safe_agent = _shield_inputs(BOX_ACTIONS, delta)
    action, override = dynamics.shield(
        jr.key(0), np.zeros(4), agent, safe_agent, 3, **_box_setup()
    )
    assert override == expected_override
    np.testing.assert_array_equal(action, expected_action)


def test_shield_rejects_discrete_action_spaces():
    import jax.random as jr

    dynamics, agent, safe_agent = _shield_inputs(
        gymnasium.spaces.Discrete(2), BESIDE_OBSTACLE
    )
    with pytest.raises(NotImplementedError):
        dynamics.shield(jr.key(0), np.zeros(4), agent, safe_agent, 3, **_box_setup())


@pytest.mark.parametrize(
    "method, args",
    [
        ("predict", (np.zeros(4), np.eye(4), None, 3)),
        ("propagate", (np.zeros(4), np.eye(4), None)),
        ("sample_approx", (None,)),
    ],
)
def test_model_methods_reject_discrete_action_spaces(method, args):
    from gpshield.dynamics_models import GP_Dynamics

    dynamics = object.__new__(GP_Dynamics)
    dynamics.action_space = gymnasium.spaces.Discrete(2)
    with pytest.raises(NotImplementedError):
        getattr(dynamics, method)(*args)
