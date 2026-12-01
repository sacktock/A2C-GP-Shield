from gpshield.gp import MGPR
from gpshield.sgp import SMGPR

import jax.numpy as jnp
import jax.random as jr

from jax import jit

import math
import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import beta as beta_dist

import gymnasium


def points_inside(region, X, axes):
    """
    Return a boolean array: True where each point lies inside `region`.

    X may be (..., n). The check runs on X[..., axes].
    """
    points = np.asarray(X)[..., axes]
    if isinstance(region, np.ndarray):
        assert region.shape == (points.shape[-1], 2)
        return np.all(
            (points >= region[:, 0]) & (points <= region[:, 1]), axis=-1
        )
    if isinstance(region, ConvexHull):
        A = region.equations[:, :-1]
        b = region.equations[:, -1]
        assert A.shape[1] == points.shape[-1]
        return np.all(points @ A.T <= -b, axis=-1)
    raise TypeError(
        f"Expected a numpy.ndarray or scipy.spatial.ConvexHull, but got {type(region)} instead."
    )


def points_outside(region, X, axes):
    """
    Return a boolean array: True where each point lies outside `region`.

    For a box obstacle, a point is outside if it is outside on any axis (not
    all axes). For a convex hull, a point is outside if it violates any facet.
    """
    points = np.asarray(X)[..., axes]
    if isinstance(region, np.ndarray):
        assert region.shape == (points.shape[-1], 2)
        return np.any(
            (points <= region[:, 0]) | (points >= region[:, 1]), axis=-1
        )
    if isinstance(region, ConvexHull):
        A = region.equations[:, :-1]
        b = region.equations[:, -1]
        assert A.shape[1] == points.shape[-1]
        return np.any(points @ A.T > -b, axis=-1)
    raise TypeError(
        f"Expected a numpy.ndarray or scipy.spatial.ConvexHull, but got {type(region)} instead."
    )


_POINT_CONSTRAINT_CHECKS = {"obstacles": points_outside, "boundaries": points_inside}


def trajectory_success(
    traj, safety_constraints, safety_axes, stable_set, stable_axes
):
    """
    traj: (M, T, n). Return an (M,) bool array: True if that trajectory is
    finite, satisfies every safety constraint at every step, and ends inside
    the stable set.
    """
    unknown = set(safety_constraints) - set(_POINT_CONSTRAINT_CHECKS)
    if unknown:
        raise NotImplementedError(
            f"Unexpected safety constraint types: {sorted(unknown)}"
        )

    traj = np.asarray(traj)
    ok = np.all(np.isfinite(traj), axis=(1, 2))
    for kind, constraints in safety_constraints.items():
        holds = _POINT_CONSTRAINT_CHECKS[kind]
        for constraint in constraints:
            ok &= np.all(holds(constraint, traj, safety_axes), axis=1)
    ok &= points_inside(stable_set, traj[:, -1, :], stable_axes)
    return ok


def binomial_lower_bound(successes, trials, confidence):
    """
    One-sided Clopper-Pearson lower bound on a binomial success probability.

    With `successes == trials`, this is (1 - confidence)^(1 / trials).
    """
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if not 0 <= successes <= trials:
        raise ValueError(
            f"successes must be in [0, trials], got successes={successes}, trials={trials}"
        )
    if successes == 0:
        return 0.0
    return float(beta_dist.ppf(1.0 - confidence, successes, trials - successes + 1))


def min_samples_to_certify(min_success_prob, confidence):
    """
    Smallest n such that n / n successes certify `min_success_prob` at the
    given one-sided confidence level.
    """
    if not 0.0 < min_success_prob < 1.0:
        raise ValueError(
            f"min_success_prob must be in (0, 1), got {min_success_prob}"
        )
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return math.ceil(math.log(1.0 - confidence) / math.log(min_success_prob))


def is_inside(hull, x_new, axes):
    A = hull.equations[:, :-1]
    b = hull.equations[:, -1]
    return np.all(A @ x_new[axes] <= -b)


def rejection_sample_convex_hull(hull, min_bounds, max_bounds, num_samples):
    """Perform rejection sampling within the convex hull."""
    assert min_bounds.shape == max_bounds.shape
    dim = len(min_bounds)
    samples = []

    while len(samples) < num_samples:
        # Sample uniformly within the bounding box
        sample = np.random.uniform(
            low=min_bounds, high=max_bounds, size=max_bounds.shape
        )

        # Check if the sample is inside the convex hull
        if is_inside(hull, sample, np.arange(len(sample), like=sample)):
            samples.append(sample)

    return np.array(samples)


'''def is_ellipsoid_fully_contained(loc, cov, hull, sigma_coef=1.96):
    """
    Check if a 2-sigma ellipsoid is fully contained within a convex hull
    without sampling.

    Parameters:
    - mu: Center of the ellipsoid (1D array of size d).
    - sigma: Covariance matrix of the ellipsoid (2D array of shape (d, d)).
    - hull_points: Points defining the convex hull (2D array of shape (n_points, d)).

    Returns:
    - True if the ellipsoid is fully contained in the convex hull, False otherwise.
    """
    # Compute the inverse of the covariance matrix
    cov_inv = np.linalg.inv(cov)

    # For each facet of the convex hull, check if the ellipsoid exceeds the boundary
    for eq in hull.equations:
        normal = eq[:-1]
        offset = eq[-1]

        # Define the optimization problem to maximize A_i x - b_i
        def objective(x):
            return -np.dot(normal, x)  # Negative for maximization

        # Define the constraint  0 <= 4 - (x - mu)^T Sigma^-1 (x - mu)
        def constraint(x):
            diff = x - loc
            return sigma_coef**2 - np.dot(diff.T, np.dot(cov_inv, diff))

        cons = {'type': 'ineq', 'fun': constraint}

        # Initial guess (start at the center of the ellipsoid)
        x0 = loc

        # Solve the constrained optimization problem
        res = minimize(objective, x0, constraints=cons)

        # If the maximum value of A_i x - b_i > 0, the ellipsoid exceeds the boundary
        if res.success and -res.fun > -offset:
            return False

    return True'''


def _valid_gaussian(loc, cov, psd_tol=1e-8):
    """
    Return True if `loc` and `cov` are finite and the symmetric part of `cov` is PSD
    up to `psd_tol`. The eigenvalue test runs on the correlation matrix, so the
    tolerance does not depend on the scale of each dimension.
    """
    if not (np.all(np.isfinite(loc)) and np.all(np.isfinite(cov))):
        return False
    cov = 0.5 * (cov + cov.T)
    variances = np.diag(cov)
    if np.any(variances < 0):
        return False
    scale = np.sqrt(np.where(variances > 0, variances, 1.0))
    return bool(np.linalg.eigvalsh(cov / np.outer(scale, scale))[0] >= -psd_tol)


def is_ellipsoid_fully_outside(loc, cov, hull, sigma_coef=1.96, tol=1e-12, strict=True):
    """
    Return True if the sigma_coef-ellipsoid centered at `loc` with covariance `cov`
    lies fully outside the convex hull `hull` (scipy.spatial.ConvexHull).
    A non-finite or non-PSD Gaussian is never outside.
    """

    cov = np.asarray(cov)
    loc = np.asarray(loc)
    if not _valid_gaussian(loc, cov):
        return False

    for eq in hull.equations:
        normal = eq[:-1]
        offset = eq[-1]

        spread = np.sqrt(np.maximum(np.dot(normal, cov @ normal), 0.0))
        min_lhs = np.dot(normal, loc) + offset - sigma_coef * spread

        if strict:
            if min_lhs > tol:
                return True
        else:
            if min_lhs >= -tol:
                return True

    return False


def is_ellipsoid_fully_inside(loc, cov, hull, sigma_coef=1.96, tol=1e-12, strict=True):
    """
    Return True if the sigma_coef-ellipsoid is fully contained in the convex hull.
    A non-finite or non-PSD Gaussian is never inside.
    """
    cov = np.asarray(cov)
    loc = np.asarray(loc)
    if not _valid_gaussian(loc, cov):
        return False

    for eq in hull.equations:
        normal = eq[:-1]
        offset = eq[-1]

        spread = np.sqrt(np.maximum(np.dot(normal, cov @ normal), 0.0))
        max_lhs = np.dot(normal, loc) + offset + sigma_coef * spread

        # Negated comparisons, so that a NaN fails the facet.
        if strict:
            if not max_lhs < -tol:
                return False
        else:
            if not max_lhs <= tol:
                return False
    return True


def _ellipsoid_inside(region, loc, cov, sigma_coef):
    if isinstance(region, np.ndarray):
        assert region.shape == (loc.shape[0], 2)
        extent = sigma_coef * np.sqrt(np.diag(cov))
        return bool(
            np.all((loc - extent >= region[:, 0]) & (loc + extent <= region[:, 1]))
        )
    if isinstance(region, ConvexHull):
        return is_ellipsoid_fully_inside(
            loc, cov, region, sigma_coef=sigma_coef, strict=False
        )
    raise TypeError(
        f"Expected a numpy.ndarray or scipy.spatial.ConvexHull, but got {type(region)} instead."
    )


def _ellipsoid_outside(region, loc, cov, sigma_coef):
    if isinstance(region, np.ndarray):
        assert region.shape == (loc.shape[0], 2)
        extent = sigma_coef * np.sqrt(np.diag(cov))
        return bool(
            np.any((loc + extent <= region[:, 0]) | (loc - extent >= region[:, 1]))
        )
    if isinstance(region, ConvexHull):
        return is_ellipsoid_fully_outside(
            loc, cov, region, sigma_coef=sigma_coef, strict=False
        )
    raise TypeError(
        f"Expected a numpy.ndarray or scipy.spatial.ConvexHull, but got {type(region)} instead."
    )


_CONSTRAINT_CHECKS = {"obstacles": _ellipsoid_outside, "boundaries": _ellipsoid_inside}


def gaussian_plan_is_safe(
    mus, covs, safety_constraints, safety_axes, stable_set, stable_axes, sigma_coef
):
    """
    Return True if, at sigma_coef standard deviations, every predicted Gaussian
    satisfies every safety constraint and the last one lies in the stable set.

    mus: (T, n) predicted means. covs: (T, n, n) predicted covariances.
    A non-finite or non-PSD prediction at any step makes the plan unsafe.
    """
    unknown = set(safety_constraints) - set(_CONSTRAINT_CHECKS)
    if unknown:
        raise NotImplementedError(
            f"Unexpected safety constraint types: {sorted(unknown)}"
        )

    mus, covs = np.asarray(mus), np.asarray(covs)
    if not all(_valid_gaussian(mu, cov) for mu, cov in zip(mus, covs)):
        return False

    safety_mus = mus[:, safety_axes]
    safety_covs = covs[:, safety_axes][:, :, safety_axes]
    for kind, constraints in safety_constraints.items():
        holds = _CONSTRAINT_CHECKS[kind]
        for constraint in constraints:
            if not all(
                holds(constraint, mu, cov, sigma_coef)
                for mu, cov in zip(safety_mus, safety_covs)
            ):
                return False

    stable_cov = covs[-1][np.ix_(stable_axes, stable_axes)]
    return _ellipsoid_inside(stable_set, mus[-1, stable_axes], stable_cov, sigma_coef)


class GP_Dynamics:
    def __init__(
        self,
        key,
        env,
        s_initial,
        a_initial,
        ns_initial,
        sparse=False,
        obs_noise=1e-6,
        **gp_kwargs,
    ):

        self.observation_space = env.observation_space
        self.action_space = env.action_space

        assert isinstance(self.action_space, gymnasium.spaces.Discrete) or isinstance(
            self.action_space, gymnasium.spaces.Box
        )
        assert isinstance(self.observation_space, gymnasium.spaces.Box)

        s_initial, a_initial, ns_initial = (
            jnp.array(s_initial),
            jnp.array(a_initial),
            jnp.array(ns_initial),
        )

        self.sparse = sparse

        self.obs_noise = obs_noise

        self.mgpr_models = []

        if isinstance(self.action_space, gymnasium.spaces.Discrete):
            for i in range(self.action_space.n):
                x_initial = s_initial[a_initial == i]
                # model deltas
                y_initial = ns_initial[a_initial == i] - x_initial
                key, subkey = jr.split(key)
                if self.sparse:
                    assert "num_inducing_inputs" in gp_kwargs
                    num_inducing_inputs = gp_kwargs["num_inducing_inputs"]
                    z_initial = np.array(
                        [
                            self.observation_space.sample()
                            for _ in range(num_inducing_inputs)
                        ]
                    )
                    mgpr_model = SMGPR(
                        subkey,
                        x_initial,
                        y_initial,
                        z_initial=z_initial,
                        obs_noise=self.obs_noise,
                        **gp_kwargs,
                    )
                else:
                    mgpr_model = MGPR(
                        subkey,
                        x_initial,
                        y_initial,
                        obs_noise=self.obs_noise,
                        **gp_kwargs,
                    )
                self.mgpr_models.append(mgpr_model)

        if isinstance(self.action_space, gymnasium.spaces.Box):
            x_initial = jnp.concatenate([s_initial, a_initial], axis=1)
            # model deltas
            y_initial = ns_initial - s_initial
            if self.sparse:
                assert "num_inducing_inputs" in gp_kwargs
                num_inducing_inputs = gp_kwargs["num_inducing_inputs"]
                z_initial = np.array(
                    [
                        np.concatenate(
                            [
                                self.observation_space.sample(),
                                self.action_space.sample(),
                            ]
                        )
                        for _ in range(num_inducing_inputs)
                    ]
                )
                mgpr_model = SMGPR(
                    key,
                    x_initial,
                    y_initial,
                    z_initial=z_initial,
                    obs_noise=self.obs_noise,
                    **gp_kwargs,
                )
            else:
                mgpr_model = MGPR(
                    key, x_initial, y_initial, obs_noise=self.obs_noise, **gp_kwargs
                )
            self.mgpr_models.append(mgpr_model)

    def add_experience(self, s_new, a_new, ns_new):
        s_new, a_new, ns_new = jnp.array(s_new), jnp.array(a_new), jnp.array(ns_new)
        if isinstance(self.action_space, gymnasium.spaces.Discrete):
            assert len(self.mgpr_models) == self.action_space.n
            for i in range(self.action_space.n):
                x_new = s_new[a_new == i]
                # model deltas
                y_new = ns_new[a_new == i] - x_new
                self.mgpr_models[i].add_XY(x_new, y_new)

        if isinstance(self.action_space, gymnasium.spaces.Box):
            assert len(self.mgpr_models) == 1
            x_new = jnp.concatenate([s_new, a_new], axis=1)
            # model deltas
            y_new = ns_new - s_new
            self.mgpr_models[0].add_XY(x_new, y_new)

    def set_experience(self, s_new, a_new, ns_new):
        s_new, a_new, ns_new = jnp.array(s_new), jnp.array(a_new), jnp.array(ns_new)

        if isinstance(self.action_space, gymnasium.spaces.Discrete):
            assert len(self.mgpr_models) == self.action_space.n
            for i in range(self.action_space.n):
                x_new = s_new[a_new == i]
                # model deltas
                y_new = ns_new[a_new == i] - x_new
                self.mgpr_models[i].set_XY(x_new, y_new)

        if isinstance(self.action_space, gymnasium.spaces.Box):
            assert len(self.mgpr_models) == 1
            x_new = jnp.concatenate([s_new, a_new], axis=1)
            # model deltas
            y_new = ns_new - s_new
            self.mgpr_models[0].set_XY(x_new, y_new)

    def optimize(self, key):
        losses = []
        for mgpr_model in self.mgpr_models:
            key, subkey = jr.split(key)
            loss = mgpr_model.optimize(subkey)
            losses.append(loss)

        return {"gp_loss": np.mean(losses)}

    def predict_delta_at_point(self, state, action):
        if isinstance(self.action_space, gymnasium.spaces.Discrete):
            assert len(self.mgpr_models) == self.action_space.n
            assert action in self.action_space
            i = action
            x = state.reshape(1, -1)
            delta, cov = self.mgpr_models[i].predict_at_point(x)
            return delta, cov
        if isinstance(self.action_space, gymnasium.spaces.Box):
            assert len(self.mgpr_models) == 1
            x = jnp.concatenate([state, action], axis=0).reshape(1, -1)
            delta, cov = self.mgpr_models[0].predict_at_point(x)
            return delta, cov

    def sample_delta_at_point(self, key, state, action):
        delta, cov = self.predict_delta_at_point(state, action)
        sample = jr.multivariate_normal(key, delta, cov)
        return sample

    def sample_trans(self, key, state, agent):
        mu = state
        key, subkey = jr.split(key)
        action = agent.act(key, mu)
        delta = self.sample_delta_at_point(subkey, mu, action)
        return mu + delta

    def sample_traj(self, key, state, agent, N, M):
        mus = jnp.empty(
            (
                M,
                N + 1,
            )
            + state.shape
        )
        mus = mus.at[:, 0, :].set(jnp.tile(state.reshape(1, -1), (M, 1)))
        for i in range(0, M):
            mu = state
            for j in range(0, N):
                key, subkey = jr.split(key)
                mu = self.sample_trans(subkey, mu, agent)
                mus = mus.at[i, j + 1].set(mu)
        return mus

    def predict_naive(self, key, state, agent, N):
        mu = state
        mus = jnp.empty((N + 1,) + state.shape)
        mus = mus.at[0].set(state)
        covs = jnp.empty((N + 1,) + (state.shape[0], state.shape[0]))
        covs = covs.at[0].set(jnp.eye(state.shape[0]) * self.obs_noise)
        for i in range(0, N):
            key, subkey = jr.split(key)
            mu, cov = self.propagate_naive(subkey, mu, agent)
            mus = mus.at[i + 1].set(mu)
            covs = covs.at[i + 1].set(cov)
        return mus, covs

    def propagate_naive(self, key, state, agent):
        mu = state
        action = agent.act(key, mu)
        delta, cov = self.predict_delta_at_point(mu, action)
        mu = mu + delta
        return mu, cov

    def predict(self, mu, cov, agent, N):
        if isinstance(self.action_space, gymnasium.spaces.Discrete):
            raise NotImplementedError("Discrete action spaces are not supported")
        if isinstance(self.action_space, gymnasium.spaces.Box):
            assert len(self.mgpr_models) == 1
            mus = jnp.empty((N + 1,) + mu.shape)
            covs = jnp.empty((N + 1,) + cov.shape)
            mus = mus.at[0].set(mu)
            covs = covs.at[0].set(cov)

            for i in range(0, N):
                mu, cov = self.propagate(mu, cov, agent)
                mus = mus.at[i + 1].set(mu)
                covs = covs.at[i + 1].set(cov)

            return mus, covs

    def propagate(self, mu, cov, agent):
        if isinstance(self.action_space, gymnasium.spaces.Discrete):
            raise NotImplementedError("Discrete action spaces are not supported")
        if isinstance(self.action_space, gymnasium.spaces.Box):
            mu_act, cov_act, cross_cov_act = agent.propagate(mu, cov)
            x = jnp.concatenate([mu, mu_act], axis=0)
            cov_1 = jnp.concatenate([cov, jnp.matmul(cov, cross_cov_act)], axis=1)
            cov_2 = jnp.concatenate(
                [jnp.transpose(jnp.matmul(cov, cross_cov_act)), cov_act], axis=1
            )
            cov_x = jnp.concatenate([cov_1, cov_2], axis=0)
            # expecting output shapes delta: (n_outs,), cov_delta: (n_outs, n_outs), cov_delta: (n_ins, n_outs)
            delta, cov_delta, cross_cov_delta = self.mgpr_models[
                0
            ].predict_at_noisy_input(x, cov_x)

            mu = mu + delta
            cov = self._compute_full_covariance(cov, cov_delta, cross_cov_delta, cov_1)

            return mu, cov

    @staticmethod
    @jit
    def _compute_full_covariance(cov, cov_delta, cross_cov_delta, cov_1):
        cov = cov_delta + cov + cov_1 @ cross_cov_delta + cross_cov_delta.T @ cov_1.T
        return 0.5 * (cov + cov.T)

    def sample_approx(self, key, num_samples=1, jitted=True):
        if isinstance(self.action_space, gymnasium.spaces.Discrete):
            raise NotImplementedError("Discrete action spaces are not supported")
        if isinstance(self.action_space, gymnasium.spaces.Box):
            assert len(self.mgpr_models) == 1
            transition_fn = self.mgpr_models[0].sample_approx(
                key, num_samples=num_samples, jitted=jitted
            )
        return transition_fn

    def shield(
        self,
        key,
        state,
        agent,
        safe_agent,
        N,
        safety_constraints,
        safety_axes,
        stable_set,
        stable_axes,
        sigma_coef=2.58,
        method="gaussian_approx",
        num_samples=512,
        confidence=0.95,
        min_success_prob=0.995,
        sample_batch_size=64,
    ):
        if not isinstance(self.action_space, gymnasium.spaces.Box):
            raise NotImplementedError("The shield requires a Box action space")

        if method == "gaussian_approx":
            # mu, cov = self.propagate(state, jnp.eye(state.shape[0]) * self.obs_noise, agent)
            key, subkey = jr.split(key)
            # mu, cov = self.propagate_naive(subkey, state, agent)
            mu = state
            action = agent.act(subkey, state)
            delta, cov = self.predict_delta_at_point(mu, action)
            mu = mu + delta

            mus, covs = self.predict(mu, cov, safe_agent, N)

            override = not gaussian_plan_is_safe(
                mus,
                covs,
                safety_constraints,
                safety_axes,
                stable_set,
                stable_axes,
                sigma_coef,
            )

            """if override:
                outfile = f"shield_ellipses_override_{t}.pdf"
            else:
                outfile = f"shield_ellipses_{t}.pdf"
                
            plot_ellipses_and_hull(mus, covs, stable_set, axes=stable_axes, x_limits=[-1.2, 0.6], y_limits=[-0.07, 0.07], fit_to_limits=True, x_name="car pos", y_name="car vel", sigma_coef=sigma_coef, outfile=outfile)"""

            if override:
                return safe_agent.policy(None, state), True
            else:
                return action, False
        elif method == "posterior_sample_approx":
            M = int(num_samples)
            required = min_samples_to_certify(min_success_prob, confidence)
            if M < required:
                raise ValueError(
                    f"num_samples={M} cannot certify min_success_prob={min_success_prob} "
                    f"at confidence={confidence} even with zero failures "
                    f"(need at least {required})"
                )
            if sample_batch_size <= 0:
                raise ValueError(
                    f"sample_batch_size must be positive, got {sample_batch_size}"
                )

            key, act_key = jr.split(key)
            action = agent.act(act_key, state)
            state = jnp.asarray(state)
            action_batch_template = jnp.asarray(action)

            failures = 0
            for start in range(0, M, sample_batch_size):
                batch = min(sample_batch_size, M - start)
                key, fn_key = jr.split(key)
                transition_fn = self.sample_approx(
                    fn_key, num_samples=batch, jitted=False
                )
                idx = jnp.arange(batch)
                s = jnp.tile(state.reshape(1, -1), (batch, 1))
                a = jnp.tile(action_batch_template.reshape(1, -1), (batch, 1))
                traj = []
                for _ in range(N + 1):
                    x = jnp.concatenate([s, a], axis=-1)
                    s = s + transition_fn(x)[idx, idx]
                    traj.append(s)
                    a = safe_agent.act_dim(s)
                ok = trajectory_success(
                    np.stack(traj, axis=1),
                    safety_constraints,
                    safety_axes,
                    stable_set,
                    stable_axes,
                )
                failures += int(np.sum(~ok))
                if (
                    binomial_lower_bound(M - failures, M, confidence)
                    < min_success_prob
                ):
                    return safe_agent.policy(None, state), True

            return action, False

        else:
            raise NotImplementedError
