"""One-dimensional tail checks of the Gaussian shield against samples."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import norm

from diagnostics.tables import binomial_upper_bound, format_float, format_table

Z_VALUES = (1.64, 2.33, 2.58, 3.09, 3.82)
MIN_VARIANCE = 1e-24


def constraint_halfspaces(region, axes, n_state, name):
    """Finite halfspaces of a box or convex hull, as (label, normal) in full state."""
    axes = np.asarray(axes, dtype=int)
    if isinstance(region, np.ndarray):
        if region.shape != (len(axes), 2):
            raise ValueError(
                f"{name} has shape {region.shape}, expected {(len(axes), 2)}"
            )
        halfspaces = []
        for i, axis in enumerate(axes):
            lo, hi = float(region[i, 0]), float(region[i, 1])
            if np.isfinite(hi):
                normal = np.zeros(n_state)
                normal[axis] = 1.0
                halfspaces.append((f"{name} axis {axis} <= {hi:g}", normal))
            if np.isfinite(lo):
                normal = np.zeros(n_state)
                normal[axis] = -1.0
                halfspaces.append((f"{name} axis {axis} >= {lo:g}", normal))
        return halfspaces
    if isinstance(region, ConvexHull):
        halfspaces = []
        for i, equation in enumerate(region.equations):
            normal = np.zeros(n_state)
            normal[axes] = equation[:-1]
            halfspaces.append((f"{name} facet {i}", normal))
        return halfspaces
    raise TypeError(
        f"Expected a numpy.ndarray or scipy.spatial.ConvexHull, got {type(region)}"
    )


def projection_specs(
    n_steps, n_state, safety_constraints, safety_axes, stable_set, stable_axes
):
    """Each safety halfspace at every step, and each stable-set halfspace at the last step."""
    unknown = set(safety_constraints) - {"obstacles", "boundaries"}
    if unknown:
        raise NotImplementedError(
            f"Unexpected safety constraint types: {sorted(unknown)}"
        )
    specs = []
    for kind, regions in safety_constraints.items():
        for i, region in enumerate(regions):
            for label, normal in constraint_halfspaces(
                region, safety_axes, n_state, f"{kind}[{i}]"
            ):
                for step in range(n_steps):
                    specs.append((step, label, normal))
    for label, normal in constraint_halfspaces(
        stable_set, stable_axes, n_state, "stable"
    ):
        specs.append((n_steps - 1, label, normal))
    return specs


def projected_tail_rows(
    mus,
    covs,
    samples,
    safety_constraints,
    safety_axes,
    stable_set,
    stable_axes,
    confidence=0.95,
):
    """
    Worst empirical rate of a·x > a·μ + z√(a·Σa) over constraint normals.

    `samples` maps a mode name to trajectories of shape (M, T, n). T matches `mus`.
    """
    mus = np.asarray(mus, dtype=float)
    covs = np.asarray(covs, dtype=float)
    n_steps, n_state = mus.shape
    specs = projection_specs(
        n_steps,
        n_state,
        safety_constraints,
        safety_axes,
        stable_set,
        stable_axes,
    )
    rows = []
    for mode, trajectories in samples.items():
        trajectories = np.asarray(trajectories, dtype=float)
        if trajectories.shape[1:] != mus.shape:
            raise ValueError(
                f"{mode} trajectories have shape {trajectories.shape}, "
                f"expected (M, {n_steps}, {n_state})"
            )
        residuals = []
        for step, label, normal in specs:
            variance = float(normal @ covs[step] @ normal)
            if not np.isfinite(variance) or variance <= MIN_VARIANCE:
                continue
            scale = np.sqrt(variance)
            residual = (trajectories[:, step, :] @ normal - mus[step] @ normal) / scale
            residuals.append((step, label, residual))
        n_samples = trajectories.shape[0]
        for z in Z_VALUES:
            worst = None
            for step, label, residual in residuals:
                exceedances = int(np.sum(residual > z))
                rate = exceedances / n_samples
                if worst is None or rate > worst["rate"]:
                    worst = {
                        "step": step,
                        "constraint": label,
                        "exceedances": exceedances,
                        "rate": rate,
                    }
            if worst is None:
                continue
            rows.append(
                {
                    "sampling": mode,
                    "z": z,
                    "nominal": float(norm.sf(z)),
                    "worst_rate": worst["rate"],
                    "upper_bound": binomial_upper_bound(
                        worst["exceedances"], n_samples, confidence
                    ),
                    "step": worst["step"],
                    "constraint": worst["constraint"],
                }
            )
    return rows


def render_tail_table(rows, output="md"):
    """Format projected-tail rows as Markdown or LaTeX."""
    headers = [
        "sampling",
        "z",
        "nominal",
        "worst rate",
        "upper bound",
        "step",
        "constraint",
    ]
    body = [
        [
            row["sampling"],
            f"{row['z']:.2f}",
            format_float(row["nominal"]),
            format_float(row["worst_rate"]),
            format_float(row["upper_bound"]),
            row["step"],
            row["constraint"],
        ]
        for row in rows
    ]
    return format_table(headers, body, output)
