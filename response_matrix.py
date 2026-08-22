"""Response-matrix diagnostic for cosmological tensions.

Central scientific object of the CosmoTwin "tensions as eigenmodes" program:

    J_ki = ∂O_k / ∂θ_i

Then covariance-weighted projection, explainability η, and SVD mode structure.

η = ||J̃ Δθ*||² / ||R̃||²

Interpretation:
  η ≈ 0   → model explains almost none of the residual pattern
  η ~ 0.3 → weak but interesting
  η ~ 0.6 → serious
  η > 0.8 → strong (check overfitting / priors)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp

from .constants import EPS


@dataclass(frozen=True)
class ResponseMatrixResult:
    theta_names: tuple[str, ...]
    obs_names: tuple[str, ...]
    J: jax.Array          # (n_obs, n_params)
    residual: jax.Array   # (n_obs,)
    covariance: jax.Array # (n_obs, n_obs)
    delta_theta: jax.Array
    eta: jax.Array
    singular_values: jax.Array
    left_modes: jax.Array   # U
    right_modes: jax.Array  # Vh

    def summary(self) -> dict:
        return {
            "eta": float(self.eta),
            "rank_estimate": int(jnp.sum(self.singular_values > 1e-6 * self.singular_values[0])),
            "delta_theta": {
                name: float(val)
                for name, val in zip(self.theta_names, self.delta_theta)
            },
            "singular_values": [float(s) for s in self.singular_values],
        }


def compute_response_matrix(
    observable_fn: Callable[[jax.Array], jax.Array],
    theta: jax.Array,
) -> jax.Array:
    """J = ∂O/∂θ via forward-mode Jacobian.

    observable_fn(theta) -> O, shape (n_obs,)
    theta shape (n_params,)
    returns J shape (n_obs, n_params)
    """
    return jax.jacobian(observable_fn)(theta)


def weighted_response_matrix(J: jax.Array, covariance: jax.Array) -> jax.Array:
    """J̃ = C^{-1/2} J."""
    # Use Cholesky of covariance: C = L L^T → C^{-1/2} ≈ inv(L)^T in the whitening sense.
    L = jnp.linalg.cholesky(covariance + EPS * jnp.eye(covariance.shape[0]))
    # Solve L X = J  → X = L^{-1} J; then J̃ = X (row-whitened).
    J_tilde = jax.scipy.linalg.solve_triangular(L, J, lower=True)
    return J_tilde


def project_residuals(
    J: jax.Array,
    residual: jax.Array,
    covariance: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Best-fit local displacement Δθ* and reconstructed residual.

    Δθ* = (J̃^T J̃)^{-1} J̃^T R̃
    """
    J_tilde = weighted_response_matrix(J, covariance)
    L = jnp.linalg.cholesky(covariance + EPS * jnp.eye(covariance.shape[0]))
    R_tilde = jax.scipy.linalg.solve_triangular(L, residual, lower=True)

    JTJ = J_tilde.T @ J_tilde
    # Tikhonov stabilisation for rank-deficient cases.
    JTJ = JTJ + 1e-12 * jnp.eye(JTJ.shape[0])
    delta_theta = jnp.linalg.solve(JTJ, J_tilde.T @ R_tilde)
    R_recon_tilde = J_tilde @ delta_theta
    return delta_theta, R_recon_tilde, R_tilde


def explainability_fraction(
    J: jax.Array,
    residual: jax.Array,
    covariance: jax.Array,
) -> jax.Array:
    """η = ||J̃ Δθ*||² / ||R̃||²."""
    _, R_recon_tilde, R_tilde = project_residuals(J, residual, covariance)
    num = jnp.sum(R_recon_tilde ** 2)
    den = jnp.maximum(jnp.sum(R_tilde ** 2), EPS)
    return num / den


def svd_modes(
    J: jax.Array,
    covariance: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """SVD of the whitened response matrix J̃ = U Σ Vh."""
    J_tilde = weighted_response_matrix(J, covariance)
    U, S, Vh = jnp.linalg.svd(J_tilde, full_matrices=False)
    return U, S, Vh


def analyze_response(
    observable_fn: Callable[[jax.Array], jax.Array],
    theta: jax.Array,
    theta_names: Sequence[str],
    obs_names: Sequence[str],
    residual: jax.Array,
    covariance: jax.Array,
) -> ResponseMatrixResult:
    """Full response-matrix analysis for one model."""
    J = compute_response_matrix(observable_fn, theta)
    delta_theta, _, _ = project_residuals(J, residual, covariance)
    eta = explainability_fraction(J, residual, covariance)
    U, S, Vh = svd_modes(J, covariance)
    return ResponseMatrixResult(
        theta_names=tuple(theta_names),
        obs_names=tuple(obs_names),
        J=J,
        residual=residual,
        covariance=covariance,
        delta_theta=delta_theta,
        eta=eta,
        singular_values=S,
        left_modes=U,
        right_modes=Vh,
    )


def compare_model_families(
    models: Mapping[str, dict],
    residual: jax.Array,
    covariance: jax.Array,
) -> dict[str, dict]:
    """Compare several model families via η and rank.

    models[name] = {
        "observable_fn": callable,
        "theta": array,
        "theta_names": sequence,
        "obs_names": sequence,
    }
    """
    results = {}
    for name, spec in models.items():
        res = analyze_response(
            observable_fn=spec["observable_fn"],
            theta=spec["theta"],
            theta_names=spec["theta_names"],
            obs_names=spec["obs_names"],
            residual=residual,
            covariance=covariance,
        )
        results[name] = res.summary()
        results[name]["eta"] = float(res.eta)
    return results
