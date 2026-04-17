"""Linear CDM perturbation growth with Q-drag back-reaction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import jax
import jax.numpy as jnp

from .background import BackgroundResult
from .constants import EPS
from .integrators import SolverConfig, solve_ode


@dataclass(frozen=True)
class PerturbationResult:
    N: jax.Array
    delta_cdm: jax.Array
    delta_prime: jax.Array
    growth_rate: jax.Array
    drag_rate: jax.Array

    def as_dict(self) -> dict[str, jax.Array]:
        return {
            "N": self.N,
            "delta_cdm": self.delta_cdm,
            "delta_prime": self.delta_prime,
            "growth_rate": self.growth_rate,
            "drag_rate": self.drag_rate,
        }


def _interp(N, grid, values):
    return jnp.interp(N, grid, values)


def make_growth_rhs(background: BackgroundResult, perturbation_config: Mapping):
    """Return manuscript growth RHS with phenomenological Q-drag terms."""

    drag_strength = float(perturbation_config.get("drag_backreaction", 1.0))
    effective_gravity = float(perturbation_config.get("effective_gravity", 1.0))

    def rhs(N, y, _args=None):
        D, F = y
        H = _interp(N, background.N, background.H)
        rho_m = _interp(N, background.N, background.rho_m)
        omega_phi = _interp(N, background.N, background.omega_phi)
        hprime = _interp(N, background.N, background.H_prime_over_H)
        q = _interp(N, background.N, background.q)
        gamma_q = drag_strength * q / jnp.maximum(H * rho_m, EPS)
        friction = 3.0 + hprime + gamma_q
        source = 1.5 * effective_gravity * (1.0 - omega_phi)
        return jnp.asarray([F, -friction * F + source * D])

    return rhs


def simulate_perturbations(
    config: Mapping,
    background: BackgroundResult,
    solver_config: SolverConfig,
) -> PerturbationResult:
    """Integrate linear CDM perturbation growth over the background grid."""

    perturb = config.get("perturbations", {})
    N_start = float(perturb.get("N_start", float(background.N[0])))
    N_end = float(perturb.get("N_end", float(background.N[-1])))
    n_eval = int(perturb.get("n_eval", int(background.N.shape[0])))
    if N_end <= N_start:
        raise ValueError("perturbations.N_end must be larger than perturbations.N_start.")
    if n_eval < 2:
        raise ValueError("perturbations.n_eval must be at least 2.")
    D0 = float(perturb.get("delta_initial", jnp.exp(N_start)))
    F0 = float(perturb.get("delta_prime_initial", D0))
    N_eval = jnp.linspace(N_start, N_end, n_eval)
    rhs = make_growth_rhs(background, perturb)
    ys = solve_ode(rhs, jnp.asarray([D0, F0]), N_start, N_end, N_eval, solver_config)
    drag = jnp.interp(N_eval, background.N, background.q) / jnp.maximum(
        jnp.interp(N_eval, background.N, background.H)
        * jnp.interp(N_eval, background.N, background.rho_m),
        EPS,
    )
    growth_rate = ys[:, 1] / jnp.maximum(jnp.abs(ys[:, 0]), EPS)
    return PerturbationResult(
        N=N_eval,
        delta_cdm=ys[:, 0],
        delta_prime=ys[:, 1],
        growth_rate=growth_rate,
        drag_rate=drag,
    )
