"""Background FRW + scalar-field dynamics in N = ln(a).

Hardened for jax.grad / jax.jacobian:
- All Python control flow and float() extraction stay outside traced paths.
- RHS and diagnostics are pure jnp (no Python if/max on tracers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import jax
import jax.numpy as jnp

from .constants import EPS
from .integrators import SolverConfig, solve_ode
from .interactions import Interaction
from .potentials import Potential


@dataclass(frozen=True)
class BackgroundResult:
    N: jax.Array
    phi: jax.Array
    pi: jax.Array
    rho_m: jax.Array
    rho_r: jax.Array
    H: jax.Array
    H_prime_over_H: jax.Array
    rho_phi: jax.Array
    pressure_phi: jax.Array
    omega_phi: jax.Array
    omega_m: jax.Array
    omega_r: jax.Array
    q: jax.Array

    def as_dict(self) -> dict[str, jax.Array]:
        return {
            "N": self.N,
            "phi": self.phi,
            "pi": self.pi,
            "rho_m": self.rho_m,
            "rho_r": self.rho_r,
            "H": self.H,
            "H_prime_over_H": self.H_prime_over_H,
            "rho_phi": self.rho_phi,
            "pressure_phi": self.pressure_phi,
            "omega_phi": self.omega_phi,
            "omega_m": self.omega_m,
            "omega_r": self.omega_r,
            "q": self.q,
        }


def density_config(cosmology: Mapping) -> tuple[float, float, float]:
    """Return present-day densities in reduced Planck units with H0=1.

    Pure Python / static extraction — never call this inside a jax-transformed
    function on traced values.
    """

    if "rho_m0" in cosmology:
        rho_m0 = float(cosmology["rho_m0"])
    else:
        rho_m0 = 3.0 * float(cosmology.get("Omega_m0", 0.315))
    if "rho_r0" in cosmology:
        rho_r0 = float(cosmology["rho_r0"])
    else:
        rho_r0 = 3.0 * float(cosmology.get("Omega_r0", 9.2e-5))
    if "rho_lambda" in cosmology:
        rho_lambda = float(cosmology["rho_lambda"])
    else:
        rho_lambda = 3.0 * float(cosmology.get("Omega_lambda0", 0.685))
    return rho_m0, rho_r0, rho_lambda


def initial_background_state(cosmology: Mapping):
    """Build initial [phi, dphi/dN, rho_m, rho_r] at N_start.

    All arithmetic that could involve arrays is done with pure Python floats
    so that the returned array is a static initial condition for Diffrax.
    """

    N_start = float(cosmology.get("N_start", -9.5))
    rho_m0, rho_r0, _ = density_config(cosmology)
    initial = cosmology.get("initial", {}) or {}
    phi0 = float(initial.get("phi", 0.0))
    pi0 = float(initial.get("pi", 1.0e-6))
    # Use Python math for the default scaling so float() never wraps a tracer.
    import math

    rho_m_default = rho_m0 * math.exp(-3.0 * N_start)
    rho_r_default = rho_r0 * math.exp(-4.0 * N_start)
    rho_m = float(initial.get("rho_m", rho_m_default))
    rho_r = float(initial.get("rho_r", rho_r_default))
    return jnp.asarray([phi0, pi0, rho_m, rho_r], dtype=jnp.float64)


def background_diagnostics(
    N,
    y,
    potential: Potential,
    interaction: Interaction,
    rho_lambda: float,
) -> dict[str, jax.Array]:
    """Compute derived FRW quantities for a single background state.

    Pure jnp — safe under jax.grad / vmap / jit.
    """

    phi, pi, rho_m, rho_r = y
    V = potential.value(phi, N=N)
    # Guard kinetic contribution so H^2 stays positive under large |pi|.
    denominator = jnp.maximum(3.0 - 0.5 * pi * pi, EPS)
    H2 = jnp.maximum((rho_m + rho_r + rho_lambda + V) / denominator, EPS)
    H = jnp.sqrt(H2)
    kinetic = 0.5 * H2 * pi * pi
    rho_phi = kinetic + V
    pressure_phi = kinetic - V
    rho_total = 3.0 * H2
    omega_phi = rho_phi / jnp.maximum(rho_total, EPS)
    omega_m = rho_m / jnp.maximum(rho_total, EPS)
    omega_r = rho_r / jnp.maximum(rho_total, EPS)
    hprime_over_h = -0.5 * (rho_m + (4.0 / 3.0) * rho_r + H2 * pi * pi) / H2
    q = interaction.q(N, H, rho_phi, rho_m, phi=phi, pi=pi)
    return {
        "H": H,
        "H2": H2,
        "kinetic": kinetic,
        "rho_phi": rho_phi,
        "pressure_phi": pressure_phi,
        "omega_phi": omega_phi,
        "omega_m": omega_m,
        "omega_r": omega_r,
        "H_prime_over_H": hprime_over_h,
        "q": q,
    }


def make_background_rhs(
    potential: Potential,
    interaction: Interaction,
    rho_lambda: float,
    scalar_drag_eps: float = 1.0e-8,
    scalar_drag_cap: float = 1.0e4,
):
    """Return RHS y' = f(N, y) for scalar-field + CDM + radiation.

    Fully jnp / jax.lax compatible. No Python conditionals on tracers.
    """

    def rhs(N, y, _args=None):
        phi, pi, rho_m, rho_r = y
        diag = background_diagnostics(N, y, potential, interaction, rho_lambda)
        H = diag["H"]
        H2 = diag["H2"]
        rho_phi = diag["rho_phi"]
        hprime_over_h = diag["H_prime_over_H"]
        q = diag["q"]
        dV_dphi = potential.gradient(phi, N=N)

        # Avoid division by zero in the optional scalar back-reaction term.
        # signed_pi is always >= scalar_drag_eps in magnitude.
        abs_pi = jnp.maximum(jnp.abs(pi), scalar_drag_eps)
        signed_pi = jnp.where(pi >= 0.0, abs_pi, -abs_pi)
        scalar_source_raw = q / (jnp.maximum(H * H * H, EPS) * signed_pi)
        scalar_source = jnp.clip(scalar_source_raw, -scalar_drag_cap, scalar_drag_cap)

        dphi_dN = pi
        dpi_dN = (
            -(3.0 + hprime_over_h) * pi
            - dV_dphi / jnp.maximum(H2, EPS)
            + scalar_source
        )
        drho_m_dN = -3.0 * rho_m - interaction.q_over_h(
            N, H, rho_phi, rho_m, phi=phi, pi=pi
        )
        drho_r_dN = -4.0 * rho_r
        return jnp.stack([dphi_dN, dpi_dN, drho_m_dN, drho_r_dN])

    return rhs


def simulate_background(
    config: Mapping,
    potential: Potential,
    interaction: Interaction,
    solver_config: SolverConfig,
) -> BackgroundResult:
    """Integrate the background system across N = ln(a).

    Config extraction is pure Python (static). The ODE path is fully
    differentiable with respect to potential / interaction parameters that
    enter through pure jnp functions.
    """

    cosmology = config.get("cosmology", {}) or {}
    N_start = float(cosmology.get("N_start", -9.5))
    N_end = float(cosmology.get("N_end", 0.0))
    n_eval = int(cosmology.get("n_eval", 800))
    if N_end <= N_start:
        raise ValueError("cosmology.N_end must be larger than cosmology.N_start.")
    if n_eval < 2:
        raise ValueError("cosmology.n_eval must be at least 2.")

    _, _, rho_lambda = density_config(cosmology)
    y0 = initial_background_state(cosmology)
    # Static-length evaluation grid — no tracer-dependent shape.
    N_eval = jnp.linspace(N_start, N_end, n_eval)

    rhs = make_background_rhs(
        potential,
        interaction,
        rho_lambda=rho_lambda,
        scalar_drag_eps=float(cosmology.get("scalar_drag_eps", 1.0e-8)),
        scalar_drag_cap=float(cosmology.get("scalar_drag_cap", 1.0e4)),
    )
    ys = solve_ode(rhs, y0, N_start, N_end, N_eval, solver_config)

    diagnostics = jax.vmap(
        lambda Ni, yi: background_diagnostics(
            Ni, yi, potential, interaction, rho_lambda
        )
    )(N_eval, ys)

    return BackgroundResult(
        N=N_eval,
        phi=ys[:, 0],
        pi=ys[:, 1],
        rho_m=ys[:, 2],
        rho_r=ys[:, 3],
        H=diagnostics["H"],
        H_prime_over_H=diagnostics["H_prime_over_H"],
        rho_phi=diagnostics["rho_phi"],
        pressure_phi=diagnostics["pressure_phi"],
        omega_phi=diagnostics["omega_phi"],
        omega_m=diagnostics["omega_m"],
        omega_r=diagnostics["omega_r"],
        q=diagnostics["q"],
    )
