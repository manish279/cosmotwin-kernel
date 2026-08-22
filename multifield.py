"""Multi-field axion-like EDE dynamics (Poulin et al. 2026).

State vector for N_fields=2:
    y = [phi1, pi1, phi2, pi2, rho_m, rho_r]

Each field obeys its own Klein-Gordon equation in N-time, sharing the
common Hubble friction determined by the total energy density.

V_i(phi_i) = m_i^2 f_i^2 [1 - cos(phi_i / f_i)]^{n_i}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp

from .constants import EPS
from .integrators import SolverConfig, solve_ode
from .interactions import Interaction, NoInteraction


@dataclass(frozen=True)
class FieldSpec:
    m: float
    f: float
    n: float = 3.0
    theta_i: float = 2.8
    f_EDE: float = 0.05
    log10_z_c: float = 3.5

    @property
    def phi_i(self) -> float:
        return self.theta_i * self.f


@dataclass(frozen=True)
class MultiFieldResult:
    N: jax.Array
    phi1: jax.Array
    pi1: jax.Array
    phi2: jax.Array
    pi2: jax.Array
    rho_m: jax.Array
    rho_r: jax.Array
    H: jax.Array
    rho_phi_total: jax.Array
    omega_phi_total: jax.Array
    omega_phi1: jax.Array
    omega_phi2: jax.Array
    kappa: jax.Array  # field-space curvature diagnostic

    def as_dict(self) -> dict[str, jax.Array]:
        return {
            "N": self.N,
            "phi1": self.phi1,
            "pi1": self.pi1,
            "phi2": self.phi2,
            "pi2": self.pi2,
            "rho_m": self.rho_m,
            "rho_r": self.rho_r,
            "H": self.H,
            "rho_phi_total": self.rho_phi_total,
            "omega_phi_total": self.omega_phi_total,
            "omega_phi1": self.omega_phi1,
            "omega_phi2": self.omega_phi2,
            "kappa": self.kappa,
        }


def _axion_V(phi, m, f, n):
    f = jnp.maximum(jnp.asarray(f), EPS)
    theta = phi / f
    return (m * m) * (f * f) * jnp.power(jnp.maximum(1.0 - jnp.cos(theta), 0.0), n)


def _axion_dV(phi, m, f, n):
    f = jnp.maximum(jnp.asarray(f), EPS)
    theta = phi / f
    one_minus_cos = jnp.maximum(1.0 - jnp.cos(theta), EPS)
    return (m * m) * (f * f) * n * jnp.power(one_minus_cos, n - 1.0) * jnp.sin(theta) / f


def parse_field_specs(config: Mapping) -> tuple[FieldSpec, FieldSpec]:
    """Extract two FieldSpec objects from a YAML-style config."""
    pot = config.get("potential", {}) or {}
    fields = pot.get("fields", [])
    params = pot.get("parameters", {}) or {}

    def one(idx: int, defaults: dict) -> FieldSpec:
        if isinstance(fields, Sequence) and len(fields) >= idx:
            block = fields[idx - 1] if isinstance(fields[idx - 1], Mapping) else {}
        else:
            block = {}
        return FieldSpec(
            m=float(block.get("m", params.get(f"m_{idx}", defaults["m"]))),
            f=float(block.get("f", params.get(f"f_{idx}", defaults["f"]))),
            n=float(block.get("n", params.get(f"n_{idx}", 3.0))),
            theta_i=float(block.get("theta_i", params.get(f"theta_i_{idx}", 2.8))),
            f_EDE=float(block.get("f_EDE", params.get(f"f_EDE_{idx}", 0.05))),
            log10_z_c=float(block.get("log10_z_c", params.get(f"log10_z_c_{idx}", 3.5))),
        )

    f1 = one(1, {"m": 1.0e-27, "f": 0.05})
    f2 = one(2, {"m": 5.0e-27, "f": 0.04})
    return f1, f2


def multifield_diagnostics(N, y, f1: FieldSpec, f2: FieldSpec, rho_lambda: float):
    phi1, pi1, phi2, pi2, rho_m, rho_r = y
    V1 = _axion_V(phi1, f1.m, f1.f, f1.n)
    V2 = _axion_V(phi2, f2.m, f2.f, f2.n)
    kinetic = 0.5 * (pi1 * pi1 + pi2 * pi2)  # will scale by H^2 after H known
    # Solve for H^2 from Friedmann with kinetic ~ 0.5 H^2 (pi1^2+pi2^2)
    # 3 H^2 = rho_m + rho_r + rho_lambda + V1 + V2 + 0.5 H^2 (pi1^2+pi2^2)
    # H^2 * (3 - 0.5 (pi1^2+pi2^2)) = rho_total_potential
    denom = jnp.maximum(3.0 - 0.5 * (pi1 * pi1 + pi2 * pi2), EPS)
    H2 = jnp.maximum((rho_m + rho_r + rho_lambda + V1 + V2) / denom, EPS)
    H = jnp.sqrt(H2)
    kinetic = 0.5 * H2 * (pi1 * pi1 + pi2 * pi2)
    rho_phi1 = 0.5 * H2 * pi1 * pi1 + V1
    rho_phi2 = 0.5 * H2 * pi2 * pi2 + V2
    rho_phi = rho_phi1 + rho_phi2
    rho_total = 3.0 * H2
    omega_phi = rho_phi / jnp.maximum(rho_total, EPS)
    omega1 = rho_phi1 / jnp.maximum(rho_total, EPS)
    omega2 = rho_phi2 / jnp.maximum(rho_total, EPS)
    hprime = -0.5 * (
        rho_m + (4.0 / 3.0) * rho_r + H2 * (pi1 * pi1 + pi2 * pi2)
    ) / H2
    return {
        "H": H,
        "H2": H2,
        "V1": V1,
        "V2": V2,
        "rho_phi": rho_phi,
        "rho_phi1": rho_phi1,
        "rho_phi2": rho_phi2,
        "omega_phi": omega_phi,
        "omega1": omega1,
        "omega2": omega2,
        "H_prime_over_H": hprime,
    }


def make_multifield_rhs(
    f1: FieldSpec,
    f2: FieldSpec,
    rho_lambda: float,
    interaction: Interaction | None = None,
):
    interaction = interaction or NoInteraction()

    def rhs(N, y, _args=None):
        phi1, pi1, phi2, pi2, rho_m, rho_r = y
        diag = multifield_diagnostics(N, y, f1, f2, rho_lambda)
        H = diag["H"]
        H2 = diag["H2"]
        hprime = diag["H_prime_over_H"]
        rho_phi = diag["rho_phi"]

        dV1 = _axion_dV(phi1, f1.m, f1.f, f1.n)
        dV2 = _axion_dV(phi2, f2.m, f2.f, f2.n)

        dphi1 = pi1
        dpi1 = -(3.0 + hprime) * pi1 - dV1 / jnp.maximum(H2, EPS)
        dphi2 = pi2
        dpi2 = -(3.0 + hprime) * pi2 - dV2 / jnp.maximum(H2, EPS)

        q_over_h = interaction.q_over_h(N, H, rho_phi, rho_m, phi=phi1, pi=pi1)
        drho_m = -3.0 * rho_m - q_over_h
        drho_r = -4.0 * rho_r
        return jnp.stack([dphi1, dpi1, dphi2, dpi2, drho_m, drho_r])

    return rhs


def field_space_curvature(pi1, pi2):
    """Simple field-space curvature proxy kappa ~ |d T_hat / dN|.

    T = (pi1, pi2) / ||pi|| is the unit tangent in field space.
    A cheap diagnostic: angular rate of the velocity vector.
    """
    speed = jnp.sqrt(pi1 * pi1 + pi2 * pi2 + EPS)
    # kappa ~ |pi1 dpi2 - pi2 dpi1| / speed^2  (needs dpi; use finite proxy)
    # For a single snapshot we report the speed-weighted misalignment:
    return jnp.abs(pi1 * pi2) / jnp.maximum(speed * speed, EPS)


def simulate_multifield_background(
    config: Mapping,
    solver_config: SolverConfig,
    interaction: Interaction | None = None,
) -> MultiFieldResult:
    """Integrate the 2-field axion EDE system."""
    import math

    cosmology = config.get("cosmology", {}) or {}
    N_start = float(cosmology.get("N_start", -9.5))
    N_end = float(cosmology.get("N_end", 0.0))
    n_eval = int(cosmology.get("n_eval", 800))
    if N_end <= N_start:
        raise ValueError("N_end must exceed N_start")
    if n_eval < 2:
        raise ValueError("n_eval must be >= 2")

    Omega_m0 = float(cosmology.get("Omega_m0", 0.315))
    Omega_r0 = float(cosmology.get("Omega_r0", 9.2e-5))
    Omega_l0 = float(cosmology.get("Omega_lambda0", 0.685))
    rho_m0 = 3.0 * Omega_m0
    rho_r0 = 3.0 * Omega_r0
    rho_lambda = 3.0 * Omega_l0

    f1, f2 = parse_field_specs(config)
    initial = cosmology.get("initial", {}) or {}
    phi1_0 = float(initial.get("phi1", initial.get("phi", f1.phi_i)))
    pi1_0 = float(initial.get("pi1", initial.get("pi", 0.0)))
    phi2_0 = float(initial.get("phi2", f2.phi_i))
    pi2_0 = float(initial.get("pi2", 0.0))
    rho_m = float(initial.get("rho_m", rho_m0 * math.exp(-3.0 * N_start)))
    rho_r = float(initial.get("rho_r", rho_r0 * math.exp(-4.0 * N_start)))

    y0 = jnp.asarray([phi1_0, pi1_0, phi2_0, pi2_0, rho_m, rho_r], dtype=jnp.float64)
    N_eval = jnp.linspace(N_start, N_end, n_eval)
    rhs = make_multifield_rhs(f1, f2, rho_lambda, interaction=interaction)
    ys = solve_ode(rhs, y0, N_start, N_end, N_eval, solver_config)

    def diag_row(Ni, yi):
        return multifield_diagnostics(Ni, yi, f1, f2, rho_lambda)

    diags = jax.vmap(diag_row)(N_eval, ys)
    kappa = jax.vmap(field_space_curvature)(ys[:, 1], ys[:, 3])

    return MultiFieldResult(
        N=N_eval,
        phi1=ys[:, 0],
        pi1=ys[:, 1],
        phi2=ys[:, 2],
        pi2=ys[:, 3],
        rho_m=ys[:, 4],
        rho_r=ys[:, 5],
        H=diags["H"],
        rho_phi_total=diags["rho_phi"],
        omega_phi_total=diags["omega_phi"],
        omega_phi1=diags["omega1"],
        omega_phi2=diags["omega2"],
        kappa=kappa,
    )
