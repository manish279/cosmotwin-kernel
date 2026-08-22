"""Stable, differentiable observable contract for CosmoTwin.

Provides the common interface used by Fisher, likelihood, and the
response-matrix diagnostic:

    H(z), D_A(z), f_EDE(z), Omega_phi(z), w_phi(z), f(z), fsigma8, S8, ...

All functions are pure jnp / jax-compatible when given BackgroundResult
and PerturbationResult arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import jax
import jax.numpy as jnp

from .background import BackgroundResult
from .constants import EPS
from .perturbations import PerturbationResult


@dataclass(frozen=True)
class ObservableVector:
    """Compressed observable bundle used by response_matrix and likelihood."""

    names: tuple[str, ...]
    values: jax.Array  # shape (n_obs,)

    def as_dict(self) -> dict[str, float]:
        return {name: float(val) for name, val in zip(self.names, self.values)}


def _interp(N_query, N_grid, values):
    return jnp.interp(N_query, N_grid, values)


def redshift_from_N(N):
    """z = e^{-N} - 1."""
    return jnp.exp(-N) - 1.0


def N_from_redshift(z):
    """N = ln(a) = -ln(1+z)."""
    return -jnp.log(1.0 + z)


def H_of_z(background: BackgroundResult, z):
    """Hubble parameter H(z) interpolated from background."""
    N = N_from_redshift(jnp.asarray(z))
    return _interp(N, background.N, background.H)


def omega_phi_of_z(background: BackgroundResult, z):
    N = N_from_redshift(jnp.asarray(z))
    return _interp(N, background.N, background.omega_phi)


def w_phi_of_z(background: BackgroundResult, z):
    """Equation-of-state of the scalar sector."""
    N = N_from_redshift(jnp.asarray(z))
    rho = _interp(N, background.N, background.rho_phi)
    p = _interp(N, background.N, background.pressure_phi)
    return p / jnp.maximum(rho, EPS)


def f_EDE_peak(background: BackgroundResult) -> jax.Array:
    """Maximum fractional energy density in the scalar sector (f_EDE proxy)."""
    return jnp.max(background.omega_phi)


def f_EDE_at_equality_proxy(background: BackgroundResult) -> jax.Array:
    """omega_phi near matter-radiation equality (N ~ ln(1/3400) ≈ -8.13)."""
    N_eq = -jnp.log(3400.0)
    return _interp(N_eq, background.N, background.omega_phi)


def growth_rate_f(perturbations: PerturbationResult, z=0.0):
    """Linear growth rate f = dlnD / dln a at redshift z."""
    N = N_from_redshift(jnp.asarray(z))
    return _interp(N, perturbations.N, perturbations.growth_rate)


def comoving_distance_chi(background: BackgroundResult, z, n_steps: int = 256):
    """Comoving distance chi(z) via static-length lax.scan RK4 (grad-safe).

    Uses a fixed number of steps so the shape never depends on a tracer.
    """
    a_obs = 1.0 / (1.0 + jnp.asarray(z))
    a_grid = jnp.linspace(a_obs, 1.0, n_steps)
    da = a_grid[1] - a_grid[0]

    def Hubble_a(a):
        N = jnp.log(jnp.maximum(a, EPS))
        return _interp(N, background.N, background.H)

    def integrand(a):
        return 1.0 / (jnp.maximum(a * a * Hubble_a(a), EPS))

    def step(carry, a):
        k1 = integrand(a)
        k2 = integrand(a + 0.5 * da)
        k3 = integrand(a + 0.5 * da)
        k4 = integrand(a + da)
        return carry + (da / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None

    chi, _ = jax.lax.scan(step, 0.0, a_grid[:-1])
    return chi


def angular_diameter_distance(background: BackgroundResult, z, n_steps: int = 256):
    """D_A(z) = chi(z) / (1+z) in units where c/H0 is absorbed into H."""
    chi = comoving_distance_chi(background, z, n_steps=n_steps)
    return chi / (1.0 + jnp.asarray(z))


def S8_proxy(
    background: BackgroundResult,
    perturbations: PerturbationResult,
    sigma8_lcdm: float = 0.81,
) -> jax.Array:
    """Rough S8 proxy using growth suppression relative to a reference σ8.

    S8 ≈ σ8 * (Ω_m / 0.3)^0.5. Here we rescale the reference σ8 by the
    ratio of growth rates at z=0 versus a pure ΛCDM expectation (~0.5).
    This is a diagnostic, not a replacement for a full Boltzmann σ8.
    """
    f0 = growth_rate_f(perturbations, z=0.0)
    omega_m0 = background.omega_m[-1]
    # Approximate growth factor ratio via f; calibrate against validation suite.
    growth_ratio = f0 / 0.5
    sigma8 = sigma8_lcdm * growth_ratio
    return sigma8 * jnp.sqrt(jnp.maximum(omega_m0, EPS) / 0.3)


def default_observable_vector(
    background: BackgroundResult,
    perturbations: PerturbationResult | None = None,
    z_bao: tuple[float, ...] = (0.38, 0.51, 0.61, 1.48),
) -> ObservableVector:
    """Build a standard compressed observable vector for response-matrix work."""

    names: list[str] = []
    values: list[jax.Array] = []

    # EDE peak and equality proxy
    names.append("f_EDE_peak")
    values.append(f_EDE_peak(background))
    names.append("f_EDE_eq")
    values.append(f_EDE_at_equality_proxy(background))

    # Late-time expansion
    names.append("H0_proxy")
    values.append(background.H[-1])
    names.append("Omega_m0")
    values.append(background.omega_m[-1])
    names.append("w_phi0")
    values.append(w_phi_of_z(background, 0.0))

    # BAO-like distance ratios (chi(z) proxies)
    for z in z_bao:
        names.append(f"chi_z{z}")
        values.append(comoving_distance_chi(background, z))

    if perturbations is not None:
        names.append("f_z0")
        values.append(growth_rate_f(perturbations, 0.0))
        names.append("S8_proxy")
        values.append(S8_proxy(background, perturbations))

    return ObservableVector(
        names=tuple(names),
        values=jnp.stack(values),
    )
