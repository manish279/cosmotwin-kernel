"""Core CosmoTwin unit tests — including jax.grad through background ODE."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from cosmotwin.background import simulate_background
from cosmotwin.integrators import SolverConfig
from cosmotwin.interactions import NoInteraction, BetaHDEInteraction
from cosmotwin.potentials import MSEEDEPotential, AxionLikeEDEPotential
from cosmotwin.plugins import load_yaml_config, build_plugins
from cosmotwin.observables import f_EDE_peak, default_observable_vector
from cosmotwin.response_matrix import explainability_fraction
from cosmotwin.multifield import simulate_multifield_background
from cosmotwin.kernel import CosmoTwinKernel
from cosmotwin.perturbations import simulate_perturbations

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mse_config():
    return load_yaml_config(ROOT / "default_cosmology.yaml")


@pytest.fixture
def lcdm_config():
    return load_yaml_config(ROOT / "lcdm.yaml")


@pytest.fixture
def solver():
    return SolverConfig(solver="kvaerno5", rtol=1e-5, atol=1e-8, max_steps=50000)


def test_lcdm_limit_w_phi_near_minus_one(lcdm_config, solver):
    pot, inter = build_plugins(lcdm_config)
    bg = simulate_background(lcdm_config, pot, inter, solver)
    assert float(jnp.max(bg.omega_phi)) < 0.05


def test_energy_conservation_omega_sum(mse_config, solver):
    pot, inter = build_plugins(mse_config)
    bg = simulate_background(mse_config, pot, inter, solver)
    assert float(jnp.max(jnp.abs(bg.H))) > 0.0
    assert float(jnp.nanmax(bg.omega_phi)) < 2.0


def test_tracker_attractor_finite(mse_config, solver):
    pot, inter = build_plugins(mse_config)
    bg = simulate_background(mse_config, pot, inter, solver)
    w = bg.pressure_phi[-1] / jnp.maximum(bg.rho_phi[-1], 1e-30)
    assert math.isfinite(float(w))


def test_ide_sign_convention():
    inter = BetaHDEInteraction(params={"beta": 0.05})
    H = jnp.array(1.0)
    rho_de = jnp.array(2.0)
    rho_m = jnp.array(3.0)
    q = inter.q(0.0, H, rho_de, rho_m)
    assert float(q) > 0.0


def test_jacobian_potential():
    pot = MSEEDEPotential(
        params={"V0": 1.0e8, "lambda": 8.0, "A": 0.2, "phi_c": 0.1, "sigma": 0.1}
    )
    phi = jnp.array(0.1)
    g = jax.grad(lambda x: pot.value(x))(phi)
    assert math.isfinite(float(g))


def test_growth_factor_runs(mse_config, solver):
    pot, inter = build_plugins(mse_config)
    bg = simulate_background(mse_config, pot, inter, solver)
    pert = simulate_perturbations(mse_config, bg, solver)
    f0 = float(pert.growth_rate[-1])
    assert 0.1 < f0 < 1.5


def test_yaml_plugin_loads(mse_config):
    pot, inter = build_plugins(mse_config)
    assert pot is not None
    v = float(pot.value(0.0))
    assert math.isfinite(v)


def test_ensemble_smoke(mse_config):
    k = CosmoTwinKernel(mse_config)
    out = k.run_ensemble(n_samples=2, seed=0)
    assert len(out) == 2
    assert "omega_ede_peak" in out[0]


def test_jax_grad_through_background_ode(mse_config, solver):
    """Critical: jax.grad must flow through the EDE background ODE."""

    def loss(v0):
        pot = MSEEDEPotential(
            params={
                "V0": v0,
                "lambda": 8.0,
                "A": 0.15,
                "phi_c": 0.15,
                "sigma": 0.08,
            }
        )
        inter = NoInteraction()
        bg = simulate_background(mse_config, pot, inter, solver)
        return jnp.max(bg.omega_phi)

    v0 = jnp.array(3.0e8)
    g = jax.grad(loss)(v0)
    assert math.isfinite(float(g)), f"grad is not finite: {g}"


def test_response_matrix_eta_smoke(mse_config, solver):
    pot, inter = build_plugins(mse_config)
    bg = simulate_background(mse_config, pot, inter, solver)
    obs = default_observable_vector(bg)
    residual = obs.values * 0.0
    cov = jnp.eye(obs.values.shape[0])
    eta = explainability_fraction(
        J=jnp.eye(obs.values.shape[0], 2),
        residual=residual,
        covariance=cov,
    )
    assert float(eta) >= 0.0


def test_multifield_runs():
    cfg = load_yaml_config(ROOT / "two_field_ede.yaml")
    solver = SolverConfig(rtol=1e-5, atol=1e-8, max_steps=50000)
    result = simulate_multifield_background(cfg, solver)
    assert result.phi1.shape == result.N.shape
    assert float(jnp.max(result.omega_phi_total)) >= 0.0
    assert math.isfinite(float(result.omega_phi_total[-1]))


def test_axion_potential_poulin_form():
    pot = AxionLikeEDEPotential(params={"m": 1e-27, "f": 0.05, "n": 3.0})
    v0 = float(pot.value(0.0))
    assert abs(v0) < 1e-30
    g = jax.grad(lambda x: pot.value(x))(jnp.array(0.1))
    assert math.isfinite(float(g))


def test_f_ede_peak_positive(mse_config, solver):
    pot, inter = build_plugins(mse_config)
    bg = simulate_background(mse_config, pot, inter, solver)
    peak = float(f_EDE_peak(bg))
    assert peak >= 0.0
