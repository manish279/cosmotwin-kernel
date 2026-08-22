"""Pytest-free smoke runner for CosmoTwin CI.

The flat package-dir layout confuses pytest collection of the root __init__.
This script validates the critical paths without pytest.

  python tests/run_smoke.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from cosmotwin.background import simulate_background
from cosmotwin.integrators import SolverConfig
from cosmotwin.interactions import NoInteraction, BetaHDEInteraction
from cosmotwin.kernel import CosmoTwinKernel
from cosmotwin.multifield import simulate_multifield_background
from cosmotwin.observables import default_observable_vector, f_EDE_peak
from cosmotwin.plugins import build_plugins, load_yaml_config
from cosmotwin.potentials import AxionLikeEDEPotential, MSEEDEPotential
from cosmotwin.perturbations import simulate_perturbations
from cosmotwin.response_matrix import explainability_fraction

ROOT = Path(__file__).resolve().parents[1]


def check(name: str, cond: bool, detail: str = ""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        raise SystemExit(1)


def main():
    solver = SolverConfig(rtol=1e-5, atol=1e-8, max_steps=50000)

    # 1. LCDM limit
    lcdm = load_yaml_config(ROOT / "lcdm.yaml")
    pot, inter = build_plugins(lcdm)
    bg = simulate_background(lcdm, pot, inter, solver)
    check("LCDM omega_phi small", float(jnp.max(bg.omega_phi)) < 0.05, f"max={float(jnp.max(bg.omega_phi)):.4e}")

    # 2. MSE runs
    mse = load_yaml_config(ROOT / "default_cosmology.yaml")
    pot, inter = build_plugins(mse)
    bg = simulate_background(mse, pot, inter, solver)
    peak = float(f_EDE_peak(bg))
    check("MSE f_EDE peak finite", math.isfinite(peak) and peak >= 0.0, f"peak={peak:.4f}")

    # 3. Growth
    pert = simulate_perturbations(mse, bg, solver)
    f0 = float(pert.growth_rate[-1])
    check("Growth rate in range", 0.1 < f0 < 1.5, f"f0={f0:.4f}")

    # 4. IDE sign
    q = float(BetaHDEInteraction(params={"beta": 0.05}).q(0.0, jnp.array(1.0), jnp.array(2.0), jnp.array(3.0)))
    check("IDE positive Q for positive beta", q > 0.0, f"Q={q}")

    # 5. jax.grad through background ODE — THE critical test
    def loss(v0):
        pot = MSEEDEPotential(
            params={"V0": v0, "lambda": 8.0, "A": 0.15, "phi_c": 0.15, "sigma": 0.08}
        )
        bg = simulate_background(mse, pot, NoInteraction(), solver)
        return jnp.max(bg.omega_phi)

    g = jax.grad(loss)(jnp.array(3.0e8))
    check("jax.grad through background ODE is finite", bool(jnp.isfinite(g)), f"grad={float(g):.4e}")

    # 6. Response matrix smoke
    obs = default_observable_vector(bg)
    eta = explainability_fraction(
        J=jnp.eye(obs.values.shape[0], 2),
        residual=obs.values * 0.0,
        covariance=jnp.eye(obs.values.shape[0]),
    )
    check("eta >= 0", float(eta) >= 0.0, f"eta={float(eta):.4f}")

    # 7. Multifield
    cfg2 = load_yaml_config(ROOT / "two_field_ede.yaml")
    mf = simulate_multifield_background(cfg2, solver)
    check("multifield runs", math.isfinite(float(mf.omega_phi_total[-1])), f"peak={float(jnp.max(mf.omega_phi_total)):.4e}")

    # 8. Axion potential at theta=0
    pot_ax = AxionLikeEDEPotential(params={"m": 1.0, "f": 0.05, "n": 3.0})
    check("axion V(0) ~ 0", abs(float(pot_ax.value(0.0))) < 1e-12)

    # 9. Ensemble smoke
    out = CosmoTwinKernel(mse).run_ensemble(n_samples=2, seed=0)
    check("ensemble length 2", len(out) == 2)

    print("\nAll smoke checks passed.")


if __name__ == "__main__":
    main()
