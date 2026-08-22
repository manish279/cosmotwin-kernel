"""First response-matrix eta comparison: LambdaCDM vs single-field MSE-EDE.

This is the diagnostic gate from the CosmoTwin research plan:
  If eta_M1 - eta_M0 is informative on the H0 / f_EDE direction,
  the response-matrix program is worth continuing.

Run from repo root:
  python examples/eta_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from background import simulate_background
from integrators import SolverConfig
from interactions import NoInteraction
from observables import default_observable_vector, f_EDE_peak
from plugins import build_plugins, load_yaml_config
from potentials import MSEEDEPotential
from response_matrix import analyze_response, compare_model_families


def run_bg(config_path: Path, solver: SolverConfig):
    cfg = load_yaml_config(config_path)
    pot, inter = build_plugins(cfg)
    return simulate_background(cfg, pot, inter, solver), cfg


def main():
    solver = SolverConfig(rtol=1e-5, atol=1e-8, max_steps=80000)

    bg_lcdm, _ = run_bg(ROOT / "lcdm.yaml", solver)
    bg_mse, cfg_mse = run_bg(ROOT / "default_cosmology.yaml", solver)

    obs_lcdm = default_observable_vector(bg_lcdm)
    obs_mse = default_observable_vector(bg_mse)

    print("=== Observable vectors ===")
    print("LCDM:", obs_lcdm.as_dict())
    print("MSE :", obs_mse.as_dict())
    print(f"f_EDE peak (MSE) = {float(f_EDE_peak(bg_mse)):.4f}")

    # Residual of MSE relative to LCDM (proxy for 'what LCDM fails to explain'
    # when the true universe is MSE-like). In a real analysis residual comes
    # from data - model_LCDM.
    residual = obs_mse.values - obs_lcdm.values
    # Diagonal covariance with 5% relative errors (placeholder).
    cov = jnp.diag((0.05 * jnp.maximum(jnp.abs(obs_lcdm.values), 1e-3)) ** 2)

    # Parameter vector for MSE model: (V0, lambda, A)
    theta0 = jnp.array([
        float(cfg_mse["potential"]["parameters"]["V0"]),
        float(cfg_mse["potential"]["parameters"]["lambda"]),
        float(cfg_mse["potential"]["parameters"]["A"]),
    ])
    theta_names = ("V0", "lambda", "A")

    def observable_fn(theta):
        pot = MSEEDEPotential(
            params={
                "V0": theta[0],
                "lambda": theta[1],
                "A": theta[2],
                "phi_c": float(cfg_mse["potential"]["parameters"].get("phi_c", 0.15)),
                "sigma": float(cfg_mse["potential"]["parameters"].get("sigma", 0.08)),
            }
        )
        bg = simulate_background(cfg_mse, pot, NoInteraction(), solver)
        return default_observable_vector(bg).values

    print("\n=== Response matrix (MSE model) ===")
    result = analyze_response(
        observable_fn=observable_fn,
        theta=theta0,
        theta_names=theta_names,
        obs_names=obs_mse.names,
        residual=residual,
        covariance=cov,
    )
    summary = result.summary()
    print(f"eta = {summary['eta']:.4f}")
    print(f"rank_estimate = {summary['rank_estimate']}")
    print(f"delta_theta = {summary['delta_theta']}")
    print(f"singular_values = {summary['singular_values']}")

    # LCDM has no free EDE params — treat as zero-column response for comparison.
    print("\n=== Model family comparison ===")
    # For LCDM we use a dummy constant observable_fn so J~0 → eta~0.
    def lcdm_fn(theta):
        return obs_lcdm.values

    models = {
        "M0_LCDM": {
            "observable_fn": lcdm_fn,
            "theta": jnp.array([0.0]),
            "theta_names": ("dummy",),
            "obs_names": obs_lcdm.names,
        },
        "M1_MSE": {
            "observable_fn": observable_fn,
            "theta": theta0,
            "theta_names": theta_names,
            "obs_names": obs_mse.names,
        },
    }
    comparison = compare_model_families(models, residual=residual, covariance=cov)
    for name, stats in comparison.items():
        print(f"  {name}: eta={stats['eta']:.4f}, rank={stats['rank_estimate']}")

    eta_m0 = comparison["M0_LCDM"]["eta"]
    eta_m1 = comparison["M1_MSE"]["eta"]
    print(f"\nDelta eta (M1 - M0) = {eta_m1 - eta_m0:.4f}")
    if eta_m1 - eta_m0 > 0.1:
        print("PASS: response matrix is informative on this residual direction.")
    else:
        print("NOTE: small Delta eta — check residual definition / observable set.")


if __name__ == "__main__":
    main()
