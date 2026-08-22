"""η comparison with real Planck / DESI / SH0ES compressed residuals.

M0 = ΛCDM (A=0)
M1 = single-field MSE-EDE

Residual R = data - model_prediction from likelihood.predict_tension_vector.

Run:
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

from cosmotwin.background import simulate_background
from cosmotwin.data_vectors import h0_tension_sigma, tension_data_vector
from cosmotwin.integrators import SolverConfig
from cosmotwin.interactions import NoInteraction
from cosmotwin.likelihood import (
    evaluate_compressed_likelihood,
    residual_for_response_matrix,
)
from cosmotwin.plugins import build_plugins, load_yaml_config
from cosmotwin.potentials import MSEEDEPotential
from cosmotwin.perturbations import simulate_perturbations
from cosmotwin.response_matrix import analyze_response, compare_model_families


def run_model(config_path: Path, solver: SolverConfig):
    cfg = load_yaml_config(config_path)
    pot, inter = build_plugins(cfg)
    bg = simulate_background(cfg, pot, inter, solver)
    pert = simulate_perturbations(cfg, bg, solver)
    return bg, pert, cfg


def main():
    solver = SolverConfig(rtol=1e-5, atol=1e-8, max_steps=80000)
    data = tension_data_vector()

    print("=== Compressed data vector ===")
    print("Source:", data.source)
    for n, v, s in zip(data.names, data.values, data.sigma):
        print(f"  {n:12s} = {float(v):8.4f} ± {float(s):.4f}")
    print(f"Planck vs SH0ES tension ≈ {h0_tension_sigma():.2f} σ")

    bg0, pert0, _ = run_model(ROOT / "lcdm.yaml", solver)
    bg1, pert1, cfg1 = run_model(ROOT / "default_cosmology.yaml", solver)

    like0 = evaluate_compressed_likelihood(bg0, pert0)
    like1 = evaluate_compressed_likelihood(bg1, pert1)
    print("\n=== Compressed χ² ===")
    print(f"  M0 ΛCDM  χ² = {float(like0.chi2):.3f}")
    print(f"  M1 MSE    χ² = {float(like1.chi2):.3f}")
    print("  M0 residual:", like0.summary()["residual"])
    print("  M1 residual:", like1.summary()["residual"])
    print("  M1 prediction:", like1.summary()["prediction"])

    # Residual of LCDM against data — what EDE tries to explain
    residual, cov, obs_names = residual_for_response_matrix(bg0, pert0)

    theta0 = jnp.array([
        float(cfg1["potential"]["parameters"]["V0"]),
        float(cfg1["potential"]["parameters"]["lambda"]),
        float(cfg1["potential"]["parameters"]["A"]),
    ])
    theta_names = ("V0", "lambda", "A")

    def mse_observable_fn(theta):
        pot = MSEEDEPotential(
            params={
                "V0": theta[0],
                "lambda": theta[1],
                "A": theta[2],
                "phi_c": float(cfg1["potential"]["parameters"].get("phi_c", 0.15)),
                "sigma": float(cfg1["potential"]["parameters"].get("sigma", 0.08)),
            }
        )
        bg = simulate_background(cfg1, pot, NoInteraction(), solver)
        pert = simulate_perturbations(cfg1, bg, solver)
        from cosmotwin.likelihood import predict_tension_vector

        return predict_tension_vector(bg, pert)

    def lcdm_fn(theta):
        from cosmotwin.likelihood import predict_tension_vector

        return predict_tension_vector(bg0, pert0)

    print("\n=== Response matrix η (residual = data − ΛCDM) ===")
    models = {
        "M0_LCDM": {
            "observable_fn": lcdm_fn,
            "theta": jnp.array([0.0]),
            "theta_names": ("dummy",),
            "obs_names": obs_names,
        },
        "M1_MSE": {
            "observable_fn": mse_observable_fn,
            "theta": theta0,
            "theta_names": theta_names,
            "obs_names": obs_names,
        },
    }
    comparison = compare_model_families(models, residual=residual, covariance=cov)
    for name, stats in comparison.items():
        print(f"  {name}: eta={stats['eta']:.4f}, rank≈{stats['rank_estimate']}")

    res_m1 = analyze_response(
        observable_fn=mse_observable_fn,
        theta=theta0,
        theta_names=theta_names,
        obs_names=obs_names,
        residual=residual,
        covariance=cov,
    )
    print("  M1 delta_theta:", res_m1.summary()["delta_theta"])
    print("  M1 singular_values:", res_m1.summary()["singular_values"])

    delta_eta = comparison["M1_MSE"]["eta"] - comparison["M0_LCDM"]["eta"]
    print(f"\nΔη (M1 − M0) = {delta_eta:.4f}")
    if delta_eta > 0.05:
        print("Informative: MSE response captures part of the residual pattern.")
    else:
        print("Small Δη — retune A/λ or expand observable set (BAO ratios next).")


if __name__ == "__main__":
    main()
