"""Example 1: cosmological EDE background plus Q-drag perturbation growth."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

from cosmotwin import CosmoTwinKernel


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the EDE example."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default_cosmology.yaml",
        help="Path to a CosmoTwin YAML configuration.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for saving the generated plot.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open an interactive Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the default EDE + drag background and perturbation example."""

    args = parse_args()
    kernel = CosmoTwinKernel(args.config)
    print(kernel.accelerator_summary())
    background = kernel.simulate_background()
    perturbations = kernel.simulate_perturbations(background)
    equality_N = float(-jnp.log1p(3400.0))
    equality_peak = jnp.max(
        jnp.where(jnp.abs(background.N - equality_N) < 0.75, background.omega_phi, 0.0)
    )
    print(f"Peak Omega_EDE near equality: {float(equality_peak):.5f}")
    print(f"Final growth D: {float(perturbations.delta_cdm[-1]):.5e}")

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    axes[0].plot(background.N, background.omega_phi, label="Omega_EDE")
    axes[0].plot(background.N, background.omega_m, label="Omega_m")
    axes[0].set_ylabel("fraction")
    axes[0].legend()
    axes[1].plot(perturbations.N, perturbations.growth_rate, label="f = d ln D / dN")
    axes[1].plot(perturbations.N, perturbations.drag_rate, label="Q / (H rho_m)")
    axes[1].set_xlabel("N = ln a")
    axes[1].legend()
    fig.tight_layout()
    if args.output is not None:
        fig.savefig(args.output, dpi=180)
        print(f"Saved plot to {args.output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
