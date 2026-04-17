"""Example 3: climate-style custom potential and inertial feedback plugin."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

from cosmotwin import CosmoTwinKernel


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the climate plugin example."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "climate_feedback.yaml",
        help="Path to a climate-style CosmoTwin YAML plugin.",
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
    """Run the climate-style custom potential and Q-term YAML plugin."""

    args = parse_args()
    kernel = CosmoTwinKernel(args.config)
    background = kernel.simulate_background()
    print("Loaded custom YAML potential and custom Q expression.")
    print(f"phi range: {float(jnp.min(background.phi)):.4f} .. {float(jnp.max(background.phi)):.4f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(background.N, background.phi, label="ocean-like slow mode")
    ax.plot(background.N, background.q, label="inertial feedback Q")
    ax.set_xlabel("model time coordinate")
    ax.legend()
    fig.tight_layout()
    if args.output is not None:
        fig.savefig(args.output, dpi=180)
        print(f"Saved plot to {args.output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
