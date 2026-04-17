"""Example 2: two-body spacecraft trajectory with cosmological drag."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

from cosmotwin import CosmoTwinKernel
from cosmotwin.constants import AU_METERS, YEAR_SECONDS


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the trajectory example."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default_cosmology.yaml",
        help="Path to a CosmoTwin YAML configuration.",
    )
    parser.add_argument(
        "--duration-years",
        type=float,
        default=0.25,
        help="Propagation duration in Julian years.",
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
    """Run a Sun-centered two-body propagation with cosmological Q-drag."""

    args = parse_args()
    kernel = CosmoTwinKernel(args.config)
    initial_state = {
        "position_m": jnp.asarray([AU_METERS, 0.0, 0.0]),
        "velocity_m_s": jnp.asarray([0.0, 29_780.0, 0.0]),
    }
    trajectory = kernel.simulate_trajectory(
        initial_state,
        duration=args.duration_years * YEAR_SECONDS,
    )
    final_r = trajectory.position[-1]
    final_drag = jnp.linalg.norm(trajectory.acceleration_drag[-1])
    final_correction = jnp.linalg.norm(trajectory.acceleration_correction[-1])
    print(f"Final position [m]: {final_r}")
    print(f"Final Q-drag acceleration [m/s^2]: {float(final_drag):.5e}")
    print(f"Final total cosmological correction [m/s^2]: {float(final_correction):.5e}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(trajectory.position[:, 0] / AU_METERS, trajectory.position[:, 1] / AU_METERS)
    ax.scatter([0.0], [0.0], s=80, label="central body")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [AU]")
    ax.set_ylabel("y [AU]")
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
