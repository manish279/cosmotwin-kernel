"""Spacecraft trajectory integration with cosmological drag correction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import jax
import jax.numpy as jnp

from .background import BackgroundResult
from .constants import EPS, MPC_METERS, SUN_MU_SI
from .integrators import SolverConfig, solve_ode


@dataclass(frozen=True)
class TrajectoryResult:
    t: jax.Array
    position: jax.Array
    velocity: jax.Array
    acceleration_gravity: jax.Array
    acceleration_drag: jax.Array
    acceleration_ede: jax.Array
    acceleration_relativistic: jax.Array
    acceleration_correction: jax.Array

    def as_dict(self) -> dict[str, jax.Array]:
        return {
            "t": self.t,
            "position": self.position,
            "velocity": self.velocity,
            "acceleration_gravity": self.acceleration_gravity,
            "acceleration_drag": self.acceleration_drag,
            "acceleration_ede": self.acceleration_ede,
            "acceleration_relativistic": self.acceleration_relativistic,
            "acceleration_correction": self.acceleration_correction,
        }


def h0_to_inverse_seconds(H0_km_s_mpc: float) -> float:
    """Convert H0 from km/s/Mpc to inverse seconds."""

    return H0_km_s_mpc * 1000.0 / MPC_METERS


def _initial_state_array(initial_state):
    if isinstance(initial_state, Mapping):
        r = jnp.asarray(initial_state["position_m"], dtype=float)
        v = jnp.asarray(initial_state["velocity_m_s"], dtype=float)
        return jnp.concatenate([r, v])
    arr = jnp.asarray(initial_state, dtype=float)
    if arr.shape != (6,):
        raise ValueError("initial_state must be a 6-vector or a mapping with position_m/velocity_m_s.")
    return arr


def _background_E(background: BackgroundResult | None, N):
    if background is None:
        return 1.0
    H_today = jnp.interp(0.0, background.N, background.H)
    return jnp.interp(N, background.N, background.H) / jnp.maximum(H_today, EPS)


def _background_q_drag_ratio(background: BackgroundResult | None, N, manual_ratio: float = 0.0):
    """Return Q / (3 H rho_m) for the manuscript inertial-drag term."""

    if background is None:
        return jnp.asarray(manual_ratio)
    H = jnp.interp(N, background.N, background.H)
    rho_m = jnp.interp(N, background.N, background.rho_m)
    q = jnp.interp(N, background.N, background.q)
    return q / jnp.maximum(3.0 * H * rho_m, EPS)


def _accelerations(
    state,
    t,
    trajectory_config: Mapping,
    background: BackgroundResult | None,
):
    r = state[:3]
    v = state[3:]
    mu = float(trajectory_config.get("mu", SUN_MU_SI))
    softening = float(trajectory_config.get("softening_m", 0.0))
    H0_si = h0_to_inverse_seconds(float(trajectory_config.get("H0_km_s_Mpc", 67.4)))
    drag_scale = float(trajectory_config.get("cosmological_drag_scale", 1.0))
    manual_drag_ratio = float(trajectory_config.get("manual_q_drag_ratio", 0.0))
    ede_radial_scale = float(trajectory_config.get("ede_radial_scale", 0.0))
    relativistic = jnp.asarray(
        trajectory_config.get("relativistic_acceleration_m_s2", [0.0, 0.0, 0.0]),
        dtype=float,
    )
    N0 = float(trajectory_config.get("N0", 0.0))
    N = N0 + H0_si * t
    radius = jnp.sqrt(jnp.sum(r * r) + softening * softening)
    gravity = -mu * r / jnp.maximum(radius**3, EPS)
    q_drag_ratio = _background_q_drag_ratio(background, N, manual_ratio=manual_drag_ratio)
    drag = -drag_scale * H0_si * q_drag_ratio * v
    omega_phi = 0.0 if background is None else jnp.interp(N, background.N, background.omega_phi)
    ede_accel = -ede_radial_scale * (H0_si * _background_E(background, N)) ** 2 * omega_phi * r
    return gravity, drag, ede_accel, relativistic


def simulate_trajectory(
    config: Mapping,
    initial_state,
    duration: float,
    solver_config: SolverConfig,
    background: BackgroundResult | None = None,
) -> TrajectoryResult:
    """Integrate a two-body trajectory plus a cosmological inertial drag term."""

    trajectory = config.get("trajectory", {})
    n_eval = int(trajectory.get("n_eval", 1000))
    if duration <= 0.0:
        raise ValueError("Trajectory duration must be positive.")
    if n_eval < 2:
        raise ValueError("trajectory.n_eval must be at least 2.")
    t_eval = jnp.linspace(0.0, float(duration), n_eval)
    y0 = _initial_state_array(initial_state)

    def rhs(t, y, _args=None):
        gravity, drag, ede_accel, relativistic = _accelerations(y, t, trajectory, background)
        correction = drag + ede_accel + relativistic
        return jnp.concatenate([y[3:], gravity + correction])

    ys = solve_ode(rhs, y0, 0.0, float(duration), t_eval, solver_config)
    accel = jax.vmap(lambda t, y: _accelerations(y, t, trajectory, background))(t_eval, ys)
    correction = accel[1] + accel[2] + accel[3]
    return TrajectoryResult(
        t=t_eval,
        position=ys[:, :3],
        velocity=ys[:, 3:],
        acceleration_gravity=accel[0],
        acceleration_drag=accel[1],
        acceleration_ede=accel[2],
        acceleration_relativistic=accel[3],
        acceleration_correction=correction,
    )
