"""ODE integration wrappers for Diffrax."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SolverConfig:
    solver: str = "kvaerno5"
    rtol: float = 1.0e-6
    atol: float = 1.0e-9
    dt0: float | None = None
    max_steps: int = 100_000

    @classmethod
    def from_mapping(cls, config: dict[str, Any] | None) -> "SolverConfig":
        if not config:
            return cls()
        dt0 = config.get("dt0", cls.dt0)
        return cls(
            solver=config.get("solver", cls.solver),
            rtol=float(config.get("rtol", cls.rtol)),
            atol=float(config.get("atol", cls.atol)),
            dt0=None if dt0 is None else float(dt0),
            max_steps=int(config.get("max_steps", cls.max_steps)),
        )


def _require_diffrax():
    try:
        import diffrax
    except ImportError as exc:
        raise ImportError(
            "CosmoTwin Kernel requires diffrax. Install with "
            "`pip install jax jaxlib diffrax optax matplotlib pyyaml`."
        ) from exc
    return diffrax


def _make_solver(diffrax, name: str):
    key = name.lower()
    if key in {"auto", "stiff", "kvaerno5", "implicit"}:
        return diffrax.Kvaerno5()
    if key in {"tsit5", "rk", "explicit"}:
        return diffrax.Tsit5()
    if key in {"dopri5"}:
        return diffrax.Dopri5()
    if key in {"euler"}:
        return diffrax.Euler()
    raise ValueError(f"Unknown Diffrax solver: {name}")


def _is_adaptive_solver(name: str) -> bool:
    return name.lower() not in {"euler"}


def solve_ode(
    rhs: Callable,
    y0,
    t0: float,
    t1: float,
    ts,
    config: SolverConfig,
    args=None,
) -> jax.Array:
    """Solve an ODE with Diffrax and return saved states at ``ts``."""

    diffrax = _require_diffrax()
    solver = _make_solver(diffrax, config.solver)
    if int(jnp.size(ts)) < 2:
        raise ValueError("At least two save times are required for ODE integration.")
    dt0 = config.dt0
    if dt0 is None:
        span = float(t1 - t0)
        dt0 = span / max(int(jnp.size(ts)) - 1, 1)
    if dt0 == 0.0:
        raise ValueError("Initial ODE step dt0 must be nonzero.")
    controller = (
        diffrax.PIDController(rtol=config.rtol, atol=config.atol)
        if _is_adaptive_solver(config.solver)
        else diffrax.ConstantStepSize()
    )
    term = diffrax.ODETerm(lambda t, y, ode_args: rhs(t, y, ode_args))
    try:
        solution = diffrax.diffeqsolve(
            term,
            solver,
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            args=args,
            saveat=diffrax.SaveAt(ts=ts),
            stepsize_controller=controller,
            max_steps=config.max_steps,
        )
    except Exception as exc:
        raise RuntimeError(
            "ODE integration failed. Try loosening tolerances, reducing the "
            "integration span, changing solver, or increasing max_steps. "
            f"SolverConfig={config!r}"
        ) from exc
    return solution.ys
