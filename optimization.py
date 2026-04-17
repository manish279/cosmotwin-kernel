"""Parameter scanning utilities for EDE target matching."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

import jax
import jax.numpy as jnp

from .plugins import deep_update


@dataclass(frozen=True)
class ScanCandidate:
    parameters: dict[str, float]
    omega_ede_at_equality: float
    omega_ede_peak: float
    score: float


def equality_efold(z_eq: float = 3400.0) -> float:
    return float(-jnp.log1p(z_eq))


def ede_score(
    omega_at_equality: float,
    omega_peak: float,
    target_window: tuple[float, float] = (0.03, 0.05),
) -> float:
    low, high = target_window
    center = 0.5 * (low + high)
    inside_penalty = 0.0 if low <= omega_peak <= high else min(
        (omega_peak - low) ** 2,
        (omega_peak - high) ** 2,
    )
    return float((omega_at_equality - center) ** 2 + 10.0 * inside_penalty)


def grid_search(
    kernel_factory,
    base_config: Mapping,
    search_space: Mapping[str, list[float]],
    target_window: tuple[float, float] = (0.03, 0.05),
    equality_N: float | None = None,
    top_k: int = 10,
) -> list[ScanCandidate]:
    """Run a simple production-friendly Python grid search.

    ``kernel_factory`` should be a callable accepting a config dict and returning
    a ``CosmoTwinKernel``.  This avoids a circular import and lets callers use
    subclasses or custom plugin registries.
    """

    if equality_N is None:
        equality_N = equality_efold()
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    keys = tuple(search_space.keys())
    if not keys:
        raise ValueError("search_space must contain at least one parameter.")
    for key, values in search_space.items():
        if not values:
            raise ValueError(f"search_space[{key!r}] must contain at least one value.")
    candidates: list[ScanCandidate] = []
    for values in product(*(search_space[key] for key in keys)):
        params = dict(zip(keys, map(float, values)))
        potential_updates = {
            key: value
            for key, value in params.items()
            if key in {"V0", "lambda", "lam", "A", "sigma", "phi_c", "phic"}
        }
        interaction_updates = {
            key: value
            for key, value in params.items()
            if key in {"beta"}
        }
        updates = {
            "potential": {"parameters": potential_updates},
            "interaction": {"parameters": interaction_updates},
        }
        config = deep_update(dict(base_config), updates)
        kernel = kernel_factory(config)
        background = kernel.simulate_background()
        omega_eq = float(jnp.interp(equality_N, background.N, background.omega_phi))
        window = jnp.abs(background.N - equality_N) < 0.75
        peak = float(jnp.max(jnp.where(window, background.omega_phi, 0.0)))
        candidates.append(
            ScanCandidate(
                parameters=params,
                omega_ede_at_equality=omega_eq,
                omega_ede_peak=peak,
                score=ede_score(omega_eq, peak, target_window),
            )
        )
    return sorted(candidates, key=lambda item: item.score)[:top_k]


def sample_parameter_ensemble(
    key,
    ranges: Mapping[str, tuple[float, float]],
    n_samples: int,
) -> list[dict[str, float]]:
    """Sample parameter dictionaries uniformly from configured ranges."""

    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    if not ranges:
        raise ValueError("At least one sampling range is required.")
    names = tuple(ranges.keys())
    lows = jnp.asarray([ranges[name][0] for name in names], dtype=float)
    highs = jnp.asarray([ranges[name][1] for name in names], dtype=float)
    draws = jax.random.uniform(key, shape=(n_samples, len(names)))
    values = lows + (highs - lows) * draws
    return [
        {name: float(values[i, j]) for j, name in enumerate(names)}
        for i in range(n_samples)
    ]
