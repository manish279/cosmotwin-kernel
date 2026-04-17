"""Main CosmoTwin Kernel class."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp

from .background import BackgroundResult, simulate_background
from .integrators import SolverConfig
from .optimization import grid_search, sample_parameter_ensemble
from .perturbations import PerturbationResult, simulate_perturbations
from .plugins import build_plugins, deep_update, load_yaml_config
from .trajectory import TrajectoryResult, simulate_trajectory


class CosmoTwinKernel:
    """Top-level differentiable physics engine.

    Parameters
    ----------
    config:
        Optional YAML path or mapping.  If omitted, the built-in default MSE-EDE
        configuration is used.
    **overrides:
        Recursive configuration overrides applied after ``config``.
    """

    def __init__(self, config: str | Path | Mapping[str, Any] | None = None, **overrides: Any):
        if isinstance(config, (str, Path)) or config is None:
            self.config = load_yaml_config(config, overrides=overrides or None)
        else:
            self.config = load_yaml_config(None, overrides=deep_update(dict(config), overrides))
        self.potential, self.interaction = build_plugins(self.config)
        self.solver_config = SolverConfig.from_mapping(self.config.get("integrator", {}))
        self._background_cache: BackgroundResult | None = None

    @property
    def devices(self) -> list[jax.Device]:
        """Return JAX devices visible to this process."""

        return jax.devices()

    def accelerator_summary(self) -> str:
        """Return a compact description of the active JAX backend."""

        platforms = sorted({device.platform for device in jax.devices()})
        return f"JAX backend={jax.default_backend()}, devices={platforms}"

    def potential_value(self, phi, N=0.0):
        """Evaluate the configured scalar potential at ``phi`` and ``N``."""

        return self.potential.value(phi, N=N)

    def potential_gradient(self, phi, N=0.0):
        """Evaluate ``dV/dphi`` for the configured scalar potential."""

        return self.potential.gradient(phi, N=N)

    def simulate_background(self, use_cache: bool = True) -> BackgroundResult:
        """Integrate the background FRW/Klein-Gordon system."""

        if use_cache and self._background_cache is not None:
            return self._background_cache
        result = simulate_background(
            self.config,
            self.potential,
            self.interaction,
            self.solver_config,
        )
        if use_cache:
            self._background_cache = result
        return result

    def simulate_perturbations(
        self,
        background: BackgroundResult | None = None,
    ) -> PerturbationResult:
        """Integrate linear CDM perturbation growth over a background."""

        if background is None:
            background = self.simulate_background()
        return simulate_perturbations(self.config, background, self.solver_config)

    def simulate_trajectory(
        self,
        initial_state,
        duration: float,
        background: BackgroundResult | None = None,
    ) -> TrajectoryResult:
        """Integrate a two-body spacecraft trajectory plus cosmological terms."""

        if background is None and self.config.get("trajectory", {}).get("use_background", True):
            background = self.simulate_background()
        return simulate_trajectory(
            self.config,
            initial_state=initial_state,
            duration=duration,
            solver_config=self.solver_config,
            background=background,
        )

    def run_ensemble(self, n_samples: int, seed: int = 0) -> list[dict]:
        """Sample configured parameter ranges and simulate background outcomes."""

        if n_samples < 1:
            raise ValueError("n_samples must be at least 1.")
        ranges = self.config.get("ensemble", {}).get(
            "ranges",
            {
                "V0": [1.0e6, 1.0e10],
                "lambda": [5.0, 12.0],
                "A": [0.0, 0.6],
                "sigma": [0.03, 0.2],
                "beta": [-0.03, 0.03],
            },
        )
        normalized_ranges = {key: tuple(value) for key, value in ranges.items()}
        samples = sample_parameter_ensemble(
            jax.random.PRNGKey(seed),
            normalized_ranges,
            n_samples=n_samples,
        )
        outputs = []
        for params in samples:
            potential_updates = {
                key: value
                for key, value in params.items()
                if key in {"V0", "lambda", "lam", "A", "sigma", "phi_c", "phic"}
            }
            interaction_updates = {
                key: value for key, value in params.items() if key == "beta"
            }
            config = deep_update(
                self.config,
                {
                    "potential": {"parameters": potential_updates},
                    "interaction": {"parameters": interaction_updates},
                },
            )
            kernel = CosmoTwinKernel(config)
            background = kernel.simulate_background()
            outputs.append(
                {
                    "parameters": params,
                    "omega_ede_peak": float(jnp.max(background.omega_phi)),
                    "omega_ede_today": float(background.omega_phi[-1]),
                }
            )
        return outputs

    def grid_search(self, search_space: Mapping[str, list[float]], **kwargs):
        """Tune V0, lambda, A, sigma, beta against the EDE target window."""

        if not search_space:
            raise ValueError("search_space must contain at least one parameter.")
        return grid_search(CosmoTwinKernel, self.config, search_space, **kwargs)
