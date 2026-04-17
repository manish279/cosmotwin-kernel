"""YAML configuration and runtime plugin loading."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

from .interactions import build_interaction
from .potentials import build_potential


DEFAULT_CONFIG: dict = {
    "name": "cosmotwin-default",
    "cosmology": {
        "N_start": -9.5,
        "N_end": 0.0,
        "n_eval": 800,
        "Omega_m0": 0.315,
        "Omega_r0": 9.2e-5,
        "Omega_lambda0": 0.685,
        "scalar_drag_eps": 1.0e-4,
        "scalar_drag_cap": 1.0e4,
        "initial": {"phi": 0.0, "pi": 1.0e-3},
    },
    "potential": {
        "type": "mse_ede",
        "parameters": {
            "V0": 3.0e8,
            "lambda": 8.0,
            "A": 0.25,
            "phi_c": 0.15,
            "sigma": 0.08,
        },
    },
    "interaction": {
        "type": "beta_h_de",
        "parameters": {"beta": 0.01},
    },
    "integrator": {
        "solver": "kvaerno5",
        "rtol": 1.0e-6,
        "atol": 1.0e-9,
        "max_steps": 100000,
    },
    "perturbations": {
        "drag_backreaction": 1.0,
        "effective_gravity": 1.0,
    },
    "trajectory": {
        "mu": 1.32712440018e20,
        "H0_km_s_Mpc": 67.4,
        "cosmological_drag_scale": 1.0,
        "N0": 0.0,
        "n_eval": 1000,
    },
}


class ConfigError(ValueError):
    """Raised when a YAML or mapping configuration is invalid."""


def deep_update(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Return a recursive merge of ``updates`` onto ``base``."""

    if not isinstance(updates, Mapping):
        raise ConfigError("Configuration updates must be a mapping.")
    result = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def normalize_yaml_scalars(value: Any) -> Any:
    """Coerce numeric-looking YAML strings into Python floats recursively.

    PyYAML's core schema can leave scientific notation like ``1.0e8`` as a
    string on some versions.  Runtime plugin expressions are preserved because
    they do not parse as a single float.
    """

    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    if isinstance(value, list):
        return [normalize_yaml_scalars(item) for item in value]
    if isinstance(value, Mapping):
        return {key: normalize_yaml_scalars(item) for key, item in value.items()}
    return value


def load_yaml_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML config and merge it onto the built-in defaults."""

    config = deepcopy(DEFAULT_CONFIG)
    if path is not None:
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise ConfigError(f"Config file does not exist: {yaml_path}")
        try:
            with yaml_path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Could not parse YAML config {yaml_path}: {exc}") from exc
        if not isinstance(loaded, Mapping):
            raise ConfigError(f"YAML config must contain a mapping at top level: {yaml_path}")
        config = deep_update(config, loaded)
    if overrides:
        config = deep_update(config, overrides)
    return normalize_yaml_scalars(config)


def build_plugins(config: Mapping[str, Any]):
    """Instantiate potential and interaction plugins from a loaded config."""

    potential = build_potential(config.get("potential", {}))
    interaction = build_interaction(config.get("interaction", {}))
    return potential, interaction
