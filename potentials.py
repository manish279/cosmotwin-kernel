"""Scalar-field potentials for early dark energy and plugin extensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import jax
import jax.numpy as jnp

from .constants import EPS
from .expressions import CompiledExpression, ExpressionError, compile_expression


def _param(params: Mapping[str, float], *names: str, default: float | None = None):
    for name in names:
        if name in params:
            return params[name]
    if default is not None:
        return default
    raise KeyError(f"Missing parameter; expected one of {names}")


def _strip_assignment(expression: str) -> str:
    """Allow paper-style plugin strings such as ``V = ...``."""

    if "=" in expression:
        lhs, rhs = expression.split("=", 1)
        if lhs.strip().isidentifier():
            return rhs.strip()
    return expression


def _numeric_params(config: Mapping[str, Any]) -> dict[str, float]:
    """Extract numeric plugin parameters from top-level and nested YAML fields."""

    params = {
        key: value
        for key, value in config.items()
        if key not in {"type", "name", "expression", "derivative", "form", "fields"}
        and isinstance(value, (int, float))
    }
    nested = config.get("parameters", {})
    if nested:
        if not isinstance(nested, Mapping):
            raise ValueError("Potential 'parameters' must be a mapping.")
        params.update(
            {
                key: value
                for key, value in nested.items()
                if isinstance(value, (int, float))
            }
        )
    return params


class Potential(Protocol):
    """Protocol implemented by all scalar-field potentials."""

    params: Mapping[str, float]

    def value(self, phi, N=None):
        ...

    def gradient(self, phi, N=None):
        ...


@dataclass(frozen=True)
class MSEEDEPotential:
    """Modified single-exponential EDE potential.

    Exact implemented form:

    V(phi) = V0 * exp(-lambda * phi)
             * (1 + A * exp(-((phi - phi_c)^2) / (2 sigma^2)))
    """

    params: Mapping[str, float]

    def value(self, phi, N=None):
        V0 = _param(self.params, "V0")
        lam = _param(self.params, "lambda", "lam")
        A = _param(self.params, "A", default=0.0)
        phi_c = _param(self.params, "phi_c", "phic", default=0.0)
        sigma = jnp.maximum(jnp.asarray(_param(self.params, "sigma", default=1.0)), EPS)
        dphi = phi - phi_c
        gaussian = jnp.exp(-(dphi * dphi) / (2.0 * sigma * sigma))
        return V0 * jnp.exp(-lam * phi) * (1.0 + A * gaussian)

    def gradient(self, phi, N=None):
        V0 = _param(self.params, "V0")
        lam = _param(self.params, "lambda", "lam")
        A = _param(self.params, "A", default=0.0)
        phi_c = _param(self.params, "phi_c", "phic", default=0.0)
        sigma = jnp.maximum(jnp.asarray(_param(self.params, "sigma", default=1.0)), EPS)
        dphi = phi - phi_c
        gaussian = jnp.exp(-(dphi * dphi) / (2.0 * sigma * sigma))
        base = V0 * jnp.exp(-lam * phi)
        boost = 1.0 + A * gaussian
        return base * (-lam * boost - A * gaussian * dphi / (sigma * sigma))


@dataclass(frozen=True)
class ExponentialPotential:
    """Simple exponential potential useful for plugin tests and baselines."""

    params: Mapping[str, float]

    def value(self, phi, N=None):
        V0 = _param(self.params, "V0")
        lam = _param(self.params, "lambda", "lam", default=0.0)
        return V0 * jnp.exp(-lam * phi)

    def gradient(self, phi, N=None):
        lam = _param(self.params, "lambda", "lam", default=0.0)
        return -lam * self.value(phi, N=N)


@dataclass(frozen=True)
class AxionLikeEDEPotential:
    """Single axion-like EDE potential (Poulin et al. form).

    V(φ) = m² f² [1 - cos(φ / f)]^n

    Phenomenological convenience parameters (optional):
      f_EDE, log10_z_c  — stored for metadata; microscopic m, f drive the ODE.
    Standard Poulin defaults: n=3, theta_i = φ_i/f = 2.8.
    """

    params: Mapping[str, float]

    def value(self, phi, N=None):
        m = _param(self.params, "m", "mass", default=1.0)
        f = jnp.maximum(jnp.asarray(_param(self.params, "f", "decay_constant", default=1.0)), EPS)
        n = _param(self.params, "n", "n_scf", default=3.0)
        theta = phi / f
        return (m * m) * (f * f) * jnp.power(jnp.maximum(1.0 - jnp.cos(theta), 0.0), n)

    def gradient(self, phi, N=None):
        m = _param(self.params, "m", "mass", default=1.0)
        f = jnp.maximum(jnp.asarray(_param(self.params, "f", "decay_constant", default=1.0)), EPS)
        n = _param(self.params, "n", "n_scf", default=3.0)
        theta = phi / f
        one_minus_cos = jnp.maximum(1.0 - jnp.cos(theta), EPS)
        # dV/dφ = m² f² * n * (1-cos)^{n-1} * sin(θ) * (1/f)
        dV = (m * m) * (f * f) * n * jnp.power(one_minus_cos, n - 1.0) * jnp.sin(theta) / f
        return dV


@dataclass(frozen=True)
class TwoFieldAxionEDEPotential:
    """Two non-interacting axion-like EDE fields (Poulin et al. 2026).

    Each field has its own m_i, f_i, n_i:
        V_i(φ_i) = m_i² f_i² [1 - cos(φ_i / f_i)]^{n_i}

    Total potential V = V_1(φ_1) + V_2(φ_2).

    For the single-scalar CosmoTwin background ODE we expose an *effective*
    one-dimensional potential along a weighted path, or the user can drive
    a multi-field state externally. The value/gradient methods treat `phi`
    as the first field and use a fixed second-field value stored in params
    (phi2_fixed) for a first implementation that stays compatible with the
    existing 4-component background state.

    Full multi-field state vector support is the next upgrade (multifield.py).
    """

    params: Mapping[str, float]

    def _field_params(self, index: int) -> dict[str, float]:
        suffix = f"_{index}"
        return {
            "m": float(self.params.get(f"m{suffix}", self.params.get("m", 1.0))),
            "f": float(self.params.get(f"f{suffix}", self.params.get("f", 1.0))),
            "n": float(self.params.get(f"n{suffix}", self.params.get("n", 3.0))),
            "f_EDE": float(self.params.get(f"f_EDE{suffix}", 0.05)),
            "log10_z_c": float(self.params.get(f"log10_z_c{suffix}", 3.5)),
            "theta_i": float(self.params.get(f"theta_i{suffix}", 2.8)),
        }

    def value(self, phi, N=None):
        # Field 1 uses the dynamic phi; field 2 uses a frozen background value
        # so the existing single-field ODE remains valid while we develop
        # multifield.py.
        p1 = self._field_params(1)
        p2 = self._field_params(2)
        phi2 = float(self.params.get("phi2_fixed", p2["theta_i"] * p2["f"]))

        def V_one(phi_i, p):
            f = jnp.maximum(jnp.asarray(p["f"]), EPS)
            m = p["m"]
            n = p["n"]
            theta = phi_i / f
            return (m * m) * (f * f) * jnp.power(jnp.maximum(1.0 - jnp.cos(theta), 0.0), n)

        return V_one(phi, p1) + V_one(phi2, p2)

    def gradient(self, phi, N=None):
        # Gradient w.r.t. the dynamic field only (field 1).
        p1 = self._field_params(1)
        f = jnp.maximum(jnp.asarray(p1["f"]), EPS)
        m = p1["m"]
        n = p1["n"]
        theta = phi / f
        one_minus_cos = jnp.maximum(1.0 - jnp.cos(theta), EPS)
        return (m * m) * (f * f) * n * jnp.power(one_minus_cos, n - 1.0) * jnp.sin(theta) / f


@dataclass(frozen=True)
class CustomExpressionPotential:
    """Potential defined at runtime from YAML expressions."""

    params: Mapping[str, float]
    expression: CompiledExpression
    derivative_expression: CompiledExpression | None = None

    @classmethod
    def from_yaml(
        cls,
        params: Mapping[str, float],
        expression: str,
        derivative: str | None = None,
    ) -> "CustomExpressionPotential":
        value_expr = compile_expression(
            _strip_assignment(expression),
            params,
            variables=("phi", "N"),
        )
        derivative_expr = (
            compile_expression(
                _strip_assignment(derivative),
                params,
                variables=("phi", "N"),
            )
            if derivative
            else None
        )
        return cls(params=params, expression=value_expr, derivative_expression=derivative_expr)

    def value(self, phi, N=None):
        if N is None:
            N = 0.0
        return self.expression(self.params, phi=phi, N=N)

    def gradient(self, phi, N=None):
        if self.derivative_expression is not None:
            if N is None:
                N = 0.0
            return self.derivative_expression(self.params, phi=phi, N=N)
        return jax.grad(lambda x: self.value(x, N=N))(phi)


def build_potential(config: Mapping) -> Potential:
    """Create a potential object from a config dictionary."""

    kind = str(config.get("type", config.get("name", "mse_ede"))).lower()
    params = _numeric_params(config)

    # Flatten nested field blocks for two-field axion EDE.
    fields = config.get("fields")
    if isinstance(fields, Sequence):
        for i, field in enumerate(fields, start=1):
            if not isinstance(field, Mapping):
                continue
            for key, value in field.items():
                if isinstance(value, (int, float)):
                    params[f"{key}_{i}"] = float(value)

    if kind in {"mse", "mse_ede", "modified_single_exponential"}:
        return MSEEDEPotential(params=params)
    if kind in {"exponential", "exp"}:
        return ExponentialPotential(params=params)
    if kind in {"axion", "axion_ede", "axion_like"}:
        return AxionLikeEDEPotential(params=params)
    if kind in {"two_field_axion", "two_field_ede", "2field_ede", "poulin_2field"}:
        return TwoFieldAxionEDEPotential(params=params)
    if kind in {"custom", "expression"}:
        expression = config.get("expression")
        if not expression:
            raise ValueError("Custom potential requires an 'expression' field.")
        try:
            return CustomExpressionPotential.from_yaml(
                params=params,
                expression=expression,
                derivative=config.get("derivative"),
            )
        except ExpressionError as exc:
            raise ValueError(f"Invalid custom potential expression: {exc}") from exc
    raise ValueError(f"Unknown potential type: {kind}")
