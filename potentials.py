"""Scalar-field potentials for early dark energy and plugin extensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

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
        if key not in {"type", "name", "expression", "derivative", "form"}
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
    if kind in {"mse", "mse_ede", "modified_single_exponential"}:
        return MSEEDEPotential(params=params)
    if kind in {"exponential", "exp"}:
        return ExponentialPotential(params=params)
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
