"""Interacting dark-sector Q terms and plugin extensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import jax.numpy as jnp

from .constants import EPS
from .expressions import CompiledExpression, ExpressionError, compile_expression


class Interaction(Protocol):
    """Protocol for dark-sector interaction terms.

    ``q`` returns the cosmic-time transfer Q in the convention

        rho_m_dot + 3 H rho_m = -Q
        rho_de_dot + 3 H (rho_de + p_de) = +Q

    so positive Q transfers CDM energy into the scalar dark-energy sector.
    """

    params: Mapping[str, float]

    def q(self, N, H, rho_de, rho_m, phi=None, pi=None):
        ...

    def q_over_h(self, N, H, rho_de, rho_m, phi=None, pi=None):
        ...


def _numeric_params(config: Mapping[str, Any]) -> dict[str, float]:
    """Extract numeric plugin parameters from top-level and nested YAML fields."""

    params = {
        key: value
        for key, value in config.items()
        if key not in {"type", "name", "expression", "form"}
        and isinstance(value, (int, float))
    }
    nested = config.get("parameters", {})
    if nested:
        if not isinstance(nested, Mapping):
            raise ValueError("Interaction 'parameters' must be a mapping.")
        params.update(
            {
                key: value
                for key, value in nested.items()
                if isinstance(value, (int, float))
            }
        )
    return params


@dataclass(frozen=True)
class NoInteraction:
    params: Mapping[str, float] | None = None

    def q(self, N, H, rho_de, rho_m, phi=None, pi=None):
        return jnp.zeros_like(H)

    def q_over_h(self, N, H, rho_de, rho_m, phi=None, pi=None):
        return jnp.zeros_like(H)


@dataclass(frozen=True)
class BetaRhoDERhoMInteraction:
    """Q = beta * rho_de * rho_m."""

    params: Mapping[str, float]

    def q(self, N, H, rho_de, rho_m, phi=None, pi=None):
        beta = self.params.get("beta", 0.0)
        return beta * rho_de * rho_m

    def q_over_h(self, N, H, rho_de, rho_m, phi=None, pi=None):
        return self.q(N, H, rho_de, rho_m, phi=phi, pi=pi) / jnp.maximum(jnp.abs(H), EPS)


@dataclass(frozen=True)
class BetaHDEInteraction:
    """Q = beta * H * rho_de."""

    params: Mapping[str, float]

    def q(self, N, H, rho_de, rho_m, phi=None, pi=None):
        beta = self.params.get("beta", 0.0)
        return beta * H * rho_de

    def q_over_h(self, N, H, rho_de, rho_m, phi=None, pi=None):
        beta = self.params.get("beta", 0.0)
        return beta * rho_de


@dataclass(frozen=True)
class CustomExpressionInteraction:
    """Q interaction defined by a safe YAML expression."""

    params: Mapping[str, float]
    expression: CompiledExpression

    @classmethod
    def from_yaml(cls, params: Mapping[str, float], expression: str):
        expression = _strip_assignment(expression)
        compiled = compile_expression(
            expression,
            params,
            variables=(
                "N",
                "H",
                "rho_de",
                "rho_m",
                "rho_ocean",
                "rho_atm",
                "phi",
                "pi",
            ),
        )
        return cls(params=params, expression=compiled)

    def q(self, N, H, rho_de, rho_m, phi=None, pi=None):
        if phi is None:
            phi = 0.0
        if pi is None:
            pi = 0.0
        return self.expression(
            self.params,
            N=N,
            H=H,
            rho_de=rho_de,
            rho_m=rho_m,
            rho_ocean=rho_de,
            rho_atm=rho_m,
            phi=phi,
            pi=pi,
        )

    def q_over_h(self, N, H, rho_de, rho_m, phi=None, pi=None):
        return self.q(N, H, rho_de, rho_m, phi=phi, pi=pi) / jnp.maximum(jnp.abs(H), EPS)


def build_interaction(config: Mapping | None) -> Interaction:
    """Create an interaction model from a config dictionary."""

    if not config:
        return NoInteraction()
    kind = str(config.get("type", config.get("name", "none"))).lower()
    params = _numeric_params(config)
    if kind in {"none", "off", "zero"}:
        return NoInteraction(params=params)
    if kind in {"beta_rho_de_rho_m", "rho_product", "beta_product"}:
        return BetaRhoDERhoMInteraction(params=params)
    if kind in {"beta_h_de", "beta_h_rho_de", "h_de"}:
        return BetaHDEInteraction(params=params)
    if kind in {"custom", "expression", "q_term"}:
        expression = config.get("expression", config.get("form"))
        if not expression:
            raise ValueError("Custom interaction requires an 'expression' or 'form' field.")
        try:
            return CustomExpressionInteraction.from_yaml(params=params, expression=expression)
        except ExpressionError as exc:
            raise ValueError(f"Invalid custom interaction expression: {exc}") from exc
    raise ValueError(f"Unknown interaction type: {kind}")


def _strip_assignment(expression: str) -> str:
    """Allow paper-style plugin strings such as ``Q = ...``."""

    if "=" in expression:
        lhs, rhs = expression.split("=", 1)
        if lhs.strip().isidentifier():
            return rhs.strip()
    return expression
