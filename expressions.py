"""Safe expression compiler for YAML-defined physics plugins.

The plugin loader accepts small mathematical expressions such as
``beta * H * rho_de``.  They are parsed with ``ast`` and evaluated with an
allow-list of JAX functions.  This keeps runtime plugins flexible without
allowing imports, attributes, subscripts, or arbitrary Python execution.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import jax.numpy as jnp


SAFE_FUNCTIONS: dict[str, Callable] = {
    "abs": jnp.abs,
    "arctan": jnp.arctan,
    "clip": jnp.clip,
    "cos": jnp.cos,
    "cosh": jnp.cosh,
    "exp": jnp.exp,
    "log": jnp.log,
    "maximum": jnp.maximum,
    "minimum": jnp.minimum,
    "power": jnp.power,
    "sin": jnp.sin,
    "sinh": jnp.sinh,
    "sqrt": jnp.sqrt,
    "tanh": jnp.tanh,
    "where": jnp.where,
}

SAFE_CONSTANTS = {
    "pi": jnp.pi,
    "e": jnp.e,
}

ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
)


class ExpressionError(ValueError):
    """Raised when a YAML expression is not part of the safe subset."""


class _Validator(ast.NodeVisitor):
    def __init__(self, allowed_names: set[str]):
        self.allowed_names = allowed_names

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, ALLOWED_NODES):
            raise ExpressionError(f"Unsupported expression node: {type(node).__name__}")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in self.allowed_names:
            raise ExpressionError(f"Unknown name in expression: {node.id}")

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name):
            raise ExpressionError("Only direct calls to allow-listed functions are supported.")
        if node.func.id not in SAFE_FUNCTIONS:
            raise ExpressionError(f"Unsupported function in expression: {node.func.id}")
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ExpressionError("Starred keyword arguments are not supported.")
        self.generic_visit(node)


@dataclass(frozen=True)
class CompiledExpression:
    """Callable JAX expression compiled from a safe YAML string."""

    expression: str
    parameter_names: tuple[str, ...]
    variable_names: tuple[str, ...]

    def __post_init__(self) -> None:
        allowed = set(self.parameter_names) | set(self.variable_names)
        allowed |= set(SAFE_FUNCTIONS) | set(SAFE_CONSTANTS)
        tree = ast.parse(self.expression, mode="eval")
        _Validator(allowed).visit(tree)
        object.__setattr__(self, "_code", compile(tree, "<cosmotwin-plugin>", "eval"))

    def __call__(self, params: Mapping[str, float], **variables):
        env = dict(SAFE_FUNCTIONS)
        env.update(SAFE_CONSTANTS)
        env.update({name: jnp.asarray(params[name]) for name in self.parameter_names})
        env.update(variables)
        return eval(self._code, {"__builtins__": {}}, env)


def compile_expression(
    expression: str,
    parameters: Mapping[str, float] | Iterable[str],
    variables: Iterable[str],
) -> CompiledExpression:
    """Compile a JAX-compatible expression from YAML plugin content."""

    normalized_expression = expression.replace("^", "**")
    if isinstance(parameters, Mapping):
        parameter_names = tuple(parameters.keys())
    else:
        parameter_names = tuple(parameters)
    return CompiledExpression(
        expression=normalized_expression,
        parameter_names=parameter_names,
        variable_names=tuple(variables),
    )
