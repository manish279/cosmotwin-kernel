"""CosmoTwin Kernel public API."""

from jax import config as _jax_config

_jax_config.update("jax_enable_x64", True)

__version__ = "0.1.0"

from .kernel import CosmoTwinKernel
from .plugins import ConfigError, load_yaml_config
from .potentials import MSEEDEPotential, CustomExpressionPotential
from .interactions import (
    BetaHDEInteraction,
    BetaRhoDERhoMInteraction,
    CustomExpressionInteraction,
)

__all__ = [
    "CosmoTwinKernel",
    "ConfigError",
    "load_yaml_config",
    "MSEEDEPotential",
    "CustomExpressionPotential",
    "BetaHDEInteraction",
    "BetaRhoDERhoMInteraction",
    "CustomExpressionInteraction",
]
