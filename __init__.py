"""CosmoTwin Kernel public API."""

from jax import config as _jax_config

_jax_config.update("jax_enable_x64", True)

__version__ = "0.2.0"

from .kernel import CosmoTwinKernel
from .plugins import ConfigError, load_yaml_config
from .potentials import (
    MSEEDEPotential,
    CustomExpressionPotential,
    AxionLikeEDEPotential,
    TwoFieldAxionEDEPotential,
)
from .interactions import (
    BetaHDEInteraction,
    BetaRhoDERhoMInteraction,
    CustomExpressionInteraction,
)
from .observables import (
    ObservableVector,
    default_observable_vector,
    f_EDE_peak,
    H_of_z,
    S8_proxy,
)
from .response_matrix import (
    ResponseMatrixResult,
    analyze_response,
    compare_model_families,
    explainability_fraction,
)
from .multifield import (
    MultiFieldResult,
    FieldSpec,
    simulate_multifield_background,
    parse_field_specs,
)

__all__ = [
    "CosmoTwinKernel",
    "ConfigError",
    "load_yaml_config",
    "MSEEDEPotential",
    "CustomExpressionPotential",
    "AxionLikeEDEPotential",
    "TwoFieldAxionEDEPotential",
    "BetaHDEInteraction",
    "BetaRhoDERhoMInteraction",
    "CustomExpressionInteraction",
    "ObservableVector",
    "default_observable_vector",
    "f_EDE_peak",
    "H_of_z",
    "S8_proxy",
    "ResponseMatrixResult",
    "analyze_response",
    "compare_model_families",
    "explainability_fraction",
    "MultiFieldResult",
    "FieldSpec",
    "simulate_multifield_background",
    "parse_field_specs",
]
