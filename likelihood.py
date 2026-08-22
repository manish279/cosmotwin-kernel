"""Compressed Gaussian likelihood + residual builder + candl adapter stub.

Design:
  - CosmoTwin works in H0=1 units for the ODE. Physical H0 is mapped via an
    effective early-universe shift calibrated to the literature scaling
    ΔH0 ≈ α * f_EDE_peak  (α ~ 50–100 km/s/Mpc per unit f_EDE; we use 80
    as a transparent default documented in the paper).
  - S8_model uses the growth-based S8_proxy.
  - Omega_m from background.omega_m[-1].

candl interface:
  Full CMB spectra need a Boltzmann solver. The CandlAdapter provides the
  hook shape: theory_dict → logL, so a future CLASS/CAMB/candl backend can
  plug in without changing the response-matrix layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

import jax
import jax.numpy as jnp

from .background import BackgroundResult
from .data_vectors import CompressedDataVector, tension_data_vector
from .observables import S8_proxy, f_EDE_peak
from .perturbations import PerturbationResult


# Literature-motivated mapping: EDE fraction → upward H0 shift (km/s/Mpc).
# Order-of-magnitude from Poulin et al. EDE analyses (f_EDE~0.1 → ΔH0~5–10).
DEFAULT_ALPHA_H0 = 80.0  # km/s/Mpc per unit f_EDE
H0_PLANCK_LCDM = 67.4


@dataclass(frozen=True)
class LikelihoodResult:
    chi2: jnp.ndarray
    residual: jnp.ndarray
    prediction: jnp.ndarray
    data: CompressedDataVector
    names: tuple[str, ...]

    def summary(self) -> dict:
        return {
            "chi2": float(self.chi2),
            "n_obs": len(self.names),
            "residual": {n: float(r) for n, r in zip(self.names, self.residual)},
            "prediction": {n: float(p) for n, p in zip(self.names, self.prediction)},
        }


def predict_tension_vector(
    background: BackgroundResult,
    perturbations: PerturbationResult | None = None,
    alpha_h0: float = DEFAULT_ALPHA_H0,
    h0_base: float = H0_PLANCK_LCDM,
) -> jnp.ndarray:
    """Map CosmoTwin state → compressed prediction vector.

    Order matches tension_data_vector():
      H0_cmb, H0_local, Omega_m, S8_cmb, S8_wl

    H0_cmb: Planck-like early-inferred H0 raised by EDE shift.
    H0_local: model does not change local ladder; fixed at data mean for residual
              construction (EDE does not alter Cepheids). We still include it so
              the residual encodes the tension the model tries to absorb via H0_cmb.
    """
    f_ede = f_EDE_peak(background)
    h0_cmb = h0_base + alpha_h0 * f_ede
    # Local H0 is an external measurement; model prediction for the *ladder*
    # stays at the SH0ES central value so residual on that component is ~0.
    # The tension is then carried by (H0_local - H0_cmb) through the CMB slot.
    h0_local = 73.04
    omega_m = background.omega_m[-1]
    if perturbations is not None:
        s8 = S8_proxy(background, perturbations)
    else:
        s8 = 0.834 * jnp.ones_like(omega_m)
    # CMB-inferred S8 vs WL S8: same model prediction for both slots;
    # residual then captures CMB vs WL tension relative to model.
    return jnp.stack([h0_cmb, h0_local, omega_m, s8, s8])


def gaussian_chi2(residual: jnp.ndarray, covariance: jnp.ndarray) -> jnp.ndarray:
    """χ² = R^T C^{-1} R."""
    inv = jnp.linalg.inv(covariance + 1e-18 * jnp.eye(covariance.shape[0]))
    return residual @ inv @ residual


def evaluate_compressed_likelihood(
    background: BackgroundResult,
    perturbations: PerturbationResult | None = None,
    data: CompressedDataVector | None = None,
    alpha_h0: float = DEFAULT_ALPHA_H0,
) -> LikelihoodResult:
    """Build residual = data - prediction and return χ²."""
    data = data or tension_data_vector()
    pred = predict_tension_vector(
        background, perturbations, alpha_h0=alpha_h0
    )
    residual = data.values - pred
    chi2 = gaussian_chi2(residual, data.covariance)
    return LikelihoodResult(
        chi2=chi2,
        residual=residual,
        prediction=pred,
        data=data,
        names=data.names,
    )


def residual_for_response_matrix(
    background: BackgroundResult,
    perturbations: PerturbationResult | None = None,
    data: CompressedDataVector | None = None,
    alpha_h0: float = DEFAULT_ALPHA_H0,
) -> tuple[jnp.ndarray, jnp.ndarray, tuple[str, ...]]:
    """Convenience: residual, covariance, names for analyze_response."""
    result = evaluate_compressed_likelihood(
        background, perturbations, data=data, alpha_h0=alpha_h0
    )
    return result.residual, result.data.covariance, result.names


class TheoryProvider(Protocol):
    def cmb_spectra(self, params: Mapping) -> Mapping:
        """Return dict with keys like 'tt', 'te', 'ee', 'ell'."""
        ...


@dataclass
class CandlAdapter:
    """Stub adapter for a future candl / cobaya CMB likelihood backend.

    Usage pattern once candl is installed and a Boltzmann backend exists:

        adapter = CandlAdapter(theory=my_class_wrapper, candl_like=candl_obj)
        logL = adapter.log_likelihood(params)

    Until then, falls back to the compressed Gaussian χ² above.
    """

    theory: TheoryProvider | None = None
    candl_like: Callable | None = None
    alpha_h0: float = DEFAULT_ALPHA_H0

    def log_likelihood_compressed(
        self,
        background: BackgroundResult,
        perturbations: PerturbationResult | None = None,
    ) -> jnp.ndarray:
        result = evaluate_compressed_likelihood(
            background, perturbations, alpha_h0=self.alpha_h0
        )
        # Gaussian: logL = -0.5 chi2 - 0.5 log det(2πC)
        cov = result.data.covariance
        logdet = jnp.linalg.slogdet(cov)[1]
        n = cov.shape[0]
        return -0.5 * result.chi2 - 0.5 * logdet - 0.5 * n * jnp.log(2.0 * jnp.pi)

    def log_likelihood(self, params: Mapping) -> float:
        if self.candl_like is None or self.theory is None:
            raise RuntimeError(
                "Full candl path requires theory provider + candl likelihood. "
                "Use log_likelihood_compressed(background, perturbations) for now."
            )
        spectra = self.theory.cmb_spectra(params)
        return float(self.candl_like(spectra, params))
