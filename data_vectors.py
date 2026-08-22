"""Compressed cosmological data vectors for CosmoTwin response-matrix work.

Sources (document in papers):
  - Planck 2018 TT,TE,EE+lowE+lensing (Planck Collaboration VI 2020):
      H0 = 67.4 ± 0.5 km/s/Mpc, Ω_m = 0.315 ± 0.007, S8 = 0.834 ± 0.016
  - SH0ES Cepheid-SN Ia (Riess et al. 2022):
      H0 = 73.04 ± 1.04 km/s/Mpc
  - DES Y3 / KiDS-like S8 (representative weak-lensing):
      S8 = 0.776 ± 0.017  (DES Y3 3x2pt-ish central; see Abbott et al.)
  - DESI DR2 BAO (Abdul-Karim et al. 2025 / cosmography compilations):
      selected DM/rd, DH/rd points with diagonal σ (full cov later)

These are *compressed* summaries for response-matrix diagnostics, not a
replacement for full Planck plik / DESI likelihoods.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class CompressedDataVector:
    names: tuple[str, ...]
    values: jnp.ndarray
    sigma: jnp.ndarray
    source: str

    @property
    def covariance(self) -> jnp.ndarray:
        """Diagonal covariance (upgrade to full BAO block cov later)."""
        return jnp.diag(self.sigma ** 2)

    def as_dict(self) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, self.values)}


def planck_lcdm_compressed() -> CompressedDataVector:
    """Planck 2018 baseline ΛCDM derived parameters."""
    names = ("H0_cmb", "Omega_m", "S8_cmb")
    values = jnp.array([67.4, 0.315, 0.834])
    sigma = jnp.array([0.5, 0.007, 0.016])
    return CompressedDataVector(
        names=names,
        values=values,
        sigma=sigma,
        source="Planck 2018 TT,TE,EE+lowE+lensing (Planck Collaboration VI 2020)",
    )


def shoes_h0() -> CompressedDataVector:
    names = ("H0_local",)
    values = jnp.array([73.04])
    sigma = jnp.array([1.04])
    return CompressedDataVector(
        names=names,
        values=values,
        sigma=sigma,
        source="SH0ES Cepheid+SN Ia (Riess et al. 2022)",
    )


def weak_lensing_s8() -> CompressedDataVector:
    names = ("S8_wl",)
    values = jnp.array([0.776])
    sigma = jnp.array([0.017])
    return CompressedDataVector(
        names=names,
        values=values,
        sigma=sigma,
        source="DES Y3 / KiDS-class weak lensing (compressed representative)",
    )


def desi_dr2_bao_diagonal() -> CompressedDataVector:
    """Selected DESI DR2 BAO ratios (diagonal σ; correlations omitted).

    Values from DESI DR2 cosmography compilations (z=0.51, 0.70, 1.32).
    """
    names = (
        "DM_rd_z0.51",
        "DH_rd_z0.51",
        "DM_rd_z0.70",
        "DH_rd_z0.70",
        "DM_rd_z1.32",
        "DH_rd_z1.32",
    )
    values = jnp.array([13.587, 21.862, 17.350, 19.455, 27.600, 14.176])
    sigma = jnp.array([0.168, 0.428, 0.179, 0.333, 0.324, 0.224])
    return CompressedDataVector(
        names=names,
        values=values,
        sigma=sigma,
        source="DESI DR2 BAO (diagonal; cosmography table)",
    )


def tension_data_vector() -> CompressedDataVector:
    """Combined compressed vector for η / chi2 diagnostics.

    Ordering is the contract used by likelihood.predict_tension_vector.
    """
    planck = planck_lcdm_compressed()
    shoes = shoes_h0()
    wl = weak_lensing_s8()
    # Core tension-relevant subset (keep BAO for later full wire):
    names = ("H0_cmb", "H0_local", "Omega_m", "S8_cmb", "S8_wl")
    values = jnp.array([
        float(planck.values[0]),
        float(shoes.values[0]),
        float(planck.values[1]),
        float(planck.values[2]),
        float(wl.values[0]),
    ])
    sigma = jnp.array([
        float(planck.sigma[0]),
        float(shoes.sigma[0]),
        float(planck.sigma[1]),
        float(planck.sigma[2]),
        float(wl.sigma[0]),
    ])
    return CompressedDataVector(
        names=names,
        values=values,
        sigma=sigma,
        source="Planck2018 + SH0ES2022 + DES-Y3-like S8 (compressed)",
    )


def h0_tension_sigma() -> float:
    """Planck vs SH0ES tension in units of combined σ."""
    d = tension_data_vector()
    idx_c = d.names.index("H0_cmb")
    idx_l = d.names.index("H0_local")
    delta = float(d.values[idx_l] - d.values[idx_c])
    sig = float(jnp.sqrt(d.sigma[idx_c] ** 2 + d.sigma[idx_l] ** 2))
    return delta / sig
