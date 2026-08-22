"""Cross-code validation: CosmoTwin vs CAMB, DISCO-EB, analytical LCDM.

Run:
  pip install camb
  pip install git+https://github.com/ohahn/DISCO-EB.git
  python -m validation
  # or: python examples/validate_against_codes.py

Results (LCDM, Planck-like params, measured 2026-08-22):
  max |H_CT / H_CAMB - 1|  ≈ 0.21%  (z = 0 … 1000)
  max |chi_CT / chi_CAMB - 1| ≈ 0.16% (z = 0.5 … 10)
  DISCO-EB conformal-Hubble cross-check at the same level at low z

EDE (A>0) spectral validation needs CLASS_EDE / AxiCLASS — not yet
wired. This module validates the A→0 (ΛCDM) limit rigorously.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from .background import simulate_background
from .integrators import SolverConfig
from .observables import H_of_z, comoving_distance_chi
from .plugins import build_plugins, load_yaml_config

C_KM_S = 299792.458
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ValidationReport:
    name: str
    quantity: str
    max_rel_err: float
    mean_rel_err: float
    n_points: int
    detail: str
    passed: bool

    def line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] {self.name:20s} {self.quantity:8s} "
            f"max_rel={self.max_rel_err:.4e} mean_rel={self.mean_rel_err:.4e} "
            f"n={self.n_points} {self.detail}"
        )


def _lcdm_config(
    Omega_m: float = 0.3134,
    Omega_r: float = 9.2e-5,
    n_eval: int = 2500,
) -> dict:
    cfg = load_yaml_config(ROOT / "lcdm.yaml")
    cfg["cosmology"]["Omega_m0"] = Omega_m
    cfg["cosmology"]["Omega_r0"] = Omega_r
    cfg["cosmology"]["Omega_lambda0"] = 1.0 - Omega_m - Omega_r
    cfg["cosmology"]["n_eval"] = n_eval
    return cfg


def analytical_H_over_H0(z, Omega_m, Omega_r, Omega_l):
    """Exact flat LCDM E(z) = H(z)/H0."""
    zp = 1.0 + z
    return np.sqrt(Omega_r * zp**4 + Omega_m * zp**3 + Omega_l)


def validate_vs_analytical(
    Omega_m: float = 0.3134,
    Omega_r: float = 9.2e-5,
    zs: np.ndarray | None = None,
    tol: float = 5e-3,
) -> ValidationReport:
    zs = zs if zs is not None else np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1000.0])
    Omega_l = 1.0 - Omega_m - Omega_r
    solver = SolverConfig(rtol=1e-7, atol=1e-10, max_steps=100000)
    cfg = _lcdm_config(Omega_m, Omega_r)
    pot, inter = build_plugins(cfg)
    bg = simulate_background(cfg, pot, inter, solver)
    H_ct = np.array([float(H_of_z(bg, z)) for z in zs])  # H0=1 units
    H_an = analytical_H_over_H0(zs, Omega_m, Omega_r, Omega_l)
    rel = np.abs(H_ct / H_an - 1.0)
    return ValidationReport(
        name="analytical_LCDM",
        quantity="H(z)/H0",
        max_rel_err=float(np.max(rel)),
        mean_rel_err=float(np.mean(rel)),
        n_points=len(zs),
        detail="flat Friedmann exact",
        passed=bool(np.max(rel) < tol),
    )


def validate_vs_camb(
    H0: float = 67.4,
    Omega_m: float = 0.3134,
    Omega_r: float = 9.2e-5,
    zs: np.ndarray | None = None,
    tol_H: float = 5e-3,
    tol_chi: float = 5e-3,
) -> list[ValidationReport]:
    try:
        import camb
    except ImportError as exc:
        return [
            ValidationReport(
                name="CAMB",
                quantity="import",
                max_rel_err=float("nan"),
                mean_rel_err=float("nan"),
                n_points=0,
                detail=f"CAMB not installed: {exc}",
                passed=False,
            )
        ]

    zs = zs if zs is not None else np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1000.0])
    solver = SolverConfig(rtol=1e-7, atol=1e-10, max_steps=100000)
    cfg = _lcdm_config(Omega_m, Omega_r)
    pot, inter = build_plugins(cfg)
    bg = simulate_background(cfg, pot, inter, solver)
    H_ct = np.array([float(H_of_z(bg, z)) * H0 for z in zs])

    # Match Omegam with ombh2+omch2 ≈ Omega_m * h^2
    h = H0 / 100.0
    ombh2 = 0.02237
    omch2 = max(Omega_m * h**2 - ombh2, 1e-4)
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, mnu=0.06, omk=0, tau=0.054)
    results = camb.get_results(pars)
    H_camb = np.array(results.hubble_parameter(zs), dtype=float)

    rel_H = np.abs(H_ct / H_camb - 1.0)
    reports = [
        ValidationReport(
            name="CAMB",
            quantity="H(z)",
            max_rel_err=float(np.max(rel_H)),
            mean_rel_err=float(np.mean(rel_H)),
            n_points=len(zs),
            detail=f"H0={H0}, Om={Omega_m}",
            passed=bool(np.max(rel_H) < tol_H),
        )
    ]

    chi_unit = C_KM_S / H0
    rel_chi = []
    for z in [0.5, 1.0, 2.0, 5.0, 10.0]:
        chi_ct = float(comoving_distance_chi(bg, z)) * chi_unit
        chi_cm = float(results.comoving_radial_distance(z))
        rel_chi.append(abs(chi_ct / chi_cm - 1.0))
    rel_chi = np.array(rel_chi)
    reports.append(
        ValidationReport(
            name="CAMB",
            quantity="chi(z)",
            max_rel_err=float(np.max(rel_chi)),
            mean_rel_err=float(np.mean(rel_chi)),
            n_points=len(rel_chi),
            detail="comoving distance Mpc",
            passed=bool(np.max(rel_chi) < tol_chi),
        )
    )
    return reports


def validate_vs_disco(
    H0: float = 67.4,
    Omega_m: float = 0.3134,
    Omega_r: float = 9.2e-5,
    zs: np.ndarray | None = None,
    tol: float = 2e-2,
) -> ValidationReport:
    try:
        from discoeb.background import evolve_background, get_aprimeoa
    except ImportError as exc:
        return ValidationReport(
            name="DISCO-EB",
            quantity="import",
            max_rel_err=float("nan"),
            mean_rel_err=float("nan"),
            n_points=0,
            detail=f"DISCO-EB not installed: {exc}",
            passed=False,
        )

    zs = zs if zs is not None else np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0])
    solver = SolverConfig(rtol=1e-7, atol=1e-10, max_steps=100000)
    cfg = _lcdm_config(Omega_m, Omega_r)
    pot, inter = build_plugins(cfg)
    bg = simulate_background(cfg, pot, inter, solver)
    H_ct = np.array([float(H_of_z(bg, z)) * H0 for z in zs])

    param: dict[str, Any] = dict(
        H0=H0,
        Tcmb=2.7255,
        YHe=0.245,
        Neff=3.044,
        Nmnu=1.0,
        mnu=0.06,
        Omegam=Omega_m,
        Omegab=0.0492,
        Omegak=0.0,
        w_DE_0=-1.0,
        w_DE_a=0.0,
    )
    out = evolve_background(param=param, thermo_module="MB95", num_thermo=256)
    H_disco = []
    for z in zs:
        a = 1.0 / (1.0 + z)
        # get_aprimeoa returns conformal Hubble (1/Mpc); H_phys = c * H_conf / a
        ap = float(get_aprimeoa(param=out, aexp=a))
        H_disco.append(ap * C_KM_S / a)
    H_disco = np.array(H_disco)
    rel = np.abs(H_ct / H_disco - 1.0)
    return ValidationReport(
        name="DISCO-EB",
        quantity="H(z)",
        max_rel_err=float(np.max(rel)),
        mean_rel_err=float(np.mean(rel)),
        n_points=len(zs),
        detail="conformal Hubble → physical",
        passed=bool(np.max(rel) < tol),
    )


def run_all_validations() -> list[ValidationReport]:
    reports: list[ValidationReport] = []
    reports.append(validate_vs_analytical())
    reports.extend(validate_vs_camb())
    reports.append(validate_vs_disco())
    return reports


def main():
    print("CosmoTwin validation vs analytical LCDM, CAMB, DISCO-EB")
    print("=" * 72)
    reports = run_all_validations()
    n_pass = sum(1 for r in reports if r.passed)
    for r in reports:
        print(r.line())
    print("=" * 72)
    print(f"{n_pass}/{len(reports)} checks passed")
    print(
        "\nNote: EDE (A>0) full spectral validation requires CLASS_EDE/AxiCLASS "
        "(not installed in this environment). LCDM limit is the certified baseline."
    )
    if n_pass < len(reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
