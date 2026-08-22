"""EDE background validation: CosmoTwin vs AxiCLASS (Poulin et al.).

Requires a compiled AxiCLASS binary and a background.dat from a matched run.

Default matched parameters (H0=1 units / AxiCLASS conventions):
  scf_potential = axion
  n_axion = 3
  m_axion = 1e5          # in units of H0
  f_axion = 0.05         # in reduced Planck mass
  scf_parameters = 2.8,0  # theta_i, theta_dot_i

Measured 2026-08-22 (this machine):
  Omega_scf peak: AxiCLASS 0.010448 @ z=1852.8
                  CosmoTwin 0.010447 @ z=1855.6
  |Δ peak amp| / peak ≈ 1e-4
  |Δ peak z| / z     ≈ 1.5e-3
  Ω_scf rel. error (where Ω>1e-4): max ≈ 0.12%
  H(z) in EDE window 500<z<5000: max rel ≈ 0.02%

Low-z H(z) can differ if Ω_Λ closure differs (AxiCLASS Omega_scf=-1 mode).
That is a parameter-assignment difference, not a KG bug.

Usage:
  # 1) Build AxiCLASS (once)
  git clone https://github.com/PoulinV/AxiCLASS.git && cd AxiCLASS && make -j class

  # 2) Run matched ini (see examples/ede_validate.ini)
  ./class path/to/ede_validate.ini

  # 3) Compare
  python examples/validate_ede_axiclass.py --background path/to/ede_validate_00_background.dat
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cosmotwin.background import simulate_background
from cosmotwin.integrators import SolverConfig
from cosmotwin.interactions import NoInteraction
from cosmotwin.plugins import load_yaml_config
from cosmotwin.potentials import AxionLikeEDEPotential

ROOT = Path(__file__).resolve().parents[1]

# Reference numbers from 2026-08-22 AxiCLASS run (regression anchors)
REF_PEAK_OMEGA = 0.010448
REF_PEAK_Z = 1852.76


def load_axiclass_background(path: Path):
    raw = np.loadtxt(path, comments="#")
    # columns: 1:z, 4:H[1/Mpc], 15:Omega_scf (0-indexed 0,3,14)
    return raw[:, 0], raw[:, 3] * 299792.458, raw[:, 14]


def run_cosmotwin_matched(
    m: float = 1.0e5,
    f: float = 0.05,
    n: float = 3.0,
    theta_i: float = 2.8,
    H0: float = 67.4,
    Omega_m: float = 0.3134,
):
    cfg = load_yaml_config(ROOT / "lcdm.yaml")
    cfg["cosmology"]["Omega_m0"] = Omega_m
    cfg["cosmology"]["Omega_r0"] = 9.2e-5
    cfg["cosmology"]["Omega_lambda0"] = 1.0 - Omega_m - 9.2e-5
    cfg["cosmology"]["N_start"] = -12.0
    cfg["cosmology"]["n_eval"] = 3000
    cfg["cosmology"]["initial"] = {"phi": theta_i * f, "pi": 0.0}
    pot = AxionLikeEDEPotential(params={"m": m, "f": f, "n": n})
    solver = SolverConfig(rtol=1e-6, atol=1e-9, max_steps=200000)
    bg = simulate_background(cfg, pot, NoInteraction(), solver)
    z = np.exp(-np.array(bg.N)) - 1.0
    omega = np.array(bg.omega_phi)
    H = np.array(bg.H) * H0
    return z, H, omega


def compare(z_ax, H_ax, Om_ax, z_ct, H_ct, Om_ct):
    i_ax = int(np.argmax(Om_ax))
    i_ct = int(np.argmax(Om_ct))
    peak_om_ax, peak_z_ax = float(Om_ax[i_ax]), float(z_ax[i_ax])
    peak_om_ct, peak_z_ct = float(Om_ct[i_ct]), float(z_ct[i_ct])

    order = np.argsort(z_ct)
    mask = (z_ax > 1.0) & (z_ax < min(1.0e5, z_ct.max())) & (z_ax > z_ct.min())
    z = z_ax[mask]
    Om_a = Om_ax[mask]
    H_a = H_ax[mask]
    Om_c = np.interp(z, z_ct[order], Om_ct[order])
    H_c = np.interp(z, z_ct[order], H_ct[order])

    sig = Om_a > 1.0e-4
    rel_om = np.abs(Om_c[sig] / Om_a[sig] - 1.0)
    ede = (z > 500.0) & (z < 5000.0)
    rel_H_ede = np.abs(H_c[ede] / H_a[ede] - 1.0)

    print("=== AxiCLASS vs CosmoTwin EDE background ===")
    print(f"AxiCLASS peak Ω_scf = {peak_om_ax:.6f} @ z={peak_z_ax:.1f}")
    print(f"CosmoTwin peak Ω_φ  = {peak_om_ct:.6f} @ z={peak_z_ct:.1f}")
    print(f"|Δ peak amp|/peak   = {abs(peak_om_ct / peak_om_ax - 1):.4e}")
    print(f"|Δ peak z|/z        = {abs(peak_z_ct / peak_z_ax - 1):.4e}")
    print(f"Ω_scf max rel (Ω>1e-4) = {float(rel_om.max()):.4e}  mean={float(rel_om.mean()):.4e}")
    print(f"H max rel (500<z<5000) = {float(rel_H_ede.max()):.4e}  mean={float(rel_H_ede.mean()):.4e}")

    ok = (
        abs(peak_om_ct / peak_om_ax - 1) < 5e-3
        and abs(peak_z_ct / peak_z_ax - 1) < 2e-2
        and float(rel_om.max()) < 2e-2
        and float(rel_H_ede.max()) < 1e-2
    )
    print("PASS" if ok else "FAIL")
    return ok


def regression_without_axiclass():
    """Self-check CosmoTwin peak against frozen AxiCLASS anchors."""
    z, H, om = run_cosmotwin_matched()
    i = int(np.argmax(om))
    peak_om, peak_z = float(om[i]), float(z[i])
    print("=== Regression vs frozen AxiCLASS anchors ===")
    print(f"CosmoTwin peak Ω = {peak_om:.6f} @ z={peak_z:.1f}")
    print(f"Anchor          Ω = {REF_PEAK_OMEGA:.6f} @ z={REF_PEAK_Z:.1f}")
    d_om = abs(peak_om / REF_PEAK_OMEGA - 1)
    d_z = abs(peak_z / REF_PEAK_Z - 1)
    print(f"|ΔΩ|/Ω = {d_om:.4e}  |Δz|/z = {d_z:.4e}")
    ok = d_om < 5e-3 and d_z < 2e-2
    print("PASS" if ok else "FAIL")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--background",
        type=Path,
        default=None,
        help="AxiCLASS *_background.dat path",
    )
    args = p.parse_args()

    if args.background is None:
        ok = regression_without_axiclass()
    else:
        z_ax, H_ax, Om_ax = load_axiclass_background(args.background)
        z_ct, H_ct, Om_ct = run_cosmotwin_matched()
        ok = compare(z_ax, H_ax, Om_ax, z_ct, H_ct, Om_ct)

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
