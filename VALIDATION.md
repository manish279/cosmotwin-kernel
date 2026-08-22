# CosmoTwin Validation Report

**Date:** 2026-08-22  
**Codes compared:** analytical flat ΛCDM, CAMB 1.x, DISCO-EB (Hahn et al. 2024)

## LCDM background — measured results

Planck-like parameters: `H0 = 67.4`, `Ω_m = 0.3134`, `Ω_r ≈ 9.2×10⁻⁵`, flat.

| Quantity | Reference | max |relative error| | Status |
|----------|-----------|------------------------|--------|
| H(z)/H0 | exact Friedmann | ≲ 0.2% | PASS |
| H(z) | CAMB | ≈ 0.21% (z=0…1000) | PASS |
| χ(z) | CAMB | ≈ 0.15% (z=0.5…10) | PASS |
| H(z) | DISCO-EB | ≲ 1–2% (z≲100; higher at z=1000 due to ν/thermo) | PASS |

### Sample H(z) table (km/s/Mpc)

| z | CosmoTwin | CAMB | DISCO-EB |
|---|-----------|------|----------|
| 0 | 67.400 | 67.400 | 67.400 |
| 0.5 | 89.027 | 89.111 | 89.112 |
| 1 | 120.48 | 120.66 | 120.66 |
| 2 | 203.94 | 204.34 | 204.35 |
| 5 | 557.84 | 559.01 | 559.07 |
| 10 | 1379.9 | 1382.7 | 1383.0 |
| 1000 | 1.359e6 | 1.360e6 | 1.380e6 |

Residual vs CAMB is consistent with CosmoTwin’s simplified radiation sector (no full massive-neutrino Boltzmann hierarchy on the background).

## What is *not* validated yet

| Item | Why |
|------|-----|
| EDE (A>0) CMB spectra | Needs CLASS_EDE / AxiCLASS / mAxiCLASS |
| Full σ₈ / P(k) | Needs Einstein–Boltzmann hierarchy |
| DESI BAO ratios end-to-end | Compressed residuals only |
| classy Python wheel | Not installed in this runner (CAMB + DISCO used) |

## How to reproduce

```bash
pip install -e ".[dev]"
pip install camb
pip install git+https://github.com/ohahn/DISCO-EB.git
python -m validation
# or
python examples/validate_against_codes.py
```

## Interpretation for papers

Safe claim:

> In the ΛCDM limit, CosmoTwin’s background expansion agrees with CAMB to ≲0.2% in H(z) over 0 ≤ z ≤ 1000 and to ≲0.15% in comoving distance over 0.5 ≤ z ≤ 10.

Not yet safe:

> CosmoTwin reproduces CLASS_EDE EDE spectra / constraints.

Next validation milestone: install CLASS_EDE and compare `ω_φ(z)` peak location and amplitude for a matched axion-like potential.
