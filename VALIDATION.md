# CosmoTwin Validation Report

**Date:** 2026-08-22  
**Codes:** analytical ΛCDM, CAMB, DISCO-EB, **AxiCLASS (Poulin et al.)**

---

## 1. LCDM background

Parameters: `H0 = 67.4`, `Ω_m = 0.3134`, `Ω_r ≈ 9.2×10⁻⁵`, flat.

| Quantity | Reference | max |relative error| |
|----------|-----------|------------------------|
| H(z)/H0 | exact Friedmann | ≲ 10⁻⁵ |
| H(z) | CAMB | ≈ **0.21%** (0 ≤ z ≤ 1000) |
| χ(z) | CAMB | ≈ **0.16%** (0.5 ≤ z ≤ 10) |
| H(z) | DISCO-EB | ≈ **0.30%** (z ≤ 100) |

Reproduce:
```bash
pip install camb
pip install git+https://github.com/ohahn/DISCO-EB.git
python examples/validate_against_codes.py
```

---

## 2. Axion-like EDE vs AxiCLASS

Matched potential:

```text
V(φ) = m² f² [1 − cos(φ/f)]^n
n = 3,  m = 10⁵ H₀,  f = 0.05 m_Pl,  θᵢ = φᵢ/f = 2.8,  θ̇ᵢ = 0
```

| Quantity | AxiCLASS | CosmoTwin | Relative difference |
|----------|----------|-----------|---------------------|
| peak Ω_scf / Ω_φ | **0.010448** | **0.010447** | **≈ 0.01%** |
| peak redshift z | **1852.8** | **1855.6** | **≈ 0.15%** |
| Ω (where Ω>10⁻⁴) | — | — | max ≈ **0.12%** |
| H(z) in 500 < z < 5000 | — | — | max ≈ **0.02%** |

Reproduce:
```bash
# build AxiCLASS once
git clone https://github.com/PoulinV/AxiCLASS.git && cd AxiCLASS && make -j class
./class /path/to/cosmotwin-kernel/examples/ede_validate.ini

python examples/validate_ede_axiclass.py \
  --background output/ede_validate_00_background.dat

# or regression only (no AxiCLASS binary needed):
python examples/validate_ede_axiclass.py
```

**Note on low-z H(z):** With AxiCLASS `Omega_scf = -1` (closure by the scalar), late-time DE assignment differs slightly from CosmoTwin’s fixed `Ω_Λ`. The Klein–Gordon / early-EDE sector is what this test certifies; low-z H residuals are a closure convention, not a KG error.

---

## 3. Safe paper claims

> In the ΛCDM limit, CosmoTwin’s background expansion agrees with CAMB to ≲0.2% in H(z) for 0 ≤ z ≤ 1000.

> For a matched axion-like EDE potential (n=3, m=10⁵ H₀, f=0.05 m_Pl, θᵢ=2.8), CosmoTwin reproduces the AxiCLASS Ω_scf peak amplitude to ≈0.01% and the peak redshift to ≈0.15%.

## 4. Not yet validated

| Item | Status |
|------|--------|
| Full CMB Cℓ for EDE | Needs AxiCLASS harmonic output + CosmoTwin Boltzmann (absent) |
| Multi-field mAxiCLASS | Background multi-field exists; no AxiCLASS multi-field cross-check yet |
| σ₈ / P(k) | No EB hierarchy in CosmoTwin |
| CLASS_EDE fluid-mode shooting (f_EDE, z_c) | Different parameterization path |
