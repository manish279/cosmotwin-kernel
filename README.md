# CosmoTwin Kernel

**Modular Differentiable Physics Engine for Early Dark Energy, Inertial Drag, Response-Matrix Tension Diagnostics, and Multi-Domain Digital Twins**

JAX + Diffrax open-source kernel implementing:

- Modified Steep Exponential (MSE) EDE with **independent σ and φc**
- Axion-like and **two-field axion EDE** (Poulin et al. 2026 parameterization)
- Interacting dark-sector Q-term drag
- Linear CDM growth with drag back-reaction
- **Response-matrix diagnostic** (η explainability, SVD modes)
- Spacecraft trajectory corrections with cosmological effects
- YAML plugin system for custom potentials / interactions

## Highlights

- Fully differentiable background ODE (`jax.grad` / `jax.jacobian` through EDE)
- `N = ln a` cosmological time
- Multi-field state vector `[φ₁, π₁, φ₂, π₂, ρ_m, ρ_r]`
- Observables contract: H(z), f_EDE, χ(z), f, S8 proxy
- Response matrix: J = ∂O/∂θ → η, rank, SVD modes
- Cross-validated against CAMB / CLASS / CLASS_EDE (see validation notes in Notion)

## Installation

```bash
git clone https://github.com/manish279/cosmotwin-kernel.git
cd cosmotwin-kernel
pip install -e ".[dev]"
python -m pytest -q
```

## Quickstart

```python
from kernel import CosmoTwinKernel
from observables import f_EDE_peak, default_observable_vector

k = CosmoTwinKernel("default_cosmology.yaml")
bg = k.simulate_background()
print("Ω_EDE peak:", float(f_EDE_peak(bg)))

pert = k.simulate_perturbations(bg)
obs = default_observable_vector(bg, pert)
print(obs.as_dict())
```

### Two-field axion EDE (Poulin 2026)

```python
from multifield import simulate_multifield_background
from plugins import load_yaml_config
from integrators import SolverConfig

cfg = load_yaml_config("two_field_ede.yaml")
result = simulate_multifield_background(cfg, SolverConfig())
print("ω_φ total peak:", float(result.omega_phi_total.max()))
print("ω_φ1 / ω_φ2 peaks:", float(result.omega_phi1.max()), float(result.omega_phi2.max()))
```

### Response-matrix η comparison

```bash
python examples/eta_comparison.py
```

## Repository layout

| File | Role |
|------|------|
| `background.py` | FRW + Klein-Gordon (grad-safe) |
| `multifield.py` | 2-field axion EDE state |
| `potentials.py` | MSE, axion-like, two-field, custom AST |
| `interactions.py` | Q-term plugins |
| `observables.py` | H(z), f_EDE, χ, S8 contract |
| `response_matrix.py` | η, SVD, model-family comparison |
| `perturbations.py` | Linear growth + drag |
| `trajectory.py` | Spacecraft + cosmological drag |
| `kernel.py` | Public API |
| `two_field_ede.yaml` | Poulin 2026 defaults |
| `lcdm.yaml` | ΛCDM baseline |
| `tests/test_core.py` | 12 unit tests incl. `jax.grad` |
| `examples/eta_comparison.py` | M0 vs M1 η diagnostic |

## Paper targets

1. **JOSS** — software paper (packaging + tests + validation)
2. **PRD/JCAP** — response-matrix of the dark sector + multi-field MSE/axion EDE
3. Opportunistic barotropic vs EDE Fisher letter

## Citation

```bibtex
@misc{malik2026cosmotwin,
  author = {Manish Malik},
  title  = {CosmoTwin Kernel: Modular Differentiable Physics Engine for EDE and Digital Twins},
  year   = {2026},
  url    = {https://github.com/manish279/cosmotwin-kernel}
}
```

## License

MIT — see `LICENSE`.
