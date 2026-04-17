# CosmoTwin Kernel

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-CPU%20%7C%20GPU%20%7C%20TPU-2f7de1.svg)](https://jax.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/manishmalik/cosmotwin-kernel/actions/workflows/ci.yml/badge.svg)](https://github.com/manishmalik/cosmotwin-kernel/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-TBD-b31b1b.svg)](https://arxiv.org/abs/TBD)

CosmoTwin Kernel is a modular differentiable physics engine for inertial-drag modeling across cosmology, astrodynamics, and digital-twin experiments. It implements modified steep exponential early dark energy, interacting dark-sector Q terms, linear CDM perturbation growth, and two-body spacecraft propagation with cosmological corrections.

The repository is designed to accompany:

> Manish Malik, "A Modular Differentiable Physics Engine for Inertial-Drag Modeling: Bridging Cosmological Scalar Fields to Multi-Domain Digital Twins", manuscript for submission, April 17, 2026. arXiv placeholder: [arXiv:TBD](https://arxiv.org/abs/TBD).

CosmoTwin is backend agnostic through JAX. It runs on CPU by default and on GPU/TPU when a matching JAX accelerator build is installed. The package enables JAX 64-bit precision by default because cosmological trajectory corrections can be many orders of magnitude smaller than classical accelerations.

## Highlights

- JAX + Diffrax adaptive ODE integration with stiff-friendly `Kvaerno5` defaults.
- Native `N = ln a` cosmological time coordinate.
- Exact modified steep exponential EDE potential:

```text
V(phi) = V0 exp(-lambda phi) [1 + A exp(-(phi - phi_c)^2 / (2 sigma^2))]
```

- Interacting dark-sector Q terms:

```text
Q = beta rho_de rho_m
Q = beta H rho_de
```

- Manuscript sign convention:

```text
dot(rho_m) + 3 H rho_m = -Q
dot(rho_phi) + 3 H (rho_phi + p_phi) = +Q
```

- Linear CDM growth with phenomenological Q-drag back-reaction.
- Spacecraft trajectory correction:

```text
ddot(r) = a_classical - H0 [Q / (3 H rho_m)] v_pec + a_EDE + a_relativistic
```

- YAML plugin system for custom potentials and interaction terms.
- Ensemble and grid-search utilities for EDE parameter scans.

## Repository Layout

```text
cosmotwin/
  background.py       FRW + Klein-Gordon equations
  perturbations.py    Linear CDM growth with Q back-reaction
  trajectory.py       Two-body spacecraft dynamics plus cosmological corrections
  potentials.py       MSE EDE and custom expression potentials
  interactions.py     Q-term implementations and custom expressions
  plugins.py          YAML loading and plugin construction
  optimization.py     Grid search and ensemble sampling
  kernel.py           Public CosmoTwinKernel API
configs/
  default_cosmology.yaml
  climate_feedback.yaml
examples/
  ede_drag.py
  spacecraft_trajectory.py
  climate_plugin.py
  quickstart.ipynb
  plugin_usage.ipynb
tests/
  test_smoke.py
```

## Installation

Clone and install in editable mode:

```bash
git clone https://github.com/manishmalik/cosmotwin-kernel.git
cd cosmotwin-kernel
python -m pip install -e .
```

Install development dependencies and run tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Minimal dependency install, without cloning:

```bash
python -m pip install jax jaxlib diffrax optax matplotlib pyyaml
```

For GPU support, install the CUDA-enabled JAX wheel recommended by the official JAX documentation, then install CosmoTwin normally. CosmoTwin does not hard-code a device and will use the active JAX backend.

## Quickstart

```python
from cosmotwin import CosmoTwinKernel

kernel = CosmoTwinKernel("configs/default_cosmology.yaml")
print(kernel.accelerator_summary())

background = kernel.simulate_background()
perturbations = kernel.simulate_perturbations(background)
```

## Background EDE

```python
import jax.numpy as jnp
from cosmotwin import CosmoTwinKernel

kernel = CosmoTwinKernel("configs/default_cosmology.yaml")
background = kernel.simulate_background()

N_eq = float(-jnp.log1p(3400.0))
omega_eq_peak = jnp.max(
    jnp.where(jnp.abs(background.N - N_eq) < 0.75, background.omega_phi, 0.0)
)
print(float(omega_eq_peak))
```

The default YAML is tuned to produce an equality-window EDE peak in the approximate `0.03-0.05` target range.

## Perturbation Growth

```python
from cosmotwin import CosmoTwinKernel

kernel = CosmoTwinKernel("configs/default_cosmology.yaml")
background = kernel.simulate_background()
growth = kernel.simulate_perturbations(background)

print(float(growth.delta_cdm[-1]))
print(float(growth.growth_rate[-1]))
```

## Spacecraft Trajectory

```python
from cosmotwin import CosmoTwinKernel
from cosmotwin.constants import AU_METERS, YEAR_SECONDS

kernel = CosmoTwinKernel("configs/default_cosmology.yaml")
initial_state = {
    "position_m": [AU_METERS, 0.0, 0.0],
    "velocity_m_s": [0.0, 29_780.0, 0.0],
}
trajectory = kernel.simulate_trajectory(initial_state, duration=0.25 * YEAR_SECONDS)

print(trajectory.position[-1])
print(trajectory.acceleration_drag[-1])
print(trajectory.acceleration_correction[-1])
```

## Ensembles And Grid Search

```python
from cosmotwin import CosmoTwinKernel

kernel = CosmoTwinKernel("configs/default_cosmology.yaml")
ensemble = kernel.run_ensemble(n_samples=4, seed=1)

best = kernel.grid_search(
    {
        "V0": [1.0e8, 3.0e8, 5.0e8],
        "lambda": [6.0, 8.0, 10.0],
        "A": [0.1, 0.25, 0.4],
        "sigma": [0.05, 0.08, 0.12],
        "beta": [-0.01, 0.0, 0.01],
    },
    top_k=3,
)
for candidate in best:
    print(candidate)
```

## YAML Plugins

Built-in MSE-EDE plugin:

```yaml
potential:
  type: mse_ede
  parameters:
    V0: 3.0e8
    lambda: 8.0
    A: 0.25
    phi_c: 0.15
    sigma: 0.08

interaction:
  type: beta_h_de
  parameters:
    beta: 0.01
```

Paper-style custom plugin:

```yaml
plugin_id: climate_ocean_atmosphere_v1
potential:
  type: custom
  expression: "V = a * phi^4 + b * phi^2 + c * exp(-d * (phi - phi_c)^2)"
  derivative: "4*a*phi^3 + 2*b*phi - 2*c*d*(phi - phi_c)*exp(-d*(phi - phi_c)^2)"
  a: 0.01
  b: 0.02
  c: 0.001
  d: 1.0
  phi_c: 0.0
interaction:
  type: q_term
  form: "Q = beta * rho_ocean * rho_atm"
  beta: 0.008
```

Expressions are parsed through a safe AST allow-list. Supported functions include `exp`, `sin`, `cos`, `sqrt`, `tanh`, `where`, `minimum`, `maximum`, `clip`, and `log`.

## Examples

Run script examples:

```bash
python examples/ede_drag.py
python examples/spacecraft_trajectory.py
python examples/climate_plugin.py
```

Save plots without opening an interactive window:

```bash
python examples/ede_drag.py --no-show --output ede_drag.png
python examples/spacecraft_trajectory.py --no-show --output trajectory.png
python examples/climate_plugin.py --no-show --output climate_plugin.png
```

Notebook examples:

- `examples/quickstart.ipynb`
- `examples/plugin_usage.ipynb`

## Testing

```bash
python -m compileall cosmotwin examples tests
python -m pytest
python -m pip check
```

## Citation

Use `CITATION.cff` or cite:

```text
Manish Malik, "A Modular Differentiable Physics Engine for Inertial-Drag Modeling:
Bridging Cosmological Scalar Fields to Multi-Domain Digital Twins",
manuscript for submission, April 17, 2026.
```

## License

MIT License. See `LICENSE`.
