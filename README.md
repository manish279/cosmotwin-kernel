# CosmoTwin Kernel

**Modular Differentiable Physics Engine for Early Dark Energy, Inertial Drag Modeling, and Multi-Domain Digital Twins**

A JAX-based open-source kernel that implements:
- Modified Steep Exponential (MSE) Early Dark Energy (EDE) potentials
- Interacting dark-sector inertial drag (Q-term momentum exchange)
- Linear CDM perturbation growth with drag back-reaction
- Spacecraft trajectory corrections with cosmological effects
- YAML plugin system for rapid generalization to climate, finance, autonomy, and other domains

## Highlights
- JAX + Diffrax adaptive ODE integration with stiff-friendly Kvaerno5 defaults
- Native `N = ln a` cosmological time coordinate
- Exact modified steep exponential EDE potential
- Interacting dark-sector Q terms
- Manuscript sign convention for energy transfer
- Linear CDM growth with phenomenological Q-drag back-reaction
- Spacecraft trajectory correction
- YAML plugin system for custom potentials and interactions
- Ensemble and grid-search utilities for EDE parameter scans

## Installation

Clone and install in editable mode:

```bash
git clone https://github.com/manish279/cosmotwin-kernel.git
cd cosmotwin-kernel
pip install -e .
Install development dependencies and run tests:
pip install -e ".[dev]"
python -m pytest
Minimal dependency install (without cloning):
pip install jax jaxlib diffrax optax matplotlib pyyaml
For GPU support, install the CUDA-enabled JAX wheel recommended by the official JAX documentation, then install CosmoTwin normally.
Quickstart
from cosmotwin import CosmoTwinKernel

kernel = CosmoTwinKernel("configs/default_cosmology.yaml")

background = kernel.simulate_background()
print(f"Ω_EDE peak: {float(background.omega_phi.max()):.4f}")

perturbations = kernel.simulate_perturbations(background)
trajectory = kernel.simulate_trajectory(
    initial_state={"position_m": [1.496e11, 0, 0], "velocity_m_s": [0, 29780, 0]},
    duration=86400 * 365.25 * 2
)
Repository Layout
cosmotwin/
  background.py          FRW + Klein-Gordon equations
  perturbations.py       Linear CDM growth with Q-drag
  trajectory.py          Two-body spacecraft dynamics
  potentials.py          MSE EDE and custom expressions
  interactions.py        Q-term implementations
  plugins.py             YAML loading and plugins
  kernel.py              Public CosmoTwinKernel API
configs/
  default_cosmology.yaml
  climate_feedback.yaml
examples/
  ede_drag.py
  spacecraft_trajectory.py
  climate_plugin.py
Paper
Manish Malik, “A Modular Differentiable Physics Engine for Inertial-Drag Modeling: Bridging Cosmological Scalar Fields to Multi-Domain Digital Twins”, manuscript for submission, April 17, 2026.
arXiv: TBD
Citation
@misc{malik2026cosmotwin,
  author = {Manish Malik},
  title = {CosmoTwin Kernel: Modular Differentiable Physics Engine for Inertial-Drag Modeling},
  year = {2026},
  url = {https://github.com/manish279/cosmotwin-kernel}
}
License
MIT License — see LICENSE file for details.
---