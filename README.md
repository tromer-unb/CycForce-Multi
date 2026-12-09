<p align="center"><img src="assets/logo.svg" alt="CycForce Multi" width="760"></p>

<p align="center"><b>Differentiable chemical cycle descriptors and modular interatomic potentials</b></p>
<p align="center"><img src="https://img.shields.io/badge/status-research%20alpha-orange" alt="Research alpha"> <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"> <img src="https://img.shields.io/badge/interface-ASE-teal" alt="ASE"> <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT"></p>

[Quick start](#quick-start) · [Model catalog](#model-catalog) · [User guide](docs/USER_GUIDE.md) · [Science](docs/SCIENCE.md) · [Reproduction](docs/REPRODUCE.md)

## Overview

CycForce-Multi extends the [CycForce carbon project](https://github.com/tromer-unb/CycForce) to boron nitride, silicon, germanium and SiGe alloys. Smooth chemical-cycle features complement local geometric descriptors. Energy, forces and stress are derived from one scalar energy. The SiGe residual preserves the two pure elemental endpoints.

**Research alpha, not a universal or production-certified potential.** Each material has its own fitted coefficients. Unsupported chemistry is rejected. No GUI, cloud account, GPU, or remote calculation is required. All examples and tests execute on the user's computer; this repository has no automatic simulation workflows.

## Quick start

Clone and install using Conda (recommended for reproducible dependencies):

```bash
git clone https://github.com/tromer-unb/CycForce-Multi.git
cd CycForce-Multi
conda env create -f environment.yml
conda activate cycforce-multi
python -m pip install -e .
cycforce-multi --list
```

Or use ordinary Python in an isolated environment:

```bash
git clone https://github.com/tromer-unb/CycForce-Multi.git
cd CycForce-Multi
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/quickstart.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Git alone downloads the code; Python dependencies are still required. Conda is optional. No PyPI or Conda-channel release is claimed.

### Three lines to an ASE calculation

```python
from ase.build import bulk
from cycforce_multi import CycForce
atoms = bulk("Si", "diamond", a=5.431)
atoms.calc = CycForce("Si", "model_1")
print(atoms.get_potential_energy(), atoms.get_forces())
```

For an existing CIF, XYZ with cell, or POSCAR:

```bash
cycforce-multi structure.cif --material Si --model model_1
```

Outputs: total energy in eV, forces in eV/angstrom and tensile-positive stress in eV/angstrom^3, ASE Voigt order. A finite three-dimensional cell is required, including vacuum for 2D structures.

## Model catalog

| Material | Checkpoint | Scope | Research status |
|---|---|---|---|
| BN | model_1 | hBN, cBN; calibrated wBN | local candidate |
| BN | model_2 | vertical interlayer binding | finite-range diagnostic; registry unreliable |
| Si | model_1 | elemental Si | calibrated; external phonon comparison |
| Ge | model_1 | elemental Ge | calibrated; external phonons pending |
| SiGe | model_1 | mixed alloy | curvature-constrained; some unstable configurations |
| SiGe | model_2 | mixed alloy | unconstrained; known instability |

The same model label can occur in different material namespaces. The original fitted JSONs are bundled without coefficient changes. Carbon remains in the companion repository. Do not use the models for arbitrary mixtures of B, N, Si, Ge and C.

## Examples

| Script | Purpose |
|---|---|
| [quickstart.py](examples/quickstart.py) | BN, Si and Ge energy and forces |
| [alloy.py](examples/alloy.py) | mixed SiGe single point |
| [relax.py](examples/relax.py) | fixed-cell relaxation |
| [md.py](examples/md.py) | short NVE demonstration |

Run locally with `python examples/relax.py` or the corresponding filename.

## High-performance computing (optional)

All six archived model combinations retain their original coefficients.
Optional compiled CPU, CUDA-resident descriptors and forces, experimental
two-node MPI and GPU output-head fitting are included.

```python
from cycforce_multi import CycForce
calc = CycForce("BN", "model_1", device="cuda", topology="cuda_resident")
```

On LCCMat, BN model_1 evaluated 8,192 atoms in 0.271 s on an RTX 3060
(8.10x versus compiled serial CPU). A 100,352-atom hBN sheet completed
three short MD steps in approximately 2.96 s per step on one GPU.
All six models passed small-cell GPU and MPI equivalence tests.

![BN GPU scaling](docs/figures/hpc_scaling.svg)

[HPC discussion](docs/ACCELERATION.md) · [HPC examples and PBS](examples/hpc/README.md) ·
[Measured data](benchmarks/hpc/README.md) · [Illustrated PDF manual](docs/CycForce_Multi_User_Guide.pdf)

## Scientific context

The companion manuscript is prepared for *Journal of Chemical Theory and Computation*: **CycForce-Multi: Differentiable Chemical Cycle Descriptors and Modular Interatomic Potentials beyond Elemental Carbon** (unpublished). See [scientific notes](docs/SCIENCE.md) for benchmark scope and limitations. No DOI is assigned yet.

## Development and support

`main` is the documented research snapshot; `develop` is for integration; `release/0.1` preserves the initial packaging branch. Use feature branches and pull requests. Report reproducible issues with material, model, structure, versions and local traceback. Manual tests: `python -m unittest discover -s tests`.

The large private reproduction archive and third-party DFT datasets are not bundled. See [reproduction guide](docs/REPRODUCE.md). Code is covered by the repository MIT license; reference data retain their original terms. Citation metadata will be finalized with the authors.
