# User guide

## Install once
Follow the root README. The Conda environment reproduces the main numerical dependency versions. Editable installation uses the local checkout; pip installation copies the package and bundled JSONs into the environment. On a new machine first install Git and either Python or Miniforge/Conda. Run commands in a terminal, not the Python prompt.

## Choose the chemistry
Use CycForce("BN"), CycForce("Si"), CycForce("Ge") or CycForce("SiGe"). The second argument selects model_1 or model_2 when available. These names are material-specific. The calculator rejects unsupported species and a missing cell. BN requires both B and N. Models do not enforce all physically relevant applicability limits automatically.

## Load your own structure
```python
from ase.io import read, write
from cycforce_multi import CycForce
atoms = read("structure.cif")
atoms.calc = CycForce("BN", "model_1")
print(atoms.get_potential_energy()) # total eV
print(atoms.get_forces())           # eV/A, N x 3
print(atoms.get_stress())           # eV/A^3, xx yy zz yz xz xy
write("evaluated.extxyz", atoms)
```
For a 2D structure use a finite cell with adequate vacuum and intended PBC flags. Stress is normalized by the full cell volume; do not interpret vacuum-dependent GPa as intrinsic 2D stiffness. The long-range BN model is more expensive and is not recommended for registry predictions.

## Relaxation and dynamics
Use ASE optimizers and integrators, as in examples/relax.py and examples/md.py. Inspect convergence, energy drift, coordination and vibrational stability before any interpretation. Do not assume that a short trajectory establishes thermal equilibrium. The examples are intentionally small; no calculations run on GitHub. Full phonon dispersions require supercells and convergence testing, and polar BN needs nonanalytic electrostatic corrections not supplied here.

## Troubleshooting
- ModuleNotFoundError: activate the correct environment and run python -m pip install -e .
- Unsupported species: use the correct material family; arbitrary mixtures are not supported.
- Invalid cell: specify lattice vectors and vacuum where relevant.
- Unexpected energies: total energy zeros differ across independent parameterizations; do not compare absolute energies between families.
- Slow evaluation: increase system size cautiously; explicit cycle enumeration is sensitive to coordination and cutoff.
- Report unexpected imaginary modes rather than silently deleting them.

## Optional HPC backends
See [ACCELERATION.md](ACCELERATION.md) and the [illustrated PDF user guide](CycForce_Multi_User_Guide.pdf) for installation, CUDA, MPI, training, PBS and measured BN performance.
