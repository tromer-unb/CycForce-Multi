# High-performance computing for CycForce-Multi

Optional, experimental acceleration of the archived BN, Si, Ge and SiGe
models. The six original model checkpoints and all packaged JSONs are
unchanged. Default CPU behavior is unchanged. This is a software
equivalence study, not new DFT accuracy validation.

## Installation and execution

```bash
python -m pip install -e ".[parallel,compiled]"
python -m pip install -e ".[cuda]"
python -m pip install -e ".[mpi]"
```

CUDA requires an NVIDIA device and a compatible CUDA 12 runtime, including
NVRTC and cuBLAS. Use your cluster's environment/modules; on offline nodes,
download compatible wheels first and install using --no-index --find-links.
Match the MPI launcher and mpi4py library. The default CPU path does not
require these optional dependencies.

```python
from ase.build import graphene
from cycforce_multi import CycForce
a = graphene(formula="BN", a=2.5, size=(32,32,1), vacuum=10)
a.calc = CycForce("BN", "model_1", device="cuda", topology="cuda_resident")
print(a.get_potential_energy(), a.get_forces(), a.get_stress())
a.calc.close()
```

| Option | Operation |
|---|---|
| default | Original serial CPU |
| workers=2 | Independent descriptor tasks via CPU processes |
| topology="compiled" | Numba serial graph traversal |
| topology="compiled_parallel" | Numba threads over root atoms |
| device="cuda", topology="cuda" | GPU traversal/contraction, CPU descriptors |
| device="cuda", topology="cuda_neighbors" | Also GPU neighbor list |
| device="cuda", topology="cuda_resident" | Device neighbor lists, cycles, descriptors and contractions |

CUDA topology modes and compiled_parallel require workers=1. Set
NUMBA_NUM_THREADS before Python starts, matching the PBS allocation; set
OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. Use a
main guard in process-pool scripts and call close(). CUDA is explicit:
no silent CPU fallback. ASE orchestration, input/output and small static
metadata remain on CPU. The CLI also accepts --device, --topology,
--workers and --checkpoint.

The CUDA cell list includes periodic images in triclinic cells. Weighted
oriented closed paths of length 3--6 are counted before allocation; more
than ten million paths per call are rejected rather than truncated.
Chemical cycle channels use species canonicalization, and edge derivative
contractions replace unnecessarily large intermediates. The elemental
Si/Ge scaling, SiGe parent contributions and BN model_2 finite-range
extension retain their respective archived definitions. Dense structures
can require more memory than the graphene benchmark.

## MPI and PBS

See [examples/hpc](../examples/hpc/README.md). Adapt queue names, memory
and launcher to the cluster. The PBS examples reserve 16 or 32 CPU
threads, one GPU, or two nodes with 16/32 ranks. A reservation does not
imply full utilization. Run MPI with identical geometry and calculator
calls on all ranks. The slab inclusion-exclusion calculation adds
expanded slabs, subtracts their overlaps, collects all force
contributions and rescales local virials by local/global volume.

```python
from cycforce_multi import CycForce
from cycforce_multi.mpi import SpatialMPI
calc = SpatialMPI(lambda: CycForce("BN", "model_1", topology="compiled"),
                  halo=10., domains=2)
```

The split axis must be periodic and the cell wide enough to prevent
triple overlaps. Minimum tested halo: 10 angstrom for BN model_1, Si,
Ge and SiGe; 16 for BN model_2. Every nonempty BN subdomain must contain
both species. Validate the chosen halo and decomposition against the
serial result for the target structure. Replicated geometry, overlap
redundancy and full-vector reductions limit performance; this is not
production ghost-atom exchange or multi-GPU MPI. Network/provider errors
can occur on heterogeneous nodes.

## Fit and fine-tune in GPU

```bash
python -m cycforce_multi.fit --material BN --model model_1 \
  --train train.extxyz --test validation.extxyz --device cuda \
  --out bn_adapted.json
python -m cycforce_multi.fit --material BN --model model_1 \
  --train train.extxyz --test validation.extxyz --device cuda \
  --from-scratch --out bn_new_head.json
```

Use disjoint datasets with reference energies and forces, optionally
stress, and new output paths. The first command fits a residual head
around archived coefficients; --from-scratch starts the output head
from zero, keeping archived feature normalizers/embeddings and (for
SiGe) elemental backbone fixed. Neither is end-to-end training of a
new architecture. CPU constructs the design matrices; GPU accumulates
FP64 normal equations in chunks and solves them with CUDA Cholesky.
The fitting routine records parent hash, family/model, settings and
train/validation errors; use an independent final test for scientific
assessment. Geometry hash checking does not detect every correlated
trajectory or symmetry duplicate.

Load the new head with CycForce("BN", "model_1",
checkpoint="bn_adapted.json", device="cuda", topology="cuda_resident").
The original archives are not overwritten. The synthetic fit demo covers
all six families/checkpoints; synthetic labels are not new DFT evidence.

## LCCMat measured performance

December 2026, NVIDIA RTX 3060 12 GiB, CUDA 12.2; BN model_1, perturbed
periodic hBN sheets. Job 63319; warm force-call times, median of three
except at 100,352 atoms (one call). CPU and GPU comparison in same job.

| Atoms | CPU compiled (s) | CUDA hybrid (s) | CUDA resident (s) | CPU/resident |
|---:|---:|---:|---:|---:|
| 128 | 0.03534 | 0.03075 | 0.06736 | 0.52x |
| 2,048 | 0.46578 | 0.37785 | 0.10153 | 4.59x |
| 8,192 | 2.19809 | 1.78847 | 0.27124 | 8.10x |
| 32,768 | -- | -- | 0.98641 | -- |
| 100,352 | -- | -- | 2.97458 | -- |

![BN force evaluation scaling](figures/hpc_scaling.svg)

Small GPU calls are dominated by launch overhead. Beyond 8,192 atoms
the GPU timing is approximately linear for this hBN geometry.
The CuPy pool reserved 8.53 GiB at 100,352 atoms (not peak total
device usage). No serial 100k CPU baseline was measured.

![CPU thread scaling](figures/hpc_cpu_threads.svg)

CPU compilation reduces interpreter overhead but parallel root traversal
does not dominate total execution. At 8,192 atoms, 32 threads took
approximately 2.18 s versus 2.20 s compiled serial in job 63305.

### 100,352 atoms: short MD

Job 63314 used 32 MPI ranks on two nodes; job 63319 used one RTX 3060.
Three Velocity Verlet steps, 0.25 fs, deterministic velocities
initialized at 100 K. The GPU benchmark applies a small additional
0.0001 angstrom perturbation before MD; compare drift behavior, not
bitwise trajectories. Median 35.52 s/step MPI versus 2.962 s/step GPU,
12.0x relative to the experimental MPI method.

![Time per MD step](figures/hpc_md_timing.svg)

![Energy change per atom](figures/hpc_md_energy.svg)

After three steps the energy change was 1.60851e-7 eV/atom on both
backends. Comparing 8 and 16 MPI slabs at 100,352 atoms gave total energy
difference 1.57e-8 eV, maximum force difference 2.44e-12 eV/angstrom,
stress difference 4.26e-14 eV/angstrom cubed. At 8,192 atoms, CPU/GPU
maximum force difference was 1.49e-12 eV/angstrom. These tests establish
feasibility, not long-time conservation.

## Validation across materials

| Model | CUDA resident | Two-node MPI | Fine-tuning CPU/GPU | New head CPU/GPU |
|---|---|---|---|---|
| BN model_1 | PASS | PASS | PASS | PASS |
| BN model_2 | PASS | PASS | PASS | PASS |
| Si model_1 | PASS | PASS | PASS | PASS |
| Ge model_1 | PASS | PASS | PASS | PASS |
| SiGe model_1 | PASS | PASS | PASS | PASS |
| SiGe model_2 | PASS | PASS | PASS | PASS |

Jobs 63318, 63317, 63311 and 63316, respectively. Maximum MPI force
difference 1.60e-12 eV/angstrom, maximum fine-tuning coefficient
difference 5.15e-15, maximum new-head difference 3.57e-11.
Large 100k timings are specifically BN model_1; they are not
measurements for Si, Ge, alloy or the more expensive BN model_2.
Scientific limitations in SCIENCE.md are unchanged: BN model_2 registry
predictions, Ge external phonons and SiGe instability remain limitations.
Long trajectories, optimized MPI, multi-GPU, and fully GPU-resident
training remain open. No MLIP comparator speedup is claimed.

All calculations run locally or on allocated HPC nodes, never GitHub.
See [raw data](../benchmarks/hpc/README.md) for reproducibility.

### Integrated publication candidate

PBS job 63332 completed with exit status zero: all 11 unittest cases
passed (no GPU skips), including SiGe pure endpoints and mixed cells,
plus 12 CPU/GPU fitting comparisons with reloading new coefficients.
Maximum difference was 3.11e-15 for fine-tuning and 3.63e-11 for a new
head. Job 63331 had reported no visible CUDA device on its allocated
node; the corrected run used the known RTX 3060 node. See the
publication regression record in benchmarks/hpc.
