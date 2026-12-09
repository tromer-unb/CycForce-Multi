# Multi-element HPC examples

Install the package or set PYTHONPATH=src. Activate the environment before
submitting from the repository root. Adapt the PBS directives and CUDA/MPI
environment to your cluster. These examples run locally or via PBS, not CI.

| File | Purpose |
|---|---|
| benchmark_cpu.py | BN model_1 CPU scaling with 1--32 threads |
| benchmark_gpu.py | BN model_1 GPU scaling and 100,352-atom short MD |
| verify_mpi.py | MPI equivalence across all six checkpoints |
| md_mpi.py | BN 100,352-atom short MD |
| fit_demo.py | Synthetic CPU/GPU fit and reload for all six checkpoints |
| cpu16.pbs / cpu32.pbs | CPU thread benchmarks |
| gpu.pbs | One GPU |
| mpi16.pbs / mpi32.pbs | Two-node MPI |
| fit_gpu.pbs | CPU/GPU fitting validation |

```bash
qsub examples/hpc/cpu16.pbs
qsub examples/hpc/cpu32.pbs
qsub examples/hpc/gpu.pbs
qsub examples/hpc/mpi32.pbs
qsub examples/hpc/fit_gpu.pbs
```

Use the MPI launcher matching mpi4py (MPICH/Hydra templates), at least
8 ranks for the large example, and run from separate working copies if
jobs overlap. Results are stored in results/. The GPU scaling script
reports OOM explicitly rather than falling back. The fitting demo
generates synthetic labels and refuses an existing output directory.
For full usage and scientific limits, see ../../docs/ACCELERATION.md.
