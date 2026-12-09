# Reproducibility

The release contains inference code and original parameter JSONs, not the complete training archive. Original source snapshots: BN Lab05/Lab06; elemental Lab08; SiGe Lab09/Lab11. Only package-relative imports, loader resource paths and a user interface are added. See MODEL_PROVENANCE.json for hashes and original paths.

The separate private Paper 2 full reproduction ZIP contains Labs 01–11, source datasets, matrices, training scripts, trajectories, manifests and paper/SI. Request access from the maintainer via GitHub; no public data DOI has been assigned. Third-party datasets are not republished here. Verify original manifests before any replay; work in a separate copy. This alpha release does not claim a new full training replay.

Run manual smoke tests locally after installation. These establish software functionality and pure Si/Ge endpoint consistency, not physical accuracy.

## Optional HPC backends
See [ACCELERATION.md](ACCELERATION.md) and the [illustrated PDF user guide](CycForce_Multi_User_Guide.pdf) for installation, CUDA, MPI, training, PBS and measured BN performance.
