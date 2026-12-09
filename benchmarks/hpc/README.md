# Multi-element HPC evidence

Multi-only extracts of completed LCCMat PBS jobs (December 2026);
host labels anonymized, numerical values unchanged. No carbon records or
third-party data are included. BN scaling is model_1 unless noted.

- cpu_16.json / cpu_32.json: 63304 / 63305, CPU compilation and threads.
- gpu_neighbors.json: 63313, neighbor lists and hybrid inference (BN1/BN2).
- resident_lccmat.json: 63319, one RTX 3060, scaling and 3-step NVE.
- md100k.json: 63314, 32 ranks across two nodes.
- mpi_all.json: 63317, all six material/checkpoint combinations.
- validation_63318.txt: CPU versus resident GPU.
- validation_63311.txt / validation_63316.txt: synthetic head fitting.

Warm force-call seconds: steady_s / median_s. First-call setup: warm_s.
pool_bytes is CuPy pool reservation, not total peak GPU memory.
Energy, force and stress differences are respectively eV, eV/angstrom
and eV/angstrom cubed. max_abs in the CPU scaling files mixes units
and is only a software check. No serial reference at the largest GPU
sizes was measured. Generate the figures with:
```bash
python -m pip install -e ".[plots]"
python benchmarks/hpc/plot_results.py
```

- publication_regression_63332.txt: integrated candidate, 11 tests and
  12 fitting/reload comparisons, all passed.

The standalone SVG/PDF figures are rendered from these same numerical records. The illustrated manual embeds the original Matplotlib figures. The plotting script regenerates Matplotlib PDF, PNG and SVG copies.
