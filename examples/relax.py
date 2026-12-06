"""Local fixed-cell silicon relaxation."""
from ase.build import bulk
from ase.optimize import FIRE
from ase.io import write
from cycforce_multi import CycForce
atoms = bulk("Si", "diamond", a=5.431).repeat((2,2,2))
atoms.rattle(stdev=0.02, seed=42)
atoms.calc = CycForce("Si")
FIRE(atoms, logfile="-").run(fmax=0.01, steps=100)
write("relaxed_si.extxyz", atoms)
