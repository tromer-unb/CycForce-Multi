"""Experimental SiGe example; not a validated production simulation."""
from ase.build import bulk
from cycforce_multi import CycForce
atoms = bulk("Si", "diamond", a=5.54).repeat((2,2,2))
atoms.numbers[::2] = 32
atoms.calc = CycForce("SiGe", "model_1")
print("Energy (eV):", atoms.get_potential_energy())
print("Forces (eV/A):", atoms.get_forces())
