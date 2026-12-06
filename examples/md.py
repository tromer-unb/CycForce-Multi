"""Short local NVE integration demo, not thermal validation."""
import numpy as np
from ase import units
from ase.build import bulk
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.io.trajectory import Trajectory
from cycforce_multi import CycForce
atoms = bulk("Si", "diamond", a=5.431).repeat((2,2,2))
atoms.calc = CycForce("Si")
MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.default_rng(42))
Stationary(atoms)
dyn = VelocityVerlet(atoms, timestep=1*units.fs)
with Trajectory("si_nve.traj", "w", atoms) as traj:
    dyn.attach(traj.write, interval=5)
    dyn.run(100)
print("Final total energy (eV):", atoms.get_total_energy())
