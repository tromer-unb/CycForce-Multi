"""Run on your own computer: python examples/quickstart.py."""
from ase.build import bulk, graphene
from cycforce_multi import CycForce
for material, atoms in [
    ("BN", graphene(formula="BN", a=2.50, vacuum=10)),
    ("Si", bulk("Si", "diamond", a=5.431)),
    ("Ge", bulk("Ge", "diamond", a=5.658)),
]:
    atoms.calc = CycForce(material, "model_1")
    print(material, atoms.get_potential_energy(), atoms.get_forces())
