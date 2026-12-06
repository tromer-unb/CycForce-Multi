"""Manual local tests only: python -m unittest discover -s tests."""
import unittest
import numpy as np
from ase.build import bulk, graphene
from cycforce_multi import CycForce
class Smoke(unittest.TestCase):
    def test_models(self):
        for family, atoms, model in [
            ("BN", graphene(formula="BN", a=2.5, vacuum=10), "model_1"),
            ("BN", graphene(formula="BN", a=2.5, vacuum=10), "model_2"),
            ("Si", bulk("Si","diamond",a=5.431), "model_1"),
            ("Ge", bulk("Ge","diamond",a=5.658), "model_1"),
            ("SiGe", bulk("Si","diamond",a=5.431), "model_1"),
            ("SiGe", bulk("Ge","diamond",a=5.658), "model_2")]:
            with self.subTest(family=family,model=model):
                atoms.calc=CycForce(family,model)
                self.assertTrue(np.isfinite(atoms.get_potential_energy()))
                self.assertTrue(np.isfinite(atoms.get_forces()).all())
                self.assertTrue(np.isfinite(atoms.get_stress()).all())
    def test_endpoints(self):
        for el,a in [("Si",5.431),("Ge",5.658)]:
            atoms=bulk(el,"diamond",a=a)
            atoms.calc=CycForce(el)
            e,f,s=atoms.get_potential_energy(),atoms.get_forces(),atoms.get_stress()
            for model in ["model_1","model_2"]:
                atoms.calc=CycForce("SiGe",model)
                np.testing.assert_allclose(atoms.get_potential_energy(),e,atol=1e-9)
                np.testing.assert_allclose(atoms.get_forces(),f,atol=1e-9)
                np.testing.assert_allclose(atoms.get_stress(),s,atol=1e-9)
    def test_wrong_species(self):
        atoms=bulk("Al","fcc",a=4.05)
        atoms.calc=CycForce("Si")
        with self.assertRaises(ValueError):
            atoms.get_potential_energy()
