import unittest
import numpy as np
from ase.build import graphene, bulk
from cycforce_multi import CycForce

class TopologyTest(unittest.TestCase):
    def test_backends(self):
        cases=[(graphene(formula="BN",a=2.5,vacuum=10),("BN","model_1")),(bulk("Si","diamond",a=5.43),("Si","model_1")),(bulk("Ge","diamond",a=5.66),("Ge","model_1"))]
        for a,args in cases:
            a.positions[0]+=[0.012,0.008,0.003]
            def get(device,mode):
                c=CycForce(*args,device=device,topology=mode)
                try:
                    b=a.copy();b.calc=c
                    return np.r_[b.get_potential_energy(),b.get_forces().ravel(),b.get_stress()]
                finally:c.close()
            ref=get("cpu","python")
            try:
                import numba
            except ImportError:
                pass
            else:
                np.testing.assert_allclose(get("cpu","compiled"),ref,atol=1e-9,rtol=1e-9)
            try:
                import cupy as cp
                gpu=cp.cuda.runtime.getDeviceCount()>0
            except Exception:
                gpu=False
            if gpu:
                np.testing.assert_allclose(get("cuda","cuda"),ref,atol=1e-9,rtol=1e-9)
    def test_invalid_options(self):
        with self.assertRaises(ValueError):CycForce(topology="invalid")
        with self.assertRaises(ValueError):CycForce(topology="cuda")
        with self.assertRaises(ValueError):CycForce(device="cuda",workers=2,topology="cuda")

if __name__=="__main__":unittest.main()
