"""Optional inference backends: equivalence and explicit device selection."""
import unittest
import numpy as np
from ase.build import graphene
from cycforce_multi import CycForce

def values(a,args,device,workers):
    calc=CycForce(*args,device=device,workers=workers)
    try:
        a=a.copy();a.calc=calc
        return np.r_[a.get_potential_energy(),a.get_forces().ravel(),a.get_stress()]
    finally:
        calc.close()

class AccelerationTest(unittest.TestCase):
    def test_parallel_and_optional_cuda(self):
        a=graphene(formula="BN",a=2.5,size=(3,3,1),vacuum=10)
        a.positions[0]+=[.013,.007,.004]
        try:
            import cupy as cp
            gpu=cp.cuda.runtime.getDeviceCount()>0
        except Exception:
            gpu=False
        for args in [("BN","model_1"),("BN","model_2")]:
            expected=values(a,args,"cpu",1)
            np.testing.assert_allclose(values(a,args,"cpu",2),expected,rtol=1e-9,atol=1e-9)
            if gpu:
                for workers in (1,2):
                    np.testing.assert_allclose(values(a,args,"cuda",workers),expected,rtol=1e-9,atol=1e-9)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            CycForce(device="invalid")
        with self.assertRaises(ValueError):
            CycForce(workers=0)

if __name__=="__main__":
    unittest.main()
