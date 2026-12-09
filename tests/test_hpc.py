"""Multi-specific optional backend regression, including mixed alloy."""
import unittest
import numpy as np
from ase.build import graphene,bulk
from cycforce_multi import CycForce
from cycforce_multi.fit_backend import solve_head

def cases():
    b=graphene(formula="BN",a=2.5,size=(3,3,1),vacuum=10)
    a=bulk("Si","diamond",a=5.55,cubic=True);a.numbers[::3]=32
    return [(b.copy(),"BN",m) for m in ("model_1","model_2")]+[(bulk(s,"diamond",a=l),s,"model_1") for s,l in [("Si",5.43),("Ge",5.66)]]+[(a.copy(),"SiGe",m) for m in ("model_1","model_2")]
def values(a,material,model,**kw):
    b=a.copy();b.calc=CycForce(material,model,**kw)
    try:return np.r_[b.get_potential_energy(),b.get_forces().ravel(),b.get_stress()]
    finally:b.calc.close()
def gpu_available():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount()>0
    except Exception:return False
class HPC(unittest.TestCase):
    def test_compiled_parallel(self):
        try:import numba
        except ImportError:self.skipTest("Numba optional")
        numba.set_num_threads(min(4,numba.config.NUMBA_NUM_THREADS))
        for a,f,m in cases():
            a.positions[0]+=[.013,.007,.004];ref=values(a,f,m)
            for mode in ("compiled","compiled_parallel"):
                np.testing.assert_allclose(values(a,f,m,topology=mode),ref,atol=1e-8,rtol=1e-9)
    def test_resident(self):
        if not gpu_available():self.skipTest("CUDA optional")
        for a,f,m in cases():
            a.positions[0]+=[.013,.007,.004];ref=values(a,f,m)
            for mode in ("cuda_neighbors","cuda_resident"):
                np.testing.assert_allclose(values(a,f,m,device="cuda",topology=mode),ref,atol=1e-8,rtol=1e-9)
    def test_endpoints_resident(self):
        if not gpu_available():self.skipTest("CUDA optional")
        for s,l in [("Si",5.43),("Ge",5.66)]:
            a=bulk(s,"diamond",a=l);a.positions[0]+=[.01,.005,.003]
            ref=values(a,s,"model_1",device="cuda",topology="cuda_resident")
            for m in ("model_1","model_2"):
                np.testing.assert_allclose(values(a,"SiGe",m,device="cuda",topology="cuda_resident"),ref,atol=1e-8,rtol=1e-9)
    def test_solver(self):
        if not gpu_available():self.skipTest("CUDA optional")
        rng=np.random.default_rng(42);X=rng.normal(size=(200,32));y=rng.normal(size=200);R=np.eye(32)*.01
        np.testing.assert_allclose(solve_head(X,y,R,"cuda"),solve_head(X,y,R),atol=1e-10,rtol=1e-10)
