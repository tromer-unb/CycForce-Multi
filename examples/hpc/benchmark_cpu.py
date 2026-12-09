"""Carbon-only CPU scaling benchmark, set NUMBA_NUM_THREADS before launch."""
import argparse,json,os,time,statistics
from pathlib import Path
import numpy as np
from ase.build import graphene
from cycforce_multi import CycForce
def main():
    import numba
    p=argparse.ArgumentParser();p.add_argument("--slots",type=int,default=16);p.add_argument("--sizes",nargs="+",type=int,default=[8,16,32,64]);args=p.parse_args()
    rows=[];out=Path("results")/f"cpu_{os.environ.get('PBS_JOBID','local')}.json";out.parent.mkdir(exist_ok=True)
    for n in args.sizes:
        a=graphene(formula="BN",a=2.5,size=(n,n,1),vacuum=10);a.positions[0]+=[.013,.008,.005];ref=None
        modes=[("compiled",1)]+[("compiled_parallel",t) for t in (1,2,4,8,16,32) if t<=args.slots]
        if n<=16:modes.insert(0,("python",1))
        for mode,t in modes:
            numba.set_num_threads(t);b=a.copy();b.calc=CycForce(topology=mode)
            try:
                v=np.r_[b.get_potential_energy(),b.get_forces().ravel(),b.get_stress()]
                if ref is None:ref=v
                np.testing.assert_allclose(v,ref,rtol=1e-9,atol=1e-8)
                ts=[]
                for _ in range(3):
                    b.positions[0,0]+=.0003;start=time.perf_counter();b.get_forces();ts.append(time.perf_counter()-start)
                row=dict(atoms=len(b),mode=mode,threads=t,median_s=statistics.median(ts),max_abs=float(abs(v-ref).max()))
                rows.append(row);out.write_text(json.dumps(rows,indent=2));print(row,flush=True)
            finally:b.calc.close()
if __name__=="__main__":main()
