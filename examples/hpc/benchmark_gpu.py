"""Steady-state GPU timings and large-cell MD on the actual PBS GPU."""
import json,time,statistics,os
from pathlib import Path
import numpy as np
import cupy as cp
from ase.build import graphene
from ase import units
from ase.md.verlet import VelocityVerlet
from cycforce_multi import CycForce as M
def main():
 rows=[];Path("results").mkdir(exist_ok=True);out=Path("results/resident_"+os.environ.get("PBS_JOBID","local")+".json")
 total=cp.cuda.runtime.memGetInfo()[1]
 cp.get_default_memory_pool().set_limit(size=int(total*.88))
 def save(row):
  rows.append(row);out.write_text(json.dumps(rows,indent=2));print(row,flush=True)
 for name,cls,args,formula,lat in [("BN",M,("BN","model_1"),"BN",2.5)]:
  for size in (8,32,64,128,224):
   a=graphene(formula=formula,a=lat,size=(size,size,1),vacuum=10)
   rng=np.random.default_rng(2026);a.positions+=rng.normal(0,.003,(len(a),3))
   ref=None
   modes=[("cpu","compiled"),("cuda","cuda_neighbors"),("cuda","cuda_resident")] if size<=64 else [("cuda","cuda_resident")]
   for dev,mode in modes:
    calc=cls(*args,device=dev,topology=mode);b=a.copy();b.calc=calc
    try:
     t=time.perf_counter();E=b.get_potential_energy();F=b.get_forces();S=b.get_stress();warm=time.perf_counter()-t
     if not np.isfinite(E) or not np.isfinite(F).all() or not np.isfinite(S).all():raise RuntimeError("nonfinite")
     row=dict(model=name,atoms=len(b),mode=mode,warm_s=warm,energy=E,max_force=float(abs(F).max()),stress=S.tolist())
     if ref is None:ref=(E,F.copy(),S.copy())
     de=abs(E-ref[0]);df=float(abs(F-ref[1]).max());ds=float(abs(S-ref[2]).max())
     assert np.isclose(E,ref[0],atol=1e-6,rtol=1e-10) and df<1e-7 and ds<1e-8
     if size<=64:row.update(delta_energy=de,delta_force=df,delta_stress=ds)
     ts=[]
     for i in range(3 if size<=128 else 1):
      b.positions[0,0]+=.0001;t=time.perf_counter();b.get_forces();ts.append(time.perf_counter()-t)
     row.update(steady_s=statistics.median(ts),pool_bytes=cp.get_default_memory_pool().total_bytes(),pass_=True);save(row)
     if size==224:
      mass=b.get_masses()[:,None];mom=rng.normal(0,1,(len(b),3))*np.sqrt(mass*units.kB*100.);mom-=mom.mean(0);b.set_momenta(mom)
      dyn=VelocityVerlet(b,timestep=.25*units.fs,logfile=None);et0=b.get_potential_energy()+b.get_kinetic_energy()
      for step in range(1,4):
       t=time.perf_counter();dyn.run(1);et=b.get_potential_energy()+b.get_kinetic_energy();assert np.isfinite(et)
       save(dict(model=name,atoms=len(b),mode=mode,md_step=step,dt_fs=.25,wall_s=time.perf_counter()-t,drift_eV_per_atom=float((et-et0)/len(b))))
    except cp.cuda.memory.OutOfMemoryError as exc:
     save(dict(model=name,atoms=len(b),mode=mode,pass_=False,error="GPU OOM",detail=str(exc)));break
    finally:
     calc.close();b.calc=None;cp.get_default_memory_pool().free_all_blocks()
if __name__=="__main__":main()
