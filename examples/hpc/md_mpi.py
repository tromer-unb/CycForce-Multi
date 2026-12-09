"""Validate compact slabs and run three velocity-Verlet steps at 100352 atoms."""
import json,time,socket
from pathlib import Path
import numpy as np
from ase.build import graphene
from ase import units
from ase.md.verlet import VelocityVerlet
from mpi4py import MPI
from cycforce_multi import CycForce as M
from cycforce_multi.mpi import SpatialMPI
comm=MPI.COMM_WORLD
def main():
 hosts=comm.gather(socket.gethostname(),root=0)
 rows=[]
 if comm.rank==0:Path("results").mkdir(exist_ok=True)
 for name,cls,args,formula,lat,halo in [("BN",M,("BN","model_1"),"BN",2.5,10.)]:
  factory=lambda:cls(*args,topology="compiled")
  for size in (32,224):
   a=graphene(formula=formula,a=lat,size=(size,size,1),vacuum=10)
   rng=np.random.default_rng(2026);a.positions+=rng.normal(0,.003,(len(a),3))
   # At large size validate different slab counts, not just finite numbers.
   ref=None
   if size==32:
    if comm.rank==0:
     a.calc=factory();ref=(a.get_potential_energy(),a.get_forces(),a.get_stress());a.calc.close()
    ref=comm.bcast(ref,root=0)
   for k in ([2] if size==32 else [max(2,comm.size//4),comm.size//2]):
    c=SpatialMPI(factory,halo=halo,domains=k);a.calc=c
    t=time.perf_counter();e=a.get_potential_energy();f=a.get_forces();s=a.get_stress();wall=comm.allreduce(time.perf_counter()-t,op=MPI.MAX)
    if ref is None:ref=(e,f.copy(),s.copy())
    de=abs(e-ref[0]);df=float(abs(f-ref[1]).max());ds=float(abs(s-ref[2]).max())
    assert np.isclose(e,ref[0],atol=1e-6,rtol=1e-10) and df<1e-7 and ds<1e-8
    if comm.rank==0:
     row=dict(model=name,atoms=len(a),domains=k,ranks=comm.size,hosts=sorted(set(hosts)),wall_s=wall,delta_energy=de,delta_force=df,delta_stress=ds)
     rows.append(row);Path("results/md100k.json").write_text(json.dumps(rows,indent=2));print("PASS",row,flush=True)
    if size==224 and k==comm.size//2:
     # Same deterministic velocities on all ranks. All ranks participate in every force call.
     mass=a.get_masses()[:,None];mom=rng.normal(0,1,(len(a),3))*np.sqrt(mass*units.kB*100.)
     mom-=mom.mean(axis=0);a.set_momenta(mom)
     dyn=VelocityVerlet(a,timestep=.25*units.fs,logfile=None)
     et0=e+a.get_kinetic_energy()
     for step in range(1,4):
      t=time.perf_counter();dyn.run(1);et=a.get_potential_energy()+a.get_kinetic_energy()
      dt=comm.allreduce(time.perf_counter()-t,op=MPI.MAX)
      assert np.isfinite(et) and np.isfinite(a.positions).all()
      if comm.rank==0:
       row=dict(model=name,atoms=len(a),md_step=step,dt_fs=.25,total_e=et,drift_eV_per_atom=(et-et0)/len(a),wall_s=dt)
       rows.append(row);Path("results/md100k.json").write_text(json.dumps(rows,indent=2));print("MD",row,flush=True)
    c.close()
if __name__=="__main__":main()
