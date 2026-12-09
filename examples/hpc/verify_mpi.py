import json,socket,time
from pathlib import Path
import numpy as np
from ase.build import graphene,bulk
from mpi4py import MPI
from cycforce_multi import CycForce as M
from cycforce_multi.mpi import SpatialMPI
comm=MPI.COMM_WORLD
def main():
 hosts=comm.gather(socket.gethostname(),root=0)
 a=bulk("Si","diamond",a=5.55,cubic=True).repeat((10,2,2));a.numbers[::3]=32
 cases=[]
 cases += [("BN"+str(k),M,("BN","model_"+str(k)),graphene(formula="BN",a=2.5,size=(48,4,1),vacuum=10),16.) for k in (1,2)]
 cases += [(el,M,(el,"model_1"),bulk(el,"diamond",a=lat,cubic=True).repeat((10,2,2)),10.) for el,lat in [("Si",5.43),("Ge",5.66)]]
 cases += [("SiGe"+str(k),M,("SiGe","model_"+str(k)),a.copy(),10.) for k in (1,2)]
 rows=[]
 if comm.rank==0:Path("results").mkdir(exist_ok=True)
 for name,cls,args,a,halo in cases:
  rng=np.random.default_rng(42);a.positions+=rng.normal(0,.009,(len(a),3))
  factory=lambda:cls(*args,topology="compiled")
  c=SpatialMPI(factory,halo=halo,domains=2);a.calc=c
  e=a.get_potential_energy();f=a.get_forces();s=a.get_stress();ok=True
  if comm.rank==0:
   b=a.copy();b.calc=factory();er=b.get_potential_energy();fr=b.get_forces();sr=b.get_stress()
   de=abs(e-er);df=float(abs(f-fr).max());ds=float(abs(s-sr).max())
   ok=np.isclose(e,er,atol=1e-7,rtol=1e-10) and df<1e-8 and ds<1e-9
   row=dict(model=name,atoms=len(a),ranks=comm.size,hosts=sorted(set(hosts)),delta_energy=de,delta_force=df,delta_stress=ds,passed=bool(ok))
   rows.append(row);Path("results/mpi_all.json").write_text(json.dumps(rows,indent=2));print(row,flush=True);b.calc.close()
  if not comm.bcast(ok,root=0):raise RuntimeError("MPI equivalence failed")
  c.close()
if __name__=="__main__":main()
