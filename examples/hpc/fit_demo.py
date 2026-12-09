"""Synthetic labels only: test fitting, not physical accuracy."""
import os,json
from pathlib import Path
import numpy as np
from ase.build import graphene,bulk
from ase.io import write
from ase.calculators.singlepoint import SinglePointCalculator
from cycforce_multi import CycForce
from cycforce_multi.fit import fit
def main():
    root=Path("results")/("fitting_"+os.environ.get("PBS_JOBID","local"));root.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(42);mixed=bulk("Si","diamond",a=5.5,cubic=True);mixed.numbers[::2]=32
    cases=[("BN",m,graphene(formula="BN",a=2.5,size=(3,3,1),vacuum=10)) for m in ("model_1","model_2")]+[(s,"model_1",bulk(s,"diamond",a=l)) for s,l in [("Si",5.43),("Ge",5.66)]]+[("SiGe",m,mixed) for m in ("model_1","model_2")]
    for family,model,a in cases:
        frames=[];name=family+"_"+model
        for k in range(5):
            b=a.copy();b.positions+=rng.normal(0,.01+.002*k,(len(b),3));b.calc=CycForce(family,model)
            e=b.get_potential_energy()+.001*len(b);f=b.get_forces();s=b.get_stress()
            b.calc=SinglePointCalculator(b,energy=e,forces=f,stress=s);frames.append(b)
        tr=root/(name+"_train.xyz");te=root/(name+"_test.xyz");write(tr,frames[:3]);write(te,frames[3:])
        for scratch in (False,True):
            heads=[]
            for dev in ("cpu","cuda"):
                out=root/(name+"_"+str(scratch)+"_"+dev+".json")
                p=fit(family,model,str(tr),str(te),str(out),device=dev,from_scratch=scratch)
                heads.append(np.asarray(p["coef"]))
                b=a.copy();b.calc=CycForce(family,model,checkpoint=out,device=dev,topology="cuda_resident" if dev=="cuda" else "compiled")
                assert np.isfinite(b.get_forces()).all()
            np.testing.assert_allclose(heads[0],heads[1],atol=1e-7,rtol=1e-7)
            print("FIT PASS",family,model,"scratch",scratch,"max coefficient difference",float(abs(heads[0]-heads[1]).max()),flush=True)
if __name__=="__main__":main()
