"""Frozen-feature linear head training/fine-tuning for archived Multi models."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from ase.io import read
from . import CycForce
from .fit_backend import solve_head
from .bn.hybrid import design as bn_local
from .bn.extended_range import design as bn_ext
from .elemental.elemental import core,embed,SCALE
from .alloy.alloy import backbone,mixed
def fingerprint(a):
 return hashlib.sha256(np.round(np.r_[a.numbers,a.positions.ravel(),a.cell.array.ravel(),a.pbc],8).tobytes()).hexdigest()
def design(a,calc):
 b=calc.backend;m=calc.material;n=len(a)
 e=0.;f=np.zeros((n,3));v=np.zeros(6)
 if m=="BN":
  P,F,V=bn_local(a,b.p if calc.model=="model_1" else b.par)
  if calc.model=="model_2":
   p,g,w=bn_ext(a);P=np.r_[P,p];F=np.concatenate((F,g),2);V=np.c_[V,w]
 elif m in ("Si","Ge"):P,F,V=embed(core(a,m),b.par,SCALE[m])
 else:
  e,f,v=backbone(a);P,F,V,_=mixed(a)
 return P,F,V,e,f,v
def fit(material,model,train,test,out,device="cpu",prior=1e-3,from_scratch=False,force_weight=.1,virial_weight=.1):
 calc=CycForce(material,model);b=calc.backend
 root=Path(__file__).parent
 parent=(root/"bn"/"reference"/(model+".json") if material=="BN" else root/"elemental"/"reference"/(material+"_"+model+".json") if material in ("Si","Ge") else root/"alloy"/"reference"/(model+".json"))
 p=json.loads(parent.read_text());cparent=np.asarray(p["coef"]);c0=np.zeros_like(cparent) if from_scratch else cparent
 out=Path(out)
 if out.exists() or out.resolve()==parent.resolve():raise ValueError("new output required")
 tr=read(train,index=":");te=read(test,index=":")
 for a in tr+te:
  if not len(a) or a.cell.rank!=3 or a.get_volume()<=0:raise ValueError("nonempty finite cell required")
  from . import _SPECIES
  if not set(a.numbers).issubset(_SPECIES[material]) or (material=="BN" and set(a.numbers)!={5,7}):raise ValueError("unsupported species")
 if not tr or not te or {fingerprint(a) for a in tr}&{fingerprint(a) for a in te}:raise ValueError("disjoint nonempty datasets required")
 if prior<=0 or min(force_weight,virial_weight)<0:raise ValueError("invalid weights")
 rows=[];targets=[]
 for a in tr:
  n=len(a);P,F,V,e,f,v=design(a,calc)
  w=np.sqrt(force_weight/(3*n));rows.extend([P[None,:]/n,F.reshape(-1,len(c0))*w]);targets.extend([np.array([(a.get_potential_energy()-e-P@c0)/n]),(a.get_forces()-f-F@c0).ravel()*w])
  if virial_weight and a.cell.rank==3:
   ids=[k for k,(i,j) in enumerate([(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]) if a.pbc[i] and a.pbc[j]]
   if ids:
    try:t=a.get_stress()[ids]*a.get_volume()
    except Exception:continue
    w=np.sqrt(virial_weight/len(ids))/n;rows.append(V[ids]*w);targets.append((t-v[ids]-V[ids]@c0)*w)
 A=np.vstack(rows);y=np.concatenate(targets)
 if not np.isfinite(A).all() or not np.isfinite(y).all():raise ValueError("nonfinite features or labels")
 scale=np.maximum(np.sqrt(np.mean(A*A,axis=0)),.01)
 c=c0+solve_head(A/scale,y,np.eye(len(c0))*prior*len(y),device)/scale
 def score(frames):
  es=[];fs=[]
  for a in frames:
   P,F,V,e,f,v=design(a,calc);es.append(abs(e+P@c-a.get_potential_energy())/len(a));fs.extend(abs(f+F@c-a.get_forces()).ravel())
  return dict(energy_MAE=float(np.mean(es)),force_MAE=float(np.mean(fs)))
 result=dict(p,coef=c.tolist(),transfer=dict(material=material,model=model,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),device=device,from_scratch=from_scratch,prior=prior,train=score(tr),test=score(te)))
 out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));return result
def main():
 p=argparse.ArgumentParser();p.add_argument("--material",required=True);p.add_argument("--model",default="model_1");p.add_argument("--train",required=True);p.add_argument("--test",required=True);p.add_argument("--out",required=True);p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--from-scratch",action="store_true");p.add_argument("--prior",type=float,default=1e-3)
 a=p.parse_args();print(fit(a.material,a.model,a.train,a.test,a.out,a.device,a.prior,a.from_scratch)["transfer"])
if __name__=="__main__":main()
