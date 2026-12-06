"""Endpoint-preserving, site-local SiGe residual model."""
from pathlib import Path
import json,numpy as np
from ase.calculators.calculator import Calculator,all_changes
from .base import design as base
from .elemental import site,SCALE
R=Path(__file__).resolve().parent
PARENTS={el:json.loads((R/'reference'/f'{el}_parent.json').read_text()) for el in ['Si','Ge']}
def backbone(a):
 E=0.;F=np.zeros((len(a),3));V=np.zeros(6)
 for el,z in [('Si',14),('Ge',32)]:
  mask=(a.numbers==z).astype(float)
  if not mask.any():continue
  p=PARENTS[el];c=np.array(p['coef']);mu,sd,W,b=map(np.array,p['params']);s=SCALE[el]
  x=a.copy();x.numbers[:]=z;x.set_cell(a.cell.array/s,scale_atoms=True)
  P,f,_,v=base(x,(z,),True,3.5,1.95,True,center_weights=mask)
  h,g,i,j,D=site(x);h=np.tanh((h-mu)/sd@W+b)
  t=np.einsum('eaf,fh->eah',g,W/sd[:,None])*(1-h[i,None,:]**2)*mask[i,None,None]
  t=t@c[22:];ff=np.zeros((len(a),3));np.add.at(ff,i,t);np.add.at(ff,j,-t)
  vv=np.einsum('ea,eb->ab',D,t)[(0,1,2,1,0,0),(0,1,2,2,2,1)]
  E+=P@c[:22]+(h*mask[:,None]).sum(0)@c[22:]
  F+=(f@c[:22]+ff)/s;V+=v@c[:22]+vv
 return E,F,V
def mixed(a):
 s=2.40/1.45;b=a.copy();b.set_cell(a.cell.array/s,scale_atoms=True)
 P,F,n,V=base(b,(14,32),True,3.5,1.95,True)
 ids=[i for i,k in enumerate(n) if (k[0] in ('radial','repulsion') and k[1]==1) or (k[0] in ('scalar','vector') and len(set(k[1:4]))>1)]
 # Four pooled mixed rings plus chemically resolved sequence channels.
 cyc=[i for i,k in enumerate(n) if k[0]=='cycle' and len(set(k[1:]))>1]
 T=np.eye(len(n))[:,ids+cyc]
 return P@T,F@T/s,V@T,[n[i] for i in ids+cyc]
class Alloy(Calculator):
 implemented_properties=['energy','free_energy','forces','stress']
 def __init__(self,c=None,**kw):super().__init__(**kw);self.c=None if c is None else np.asarray(c)
 def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
  super().calculate(atoms,properties,system_changes)
  if not np.isin(self.atoms.numbers,[14,32]).all():raise ValueError('Si/Ge only')
  E,F,V=backbone(self.atoms)
  if self.c is not None:
   p,f,v,_=mixed(self.atoms);E+=p@self.c;F+=f@self.c;V+=v@self.c
  self.results=dict(energy=float(E),free_energy=float(E),forces=F,stress=V/self.atoms.get_volume())
