"""Elemental CycForce: scaled geometry, differentiable rings, invariant site map."""
import numpy as np
from ase.neighborlist import neighbor_list
from ase.calculators.calculator import Calculator,all_changes
from .base import design as base,switch
import json
SCALE={'Si':2.35/1.45,'Ge':2.45/1.45}
def scaled(a,el):
 if set(a.get_chemical_symbols())!={el}:raise ValueError('Wrong element')
 b=a.copy();s=SCALE[el];b.set_cell(a.cell.array/s,scale_atoms=True);return b
def site(a):
 n=len(a);i,j,D=neighbor_list('ijD',a,3.5);r=np.linalg.norm(D,axis=1);u=D/r[:,None];v,dv=switch(r,2.9,3.5);P=[];G=[]
 for mu in np.linspace(1.05,3.3,12):
  q=np.exp(-((r-mu)/.23)**2);f=v*q;df=q*(dv-2*v*(r-mu)/.23**2)
  P.append(np.bincount(i,weights=f,minlength=n));G.append(df[:,None]*u)
 for mu in [1.4,1.9,2.4,2.9]:
  q=np.exp(-((r-mu)/.35)**2);f=v*q;df=q*(dv-2*v*(r-mu)/.35**2)
  X=np.zeros((n,3));Q=np.zeros((n,3,3));np.add.at(X,i,f[:,None]*u);np.add.at(Q,i,f[:,None,None]*u[:,:,None]*u[:,None,:])
  P.append((X*X).sum(1));t=2*X[i];dot=(t*u).sum(1);G.append((df*dot)[:,None]*u+(f/r)[:,None]*(t-dot[:,None]*u))
  P.append((Q*Q).sum((1,2)));t=2*np.einsum('eab,eb->ea',Q[i],u);dot=(t*u).sum(1);G.append((df*dot)[:,None]*u+(2*f/r)[:,None]*(t-dot[:,None]*u))
 return np.array(P).T,np.stack(G,2),i,j,D
def core(a,el):
 b=scaled(a,el);P,F,names,V=base(b,(a.numbers[0],),True,3.5,1.95,True);x,g,i,j,D=site(b);return P,F,V,x,g,i,j,D
def embed(core,par,s):
 P,F,V,x,g,i,j,D=core;mu,sd,W,b=par;h=np.tanh((x-mu)/sd@W+b);t=np.einsum('eaf,fh->eah',g,W/sd[:,None])*(1-h[i,None,:]**2)
 f=np.zeros((len(x),3,W.shape[1]));np.add.at(f,i,t);np.add.at(f,j,-t)
 v=np.einsum('ea,ebk->abk',D,t)[(0,1,2,1,0,0),(0,1,2,2,2,1)]
 return np.r_[P,h.sum(0)],np.concatenate([F,f],2)/s,np.c_[V,v]
class Elemental(Calculator):
 implemented_properties=['energy','free_energy','forces','stress']
 def __init__(self,p,**kw):
  super().__init__(**kw);self.el=p['element'];self.c=np.array(p['coef']);self.par=tuple(np.array(x) for x in p['params'])
 def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
  super().calculate(atoms,properties,system_changes);P,F,V=embed(core(self.atoms,self.el),self.par,SCALE[self.el]);e=P@self.c;self.results=dict(energy=float(e),free_energy=float(e),forces=F@self.c,stress=V@self.c/self.atoms.get_volume())
def load(path):return Elemental(json.loads(__import__("pathlib").Path(path).read_text()))
