"""Species-resolved invariant site moments, frozen nonlinear embedding and analytic derivatives."""
import numpy as np
from ase.neighborlist import neighbor_list
from ase.calculators.calculator import Calculator,all_changes
from .base import design as base,switch
SPEC=(5,7)
def site(a):
 z=np.array([SPEC.index(int(x)) for x in a.numbers]);n=len(a)
 i,j,D=neighbor_list('ijD',a,5.0);r=np.linalg.norm(D,axis=1);u=D/r[:,None]
 v,dv=switch(r,4.3,5.0);P=[];G=[]
 for mu in np.linspace(1.2,4.7,10):
  q=np.exp(-((r-mu)/.35)**2);f=v*q;df=q*(dv-2*v*(r-mu)/.35**2)
  for k in range(2):
   m=z[j]==k;A=np.bincount(i,weights=f*m,minlength=n)
   P.append(A);G.append((df*m)[:,None]*u)
 for mu in [1.45,2.5,3.35,4.25]:
  q=np.exp(-((r-mu)/.4)**2);f=v*q;df=q*(dv-2*v*(r-mu)/.4**2)
  X=np.zeros((2,n,3));Q=np.zeros((2,n,3,3));U=u[:,:,None]*u[:,None,:]
  for k in range(2):
   m=z[j]==k;np.add.at(X[k],i[m],f[m,None]*u[m]);np.add.at(Q[k],i[m],f[m,None,None]*U[m])
  for k,l in [(0,0),(0,1),(1,1)]:
   P.append(np.sum(X[k]*X[l],axis=1));t=(z[j]==k)[:,None]*X[l,i]+(z[j]==l)[:,None]*X[k,i]
   dot=np.sum(t*u,axis=1);G.append((df*dot)[:,None]*u+(f/r)[:,None]*(t-dot[:,None]*u))
   P.append(np.sum(Q[k]*Q[l],axis=(1,2)));t=(z[j]==k)[:,None,None]*Q[l,i]+(z[j]==l)[:,None,None]*Q[k,i]
   tu=np.einsum('eab,eb->ea',t,u);dot=np.sum(tu*u,axis=1);G.append((df*dot)[:,None]*u+(2*f/r)[:,None]*(tu-dot[:,None]*u))
 return np.array(P).T,np.stack(G,axis=2),i,j,D,z
def design(a,p):
 B,F,names,V=base(a,virial=True)
 x,g,i,j,D,z=site(a);mu,sd,W,b=p
 h=np.tanh((x-mu)/sd@W+b);dh=(1-h*h)
 pp=[];ff=[];vv=[]
 for k in range(2):
  mask=z==k;pp.append(h[mask].sum(0))
  t=np.einsum('eaf,fh->eah',g,W/sd[:,None])*dh[i,None,:]*mask[i,None,None]
  force=np.zeros((len(a),3,W.shape[1]));np.add.at(force,i,t);np.add.at(force,j,-t);ff.append(force)
  vv.append(np.einsum('ea,ebk->abk',D,t)[(0,1,2,1,0,0),(0,1,2,2,2,1)])
 return np.r_[B,*pp],np.concatenate([F,*ff],axis=2),np.concatenate([V,*vv],axis=1)
class Hybrid(Calculator):
 implemented_properties=['energy','forces','stress','free_energy']
 def __init__(self,c,p,**kw):super().__init__(**kw);self.c=np.array(c);self.p=p
 def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
  super().calculate(atoms,properties,system_changes);P,F,V=design(self.atoms,self.p);e=float(P@self.c)
  self.results=dict(energy=e,free_energy=e,forces=F@self.c)
  if self.atoms.cell.rank==3:self.results['stress']=V@self.c/self.atoms.get_volume()
def load(path):
 import json
 d=json.loads(__import__("pathlib").Path(path).read_text());return Hybrid(d['coef'],tuple(np.array(x) for x in d['params']))
