"""Experimental species-resolved CycForce basis (not production checkpoint)."""
import numpy as np
from .. import topology as topo
from itertools import combinations_with_replacement
from ..gpu_neighbor import neighbor_list
from ase.calculators.calculator import Calculator,all_changes

def switch(r,a,b):
 t=np.clip((r-a)/(b-a),0,1)
 return 1-10*t**3+15*t**4-6*t**5,(-30*t*t+60*t**3-30*t**4)/(b-a)

def design(atoms,species=(5,7),cycle=True,cutoff=3.5,bond_cutoff=2.25,virial=False,center_weights=None):
 z=np.array([species.index(int(x)) for x in atoms.numbers]);n=len(z);ns=len(species);cw=np.ones(n) if center_weights is None else np.asarray(center_weights)
 i,j,S,D=neighbor_list('ijSD',atoms,cutoff);r=np.linalg.norm(D,axis=1);u=D/r[:,None]
 pair=list(combinations_with_replacement(range(ns),2));pc=np.array([pair.index(tuple(sorted((a,b)))) for a,b in zip(z[i],z[j])],int)
 v,dv=switch(r,cutoff-.6,cutoff);w,dw=switch(r,bond_cutoff-.45,bond_cutoff)
 P=[];G=[];names=[]
 def add(name,x,g):
  P.append(x);G.append(g);names.append(name)
 zero=np.zeros((len(i),3))
 for a in range(ns):add(('count',a),sum(cw*(z==a)),zero.copy())
 for p in range(len(pair)):
  mask=(pc==p)*cw[i]
  for mu in np.linspace(.85,cutoff-.2,12):
   q=np.exp(-((r-mu)/.25)**2);val=v*q;der=q*(dv-2*v*(r-mu)/.25**2)
   add(('radial',p,float(mu)),.5*sum(val*mask),(.5*der*mask)[:,None]*u)
  val=v*(1.1/r)**8;der=(dv-8*v/r)*(1.1/r)**8
  add(('repulsion',p),.5*sum(val*mask),(.5*der*mask)[:,None]*u)
 # Species-resolved central moments. Cross-species contractions preserve rotation.
 for center in range(ns):
  for mu in [1.45,2.4]:
   q=np.exp(-((r-mu)/.4)**2);f=v*q;df=q*(dv-2*v*(r-mu)/.4**2)
   X=np.zeros((ns,n,3));A=np.zeros((ns,n))
   for a in range(ns):
    m=z[j]==a
    np.add.at(X[a],i[m],f[m,None]*u[m]);np.add.at(A[a],i[m],f[m])
   for a,b in pair:
    mask=(z==center)*cw
    for kind in ['scalar','vector']:
     if kind=='scalar':
      val=np.sum(A[a]*A[b]*mask)
      g=((z[j]==a)*A[b,i]+(z[j]==b)*A[a,i])*df*mask[i]
      g=g[:,None]*u
     else:
      val=np.sum(X[a]*X[b]*mask[:,None])
      t=(z[j]==a)[:,None]*X[b,i]+(z[j]==b)[:,None]*X[a,i]
      dot=np.sum(t*u,axis=1)
      g=(df*dot)[:,None]*u+(f/r)[:,None]*(t-dot[:,None]*u)
      g*=mask[i,None]
     add((kind,center,a,b,mu),val,g)
 # Lifted periodic simple cycles, distinguished by cyclic chemical sequence.
 # Include all possible sequences so feature ordering never depends on structure.
 if cycle:
  from itertools import product
  def canon(seq):
   t=tuple(seq);rev=t[::-1];return min([t[k:]+t[:k] for k in range(len(t))]+[rev[k:]+rev[:k] for k in range(len(t))])
  keys=sorted({canon(s) for l in range(3,7) for s in product(range(ns),repeat=l)},key=lambda x:(len(x),x))
  idx={s:k for k,s in enumerate(keys)};vals=np.zeros(len(keys));jac=np.zeros((len(i),len(keys)))
  if topo.active():
   vals,jac=topo.chemical(i,j,S,w,n,z,keys,cw)
  else:
   adj=[[] for _ in range(n)]
   for e in np.flatnonzero(w>0):adj[i[e]].append((e,int(j[e]),S[e]))
   for root in range(n):
    start=(root,0,0,0);used={start};path=[];seq=[int(z[root])]
    def dfs(node,shift,prod):
     for e,t,s in adj[node]:
      sh=shift+s;ident=(t,*map(int,sh));l=len(path)+1
      if ident==start:
       if l>=3:
        k=idx[canon(seq)];val=prod*w[e]*cw[root]/(2*l);vals[k]+=val
        for h in path+[e]:jac[h,k]+=val/w[h]
      elif l<6 and ident not in used:
       used.add(ident);path.append(e);seq.append(int(z[t]))
       dfs(t,sh,prod*w[e]);seq.pop();path.pop();used.remove(ident)
    dfs(root,np.zeros(3,dtype=int),1.)
  for k,key in enumerate(keys):add(('cycle',)+key,vals[k],(jac[:,k]*dw)[:,None]*u)
 G=np.stack(G,axis=-1);F=np.zeros((n,3,len(P)));np.add.at(F,i,G);np.add.at(F,j,-G)
 return (np.array(P),F,names,np.einsum("ea,ebk->abk",D,G)[(0,1,2,1,0,0),(0,1,2,2,2,1)]) if virial else (np.array(P),F,names)
class Multi(Calculator):
 implemented_properties=['energy','free_energy','forces']
 def __init__(self,coef,species=(5,7),cycle=True,cutoff=3.5,bond_cutoff=2.25,**kwargs):
  super().__init__(**kwargs);self.coef=np.array(coef);self.species=tuple(species);self.cycle=cycle;self.cutoff=cutoff;self.bond_cutoff=bond_cutoff
 def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
  super().calculate(atoms,properties,system_changes);p,f,_=design(self.atoms,self.species,self.cycle,self.cutoff,self.bond_cutoff);e=float(p@self.coef)
  self.results=dict(energy=e,free_energy=e,forces=f@self.coef)
