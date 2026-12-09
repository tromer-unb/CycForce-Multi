import cupy as np
import numpy as hostnp
from .. import gpu_math as topo
from ..gpu_math import neighbor_list,array
from itertools import combinations_with_replacement
from .bn_base import switch
SPEC=(5,7)
def site(a):
 z=array([SPEC.index(int(x)) for x in a.numbers]);n=len(a)
 i,j,D=neighbor_list('ijD',a,5.0);r=np.linalg.norm(D,axis=1);u=D/r[:,None]
 v,dv=switch(r,4.3,5.0);P=[];G=[]
 for mu in hostnp.linspace(1.2,4.7,10):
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
 return array(P).T,np.stack(G,axis=2),i,j,D,z
