import cupy as np
import numpy as hostnp
from .. import gpu_math as topo
from ..gpu_math import neighbor_list,array
from itertools import combinations_with_replacement
from .elemental_base import switch
SPEC=(5,7)
def site(a):
 n=len(a);i,j,D=neighbor_list('ijD',a,3.5);r=np.linalg.norm(D,axis=1);u=D/r[:,None];v,dv=switch(r,2.9,3.5);P=[];G=[]
 for mu in hostnp.linspace(1.05,3.3,12):
  q=np.exp(-((r-mu)/.23)**2);f=v*q;df=q*(dv-2*v*(r-mu)/.23**2)
  P.append(np.bincount(i,weights=f,minlength=n));G.append(df[:,None]*u)
 for mu in [1.4,1.9,2.4,2.9]:
  q=np.exp(-((r-mu)/.35)**2);f=v*q;df=q*(dv-2*v*(r-mu)/.35**2)
  X=np.zeros((n,3));Q=np.zeros((n,3,3));np.add.at(X,i,f[:,None]*u);np.add.at(Q,i,f[:,None,None]*u[:,:,None]*u[:,None,:])
  P.append((X*X).sum(1));t=2*X[i];dot=(t*u).sum(1);G.append((df*dot)[:,None]*u+(f/r)[:,None]*(t-dot[:,None]*u))
  P.append((Q*Q).sum((1,2)));t=2*np.einsum('eab,eb->ea',Q[i],u);dot=(t*u).sum(1);G.append((df*dot)[:,None]*u+(2*f/r)[:,None]*(t-dot[:,None]*u))
 return array(P).T,np.stack(G,2),i,j,D
