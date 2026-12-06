"""Experimental finite-range pair features, no fitted physical parameters.
Dispersion coefficients in eV A^6 and screened electrostatic coefficient
in eV A; this is not Ewald electrostatics and cannot recover LO-TO splitting.
"""
import numpy as np
from scipy.special import erfc
from ase.neighborlist import neighbor_list
from .base import switch
def design(a,cutoff=16.,damp=2.5,kappa=.2):
 if not np.isin(a.numbers,[5,7]).all():raise ValueError('BN only')
 i,j,D=neighbor_list('ijD',a,cutoff);r=np.linalg.norm(D,axis=1);u=D/r[:,None]
 s,ds=switch(r,cutoff-2,cutoff);den=r**6+damp**6
 f=-s/den;df=-ds/den+s*6*r**5/den**2
 n=a.numbers;pair=n[i]+n[j];q=np.where(n==5,1.,-1.);qq=q[i]*q[j]
 P=[];G=[]
 for k in [10,12,14]:
  m=pair==k;P.append(.5*np.sum(f*m));G.append((.5*df*m)[:,None]*u)
 g=erfc(kappa*r)/r;dg=-2*kappa/np.sqrt(np.pi)*np.exp(-(kappa*r)**2)/r-g/r
 P.append(.5*np.sum(s*g*qq));G.append((.5*(ds*g+s*dg)*qq)[:,None]*u)
 G=np.stack(G,axis=-1);F=np.zeros((len(a),3,4));np.add.at(F,i,G);np.add.at(F,j,-G)
 V=np.einsum('ea,ebk->abk',D,G)[(0,1,2,1,0,0),(0,1,2,2,2,1)]
 return np.array(P),F,V
