"""Device-native array utilities; NumPy is used only for small static metadata."""
import numpy as hostnp
import cupy as cp
from . import topology
from .gpu_neighbor import device_neighbors

def array(x,dtype=None):
    if isinstance(x,(list,tuple)) and x and any(isinstance(t,cp.ndarray) for t in x):
        y=cp.stack([cp.asarray(t) for t in x]);return y.astype(dtype) if dtype is not None else y
    return cp.asarray(x,dtype=dtype)
def neighbor_list(q,a,cutoff,self_interaction=False):
    arr=dict(zip("ijdDS",device_neighbors(a,cutoff,self_interaction)))
    out=tuple(arr[k] for k in q);return out[0] if len(out)==1 else out
def cycles(i,j,S,w,n,lim=6):
    if topology._GPU is None:topology._GPU=cp.RawKernel(topology._SRC,"walk")
    i,j,S=map(lambda x:cp.ascontiguousarray(x,dtype=cp.int64),(i,j,S));w=cp.ascontiguousarray(w,dtype=cp.float64)
    adj=cp.flatnonzero(w>0);adj=adj[cp.argsort(i[adj])]
    ptr=cp.concatenate((cp.zeros(1,cp.int64),cp.cumsum(cp.bincount(i[adj],minlength=n))))
    args=(ptr,adj,j,S,w,hostnp.int32(n),hostnp.int32(lim))
    counts=cp.empty(n,cp.int64);dummy=cp.empty(1,cp.int64);dummyw=cp.empty(1)
    grid=((n+127)//128,);block=(128,)
    topology._GPU(grid,block,args+(counts,dummy,dummy,dummyw,hostnp.int32(0)))
    offsets=cp.concatenate((cp.zeros(1,cp.int64),cp.cumsum(counts)))
    total=int(offsets[-1]);topology._guard(total)
    edges=cp.empty((total,6),cp.int64);p=cp.empty(total)
    topology._GPU(grid,block,args+(counts,offsets,edges,p,hostnp.int32(1)))
    roots=cp.searchsorted(offsets[1:],cp.arange(total,dtype=cp.int64),side="right")
    return roots,edges,p,(edges>=0).sum(1)
def flatten(edges):
    row,slot=cp.nonzero(edges>=0);return row,edges[row,slot]
def active():return True
def chemical(i,j,S,w,n,z,keys,weights=None):
    roots,edges,p,L=cycles(i,j,S,w,n)
    ns=max(max(k) for k in keys)+1;lookup=hostnp.full((7,ns**6),-1,hostnp.int64)
    from itertools import product
    index={k:h for h,k in enumerate(keys)}
    for l in range(3,7):
        for seq in product(range(ns),repeat=l):
            rev=seq[::-1];canon=min([seq[k:]+seq[:k] for k in range(l)]+[rev[k:]+rev[:k] for k in range(l)])
            code=0
            for x in seq:code=code*ns+x
            lookup[l,code]=index[canon]
    code=cp.zeros(len(L),cp.int64)
    for slot in range(6):
        m=L>slot;code[m]=code[m]*ns+z[i[edges[m,slot]]]
    k=cp.asarray(lookup)[L,code];v=p/(2*L)
    if weights is not None:v*=weights[roots]
    vals=cp.zeros(len(keys));jac=cp.zeros((len(i),len(keys)))
    cp.add.at(vals,k,v);r,e=flatten(edges);cp.add.at(jac,(e,k[r]),v[r]/w[e])
    return vals,jac
def cycle_terms(i,j,S,w,n,lengths=(3,4,5,6)):
    roots,edges,p,L=cycles(i,j,S,w,n,max(lengths))
    lookup=cp.asarray([lengths.index(l) if l in lengths else -1 for l in range(7)])
    k=lookup[L];keep=k>=0;k,edges,p,L=k[keep],edges[keep],p[keep],L[keep]
    v=p/(2*L);vals=cp.zeros(len(lengths));jac=cp.zeros((len(i),len(lengths)))
    cp.add.at(vals,k,v);r,e=flatten(edges);cp.add.at(jac,(e,k[r]),v[r]/w[e])
    return vals,jac
