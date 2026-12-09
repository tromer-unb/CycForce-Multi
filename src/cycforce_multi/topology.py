"""Exact oriented lifted-graph cycles, optional compiled CPU or CUDA traversal.
Two passes allocate only the number of closed paths, not all open paths.
"""
import numpy as np
from contextvars import ContextVar
from contextlib import contextmanager
MODE=ContextVar("cycle_backend",default="python")
@contextmanager
def use_topology(mode):
    token=MODE.set(mode)
    try:yield
    finally:MODE.reset(token)

def active():return MODE.get()!="python"

def _walk(root,ptr,adj,j,S,w,lim,out,prodout,start,write):
    nodes=np.empty(6,np.int64);sh=np.zeros((6,3),np.int64)
    cursor=np.empty(6,np.int64);path=np.empty(6,np.int64);p=np.ones(6,np.float64)
    nodes[0]=root;cursor[0]=ptr[root];depth=0;count=0
    while depth>=0:
        if cursor[depth]>=ptr[nodes[depth]+1]:
            depth-=1;continue
        e=adj[cursor[depth]];cursor[depth]+=1
        t=j[e];x=sh[depth,0]+S[e,0];y=sh[depth,1]+S[e,1];z=sh[depth,2]+S[e,2]
        l=depth+1
        if t==root and x==0 and y==0 and z==0:
            if l>=3:
                if write:
                    for h in range(6):out[start+count,h]=path[h] if h<depth else (e if h==depth else -1)
                    prodout[start+count]=p[depth]*w[e]
                count+=1
            continue
        if l>=lim:continue
        seen=False
        for h in range(depth+1):
            if nodes[h]==t and sh[h,0]==x and sh[h,1]==y and sh[h,2]==z:seen=True;break
        if seen:continue
        path[depth]=e;p[depth+1]=p[depth]*w[e];depth+=1
        nodes[depth]=t;sh[depth,0]=x;sh[depth,1]=y;sh[depth,2]=z;cursor[depth]=ptr[t]
    return count

_CPU=None
def _cpu(ptr,adj,j,S,w,n,lim):
    global _CPU
    if _CPU is None:
        try:
            from numba import njit
        except ImportError as exc:
            raise RuntimeError("Compiled topology requires a compatible Numba installation; install the compiled extra") from exc
        _CPU=njit(cache=True)(_walk)
    counts=np.empty(n,np.int64);empty=np.empty((0,6),np.int64);emptyw=np.empty(0)
    for r in range(n):counts[r]=_CPU(r,ptr,adj,j,S,w,lim,empty,emptyw,0,False)
    offsets=np.r_[0,np.cumsum(counts)]
    _guard(offsets[-1])
    out=np.empty((offsets[-1],6),np.int64);p=np.empty(offsets[-1])
    for r in range(n):_CPU(r,ptr,adj,j,S,w,lim,out,p,offsets[r],True)
    return counts,out,p

_PARALLEL=None
def _parallel(ptr,adj,j,S,w,n,lim):
    global _PARALLEL
    if _PARALLEL is None:
        from numba import njit, prange
        walk=njit(_walk)
        @njit(parallel=True)
        def count_all(ptr,adj,j,S,w,n,lim):
            counts=np.empty(n,np.int64)
            for r in prange(n):
                empty=np.empty((0,6),np.int64);emptyw=np.empty(0)
                counts[r]=walk(r,ptr,adj,j,S,w,lim,empty,emptyw,0,False)
            return counts
        @njit(parallel=True)
        def fill_all(ptr,adj,j,S,w,n,lim,offsets,out,p):
            for r in prange(n):
                walk(r,ptr,adj,j,S,w,lim,out,p,offsets[r],True)
        _PARALLEL=(count_all,fill_all)
    count,fill=_PARALLEL
    counts=count(ptr,adj,j,S,w,n,lim)
    offsets=np.r_[0,np.cumsum(counts)]
    _guard(offsets[-1])
    out=np.empty((offsets[-1],6),np.int64);p=np.empty(offsets[-1])
    fill(ptr,adj,j,S,w,n,lim,offsets,out,p)
    return counts,out,p

_SRC=r"""
extern "C" __global__ void walk(
 const long long* ptr,const long long* adj,const long long* j,const long long* S,
 const double* w,int n,int lim,long long* counts,const long long* offsets,
 long long* out,double* prodout,int write) {
 int root=blockDim.x*blockIdx.x+threadIdx.x;
 if(root>=n)return;
 long long nodes[6],sh[6][3],cursor[6],path[6];
 double p[6];
 nodes[0]=root;sh[0][0]=sh[0][1]=sh[0][2]=0;cursor[0]=ptr[root];p[0]=1.;
 int depth=0;long long count=0;
 while(depth>=0){
   if(cursor[depth]>=ptr[nodes[depth]+1]){--depth;continue;}
   long long e=adj[cursor[depth]++],t=j[e];
   long long x=sh[depth][0]+S[3*e],y=sh[depth][1]+S[3*e+1],z=sh[depth][2]+S[3*e+2];
   int l=depth+1;
   if(t==root&&x==0&&y==0&&z==0){
     if(l>=3){
       if(write){long long row=offsets[root]+count;
         for(int h=0;h<6;++h)out[6*row+h]=h<depth?path[h]:(h==depth?e:-1);
         prodout[row]=p[depth]*w[e];}
       ++count;
     }continue;
   }
   if(l>=lim)continue;
   bool seen=false;
   for(int h=0;h<=depth;++h)if(nodes[h]==t&&sh[h][0]==x&&sh[h][1]==y&&sh[h][2]==z){seen=true;break;}
   if(seen)continue;
   path[depth]=e;p[depth+1]=p[depth]*w[e];++depth;
   nodes[depth]=t;sh[depth][0]=x;sh[depth][1]=y;sh[depth][2]=z;cursor[depth]=ptr[t];
 }
 if(!write)counts[root]=count;
}
"""
_GPU=None
def _gpu(ptr,adj,j,S,w,n,lim):
    global _GPU
    import cupy as cp
    if _GPU is None:_GPU=cp.RawKernel(_SRC,"walk")
    args=tuple(cp.asarray(a) for a in (ptr,adj,j,S,w))+(np.int32(n),np.int32(lim))
    counts=cp.empty(n,cp.int64);dummy=cp.empty(1,cp.int64);dummyw=cp.empty(1,cp.float64)
    grid=((n+127)//128,);block=(128,)
    _GPU(grid,block,args+(counts,dummy,dummy,dummyw,np.int32(0)))
    offsets=cp.concatenate((cp.zeros(1,cp.int64),cp.cumsum(counts)))
    total=int(offsets[-1]);_guard(total)
    out=cp.empty((total,6),cp.int64);p=cp.empty(total,cp.float64)
    _GPU(grid,block,args+(counts,offsets,out,p,np.int32(1)))
    return cp.asnumpy(counts),cp.asnumpy(out),cp.asnumpy(p)

def _guard(total):
    if total>10_000_000:raise MemoryError("Cycle enumeration exceeds 10 million oriented paths; use topology='python' or a smaller cell")

def cycles(i,j,S,w,n,lim=6):
    if not 3<=lim<=6:raise ValueError("cycle length must be 3..6")
    i,j,S=map(lambda x:np.ascontiguousarray(x,dtype=np.int64),(i,j,S))
    w=np.ascontiguousarray(w,dtype=np.float64)
    adj=np.flatnonzero(w>0);adj=adj[np.argsort(i[adj],kind="stable")]
    ptr=np.r_[0,np.cumsum(np.bincount(i[adj],minlength=n))].astype(np.int64)
    if n==0:return np.empty(0,np.int64),np.empty((0,6),np.int64),np.empty(0),np.empty(0,np.int64)
    counts,edges,p=({"cuda":_gpu,"cuda_neighbors":_gpu,"compiled_parallel":_parallel}.get(MODE.get(),_cpu))(ptr,adj,j,S,w,n,lim)
    roots=np.repeat(np.arange(n),counts);lengths=(edges>=0).sum(1)
    return roots,edges,p,lengths

def flatten(edges):
    row,slot=np.nonzero(edges>=0)
    return row,edges[row,slot]

def chemical(i,j,S,w,n,z,keys,weights=None):
    roots,edges,p,L=cycles(i,j,S,w,n)
    ns=int(max(max(k) for k in keys))+1
    lookup=np.full((7,ns**6),-1,np.int64)
    from itertools import product
    index={k:h for h,k in enumerate(keys)}
    for l in range(3,7):
        for seq in product(range(ns),repeat=l):
            rev=seq[::-1];canon=min([seq[k:]+seq[:k] for k in range(l)]+[rev[k:]+rev[:k] for k in range(l)])
            code=0
            for x in seq:code=code*ns+x
            lookup[l,code]=index[canon]
    code=np.zeros(len(L),np.int64)
    for slot in range(6):
        m=L>slot;code[m]=code[m]*ns+z[i[edges[m,slot]]]
    k=lookup[L,code];v=p/(2*L)
    if weights is not None:v*=weights[roots]
    vals=np.zeros(len(keys));jac=np.zeros((len(i),len(keys)))
    np.add.at(vals,k,v);r,e=flatten(edges);np.add.at(jac,(e,k[r]),v[r]/w[e])
    return vals,jac
