"""CUDA fractional-cell neighbor search, including triclinic periodic images.
Geometry and binning are on GPU; ASE wrapper returns host arrays for legacy descriptors.
"""
import numpy as np
from ase.neighborlist import neighbor_list as ase_neighbor_list
from .topology import MODE

_SRC=r"""
extern "C" __global__ void pairs(const double* f,const long long* wind,const double* cell,
 const long long* bins,const long long* bid,const long long* starts,const long long* order,
 const int* reach,const int* pbc,int n,double rc2,int self,
 long long* counts,const long long* offset,long long* oj,long long* os,double* od,int write){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 long long count=0;
 for(int dx=-reach[0];dx<=reach[0];dx++)
 for(int dy=-reach[1];dy<=reach[1];dy++)
 for(int dz=-reach[2];dz<=reach[2];dz++){
  int delta[3]={dx,dy,dz};long long b[3],im[3];bool ok=true;
  for(int k=0;k<3;k++){
   long long q=bid[3*i+k]+delta[k],nb=bins[k];
   if(!pbc[k]&&(q<0||q>=nb)){ok=false;break;}
   long long rem=((q%nb)+nb)%nb;b[k]=rem;im[k]=(q-rem)/nb;
  }
  if(!ok)continue;
  long long bin=(b[0]*bins[1]+b[1])*bins[2]+b[2];
  for(long long u=starts[bin];u<starts[bin+1];u++){
   long long j=order[u];
   if(!self&&i==j&&im[0]==0&&im[1]==0&&im[2]==0)continue;
   double x[3],d[3];
   for(int k=0;k<3;k++)x[k]=f[3*j+k]-f[3*i+k]+im[k];
   for(int k=0;k<3;k++)d[k]=x[0]*cell[k]+x[1]*cell[3+k]+x[2]*cell[6+k];
   if(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]>=rc2)continue;
   if(write){long long row=offset[i]+count;oj[row]=j;
     for(int k=0;k<3;k++){os[3*row+k]=im[k]+wind[3*i+k]-wind[3*j+k];od[3*row+k]=d[k];}}
   count++;
  }
 }
 if(!write)counts[i]=count;
}
"""
_KERNEL=None
def device_neighbors(a,cutoff,self_interaction=False):
    import cupy as cp
    global _KERNEL
    if _KERNEL is None:_KERNEL=cp.RawKernel(_SRC,"pairs")
    n=len(a);cell=cp.asarray(a.cell.complete().array,dtype=cp.float64);inv=cp.asarray(np.linalg.inv(a.cell.complete().array))
    heights=1/cp.linalg.norm(inv,axis=0)
    f=cp.asarray(a.positions)@inv
    pbc=np.asarray(a.pbc,dtype=np.int32);wind=cp.zeros((n,3),dtype=cp.int64)
    bid=cp.empty((n,3),dtype=cp.int64);bins=[];reach=[]
    if n==0:return cp.empty(0,cp.int64),cp.empty(0,cp.int64),cp.empty(0),cp.empty((0,3)),cp.empty((0,3),cp.int64)
    for k in range(3):
        h=float(heights[k]);width=cutoff/h
        if pbc[k]:
            wind[:,k]=cp.floor(f[:,k]).astype(cp.int64);f[:,k]-=wind[:,k]
            nb=max(1,int(1/width));bk=cp.minimum((f[:,k]*nb).astype(cp.int64),nb-1);rr=max(1,int(np.ceil(width*nb)))
        else:
            lo=float(f[:,k].min());hi=float(f[:,k].max());nb=max(1,int(np.ceil((hi-lo)/width)));bk=cp.clip(((f[:,k]-lo)/width).astype(cp.int64),0,nb-1);rr=1
        bins.append(nb);reach.append(rr);bid[:,k]=bk
    total=int(np.prod(bins,dtype=np.int64))
    if total>50_000_000:raise MemoryError("GPU cell list exceeds 50 million bins")
    keys=(bid[:,0]*bins[1]+bid[:,1])*bins[2]+bid[:,2]
    order=cp.argsort(keys);counts_bins=cp.bincount(keys,minlength=total);starts=cp.concatenate((cp.zeros(1,cp.int64),cp.cumsum(counts_bins)))
    args=(f,wind,cell,cp.asarray(bins,dtype=cp.int64),bid,starts,order,cp.asarray(reach,dtype=cp.int32),cp.asarray(pbc),np.int32(n),np.float64(cutoff**2),np.int32(self_interaction))
    counts=cp.empty(n,cp.int64);dummy=cp.empty(1,cp.int64);dummyf=cp.empty(1,cp.float64)
    grid=((n+127)//128,);block=(128,)
    _KERNEL(grid,block,args+(counts,dummy,dummy,dummy,dummyf,np.int32(0)))
    offsets=cp.concatenate((cp.zeros(1,cp.int64),cp.cumsum(counts)));ne=int(offsets[-1])
    if ne>50_000_000:raise MemoryError("GPU neighbor list exceeds 50 million edges")
    j=cp.empty(ne,cp.int64);S=cp.empty((ne,3),cp.int64);D=cp.empty((ne,3),cp.float64)
    _KERNEL(grid,block,args+(counts,offsets,j,S,D,np.int32(1)))
    i=cp.searchsorted(offsets[1:],cp.arange(ne,dtype=cp.int64),side="right")
    return i,j,cp.linalg.norm(D,axis=1),D,S

def neighbor_list(quantities,a,cutoff,self_interaction=False):
    if MODE.get()!="cuda_neighbors":return ase_neighbor_list(quantities,a,cutoff,self_interaction=self_interaction)
    import cupy as cp
    i,j,r,D,S=device_neighbors(a,cutoff,self_interaction)
    arr=dict(zip("ijdDS",(i,j,r,D,S)))
    out=tuple(cp.asnumpy(arr[q]) for q in quantities)
    return out[0] if len(out)==1 else out
