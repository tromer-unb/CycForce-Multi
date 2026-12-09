"""FP64 GPU normal equations, preserving training normalization and constraints."""
import numpy as np
from scipy.linalg import solve

def solve_head(X,y,reg,device="cpu",bound=None):
    if device not in ("cpu","cuda"):raise ValueError("device must be cpu or cuda")
    if device=="cpu":
        xp=np
        def spd(M,b):return solve(M,b,assume_a="pos")
    else:
        import cupy as xp
        if xp.cuda.runtime.getDeviceCount()<1:raise RuntimeError("CUDA unavailable")
        def spd(M,b):return _gpu_spd(xp,M,b)
    # Accumulate in chunks to bound device memory. Normal equations match the parent objective.
    n=X.shape[1];M=xp.asarray(reg,dtype=xp.float64).copy();rhs=xp.zeros(n,dtype=xp.float64)
    for start in range(0,len(y),65536):
        A=xp.asarray(X[start:start+65536],dtype=xp.float64)
        b=xp.asarray(y[start:start+65536],dtype=xp.float64)
        M+=A.T@A;rhs+=A.T@b
    u=spd(M,rhs)
    if bound is not None:
        k,lo=bound
        if float(u[k])<lo:
            ix=xp.asarray(np.arange(n)!=k);u[k]=lo
            u[ix]=spd(M[ix][:,ix],rhs[ix]-M[ix,k]*lo)
    result=np.asarray(u) if device=="cpu" else xp.asnumpy(u)
    if not np.isfinite(result).all():raise RuntimeError("Nonfinite fitted coefficients")
    return result

_CHOL=None
def _gpu_spd(cp,M,b):
    global _CHOL
    if _CHOL is None:
        _CHOL=cp.RawKernel(r"""
extern "C" __global__ void chol(double* A,double* b,int n,int* fail){
 int tid=threadIdx.x;
 for(int k=0;k<n;k++){
   if(tid==0){double d=A[k*n+k];if(!(d>0.)||!isfinite(d))*fail=1;else A[k*n+k]=sqrt(d);}
   __syncthreads();if(*fail)return;
   for(int i=k+1+tid;i<n;i+=blockDim.x)A[i*n+k]/=A[k*n+k];
   __syncthreads();
   int m=n-k-1;
   for(int q=tid;q<m*m;q+=blockDim.x){int i=k+1+q/m,j=k+1+q%m;if(j<=i)A[i*n+j]-=A[i*n+k]*A[j*n+k];}
   __syncthreads();
 }
 if(tid==0){
   for(int i=0;i<n;i++){double v=b[i];for(int j=0;j<i;j++)v-=A[i*n+j]*b[j];b[i]=v/A[i*n+i];}
   for(int i=n-1;i>=0;i--){double v=b[i];for(int j=i+1;j<n;j++)v-=A[j*n+i]*b[j];b[i]=v/A[i*n+i];}
 }
}
""","chol")
    A=cp.array(M,order="C",copy=True);v=cp.array(b,order="C",copy=True);fail=cp.zeros(1,cp.int32)
    _CHOL((1,),(256,),(A,v,np.int32(len(v)),fail))
    if int(fail[0]):raise RuntimeError("Normal equations not positive definite")
    return v
