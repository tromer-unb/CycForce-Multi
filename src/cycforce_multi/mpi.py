"""Experimental exact slab inclusion-exclusion for finite-range CycForce.
Compact subdomain cells rescale local virials to the full cell volume.
Periodicity is removed only in the split direction. No ghost atom forces are discarded.
"""
import numpy as np
from ase.calculators.calculator import Calculator,all_changes
from mpi4py import MPI

class SpatialMPI(Calculator):
    implemented_properties=["energy","free_energy","forces","stress"]
    def __init__(self,factory,comm=MPI.COMM_WORLD,halo=16.,axis=0,domains=None,**kw):
        super().__init__(**kw)
        self.factory=factory;self.comm=comm;self.halo=float(halo);self.axis=axis;self.domains=domains
        if not np.isfinite(self.halo) or self.halo<10.:raise ValueError("Use halo >=10 angstrom (>=16 for BN model_2)")
        if axis not in (0,1,2):raise ValueError("axis must be 0, 1 or 2")
        if domains is not None and (not isinstance(domains,int) or domains<2):raise ValueError("domains must be an integer >=2")
        self.local=None
    def calculate(self,atoms=None,properties=("energy",),system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        a=self.atoms;comm=self.comm;axis=self.axis;n=len(a)
        if not a.pbc[axis] or a.cell.rank!=3:raise ValueError("Periodic split axis and full cell required")
        inv=np.linalg.inv(a.cell.array);height=1/np.linalg.norm(inv[:,axis]);h=self.halo/height
        k=self.domains or min(max(2,comm.size//2),int(1/(2*h+1e-12)))
        if k<2 or 2*h>=1/k:raise ValueError("Cell too short for nonoverlapping slab halos")
        original=a.get_scaled_positions(wrap=False)[:,axis]
        frac=original.copy()
        frac=frac-np.floor(frac)
        localF=np.zeros((n,3));localV=np.zeros(6);localE=0.
        # Alternating expanded slab (+) and cut overlap (-).
        for t in range(comm.rank,2*k,comm.size):
            q=t//2
            lo,hi,sign=(q/k-h,(q+1)/k+h,1) if t%2==0 else (q/k-h,q/k+h,-1)
            center=(lo+hi)/2
            image=np.floor(center-frac+0.5)
            shifted=frac+image
            ids=np.flatnonzero((shifted>=lo)&(shifted<hi))
            if len(ids)==0:continue
            b=a[ids];b.pbc[axis]=False
            # Unwrap relative to original Cartesian positions.
            b.positions+=(shifted[ids]-original[ids]-lo)[:,None]*a.cell.array[axis]
            cell=a.cell.array.copy();cell[axis]*=hi-lo;b.set_cell(cell,scale_atoms=False)
            if self.local is None:self.local=self.factory()
            if self.local.material=="BN" and self.local.model=="model_2" and self.halo<16.:raise ValueError("BN model_2 needs halo >=16 angstrom")
            b.calc=self.local
            localE+=sign*b.get_potential_energy()
            localF[ids]+=sign*b.get_forces()
            localV+=sign*b.get_stress()*(hi-lo)
        E=comm.allreduce(localE,op=MPI.SUM);F=np.empty_like(localF);V=np.empty_like(localV)
        comm.Allreduce(localF,F,op=MPI.SUM);comm.Allreduce(localV,V,op=MPI.SUM)
        self.results=dict(energy=E,free_energy=E,forces=F,stress=V)
    def close(self):
        if self.local is not None:self.local.close()
