"""GPU-resident Multi inference; all descriptor arrays remain on device."""
import cupy as np
import numpy as hostnp
from types import SimpleNamespace
from .gpu_kernels import bn_base,bn_site,elemental_base,elemental_site,alloy_base,alloy_site,extended
from .elemental.elemental import scaled,SCALE
from .alloy.alloy import PARENTS
hybrid=SimpleNamespace(base=bn_base.design,site=bn_site.site)
elemental=SimpleNamespace(base=elemental_base.design,site=elemental_site.site,scaled=scaled,SCALE=SCALE)
alloy=SimpleNamespace(base=alloy_base.design,site=alloy_site.site,SCALE=SCALE,PARENTS=PARENTS)
ext=extended.design
def task(fn,*args,**kwargs):return fn,args,kwargs
def gather(*tasks):return [f(*a,**kw) for f,a,kw in tasks]
VOIGT=((0,1,2,1,0,0),(0,1,2,2,2,1))

def _contract(xp, P,F,V,c):
    P,F,V,c=map(xp.asarray,(P,F,V,c))
    return P@c,F@c,V@c

def _embedding(xp, x,g,i,j,D,par,c,mask=None):
    x,g,i,j,D,c=map(xp.asarray,(x,g,i,j,D,c))
    mu,sd,W,b=map(xp.asarray,par)
    h=xp.tanh((x-mu)/sd@W+b)
    if mask is None: mask=xp.ones(len(x),dtype=x.dtype)
    else: mask=xp.asarray(mask)
    # Contract hidden channels first, avoiding edge x 3 x hidden storage.
    dh=(1-h*h)*c*mask[:,None]
    q=dh@(W/sd[:,None]).T
    t=xp.einsum('eaf,ef->ea',g,q[i])
    f=xp.zeros((len(x),3),dtype=x.dtype)
    xp.add.at(f,i,t);xp.add.at(f,j,-t)
    v=xp.einsum('ea,eb->ab',D,t)[VOIGT]
    return (h*mask[:,None]).sum(0)@c,f,v

def _alloy_parts(a,el,z):
    mask=(a.numbers==z).astype(float)
    s=alloy.SCALE[el]
    x=a.copy();x.numbers[:]=z;x.set_cell(a.cell.array/s,scale_atoms=True)
    P,F,_,V=alloy.base(x,(z,),True,3.5,1.95,True,center_weights=mask)
    return P,F,V,alloy.site(x),mask

def evaluate(a,material,model,backend,ex):
    xp=ex.xp
    if material=="BN":
        c=backend.c if model=="model_1" else backend.coef
        par=backend.p if model=="model_1" else backend.par
        tasks=[task(hybrid.base,a,virial=True),task(hybrid.site,a)]
        if len(c)>224 and hostnp.any(c[224:]!=0): tasks.append(task(ext,a))
        parts=gather(*tasks)
        P,F,_,V=parts[0];x,g,i,j,D,z=parts[1]
        k=len(P)
        E,F,V=_contract(xp,P,F,V,c[:k])
        width=par[2].shape[1]
        for species in range(2):
            e,f,v=_embedding(xp,x,g,i,j,D,par,c[k+species*width:k+(species+1)*width],z==species)
            E+=e;F+=f;V+=v
        if len(parts)>2:
            e,f,v=_contract(xp,*parts[2],c[224:]);E+=e;F+=f;V+=v
    elif material in ("Si","Ge"):
        b=elemental.scaled(a,material)
        (P,F,_,V),(x,g,i,j,D)=gather(task(elemental.base,b,(a.numbers[0],),True,3.5,1.95,True),task(elemental.site,b))
        k=len(P)
        E,F,V=_contract(xp,P,F,V,backend.c[:k])
        e,f,v=_embedding(xp,x,g,i,j,D,backend.par,backend.c[k:])
        E+=e;F=(F+f)/elemental.SCALE[material];V+=v
    else:
        species=[(el,z) for el,z in [('Si',14),('Ge',32)] if hostnp.any(a.numbers==z)]
        tasks=[task(_alloy_parts,a,el,z) for el,z in species]
        if backend.c is not None:tasks.append(task(mixed,a))
        parts=gather(*tasks)
        E=xp.asarray(0.);F=xp.zeros((len(a),3));V=xp.zeros(6)
        for (el,z),(P,f,v,site,mask) in zip(species,parts):
            p=alloy.PARENTS[el];c=np.asarray(p['coef']);par=tuple(map(np.asarray,p['params']))
            e,ff,vv=_contract(xp,P,f,v,c[:22])
            e2,f2,v2=_embedding(xp,*site,par,c[22:],mask)
            E+=e+e2;F+=(ff+f2)/alloy.SCALE[el];V+=vv+v2
        if backend.c is not None:
            p,f,v,_=parts[-1]
            e,ff,vv=_contract(xp,p,f,v,backend.c);E+=e;F+=ff;V+=vv
    e=float(E)
    return dict(energy=e,free_energy=e,forces=ex.host(F),stress=ex.host(V/a.get_volume()))

def mixed(a):
 s=2.40/1.45;b=a.copy();b.set_cell(a.cell.array/s,scale_atoms=True)
 P,F,n,V=alloy.base(b,(14,32),True,3.5,1.95,True)
 ids=[i for i,k in enumerate(n) if (k[0] in ('radial','repulsion') and k[1]==1) or (k[0] in ('scalar','vector') and len(set(k[1:4]))>1)]
 # Four pooled mixed rings plus chemically resolved sequence channels.
 cyc=[i for i,k in enumerate(n) if k[0]=='cycle' and len(set(k[1:]))>1]
 T=np.eye(len(n))[:,ids+cyc]
 return P@T,F@T/s,V@T,[n[i] for i in ids+cyc]
