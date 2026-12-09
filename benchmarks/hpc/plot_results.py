"""Regenerate figures from archived, Multi-only LCCMat measurements."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
OUT=HERE.parent.parent/"docs"/"figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":.18})
def load(name):return json.loads((HERE/name).read_text())
def save(fig,name):
    for ext in ("pdf","png","svg"):fig.savefig(OUT/f"hpc_{name}.{ext}",dpi=180)
    plt.close(fig)
rows=load("resident_lccmat.json")
fig,ax=plt.subplots(figsize=(7,3.5))
for mode,label,color,marker in [("compiled","CPU compiled","#596b82","s"),("cuda_neighbors","CUDA hybrid","#d18a2d","^"),("cuda_resident","CUDA resident","#007a72","o")]:
 a=[r for r in rows if r["mode"]==mode and "steady_s" in r]
 ax.loglog([r["atoms"] for r in a],[r["steady_s"] for r in a],marker=marker,label=label,color=color,lw=2)
ax.set(xlabel="Number of atoms",ylabel="Force evaluation (s)");ax.legend(frameon=False);save(fig,"scaling")
a=[r for r in load("cpu_32.json") if r["atoms"]==8192]
fig,ax=plt.subplots(figsize=(7,3.2))
p=[r for r in a if r["mode"]=="compiled_parallel"];ref=next(r["median_s"] for r in a if r["mode"]=="compiled")
ax.plot([r["threads"] for r in p],[ref/r["median_s"] for r in p],"o-",color="#007a72",lw=2)
ax.axhline(1,color="#596b82",ls="--",label="Serial compiled");ax.set(xlabel="Numba threads (32 CPU allocation)",ylabel="Speedup vs compiled serial",xticks=[1,4,8,16,32]);ax.legend(frameon=False);save(fig,"cpu_threads")
mpi=[r for r in load("md100k.json") if "md_step" in r];gpu=[r for r in rows if "md_step" in r]
fig,ax=plt.subplots(figsize=(7,3.1))
for vals,label,c in [(mpi,"MPI, 32 ranks","#596b82"),(gpu,"RTX 3060","#007a72")]:
 ax.plot([r["md_step"] for r in vals],[r["wall_s"] for r in vals],"o-",label=label,color=c,lw=2)
ax.set(xlabel="Velocity Verlet step (0.25 fs)",ylabel="Wall time (s)",xticks=[1,2,3]);ax.legend(frameon=False);save(fig,"md_timing")
fig,ax=plt.subplots(figsize=(7,3.1))
for vals,label,c,m in [(mpi,"MPI, 32 ranks","#596b82","s"),(gpu,"RTX 3060","#007a72","o")]:
 ax.plot([0]+[r["md_step"]*.25 for r in vals],[0]+[1e6*r["drift_eV_per_atom"] for r in vals],marker=m,label=label,color=c,lw=2,ls="--" if m=="s" else "-")
ax.set(xlabel="Simulation time (fs)",ylabel="Energy change (micro-eV/atom)");ax.legend(frameon=False);save(fig,"md_energy")
