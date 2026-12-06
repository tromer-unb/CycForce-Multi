"""Experimental conservative local + four finite-range channels."""
from pathlib import Path
import json,numpy as np
from ase.calculators.calculator import Calculator,all_changes
from .hybrid import design as local
from .extended_range import design as ext
class RangeModel(Calculator):
 implemented_properties=['energy','free_energy','forces','stress']
 def __init__(self,path,**kw):
  super().__init__(**kw)
  p=json.loads(Path(path).read_text());self.coef=np.array(p['coef']);self.par=tuple(np.array(x) for x in p['params'])
  assert len(self.coef)==228
 def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
  super().calculate(atoms,properties,system_changes)
  P,F,V=local(self.atoms,self.par);c=self.coef
  e=P@c[:224];f=F@c[:224];v=V@c[:224]
  if np.any(c[224:]!=0):
   p,g,w=ext(self.atoms);e+=p@c[224:];f+=g@c[224:];v+=w@c[224:]
  self.results=dict(energy=float(e),free_energy=float(e),forces=f)
  if self.atoms.cell.rank==3:self.results['stress']=v/self.atoms.get_volume()
def load(path):return RangeModel(path)
