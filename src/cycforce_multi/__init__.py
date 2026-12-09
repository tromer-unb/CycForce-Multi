"""ASE interface to archived CycForce-Multi research checkpoints."""
from pathlib import Path
import json
import numpy as np
from .execution import Execution
from ase.calculators.calculator import Calculator, all_changes

__version__ = "0.1.0a1"
_ROOT = Path(__file__).resolve().parent
_MODELS = {"BN": ("model_1", "model_2"), "Si": ("model_1",),
           "Ge": ("model_1",), "SiGe": ("model_1", "model_2")}
_SPECIES = {"BN": {5, 7}, "Si": {14}, "Ge": {32}, "SiGe": {14, 32}}

def available_models():
    return dict(_MODELS)

class CycForce(Calculator):
    """Research calculator; energies eV, forces eV/angstrom, stress eV/angstrom^3."""
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, material="BN", model="model_1", *, device="cpu", workers=1, topology="python", checkpoint=None, **kwargs):
        super().__init__(**kwargs)
        self.execution = Execution(device, workers, topology)
        if material not in _MODELS or model not in _MODELS[material]:
            raise ValueError(f"Unsupported material/model: {material}/{model}. See available_models().")
        self.material = material
        self.model = model
        if material == "BN":
            from .bn.hybrid import load
            if model == "model_2":
                from .bn.model import load
            self.backend = load(_ROOT/"bn"/"reference"/f"{model}.json")
        elif material in ("Si", "Ge"):
            from .elemental.elemental import load
            self.backend = load(_ROOT/"elemental"/"reference"/f"{material}_{model}.json")
        else:
            from .alloy.alloy import Alloy
            p = json.loads((_ROOT/"alloy"/"reference"/f"{model}.json").read_text())
            self.backend = Alloy(np.asarray(p["coef"]))

        if checkpoint is not None:
            p=json.loads(Path(checkpoint).read_text())
            identity=p.get("transfer",{})
            if identity.get("material")!=material or identity.get("model")!=model:
                raise ValueError("Checkpoint must match fitted material and model")
            c=np.asarray(p["coef"],dtype=float)
            field="coef" if material=="BN" and model=="model_2" else "c"
            original=getattr(self.backend,field)
            if c.shape!=original.shape or not np.isfinite(c).all():raise ValueError("incompatible coefficient shape")
            setattr(self.backend,field,c)


    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if not len(self.atoms):
            raise ValueError("Empty structure")
        if not set(self.atoms.numbers).issubset(_SPECIES[self.material]):
            raise ValueError(f"Unsupported chemical species for {self.material}")
        if self.material == "BN" and set(self.atoms.numbers) != {5, 7}:
            raise ValueError("BN model requires both B and N; elemental B/N not validated")
        if self.atoms.cell.rank != 3 or self.atoms.get_volume() <= 0:
            raise ValueError("A finite 3D cell is required; use vacuum for slabs")
        if self.execution.device == "cpu" and self.execution.workers == 1 and self.execution.topology == "python":
            self.backend.calculate(self.atoms, properties, system_changes)
            self.results = dict(self.backend.results)
        else:
            if self.execution.topology=="cuda_resident":
                _ = self.execution.xp
                from .gpu_resident import evaluate
            else:
                from .accelerated import evaluate
            self.results = evaluate(self.atoms, self.material, self.model, self.backend, self.execution)

    def close(self):
        self.execution.close()
