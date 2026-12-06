"""Local command-line evaluation."""
import argparse
import json
from . import CycForce, available_models

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="List bundled checkpoints")
    p.add_argument("structure", nargs="?", help="ASE-readable structure")
    p.add_argument("--material", choices=available_models(), default="BN")
    p.add_argument("--model", default="model_1")
    a = p.parse_args()
    if a.list:
        print(json.dumps(available_models(), indent=2))
        return
    if not a.structure:
        p.error("provide a structure or --list")
    from ase.io import read
    atoms = read(a.structure)
    atoms.calc = CycForce(a.material, a.model)
    print(json.dumps({"energy_eV": atoms.get_potential_energy(),
                      "forces_eV_A": atoms.get_forces().tolist(),
                      "stress_eV_A3_voigt": atoms.get_stress().tolist()}, indent=2))

if __name__ == "__main__":
    main()
