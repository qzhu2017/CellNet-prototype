"""Force-field files shipped with CellNet and the short names the search accepts for them (--sage).

    updated   updated Sage 2.1 (the default): openff-2.1.0 with four twist (proper-torsion) terms fitted to
              MACE-OFF24-relaxed crystals of ~100 energetic molecules (EM/torsion_fit.py; A/B tests in
              EM_fftest/): nitrate ester O-NO2, nitramine N-NO2, sp3 C-NO2, and the C-N bond of ring
              nitramines (RDX, HMX, CL-20). Every other parameter is Sage 2.1's, so a molecule without these
              groups gets exactly Sage 2.1.
    2.1       the published Sage 2.1 (pyocse resolves versions such as 2.0 / 2.1 and *.offxml names itself)
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPDATED_SAGE = HERE / "sage21_macetors_ovringcn.offxml"
DEFAULT_SAGE = "updated"
ALIASES = {"updated": UPDATED_SAGE, "2.1-updated": UPDATED_SAGE, "sage-2.1-updated": UPDATED_SAGE}


def resolve_sage(name=None):
    """--sage value -> what PYOCSE_OPENFF should hold: the shipped file's absolute path for the short names
    above, anything else unchanged. None -> PYOCSE_OPENFF if set, else the default (updated Sage 2.1)."""
    if name is None or str(name).strip() == "":
        name = os.environ.get("PYOCSE_OPENFF") or DEFAULT_SAGE
    path = ALIASES.get(str(name).strip().lower())
    return str(path) if path else str(name).strip()
