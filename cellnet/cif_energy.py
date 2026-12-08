"""Signed energy per molecule of a structure written by a PyXtal search (DFS/QRS-openffall.cif, pair-openffall.cif).

Each block starts with ``data_<label>``; the label ends in ``-e{abs(E):.3f}``: PyXtal (optimize/base.py) and
cellnet.pair_first drop the sign. The next line, ``#Energy: <E> eV/cell``, is written by pyxtal.io from the same
``energy / sum(numMols)`` and keeps it (kcal/mol per molecule for these CHARMM searches, despite the unit text).
Reading the label as -|E| put relaxations with overlapping molecules (E > 0, up to +2000 kcal/mol) below every real
minimum, and in molecules whose energies sit near zero (CRYSEN) it mixed signs throughout.

A second fault, generation-0 structures of QRS-openffall.cif (1-11% of them) store k = 2 times their energy per
molecule in label and #Energy line alike; EM/fix_energies.py finds them (fixed-cell CHARMM check in P1) and writes
the corrected values to energy_fix.json next to the CIF, which scan_energies / file_fixes apply.
"""
import json
import math
import re
from pathlib import Path

FIX_FILE = "energy_fix.json"

LABEL_E = re.compile(r"-e(-?[0-9.]+)")


def signed_energy(label, energy_line=None):
    """Energy per molecule from a block's label and its ``#Energy:`` line: the label's magnitude with the line's
    sign. NaN when the label carries no energy; -|E| (the old reading) when the line is missing."""
    m = LABEL_E.search(label)
    if not m:
        return float("nan")
    if m.group(1).startswith("-"):  # a signed label (PyXtal's *-matched.cif writes -e{E})
        return float(m.group(1))
    mag = abs(float(m.group(1)))
    if energy_line:
        try:
            return math.copysign(mag, float(energy_line.split()[1]))
        except (IndexError, ValueError):
            pass
    return -mag


def block_energy(block):
    """Signed energy per molecule of one CIF block (text starting at ``data_``)."""
    lines = block.lstrip().splitlines()
    if not lines:
        return float("nan")
    label = lines[0][5:] if lines[0].startswith("data_") else lines[0]
    line = next((ln for ln in lines[1:4] if ln.startswith("#Energy:")), None)
    return signed_energy(label, line)


def file_fixes(path):
    """{label: corrected E} for one search CIF from the energy_fix.json beside it (EM/fix_energies.py), else {}."""
    f = Path(path).with_name(FIX_FILE)
    if not f.is_file():
        return {}
    try:
        return json.loads(f.read_text()).get(Path(path).name, {}).get("fixed", {})
    except (OSError, ValueError):
        return {}


def scan_energies(path, apply_fixes=True):
    """[(label, signed E)] of every labelled block in a search CIF, reading only the header lines (corrections
    from energy_fix.json applied unless apply_fixes=False)."""
    fixes = file_fixes(path) if apply_fixes else {}
    out, label = [], None
    with open(path, "rb") as fh:
        for raw in fh:
            if raw.startswith(b"data_"):
                if label is not None:
                    out.append((label, signed_energy(label)))
                label = raw[5:].strip().decode()
            elif label is not None and raw.startswith(b"#Energy:"):
                out.append((label, signed_energy(label, raw.decode())))
                label = None
    if label is not None:
        out.append((label, signed_energy(label)))
    return [(lab, fixes.get(lab, e)) for lab, e in out if e == e]
