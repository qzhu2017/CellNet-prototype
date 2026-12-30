#!/usr/bin/env python3
"""Build a PyXtal database (an ASE db like PyXtal's test.db) from CIFs downloaded from the CSD.

For when the CSD Python API (pyxtal.db.make_db_from_CSD) is not available: download the entries from CCDC Access
Structures (select the hits, download as CIF; one multi-block file or several files), then

    python scripts/csd_cifs_to_db.py QAXMEH.cif --smiles 's1c(Nc2c(N(=O)=O)cccc2)c(cc1C)C#N' --out datasets/QAXMEH.db

Each data block becomes a pyxtal crystal of the given molecule (pyxtal.from_seed). Duplicates are grouped with the
scoring matcher (pymatgen StructureMatcher, ltol 0.3, stol 0.3, angle 5 deg, H removed): one entry per distinct
structure, the one with the lowest R factor (then the lowest code). Rows carry the same key-value pairs as test.db
(pyxtal.db.make_entry_from_pyxtal / database.add); the row's data holds r_factor, temperature, pressure,
ccdc_number and the codes merged into it (duplicates). Blocks that fail (disorder, wrong SMILES) are listed and
skipped. --no-dedupe keeps every entry.
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path


def blocks(paths):
    """(name, text) of every data block in the CIF files (a block runs from one data_ line to the next)."""
    for path in paths:
        text = Path(path).read_text(errors="replace")
        starts = [m.start() for m in re.finditer(r"(?m)^data_\S+", text)]
        for i, s in enumerate(starts):
            chunk = text[s: starts[i + 1] if i + 1 < len(starts) else len(text)]
            yield chunk.split()[0][5:], chunk


def tag(text, name):
    """Value of a CIF tag (quotes stripped), or None."""
    m = re.search(rf"(?m)^\s*{re.escape(name)}\s+(.+?)\s*$", text)
    return m.group(1).strip().strip("'\"") if m else None


def number(value):
    """Leading number of a CIF value ('0.0452(3)' -> 0.0452), or None."""
    m = re.match(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", value or "")
    return float(m.group(0)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cifs", nargs="+", help="CIF files (multi-block files are split)")
    ap.add_argument("--smiles", required=True, help="molecule SMILES (dot-separated for several components)")
    ap.add_argument("--out", required=True, help="output .db (entries already in it are kept)")
    ap.add_argument("--no-dedupe", action="store_true", help="keep every entry, duplicates included")
    a = ap.parse_args()

    warnings.filterwarnings("ignore")
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.cif import CifParser
    from pyxtal import pyxtal
    from pyxtal.db import database, make_entry_from_pyxtal

    molecules = [s + ".smi" for s in a.smiles.split(".")]
    xtals, failed = [], []
    for name, text in blocks(a.cifs):
        code = tag(text, "_database_code_CSD") or name
        dep = tag(text, "_database_code_depnum_ccdc_archive") or ""
        ccdc = re.sub(r"\D", "", dep) or None
        meta = {"r_factor": number(tag(text, "_refine_ls_R_factor_gt") or tag(text, "_refine_ls_R_factor_all")),
                "temperature": number(tag(text, "_diffrn_ambient_temperature")
                                      or tag(text, "_cell_measurement_temperature")),
                "pressure": number(tag(text, "_diffrn_ambient_pressure")), "ccdc_number": ccdc}
        try:
            struc = CifParser.from_str(text).parse_structures(primitive=False)[0]
            x = pyxtal(molecular=True)
            x.from_seed(seed=struc, molecules=molecules)
            if not x.valid:
                raise ValueError("pyxtal could not build a valid crystal")
            x.tag = {"smiles": a.smiles, "csd_code": code, "ccdc_number": ccdc}
            s0 = x.to_pymatgen()
            s0.remove_species(["H"])
            xtals.append((code, x, s0, meta))
        except Exception as exc:  # noqa: BLE001  (disorder, SMILES mismatch, unparsable block)
            failed.append((code, str(exc).splitlines()[0][:100] if str(exc) else type(exc).__name__))

    # group duplicates; representative = lowest R factor, then lowest code
    xtals.sort(key=lambda t: (t[3]["r_factor"] if t[3]["r_factor"] is not None else 1.0, t[0]))
    groups = []  # [rep, [members]]
    matcher = StructureMatcher(ltol=0.3, stol=0.3, angle_tol=5.0)
    for item in xtals:
        for g in ([] if a.no_dedupe else groups):
            try:
                if matcher.fit(g[0][2], item[2]):
                    g[1].append(item)
                    break
            except Exception:  # noqa: BLE001
                continue
        else:
            groups.append([item, [item]])

    db = database(a.out)
    added = 0
    for rep, members in groups:
        code, x, _, meta = rep
        entry = make_entry_from_pyxtal(x)
        if entry is None:
            failed.append((code, "make_entry_from_pyxtal returned None"))
            continue
        atoms, kvp, _ = entry
        data = dict(meta, duplicates=[m[0] for m in members if m[0] != code])
        n0 = len(db.codes)
        db.add((atoms, kvp, data))
        added += len(db.codes) - n0
        print(f"{code:10s} {x.group.symbol:10s} Z'={x.get_zprime()[0]:<4g} R={meta['r_factor']!s:7s} "
              f"T={meta['temperature']!s:6s} duplicates: {', '.join(data['duplicates']) or '-'}")
    print(f"{len(xtals)} entries read, {len(groups)} distinct, {added} added to {a.out}")
    for code, why in failed:
        print(f"  skipped {code}: {why}")
    return 0 if xtals else 1


if __name__ == "__main__":
    sys.exit(main())
