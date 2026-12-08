#!/usr/bin/env python3
"""Find the generation-0 QRS structures whose stored energy is k times their energy per molecule, correct them, and
rebuild the rematch scoring with signed, corrected energies.

Found 2026-12-01: in some QRS-openffall.cif files the generation-0 structures (the first,
coarsest grid points of a fixed-lattice QRS sweep) store k = 2 times their energy per molecule, in the label and in
the #Energy line alike: -9.048 for a benzene packing whose energy is -4.524, which the same sweep finds again at
-4.524 in later generations. It comes per file (all or nearly all generation-0 structures of a box, or none); no
later-generation QRS, DFS or pair-first structure was affected (928 checked). The likely cause is a site counted at
a special-position multiplicity in numMols while the energy is scaled by the general one (Pbca 8/4, P-1 2/1,
P2_1/c 4/2), but it is measured, not assumed:

Check: a structure is read in P1 (hidden symmetry broken by 0.005 A of noise) and minimised for --steps fixed-cell
CHARMM steps with the box's OWN force field (its conf_qrs_*/calc/pyxtal.rtf and .prm, so any Sage variant of any
campaign is reproduced; atom names checked against the SMILES). An unaffected structure returns to its stored
energy (median difference 0.000 kcal/mol); an affected one to E/k (rule in _factor). Each file is screened on its
most extreme generation-0 energies (doubled ones are the extremes); files with a factor are then checked in full
(--full checks every generation-0 structure). Results go to energy_fix.json beside the CIF
({cif name: {"fixed": {label: E/k}, "factor", "checked", "failed", "screen"}}), which cellnet.cif_energy (and
EM/rematch.py, landscape.py, pick_eval.py, mace_match_check.py, ...) applies. Incremental: checked labels are
skipped, so it can be rerun while boxes are still being searched. The searches themselves are not touched.

Later generations (found 2026-12-07): in Z'=2 one-at-a-time QRS boxes
(sg_<hall>_z2*, not pair-first) a few structures of one generation store 4/3 x their energy (E_cell / 6 instead of
/ 8: one of the two molecules counted at a special-site multiplicity). Such an #Energy line usually has a repeating
decimal (>= 10 decimals; a power-of-2 divisor never makes one), but about 1 in 3 does not, so every structure of a
generation holding a flagged one is checked; exact factors 4/3 and 2 only. Z'=1, site (DFS) and pair-first boxes
were checked clean. This stage reads whole files; a file is read again only when its size or mtime changed
(energy_fix.json "later": stamp, mode, counts; "later_checked" / "later_stored"). --no-later skips it.

--rebuild-rematch then rebuilds every rematch_* folder under the runs (any cutoff / label) with
EM/rematch.py --energies-only (signed + corrected energies; no matching again).

    python EM/fix_energies.py blind84/BENZEN EM_blind --nproc 24 --rebuild-rematch
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cellnet.cif_energy import FIX_FILE, scan_energies, signed_energy  # noqa: E402

FACTORS = (2, 3, 4, 6, 8)
N_LOW, N_HIGH = 2, 1          # screening sample per file: most negative / most positive generation-0 energies
G_LATER = re.compile(r"-g[1-9][0-9]*-")
# Later generations (found 2026-12-07): in Z'=2 one-at-a-time QRS boxes a few
# structures of one generation store 4/3 x their energy (one of the two molecules counted at a special-site
# multiplicity: E_cell / 6 instead of / 8). Such an energy usually has a repeating decimal (#Energy with >= 10
# decimals; a power-of-2 divisor never gives one), but about 1 in 3 does not, so a generation holding a flagged
# structure is checked in full. Only exact factors are accepted there.
LATER_FACTORS = (4 / 3, 2, 3, 4, 6, 8)
LONG_E = re.compile(rb"^#Energy:?\s*-?[0-9]+\.[0-9]{10,}")
ALL_LONG = 0.5                # a file with more flagged structures than this is a non-power-of-2 Z: sample it
N_ALL_LONG = 8
# Stage 4, the low end (2026-12-07): the 2x fault is not confined to generation
# 0 either. QAXMEH53's 16 lowest structures were later-generation Z'=1 ones stored at exactly 2x (a 4e/8f miscount,
# no decimal fingerprint). A factor makes a negative energy more negative, so faulty structures sink to the bottom
# of the landscape: per run, the LOW_K lowest unique structures (any file kind, any generation) are checked, the
# exact factors applied, and this repeats until the LOW_K lowest are all verified. Ranks up to LOW_K and every
# energy gap to the minimum are then exact. Positive energies made larger by a factor are not caught here.
LOW_K = 50
LOW_ROUNDS = 40
PREFIXES = ("", "*/", "*/*/")  # box folders at the run itself (old EM/<CODE>), one level (blind84/<CODE>/sg_*), two
_W = {}


def _rtf_atoms(text):
    return [ln.split()[1] for ln in text.splitlines() if ln.startswith("ATOM")]


def _init(work, ffs, infos, steps):
    warnings.filterwarnings("ignore")
    _W.update(work=Path(tempfile.mkdtemp(prefix="w", dir=work)), ffs=ffs, infos=infos, steps=steps, dirs={})


def _calc_dir(key):
    """This worker's CHARMM folder holding the box force field `key`."""
    if key not in _W["dirs"]:
        d = _W["work"] / f"ff{len(_W['dirs'])}"
        d.mkdir()
        rtf, prm = _W["ffs"][key]
        (d / "pyxtal.rtf").write_text(rtf)
        (d / "pyxtal.prm").write_text(prm)
        _W["dirs"][key] = d
    return _W["dirs"][key]


def _check(item):
    """(cif, label, stored E, check E or None, error)."""
    cif, label, smi, key, block, e = item
    import numpy as np
    from pymatgen.io.cif import CifParser
    from pyxtal import pyxtal
    from pyxtal.interface.charmm import CHARMM
    try:
        calc, info = _calc_dir(key), _W["infos"][smi]
        st = CifParser.from_str(block).parse_structures(primitive=False)[0]
        rng = np.random.default_rng(0)
        for k in range(len(st)):
            st.translate_sites([k], rng.normal(0, 0.005, 3), frac_coords=False, to_unit_cell=False)
        x = pyxtal(molecular=True)
        x.from_seed(st, molecules=[s + ".smi" for s in smi.split(".")], tol=1e-4)
        here = os.getcwd()
        os.chdir(calc)
        try:
            c = CHARMM(x.copy(), "fx", steps=[_W["steps"]], atom_info=info)
            c.run()
        finally:
            os.chdir(here)
        if c.error:
            return cif, label, e, None, "charmm error"
        return cif, label, e, c.structure.energy / sum(x.numMols), None
    except Exception as ex:  # noqa: BLE001
        return cif, label, e, None, f"{type(ex).__name__}: {str(ex)[:80]}"


def _factor(e, ec, factors=FACTORS, exact_only=False):
    """k when the stored energy e is k times the checked one ec, else 1. Exact multiples are accepted at any sign.
    A minimisation only lowers the energy, so a negative stored energy far BELOW its check (by more than 0.5
    kcal/mol and 20%) is too low by a factor even when the check relaxed a little further: then the nearest factor
    is accepted within 5%. Positive energies get the exact test only (strained structures relax a long way)."""
    tol = 0.02 + 0.002 * abs(e)
    for k in factors:
        if abs(e / k - ec) < tol and abs(e - ec) > 5 * tol:
            return k
    if exact_only:
        return 1
    if e < 0 and ec < 0 and ec > e + max(0.5, 0.2 * abs(e)):
        k = round(e / ec)
        if k in FACTORS and abs(e / k - ec) < 0.05 * abs(e / k) + 0.05:
            return k
    return 1


def _smiles(conf_dir):
    """SMILES of a search from its loginfo ('smile     : ...'), '.'-joined for several components."""
    f = conf_dir / "loginfo"
    if f.is_file():
        for ln in f.read_text(errors="ignore").splitlines()[:20]:
            if ln.startswith("smile"):
                v = ln.split(":", 1)[1].strip()
                if v.startswith("["):
                    v = ".".join(re.findall(r"'([^']+)'", v))
                return v.replace(".smi", "") or None
    return None


def _atom_info(smi, sage):
    """CHARMM atom info (residue + atom names) and rtf atom names for a molecule (names do not depend on the FF)."""
    from cellnet.forcefields import resolve_sage
    os.environ["PYOCSE_OPENFF"] = resolve_sage(sage)
    from pyocse.parameters import ForceFieldParameters
    params = ForceFieldParameters(smi.split("."), style="openff", ncpu=1)
    with tempfile.TemporaryDirectory() as d:
        here = os.getcwd()
        os.chdir(d)
        try:
            ff = params.get_ase_charmm(params.params_init.copy())
            ff.write_charmmfiles(base="pyxtal")
            names = _rtf_atoms(Path("pyxtal.rtf").read_text())
        finally:
            os.chdir(here)
    return ff.get_atom_info(), names


def _g0_text(cif):
    """The generation-0 part of a QRS CIF: blocks are written generation by generation, so reading stops at the
    first later-generation label (about 1/20 of the file; discovery over a campaign is I/O bound on Lustre)."""
    lines = []
    with open(cif) as fh:
        for ln in fh:
            if ln.startswith("data_") and G_LATER.search(ln):
                break
            lines.append(ln)
    return "".join(lines)


def _later_scan(cif):
    """{generation: [(label, stored E, long decimals)]} of the later-generation blocks of a search CIF (headers)."""
    gens, label = {}, None
    with open(cif, "rb") as fh:
        for raw in fh:
            if raw.startswith(b"data_"):
                label = raw[5:].strip().decode()
            elif label is not None and raw.startswith(b"#Energy"):
                m = re.search(r"-g([0-9]+)-", label)
                if m and m.group(1) != "0":
                    gens.setdefault(int(m.group(1)), []).append(
                        (label, signed_energy(label, raw.decode()), bool(LONG_E.match(raw))))
                label = None
    return gens


def _later_pick(gens):
    """Labels to check: every structure of a generation holding a long-decimal energy. A file where most energies
    have long decimals (Z not a power of 2: normal) is sampled on its lowest N_ALL_LONG flagged structures first."""
    rows = [r for g in gens.values() for r in g]
    flagged = [r for r in rows if r[2]]
    if not flagged:
        return [], "clean"
    if len(flagged) > ALL_LONG * len(rows):
        return [r[0] for r in sorted(flagged, key=lambda r: r[1])[:N_ALL_LONG]], "sample"
    return [r[0] for g in gens.values() if any(r[2] for r in g) for r in g], "generations"


def _later_file(cif):
    """A QRS file of a Z'=2 one-at-a-time box (tag sg_<hall>_z2..., not a pair-first box): the only kind where
    later-generation structures were found with a factor (Z'=1, site / DFS and pair-first boxes checked clean)."""
    tag = next((p for p in Path(cif).parts if p.startswith("sg_")), "")
    return Path(cif).name.startswith("QRS") and "_z2" in tag and "_pair" not in tag


def _later_job(cif, generations=False):
    """(cif, [size, mtime], mode, n structures, n long-decimal, {label: (stored E, block)}) of the picks of a file;
    generations=True checks the flagged generations in full even when most energies are long-decimal."""
    st = os.stat(cif)
    gens = _later_scan(cif)
    labels, mode = _later_pick(gens)
    if generations and mode == "sample":
        labels, mode = [r[0] for g in gens.values() if any(r[2] for r in g) for r in g], "generations (escalated)"
    stored = {r[0]: r[1] for g in gens.values() for r in g}
    texts = _blocks(cif, set(labels)) if labels else {}
    return (cif, [st.st_size, int(st.st_mtime)], mode, len(stored), sum(r[2] for g in gens.values() for r in g),
            {lab: (stored[lab], texts[lab]) for lab in labels if lab in texts})


def _blocks(cif, labels):
    """{label: block text} for the given labels of a search CIF."""
    out, cur, buf = {}, None, []
    with open(cif, errors="ignore") as fh:
        for ln in fh:
            if ln.startswith("data_"):
                if cur in labels:
                    out[cur] = "".join(buf)
                cur, buf = ln[5:].strip(), []
            if cur in labels:
                buf.append(ln)
    if cur in labels:
        out[cur] = "".join(buf)
    return out


def _find(runs, pattern):
    out = set()
    for run in runs:
        for pre in PREFIXES:
            out.update(p.resolve() for p in Path(run).glob(pre + pattern))
    return sorted(out)


def _run_of(cif):
    """The run folder of a search CIF: the part of its path before the first sg_* / conf_qrs_* / adaptive_* folder."""
    parts = Path(cif).parts
    i = next((i for i, p in enumerate(parts) if p.startswith(("sg_", "conf_qrs_", "adaptive_"))), len(parts) - 1)
    return str(Path(*parts[:i]))


def _box_ff(cif):
    """(rtf, prm) texts of the box that wrote a search CIF (a pair-first box: its tag's pair_calc), else None."""
    for d in (Path(cif).parent / "calc", Path(cif).parent.parent / "pair_calc"):
        if (d / "pyxtal.rtf").is_file() and (d / "pyxtal.prm").is_file():
            return (d / "pyxtal.rtf").read_text(), (d / "pyxtal.prm").read_text()
    return None


def _scan_one(cif):
    d = re.compile(r"-d([0-9.]+)-")
    return cif, [(lab, e, float(m.group(1)) if (m := d.search(lab)) else 0.0) for lab, e in scan_energies(cif)]


def _verified(cif):
    """Labels of a search CIF that already have a check (or a failed one) in its energy_fix.json."""
    f = Path(cif).with_name(FIX_FILE)
    if not f.is_file():
        return set()
    rec = json.loads(f.read_text()).get(Path(cif).name, {})
    return set(rec.get("checked", {})) | set(rec.get("later_checked", {})) | set(rec.get("failed", {}))


def low_end(runs, nproc, k, steps, sage):
    """Stage 4: per run, check the k lowest unique structures (energy to 0.01, density to 0.001, as the rank scans
    count them) until all are verified; exact factors (LATER_FACTORS) are written to energy_fix.json."""
    cifs = sorted({str(c) for pat in ("conf_qrs_*/*all.cif", "adaptive_*/conf_qrs_*/*all.cif") for c in _find(runs, pat)})
    groups = {}
    for c in cifs:
        groups.setdefault(_run_of(c), []).append(c)
    n_all = 0
    for run, members in sorted(groups.items()):
        t0 = time.time()
        smi = next((s for s in (_smiles(Path(c).parent) for c in members) if s), None)
        try:
            info, names = _atom_info(smi, sage) if smi else (None, None)
        except Exception as ex:  # noqa: BLE001
            info = None
            print(f"low end {run}: no atom names ({type(ex).__name__}); skipped", flush=True)
        if info is None:
            continue
        ffs, ffkey = {}, {}
        for c in members:
            texts = _box_ff(c)
            if texts and _rtf_atoms(texts[0]) == names:
                key = hashlib.md5("\n".join(texts).encode()).hexdigest()
                ffs.setdefault(key, texts)
                ffkey[c] = key
        with Pool(nproc) as p:
            scanned = p.map(_scan_one, members, chunksize=4)
        E = {(c, lab): e for c, rows in scanned for lab, e, _ in rows if e == e}
        D = {(c, lab): d for c, rows in scanned for lab, _, d in rows}
        if not E:
            continue
        done = {(c, lab) for c in members for lab in _verified(c)}
        new = {}
        e_min0 = min(E.values()) if E else float("nan")
        with tempfile.TemporaryDirectory(prefix="lowE_") as work:
            with Pool(nproc, initializer=_init, initargs=(work, ffs, {smi: info}, steps)) as pool:
                for rnd in range(LOW_ROUNDS):
                    low, seen = [], set()
                    for key in sorted(E, key=E.get):
                        u = (round(abs(E[key]), 2), round(D[key], 3))
                        if u not in seen:
                            seen.add(u)
                            low.append(key)
                            if len(low) == k:
                                break
                    todo = [key for key in low if key not in done and key[0] in ffkey]
                    if not todo:
                        break
                    by_cif = {}
                    for c, lab in todo:
                        by_cif.setdefault(c, set()).add(lab)
                    items = []
                    for c, labs in by_cif.items():
                        texts = _blocks(c, labs)
                        items += [(c, lab, smi, ffkey[c], texts[lab], E[(c, lab)]) for lab in labs if lab in texts]
                    for c, lab, e, ec, err in pool.map(_check, items, chunksize=1):
                        done.add((c, lab))
                        new[(c, lab)] = (e, ec, err)
                        if ec is not None:
                            f = _factor(e, ec, LATER_FACTORS, exact_only=True)
                            if f > 1:
                                E[(c, lab)] = e / f
                    for c, lab in todo:
                        done.add((c, lab))  # a block that could not be read is not retried
        by_file = {}
        for (c, lab), v in new.items():
            by_file.setdefault(c, []).append((lab, *v))
        n_fix = 0
        for c, rows in by_file.items():
            fx_file = Path(c).with_name(FIX_FILE)
            allrec = json.loads(fx_file.read_text()) if fx_file.is_file() else {}
            rec = allrec.setdefault(Path(c).name, {})
            for key in ("checked", "fixed", "factor", "failed", "later_checked", "later_stored"):
                rec.setdefault(key, {})
            rec["method"] = f"P1 + {steps} fixed-cell CHARMM steps, box force field"
            for lab, e, ec, err in rows:
                if ec is None:
                    rec["failed"][lab] = err
                    continue
                rec["later_checked"][lab], rec["later_stored"][lab] = round(ec, 4), round(e, 6)
                f = _factor(e, ec, LATER_FACTORS, exact_only=True)
                if f > 1:
                    rec["fixed"][lab], rec["factor"][lab] = round(e / f, 4), round(f, 4)
                    n_fix += 1
            tmp = fx_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(allrec, indent=0))
            os.replace(tmp, fx_file)
        n_all += n_fix
        n_fail = sum(1 for v in new.values() if v[1] is None)
        print(f"low end {run}: {len(E):,} structures, {len(new)} checked in {rnd + 1} rounds ({n_fail} failed), "
              f"{n_fix} corrected; lowest {e_min0:.3f} -> {min(E.values()):.3f} kcal/mol "
              f"({time.time() - t0:.0f} s)", flush=True)
    print(f"low end: {n_all} structures corrected in total", flush=True)


def rebuild_rematch(runs):
    """EM/rematch.py --energies-only for every rematch_* folder under the runs, grouped by (base, label, cutoff)."""
    groups = {}
    for r in _find(runs, "rematch_*"):
        m = re.fullmatch(r"rematch_(?:(.+)_)?([0-9.]+)", r.name)
        if not m or not (r / "all_mapped.csv").is_file() or not (r / "summary.json").is_file():
            continue
        box = r.parent
        groups.setdefault((str(box.parent), m.group(1), m.group(2)), []).append(box.name)
    for (base, label, cutoff), boxes in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or "", kv[0][2])):
        cmd = [sys.executable, str(ROOT / "EM/rematch.py"), *boxes, "--dir", base, "--cutoff", cutoff, "--energies-only"]
        if label:
            cmd += ["--label", label]
        r = subprocess.run(cmd, capture_output=True, text=True)
        bad = [ln for ln in (r.stdout + r.stderr).splitlines() if "Error" in ln or "Traceback" in ln]
        print(f"rebuilt {base} rematch_{label + '_' if label else ''}{cutoff}: {len(boxes)} box folders"
              + (f"  FAILED (rc {r.returncode}): {bad[-1] if bad else ''}" if r.returncode else ""), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run or campaign folders (e.g. blind84/BENZEN, EM_blind, EM/OCHTET)")
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--steps", type=int, default=100, help="fixed-cell minimisation steps of the check")
    ap.add_argument("--min-abs", type=float, default=0.05, help="skip |E| below this (a factor cannot be told)")
    ap.add_argument("--full", action="store_true", help="check every generation-0 structure, not a screen first")
    ap.add_argument("--sage", default="updated", help="only for the atom names (the parameters are each box's own)")
    ap.add_argument("--rebuild-rematch", action="store_true", help="then rebuild every rematch_* folder")
    ap.add_argument("--no-later", action="store_true", help="skip the later-generation stage (reads whole files)")
    ap.add_argument("--no-low-end", action="store_true", help="skip the low-end stage (reads every search file)")
    ap.add_argument("--low-k", type=int, default=LOW_K, help="lowest unique structures verified per run")
    args = ap.parse_args()

    # every QRS file: generation-0 energies, its SMILES and force field (the box's own CHARMM files)
    files, ffs, smiles = {}, {}, set()
    skipped = {"no smiles": 0, "no calc files": 0}
    for cif in _find(args.runs, "conf_qrs_*/QRS-openffall.cif") + _find(args.runs, "adaptive_*/conf_qrs_*/QRS-openffall.cif"):
        smi = _smiles(cif.parent)
        rtf, prm = cif.parent / "calc/pyxtal.rtf", cif.parent / "calc/pyxtal.prm"
        if not smi:
            skipped["no smiles"] += 1
            continue
        if not rtf.is_file() or not prm.is_file():
            skipped["no calc files"] += 1
            continue
        texts = (rtf.read_text(), prm.read_text())
        key = hashlib.md5("\n".join(texts).encode()).hexdigest()
        ffs.setdefault(key, texts)
        g0 = {}
        for p in re.split(r"(?m)^data_", _g0_text(cif))[1:]:
            label = p.split("\n", 1)[0].strip()
            if re.search(r"-g0-", label):
                line = next((ln for ln in p.splitlines()[1:4] if ln.startswith("#Energy:")), None)
                g0[label] = (signed_energy(label, line), "data_" + p)
        fx_file = cif.with_name(FIX_FILE)
        rec = json.loads(fx_file.read_text()).get(cif.name, {}) if fx_file.is_file() else {}
        files[cif] = dict(smi=smi, key=key, g0=g0, rec=rec)
        smiles.add(smi)
    print(f"{len(files)} QRS files ({sum(map(_later_file, files))} Z'=2 one-at-a-time), {len(smiles)} molecules, "
          f"{len(ffs)} force fields; skipped {skipped}", flush=True)

    infos = {}
    for smi in sorted(smiles):
        try:
            infos[smi] = _atom_info(smi, args.sage)
        except Exception as ex:  # noqa: BLE001
            print(f"{smi}: no atom names ({type(ex).__name__}: {str(ex)[:80]}); its files skipped", flush=True)
    bad_ff = {cif for cif, f in files.items()
              if f["smi"] not in infos or _rtf_atoms(ffs[f["key"]][0]) != infos[f["smi"]][1]}
    if bad_ff:
        print(f"{len(bad_ff)} files skipped: box rtf atom names differ from the SMILES' (e.g. {sorted(bad_ff)[0]})")
    for cif in bad_ff:
        files.pop(cif)

    def items_for(cif, f, labels):
        done = set(f["rec"].get("checked", {}))
        return [(str(cif), lab, f["smi"], f["key"], f["g0"][lab][1], f["g0"][lab][0]) for lab in labels
                if lab not in done and f["g0"][lab][0] == f["g0"][lab][0] and abs(f["g0"][lab][0]) >= args.min_abs]

    res1, res2 = [], []
    with tempfile.TemporaryDirectory(prefix="fixE_") as work:
        ff_infos = {smi: v[0] for smi, v in infos.items()}
        with Pool(args.nproc, initializer=_init, initargs=(work, ffs, ff_infos, args.steps)) as pool:
            def run(items, what):
                if not items:
                    return []
                t0 = time.time()
                res = pool.map(_check, items, chunksize=2)
                print(f"{what}: {len(items)} structures checked in {time.time() - t0:.0f} s", flush=True)
                return res

            # stage 1: screen each file on its extremes (unless --full, or the file already has corrections)
            full, screen = [], []
            for cif, f in files.items():
                if args.full or f["rec"].get("fixed"):
                    full += items_for(cif, f, f["g0"])
                elif f["rec"].get("screen", {}).get("n_g0") != len(f["g0"]):
                    order = sorted(f["g0"], key=lambda lab: f["g0"][lab][0])
                    screen += items_for(cif, f, order[:N_LOW] + order[::-1][:N_HIGH])
            res1 = run(screen, "screen")
            # stage 2: files with a factor in the screen are checked in full
            hit = sorted({r[0] for r in res1 if r[3] is not None and _factor(r[2], r[3]) > 1})
            seen = {(r[0], r[1]) for r in res1}
            more = [it for cif in hit for it in items_for(Path(cif), files[Path(cif)], files[Path(cif)]["g0"])
                    if (it[0], it[1]) not in seen]
            res2 = run(full + more, "full check")

            # stage 3: later generations of the _later_file boxes (whole files read; skipped while unchanged)
            later = {}
            todo = []
            for cif, f in files.items():
                if args.no_later or not _later_file(cif):
                    continue
                st = cif.stat()
                if f["rec"].get("later", {}).get("stamp") != [st.st_size, int(st.st_mtime)]:
                    todo.append((str(cif), False))
            res3 = []
            for rnd in range(2):  # round 2: sampled files (most energies long-decimal) that showed a factor
                if not todo:
                    break
                t0 = time.time()
                items = []
                for cif, stamp, mode, n, n_flag, picks in pool.starmap(_later_job, todo, chunksize=1):
                    later[cif] = dict(stamp=stamp, mode=mode, n=n, flagged=n_flag)
                    done = set(files[Path(cif)]["rec"].get("later_checked", {}))
                    f = files[Path(cif)]
                    f.setdefault("later_stored", {}).update({lab: e for lab, (e, _) in picks.items()})
                    seen3 = {(r[0], r[1]) for r in res3}
                    items += [(cif, lab, f["smi"], f["key"], txt, e) for lab, (e, txt) in picks.items()
                              if lab not in done and (cif, lab) not in seen3 and e == e and abs(e) >= args.min_abs]
                print(f"later generations, round {rnd + 1}: {len(todo)} files read in {time.time() - t0:.0f} s, "
                      f"{sum(v['flagged'] > 0 for v in later.values())} with long-decimal energies", flush=True)
                r = run(items, f"later generations, round {rnd + 1}")
                res3 += r
                todo = sorted({(c, True) for c, lab, e, ec, err in r if later[c]["mode"] == "sample"
                               and ec is not None and _factor(e, ec, LATER_FACTORS, exact_only=True) > 1})

    by_file = {}
    for cif, label, e, ec, err in res1 + res2:
        by_file.setdefault(cif, []).append((label, ec, err))
    by_file3 = {}
    for cif, label, e, ec, err in res3:
        by_file3.setdefault(cif, []).append((label, ec, err))
    screened = {r[0] for r in res1}
    n_fixed = n_files_fixed = 0
    n_later = 0
    for cif, f in files.items():
        new, new3 = by_file.get(str(cif), []), by_file3.get(str(cif), [])
        scan = later.get(str(cif))
        if not new and not new3 and not scan and not f["rec"]:
            continue
        fx_file = cif.with_name(FIX_FILE)
        allrec = json.loads(fx_file.read_text()) if fx_file.is_file() else {}
        rec = allrec.setdefault(cif.name, {})
        for k in ("checked", "fixed", "factor", "failed"):
            rec.setdefault(k, {})
        rec["method"] = f"P1 + {args.steps} fixed-cell CHARMM steps, box force field"
        for key, rows in (("checked", new), ("later_checked", new3)):
            for label, ec, err in rows:
                if ec is None:
                    rec["failed"][label] = err
                else:
                    rec.setdefault(key, {})[label] = round(ec, 4)
                    rec["failed"].pop(label, None)
        if new3:
            rec.setdefault("later_stored", {}).update(
                {lab: round(f["later_stored"][lab], 6) for lab, ec, err in new3 if ec is not None})
        if scan:
            rec["later"] = scan
        fixed, factor = {}, {}
        for label, ec in rec["checked"].items():
            e = f["g0"].get(label, (None,))[0]
            k = _factor(e, ec) if e is not None else 1
            if k > 1:
                fixed[label], factor[label] = round(e / k, 4), k
        n3 = 0
        for label, ec in rec.get("later_checked", {}).items():
            e = rec["later_stored"].get(label)
            k = _factor(e, ec, LATER_FACTORS, exact_only=True) if e is not None else 1
            if k > 1:
                fixed[label], factor[label] = round(e / k, 4), round(k, 4)
                n3 += 1
        if str(cif) in screened and not any(lab in f["g0"] for lab in fixed):
            rec["screen"] = {"n_g0": len(f["g0"]), "result": "clean"}
        changed = bool(new or new3 or scan) or fixed != rec["fixed"]
        rec["fixed"], rec["factor"] = fixed, factor
        n_fixed += len(fixed)
        n_later += n3
        n_files_fixed += bool(fixed)
        if changed:
            tmp = fx_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(allrec, indent=0))
            os.replace(tmp, fx_file)
            if fixed and (new or new3):
                print(f"{cif}: {len(fixed) - n3} of {len(f['g0'])} generation-0 and {n3} later-generation corrected",
                      flush=True)
    res = res1 + res2 + res3
    n_fail = sum(1 for r in res if r[3] is None)
    print(f"done: {len(res)} newly checked ({n_fail} failed); {n_fixed} structures in {n_files_fixed} files corrected "
          f"in total ({n_later} of them later-generation)", flush=True)
    if not args.no_low_end:
        low_end(args.runs, args.nproc, args.low_k, args.steps, args.sage)
    if args.rebuild_rematch:
        rebuild_rematch(args.runs)


if __name__ == "__main__":
    main()
