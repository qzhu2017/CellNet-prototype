#!/usr/bin/env python3
"""Fully blind run of the 84 CellNet benchmark crystals with scripts/run_blind.py.

Only the SMILES goes into the search: the space group, Z′, special sites, density and packing template are all
predicted or random (scripts/run_blind.py defaults plus the fixed rule RULE below, the same for every molecule),
and the CSD entry (PyXtal's bundled test.db) is used only to score the results. The 84 codes are 78 molecules
(ACSALA/ACSALA13, OXALAC02/11, UJIRIO01/05, XAFPAY/01/03, XULDUD/01): a blind search of a molecule is the same
whichever form is the target, so each molecule is searched once and scored against every benchmark form of it
(run_blind --polymorphs). Everything goes to blind84/ (--out).

    python benchmark/blind84.py targets                 # blind84/targets.tsv (78 molecules) from benchmark/results.csv
    python benchmark/blind84.py plan [--nproc 8]        # plan + task scripts of every molecule, nothing submitted
    python benchmark/blind84.py submit [--only CODE,..] # one throttled Slurm array (+ scoring job) per molecule
    python benchmark/blind84.py stop [--every 10]       # optional: stop a molecule once every form is found
    python benchmark/blind84.py status
    sbatch EM/rescore_energies.sh blind84               # after the searches: corrected Sage energies
    python benchmark/blind84.py summary [--nproc 24]    # blind84/summary.csv: found, closest, Sage rank per crystal

Options after the subcommand that this script does not know are passed on to run_blind.py, e.g. Slurm settings
(--partition P --constraint 'genoa|turin' --throttle 8 --nice 0) or plan settings (--sg-knn-weight 0); they come
after RULE, so they also override it (--frozen pass, --min-boxes 12, ...).
Run from the repository root in the cellnet environment, with CHARMM on PATH. RULE's --frozen inline needs a PyXtal
whose QRS takes save_frozen (PyXtal branch qrs-save-frozen); if the installed one does not, add
--pythonpath <a PyXtal source tree> to plan and submit (checked before anything is planned).

Cost: the full plans of the 78 molecules are 26,196 boxes in 9,033 tasks of at most 6 boxes on 24 CPUs: 192
general-position boxes per molecule (14,976) and 11,220 special-site boxes in 51 molecules (the first rule: ~46,000
boxes, ~0.9 M CPU-h if every task runs to the end; aspirin alone, 192 boxes: 1,408 CPU-h). `stop` keeps every remaining task of the run(s) (Hall, Z′, sites)
that matched, so their hit statistics are complete, and cancels the pending tasks of all other runs once every
form of a molecule has a match (< 0.3 Å); running tasks finish. The search never sees the reference, only the
decision to stop spending CPU does; Sage ranks are then over the structures searched up to the stop. Tasks start
in plan order (most probable space group first).

Found = some structure matches the experiment within 0.3 Å (max displacement, H removed; pymatgen StructureMatcher
ltol 0.3, angle_tol 5). Sage rank = rank of the lowest-energy match among the distinct structures of the whole
search (energy to 0.01 kcal/mol, density to 0.001 g/cm3; broken relaxations more than --drop-gap kcal/mol below
the 1st percentile dropped).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# the standard blind rule (same for every molecule, never chosen from the true group): space-group settings until
# their summed probability reaches 90 % (at most 10); exactly 192 boxes split by probability (no top-up); each
# general-position Z′ = 2 box searched once (pair-first on the even selection ranks, mirror/twin on the odd ones);
# frozen-lattice minima saved from the lattice-free relaxations (no second sweep); special sites only in the
# planned settings. The first rule (blind84/ACSALA, Dec 2026) was the first four options with --min-boxes 12.
RULE = ["--sg-top-p", "0.9", "--max-halls", "10", "--total-boxes", "192", "--min-boxes", "0",
        "--z2-split", "halves", "--frozen", "inline", "--special-groups", "0"]
MATCH_CUT = "0.3"
LABEL_D = re.compile(r"-d([0-9.]+)")


def test_db():
    import pyxtal
    return os.path.join(os.path.dirname(pyxtal.__file__), "database", "test.db")


def env():
    e = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}  # safe to call inside a Slurm job
    e["PYTHONPATH"] = str(ROOT / "runtime") + (":" + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    return e


def check_frozen_inline(extra):
    """--frozen inline needs a PyXtal whose QRS takes save_frozen: check the one the tasks will import."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--frozen")
    ap.add_argument("--pythonpath", default="")
    a, _ = ap.parse_known_args(RULE + extra)
    if a.frozen != "inline":
        return
    e = env()
    if a.pythonpath:
        e["PYTHONPATH"] = ":".join([str(ROOT / "runtime"), str((ROOT / a.pythonpath).resolve())]
                                   + e["PYTHONPATH"].split(":")[1:])
    code = ("import inspect, sys; from pyxtal.optimize import QRS; "
            "sys.exit('save_frozen' not in inspect.signature(QRS.__init__).parameters)")
    if subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=e, capture_output=True).returncode:
        sys.exit("RULE runs --frozen inline, which needs a PyXtal whose QRS takes save_frozen (this one does not): "
                 "pass --pythonpath <PyXtal source with it> or --frozen pass")


def targets(out):
    f = out / "targets.tsv"
    if not f.is_file():
        sys.exit(f"{f} missing: run  python benchmark/blind84.py targets")
    return list(csv.DictReader(open(f), delimiter="\t"))


def plan_of(out, code):
    f = out / code / "blind_plan.json"
    return json.loads(f.read_text()) if f.is_file() else None


def blind_cmd(out, t, submit, extra):
    c = [sys.executable, "scripts/run_blind.py", t["code"], "--smiles", t["smiles"], "--db", test_db(),
         "--out", str(out), *RULE, *extra]
    if t["polymorphs"]:
        c += ["--polymorphs", t["polymorphs"]]
    return c + (["--submit"] if submit else [])


def cmd_targets(out):
    from rdkit import Chem

    groups = {}
    for r in csv.DictReader(open(ROOT / "benchmark/results.csv")):
        m = Chem.MolFromSmiles(r["smiles"])
        groups.setdefault(Chem.MolToSmiles(m) if m else r["smiles"], []).append(r)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "targets.tsv", "w") as fh:
        fh.write("code\tsmiles\tpolymorphs\n")
        for rs in groups.values():
            fh.write(f"{rs[0]['code']}\t{rs[0]['smiles']}\t{','.join(r['code'] for r in rs[1:])}\n")
    print(f"{sum(len(v) for v in groups.values())} codes, {len(groups)} molecules -> {out / 'targets.tsv'}")


def _plan(job):
    out, t, extra = job
    (out / t["code"]).mkdir(parents=True, exist_ok=True)
    r = subprocess.run(blind_cmd(out, t, False, extra), cwd=ROOT, capture_output=True, text=True, env=env())
    (out / t["code"] / "plan.log").write_text(r.stdout + r.stderr)
    p = plan_of(out, t["code"])
    return t["code"], r.returncode, len(p["tasks"]) if p and "tasks" in p else -1


def cmd_plan(out, nproc, extra):
    with Pool(nproc) as pool:
        res = pool.map(_plan, [(out, t, extra) for t in targets(out)], chunksize=1)
    for code, rc, n in sorted(res, key=lambda x: -x[2]):
        print(f"{code:10s} rc={rc} tasks={n}")
    print(f"total tasks {sum(n for _, _, n in res if n > 0)}; failed (see <code>/plan.log): "
          f"{[c for c, rc, n in res if rc or n < 0] or '-'}")


def cmd_submit(out, only, extra):
    for t in targets(out):
        if only and t["code"] not in only:
            continue
        p = plan_of(out, t["code"])
        if p and p.get("array_job"):
            print(f"{t['code']}: already submitted (array {p['array_job']})")
            continue
        (out / t["code"]).mkdir(parents=True, exist_ok=True)
        r = subprocess.run(blind_cmd(out, t, True, extra), cwd=ROOT, capture_output=True, text=True, env=env())
        (out / t["code"] / "plan.log").write_text(r.stdout + r.stderr)
        p = plan_of(out, t["code"]) or {}
        print(f"{t['code']}: " + (f"array {p['array_job']} ({len(p['tasks'])} tasks)" if p.get("array_job")
                                  else f"FAILED (rc {r.returncode}, see {out / t['code'] / 'plan.log'})"))


def hits_of(out, code, refs):
    """{ref: [(task index, tag, closest max_disp)]} of the finished tasks with a match < 0.3 Å."""
    tags = {tk["tag"]: i for i, tk in enumerate((plan_of(out, code) or {}).get("tasks", []))}
    hits = {}
    for ref in refs:
        for f in (out / code).glob(f"*/rematch_{ref}_0.7/summary.json"):
            try:
                sm = json.loads(f.read_text())
            except (OSError, ValueError):
                continue  # being written
            if ((sm.get("by_cutoff") or {}).get(MATCH_CUT) or {}).get("n_matched"):
                tag = f.parents[1].name
                hits.setdefault(ref, []).append((tags.get(tag, 10**6), tag, round(sm["closest"]["max_disp"], 3)))
    return hits


def refs_of(t):
    return [t["code"]] + [c for c in t["polymorphs"].split(",") if c]


def cmd_stop(out, every):
    while True:
        state_f = out / "stop_state.json"
        state = json.loads(state_f.read_text()) if state_f.is_file() else {}
        for t in targets(out):
            code, p = t["code"], plan_of(out, t["code"]) or {}
            if code in state or not p.get("array_job"):
                continue
            refs = refs_of(t)
            hits = hits_of(out, code, refs)
            if not all(r in hits for r in refs):
                continue
            tasks, groups = p["tasks"], p["groups"]
            keep = {tasks[i]["run"] for v in hits.values() for i, _, _ in v if i < len(tasks)}
            r = subprocess.run(["squeue", "-h", "-r", "-t", "PD", "-j", str(p["array_job"]), "-o", "%K"],
                               capture_output=True, text=True, env=env())
            pend = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
            drop = [i for i in pend if tasks[i]["run"] not in keep]
            for k in range(0, len(drop), 200):
                subprocess.run(["scancel", *[f"{p['array_job']}_{i}" for i in drop[k:k + 200]]],
                               capture_output=True, env=env())
            state[code] = {"time": time.strftime("%F %T"), "first_hit": {ref: min(v) for ref, v in hits.items()},
                           "kept_runs": [groups[i]["tag"] for i in sorted(keep)], "n_cancelled": len(drop)}
            print(f"{code}: found ({', '.join(f'{ref} {v[1]} {v[2]} Å' for ref, v in state[code]['first_hit'].items())})"
                  f"; finishing {state[code]['kept_runs']}, {len(drop)} pending tasks cancelled", flush=True)
            state_f.write_text(json.dumps(state, indent=1))
        if not every:
            return
        time.sleep(60 * every)


def cmd_status(out):
    n_found = 0
    for t in targets(out):
        p = plan_of(out, t["code"]) or {}
        done = len(list((out / t["code"]).glob(f"*/rematch_{t['code']}_0.7/summary.json")))
        hits = hits_of(out, t["code"], refs_of(t))
        n_found += len(hits)
        print(f"{t['code']:10s} tasks {done:4d}/{len(p.get('tasks', [])):<4d} array {p.get('array_job', '-'):>10s}  "
              f"found: {', '.join(f'{r} {min(v)[2]} Å' for r, v in hits.items()) or '-'}")
    print(f"crystals found so far: {n_found} of {sum(len(refs_of(t)) for t in targets(out))}")


def _scan(path):
    """(E kcal/mol per molecule, density) of every structure in one search CIF (corrected signed energies)."""
    from cellnet.cif_energy import scan_energies
    out = []
    for lab, e in scan_energies(path):
        d = LABEL_D.search(lab)
        if d:
            out.append((e, float(d.group(1))))
    return out


def _key(e, d):
    # |E| as in the campaign tables (the search CIF labels carry |E| only)
    return round(abs(e), 2), round(d, 3)


def sage_rank(run, ref, rows, drop_gap):
    """(rank, distinct structures, kJ/mol above the lowest) of the lowest-energy match < 0.3 Å to ref."""
    import numpy as np

    if not rows:
        return None
    e = np.array([r[0] for r in rows])
    anchor = float(np.percentile(e, 1.0))
    uniq = {}
    for r in rows:
        if r[0] >= anchor - drop_gap:
            uniq.setdefault(_key(*r), r)
    good = sorted(uniq.values())
    hits = {}
    for f in glob.glob(f"{run}/sg_*/rematch_{ref}_0.7/all_mapped.csv"):
        try:
            for r in csv.DictReader(open(f)):
                d = LABEL_D.search(r["label"])
                if d and r.get("energy") not in (None, ""):
                    k = _key(float(r["energy"]), float(d.group(1)))  # corrected energy (energy_fix.json applied)
                    hits[k] = min(hits.get(k, 9.9), float(r["max_disp"]))
        except (OSError, KeyError, ValueError):
            continue  # a table being rewritten by a running scoring job
    for i, (en, de) in enumerate(good):
        if hits.get(_key(en, de), 9.9) < float(MATCH_CUT):
            return i + 1, len(good), round((en - good[0][0]) * 4.184, 2)
    return None


def cmd_summary(out, nproc, drop_gap):
    rows_out = []
    for t in targets(out):
        run = out / t["code"]
        files = sorted(glob.glob(f"{run}/sg_*/**/*all.cif", recursive=True))
        with Pool(nproc) as p:
            rows = [r for part in p.map(_scan, files, chunksize=4) for r in part]
        for ref in refs_of(t):
            closest, found_in = (9.9, ""), []
            for f in glob.glob(f"{run}/sg_*/rematch_{ref}_0.7/summary.json"):
                try:
                    sm = json.loads(Path(f).read_text())
                except (OSError, ValueError):
                    continue
                tag = Path(f).parents[1].name
                c = (sm.get("closest") or {}).get("max_disp")
                if c is not None and c < closest[0]:
                    closest = (c, tag)
                if ((sm.get("by_cutoff") or {}).get(MATCH_CUT) or {}).get("n_matched"):
                    found_in.append(re.sub(r"_c\d+$", "", tag))
            rk = sage_rank(run, ref, rows, drop_gap) if found_in else None
            rows_out.append({"code": ref, "molecule": t["code"], "found": int(bool(found_in)),
                             "closest_max_disp": round(closest[0], 3) if closest[1] else "",
                             "closest_task": closest[1], "matched_runs": " ".join(sorted(set(found_in))),
                             "sage_rank": rk[0] if rk else "", "distinct_structures": rk[1] if rk else len(rows),
                             "dE_kJmol": rk[2] if rk else ""})
            r = rows_out[-1]
            print(f"{ref:10s} found {r['found']}  closest {r['closest_max_disp']!s:6s} rank {r['sage_rank']!s:>7s} "
                  f"of {r['distinct_structures']:>8}  dE {r['dE_kJmol']!s:>6s} kJ/mol  {r['matched_runs']}", flush=True)
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"found {sum(r['found'] for r in rows_out)} of {len(rows_out)} crystals -> {out / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["targets", "plan", "submit", "stop", "status", "summary"])
    ap.add_argument("--out", default="blind84", help="campaign folder (default blind84/)")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--only", default="", help="submit: only these molecules (comma-separated codes)")
    ap.add_argument("--every", type=float, default=0, help="stop: repeat every this many minutes (0 = once)")
    ap.add_argument("--drop-gap", type=float, default=10.0,
                    help="summary: structures more than this many kcal/mol below the 1st percentile are broken")
    a, extra = ap.parse_known_args()
    out = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    if a.command == "targets":
        cmd_targets(out)
    elif a.command == "plan":
        check_frozen_inline(extra)
        cmd_plan(out, a.nproc, extra)
    elif a.command == "submit":
        check_frozen_inline(extra)
        cmd_submit(out, {c for c in a.only.split(",") if c}, extra)
    elif a.command == "stop":
        cmd_stop(out, a.every)
    elif a.command == "status":
        cmd_status(out)
    else:
        cmd_summary(out, a.nproc, a.drop_gap)


if __name__ == "__main__":
    main()
