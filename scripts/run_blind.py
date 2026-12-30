#!/usr/bin/env python3
"""Blind CSP: predict the space group(s), then run CellNet in each, with per-draw densities.

The auxiliary model (scripts/train_aux.py) gives p(Hall, Z′ | molecule), mixed with a nearest-neighbour vote of
the 50 most similar training molecules: p = 0.7 p_aux + 0.3 p_knn (--sg-knn-weight 0.3, cellnet/sg_knn.py;
0 = auxiliary model only). The most probable
(Hall, Z′) classes are taken until their summed probability reaches --sg-top-p (at most
--max-groups), and the box budget (--total-boxes) is split between them in proportion to
probability (at least --min-boxes each). All runs go into one Slurm array (bl-CODE): each
run is sliced into tasks of at most --chunk-boxes boxes (run_pipeline --conf-slice), each
task scores itself against the CSD entry when its search ends, and a scoring job runs after
the whole array (also against the Sage-relaxed experiment). In every
job the flow draws get their own density from the density mixture (--aux-checkpoint), the
packing template is a random placement in that class (not the CSD structure), and the CSD
entry, if given, is used only to check matches.

  # plan only
  python scripts/run_blind.py YIFCAU01 --db EM_z12/YIFCAU01/YIFCAU01.db --out EM_blind
  # submit one Slurm array (24-CPU tasks, low priority) + its scoring job; --partition/--constraint as needed
  python scripts/run_blind.py YIFCAU01 --db EM_z12/YIFCAU01/YIFCAU01.db --out EM_blind --submit

Results: <out>/<CODE>/sg_<Hall>_z<Z′>[_c<slice>]/ ; plan (with the task list) in
<out>/<CODE>/blind_plan.json; task scripts in tasks/, Slurm logs in logs/

One plan per molecule, from the SMILES alone:
  * Z′ = 1, general positions: each likely Hall setting (p(Hall) from the auxiliary model).
  * Z′ = 2: --z2-share of each setting's boxes (fixed: Z′ = 2 cannot be told from the molecule, test AUC
    0.63 for the auxiliary model and for a dedicated classifier). Of these, --z2-pair-share (default 0.7) run
    pair-first (sg_<Hall>_z2_pair: the molecule's lowest vacuum pairs, mirror-image and same-handed, placed as
    rigid units; the pair pool is built once from the SMILES, cellnet/pair_first.py -> <out>/<CODE>/pairs/)
    on every box of the setting with that share of the starts per box; the one-molecule-at-a-time run
    (sg_<Hall>_z2) keeps the top (1 - share) of the boxes at full depth.
  * Special sites: only site symmetries a conformer of the molecule can adopt (inversion centre, 2-fold
    axis, mirror ...), --special-boxes per arrangement.
--pair-first instead runs every Z′ = 2 box both ways (pair-first and one at a time on the same boxes); --z2-split halves
searches each Z′ = 2 box once (pair-first on the even selection ranks, one at a time on the odd ones, both at full
depth), and --min-boxes 0 keeps the total at exactly --total-boxes (no top-up).

Energies: before quoting a Sage energy or rank, run EM/rescore_energies.sh on the finished run (it corrects search
structures that PyXtal stored with a wrong energy; see cellnet/cif_energy.py).
  # add pair-first to a finished blind run (same plan arguments as that run)
  python scripts/run_blind.py OSEWEQ --db EM_z12/OSEWEQ/OSEWEQ.db --out EM_blind --max-halls 10 --total-boxes 192 --min-boxes 12 --only-pair-first --submit
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))



def _first_existing(*paths):
    return next((p for p in paths if p.exists()), paths[0])


# shipped checkpoints first; outputs/ holds them after a local (re)training run
FLOW = _first_existing(ROOT / "checkpoints/cellnet_flow_z12/best.pt",
                       ROOT / "outputs/joint_z12/flow_scratch/given_hz_conditional_lattice_flow_gnn/best.pt")
AUX = _first_existing(ROOT / "checkpoints/aux_sg_density/best.pt", ROOT / "outputs/aux_sg_density/best.pt")

# Same search as benchmark/run_code.sh (kept in sync by hand; run_code.sh is not edited
# while jobs read it), but strictly blind: --strict-posthoc-search keeps the experimental
# structure out of the search entirely, so no box stops early on a match and the
# frozen-box pass (--adaptive-relax) always runs. Matching is done afterwards by a
# separate scoring job (EM/rematch.py) that starts when all group jobs have finished.
PROTOCOL = [
    "--strict-posthoc-search", "--qrs-stages", "12", "--qrs-samples-per-stage", "1024",
    "--max-lattice-qrs-lambda-ratio", "8.0", "--conf-ngen", "20", "--conf-npop", "96",
    "--conf-selection", "multichannel", "--conf-channel-lambda", "6", "--conf-channel-qrs-loss", "6",
    "--conf-channel-density", "4", "--conf-channel-disagreement", "4",
    "--conf-channel-axis-alternates", "12", "--axis-alternate-top", "6", "--conf-qrs-origin-only",
    "--conf-restarts", "1", "--conf-seed-stride", "100000", "--cell-blind", "--relax-lattice",
    "--adaptive-relax", "--no-conf-check-stable",
]


def plan(probs, top_p, max_halls, total_boxes, min_boxes, zprimes=(1.0, 2.0), z2_share=0.4, min_boxes_z1=0):
    """Rank Hall settings by p(Hall) = sum over Z′ (the space-group head ranks the right
    setting well, but its Z′ choice is weak: AUC 0.71 on the test set), take the top
    settings until their probability reaches top_p (at most max_halls), and run each with
    every Z′ in ``zprimes``. Boxes go to settings in proportion to p(Hall); within a setting
    Z′ = 2 gets ``z2_share`` of them. Each (setting, Z′) run then gets at least ``min_boxes``,
    which can take the total above ``total_boxes``; with ``min_boxes`` = 0 there is no top-up and
    exactly ``total_boxes`` are split (largest remainder), runs that get none being dropped.
    ``min_boxes_z1`` then tops up the Z′ = 1 runs only (a low-prior setting with 6 cells missed YOKBIK,
    found with 64), leaving the Z′ = 2 runs at their share."""
    p_hall = {}
    for hall, _zp, p in probs:
        p_hall[hall] = p_hall.get(hall, 0.0) + p
    halls, cum = [], 0.0
    for hall in sorted(p_hall, key=lambda h: -p_hall[h]):
        if len(halls) >= max_halls or (halls and cum >= top_p):
            break
        halls.append(hall)
        cum += p_hall[hall]
    psum = sum(p_hall[h] for h in halls)
    groups = []
    for h in halls:
        n_h = total_boxes * p_hall[h] / psum
        for z in zprimes:
            share = (z2_share if z == 2.0 else 1.0 - z2_share) if len(zprimes) > 1 else 1.0
            groups.append({"hall": h, "zprime": z, "prob": round(p_hall[h], 4),
                           "boxes": max(min_boxes, round(n_h * share)), "raw": n_h * share})
    if min_boxes <= 0:
        floor = [int(g["raw"]) for g in groups]
        order = sorted(range(len(groups)), key=lambda i: -(groups[i]["raw"] - floor[i]))
        for i in order[: total_boxes - sum(floor)]:
            floor[i] += 1
        for g, n in zip(groups, floor):
            g["boxes"] = n
        groups = [g for g in groups if g["boxes"] > 0]
    for g in groups:
        del g["raw"]
        if g["zprime"] == 1.0:
            g["boxes"] = max(g["boxes"], min_boxes_z1)
    return groups, cum


def skip_rare_z2(groups, probs, halls=(90, 290), max_p=0.01):
    """Drop the general-position Z′ = 2 runs of the Hall settings in ``halls`` whose predicted p(Hall, Z′ = 2) is below
    ``max_p``. Default C2/c and Pbca: Z′ = 2 puts 16 molecules in their cells, the most expensive boxes (up to ~40 CPU-h
    each, the 9-12 h stragglers of the floor reruns), yet it is 2.1% of their training crystals; for eight of nine blind
    targets the model gave it under 0.4% (UJIRIO01's Pbca Z′ = 2, 2.5%, is kept). Replayed on those nine runs it saved
    1,230 of 27,136 CPU-h and kept the cells of every Z′ = 2 form searched (UJIRIO02, BOQQUT01, ACSALA24, XAFPAY02,
    OSEWEQ). Returns (kept groups, dropped Hall numbers)."""
    p2 = {}
    for h, z, p in probs:
        if abs(float(z) - 2.0) < 1e-6:
            p2[h] = p2.get(h, 0.0) + p
    drop = {g["hall"] for g in groups
            if g["hall"] in halls and abs(float(g["zprime"]) - 2.0) < 1e-6 and p2.get(g["hall"], 0.0) < max_p}
    kept = [g for g in groups if not (g["hall"] in drop and abs(float(g["zprime"]) - 2.0) < 1e-6 and not g.get("wyckoff"))]
    return kept, sorted(drop)


def _normalizer_letter_maps(g):
    """Wyckoff-letter permutations under the group's Euclidean normalizer (origin shifts
    and other symmetry-preserving moves). Two site combinations related by one of these
    are the same crystal in a different origin, so only one is searched."""
    letters = [wp.letter for wp in g][::-1]  # a, b, c, ...
    maps = [{l: l for l in letters}]
    try:
        for row in g.get_alternatives()["Transformed WP"]:
            images = row.split()
            if len(images) == len(letters):
                maps.append(dict(zip(letters, images)))
    except Exception:  # no table for this setting: keep every combination
        pass
    return maps


class SiteFit:
    """Can the molecule sit on a site with this site symmetry? Decided from the SMILES alone:
    the search's own conformer generator must give at least one conformer whose symmetry
    contains the site symmetry (e.g. a centrosymmetric conformer for an inversion centre,
    a C2 conformer for a 2-fold axis). Cached per site point group."""

    def __init__(self, smiles):
        self.smiles = smiles.strip()
        self.cache = {}

    def __call__(self, wp):
        key = wp.get_site_symmetry_object().name.replace(".", "")
        if key not in self.cache:
            from cellnet.lattice_conf_pipeline import _pregen_component_pool

            try:
                pool, _ = _pregen_component_pool(self.smiles, [wp])
                self.cache[key] = bool(pool)
            except Exception as exc:  # conformer generation failure: treat as no fit
                print(f"  site-symmetry check {key} failed ({exc}); treated as no fit")
                self.cache[key] = False
        return self.cache[key]


def special_site_runs(hall, zprimes, fits, max_sites=4):
    """Every way to fill one Hall setting with molecules on special sites, for each Z′.

    Z′ fixes the molecules per cell, Z = Z′ x (general-position multiplicity). Each run puts
    every molecule on a special site of one site symmetry that the molecule can adopt
    (``fits``): e.g. P2_1/c Z′ = 1/2 -> 2a; Z′ = 1 -> 2a+2b, 2a+2c, 2a+2d; Fdd2 Z′ = 1/2 -> 8a;
    Z′ = 1 -> 8a+8a (two molecules on 2-fold axes). A site without free parameters (an
    inversion centre) holds at most one molecule; a site with free parameters (an axis or a
    plane) can hold several. Combinations equivalent under the normalizer are searched once.
    At most ``max_sites`` molecules in the asymmetric unit.
    Returns [(labels, zprime, site_symmetry)], fewest molecules first.
    """
    from pyxtal.symmetry import Group

    g = Group(hall, use_hall=True)
    n_gp = len(g[0])
    maps = _normalizer_letter_maps(g)
    by_symm = {}
    for wp in g:
        if wp.multiplicity < n_gp and fits(wp):
            by_symm.setdefault(wp.get_site_symmetry_object().name, []).append(wp)
    runs, seen = [], set()
    for zp in sorted(zprimes):
        z_mols = zp * n_gp
        if abs(z_mols - round(z_mols)) > 1e-6:
            continue
        z_mols = int(round(z_mols))
        for symm, wps in by_symm.items():
            wps = sorted(wps, key=lambda w: w.letter)

            def extend(start, left, chosen):
                if left == 0:
                    yield list(chosen)
                    return
                if len(chosen) >= max_sites:
                    return
                for i in range(start, len(wps)):
                    w = wps[i]
                    if w.multiplicity > left:
                        continue
                    # an inversion centre (no free parameter) takes one molecule only
                    nxt = i if w.get_dof() > 0 else i + 1
                    chosen.append(w)
                    yield from extend(nxt, left - w.multiplicity, chosen)
                    chosen.pop()

            for combo in extend(0, z_mols, []):
                letters = [w.letter for w in combo]
                key = min(tuple(sorted(m[l] for l in letters)) for m in maps)
                if (zp, key) in seen:
                    continue
                seen.add((zp, key))
                runs.append(([w.get_label() for w in combo], zp, symm))
    return runs


def make_tasks(groups, chunk, special_chunk=None):
    """Split every run into array tasks of at most `chunk` boxes (`special_chunk` for runs
    with molecules on special sites, whose DFS boxes are slower) and order them so the most
    probable group finishes first: groups in plan order; inside a Hall setting, slice 0 of
    every run, then slice 1, ... Returns [{run, slice, n_slices, tag}]."""
    by_hall = {}
    for r, g in enumerate(groups):
        by_hall.setdefault(g["hall"], []).append(r)
    tasks = []
    for runs in by_hall.values():
        n_sl = {}
        for r in runs:
            c = special_chunk if (special_chunk and groups[r].get("wyckoff")) else chunk
            n_sl[r] = max(1, -(-groups[r]["boxes"] // c))
        for i in range(max(n_sl.values())):
            for r in runs:
                if i < n_sl[r]:
                    tag = groups[r]["tag"] + (f"_c{i}" if n_sl[r] > 1 else "")
                    tasks.append({"run": r, "slice": i, "n_slices": n_sl[r], "tag": tag})
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("code", help="CSD code (for matching and folder name); with --smiles any name")
    ap.add_argument("--db", default=None, help="PyXtal db holding the CSD entry (matching only)")
    ap.add_argument("--smiles", default=None, help="SMILES (default: from --db)")
    ap.add_argument("--polymorphs", default="", metavar="CODE,...",
                    help="other known polymorphs of the molecule in --db: every task, the final scoring and the "
                    "polymorph scoring jobs also score against them (matching only; the search does not use them)")
    ap.add_argument("--out", default=str(ROOT / "EM_blind"))
    ap.add_argument("--checkpoint", default=str(FLOW))
    ap.add_argument("--aux-checkpoint", default=str(AUX))
    ap.add_argument("--sg-top-p", type=float, default=0.9)
    ap.add_argument("--sg-knn-weight", type=float, default=0.3,
                    help="mix p(Hall, Z') with the nearest-neighbour vote of training molecules: "
                         "(1 - w) p_aux + w p_knn (cellnet/sg_knn.py; default 0.3; 0 = auxiliary model only)")
    ap.add_argument("--sg-knn-k", type=int, default=50, help="training molecules in the neighbour vote")
    ap.add_argument("--max-halls", type=int, default=4, help="most Hall settings to run")
    ap.add_argument("--zprimes", default="1,2", help="Z′ values to run in each Hall setting")
    ap.add_argument("--z2-share", type=float, default=0.4, help="share of a setting's boxes for Z′ = 2")
    ap.add_argument("--groups", default=None, metavar="HALL:ZP,...",
                    help="skip the space-group prediction and run these (Hall, Z′), e.g. 143:2 "
                    "(tests the per-draw density alone)")
    ap.add_argument("--special", choices=["auto", "off"], default="auto",
                    help="special-site branch: also search arrangements with molecules on special "
                    "sites (inversion centres, 2-fold axes, mirrors, ...) whose site symmetry some "
                    "conformer of the molecule can adopt; decided from the SMILES alone")
    ap.add_argument("--only-special", action="store_true",
                    help="submit only the special-site runs (general-position runs already submitted); "
                    "plan goes to blind_plan_special.json")
    ap.add_argument("--special-groups", type=int, default=3,
                    help="besides the planned Hall settings, the most probable settings that have a "
                    "special site the molecule fits")
    ap.add_argument("--special-zprimes", default="0.5",
                    help="Z′ values for special-site arrangements (default 0.5: one molecule on one special site; "
                    "'0.5,1,2' adds two or four molecules on different sites, which were 192 of YOKBIK's 252 site cells "
                    "and found nothing that the Z′ = 1/2 and general cells did not)")
    ap.add_argument("--special-max-sites", type=int, default=4, help="most molecules in the asymmetric unit")
    ap.add_argument("--max-special-runs", type=int, default=8,
                    help="most special-site runs per Hall setting (fewest molecules per cell first)")
    ap.add_argument("--special-boxes", type=int, default=12, help="boxes per special-site run")
    ap.add_argument("--z2-pair-share", type=float, default=0.7,
                    help="share of each general-position Z′ = 2 group's boxes run pair-first (sg_<Hall>_z2_pair); "
                    "the rest run one molecule at a time. 0 = no pair-first")
    ap.add_argument("--pythonpath", default="",
                    help="directory put first on PYTHONPATH (after runtime/) in every task, pair-pool and scoring "
                    "job, e.g. a PyXtal source snapshot to run instead of the installed one")
    ap.add_argument("--frozen", choices=["pass", "inline"], default="pass",
                    help="frozen-lattice structures of general-position QRS boxes: 'pass' runs a second, "
                    "fixed-lattice sweep over the same boxes (--adaptive-relax); 'inline' saves each trial's "
                    "fixed-lattice minimum from its own lattice-free relaxation instead (run_pipeline "
                    "--save-frozen, about a third less CPU; needs a PyXtal with QRS(save_frozen)). Special-site "
                    "(DFS) boxes keep the separate pass")
    ap.add_argument("--z2-split", choices=["overlap", "halves"], default="overlap",
                    help="general-position Z′ = 2 cells: 'overlap' runs pair-first on every cell with --z2-pair-share "
                    "of the starts and one-at-a-time on the top (1 - share) of the same cells; 'halves' searches each "
                    "cell once, pair-first on the even selection ranks and one-at-a-time (mirror/twin) on the odd "
                    "ones, both at full depth (--pair-starts starts, all generations)")
    ap.add_argument("--pair-first", action="store_true",
                    help="run every general-position Z′ = 2 box both ways (pair-first on the same boxes as the "
                    "one-at-a-time run) instead of splitting them by --z2-pair-share")
    ap.add_argument("--only-pair-first", action="store_true",
                    help="submit only the pair-first runs (the rest already submitted); plan goes to "
                    "blind_plan_pair.json")
    ap.add_argument("--pair-top", type=int, default=4, help="pair-first: lowest vacuum pairs placed in each box")
    ap.add_argument("--pair-starts", type=int, default=2000, help="pair-first: rigid starts per box")
    ap.add_argument("--pair-samples", type=int, default=12000, help="pair pool: random contact pairs relaxed")
    ap.add_argument("--pair-cpus", type=int, default=48, help="CPUs of the pair-pool job")
    ap.add_argument("--plan-only", action="store_true", help="print the plan; skip the job scripts")
    ap.add_argument("--total-boxes", type=int, default=128)
    ap.add_argument("--min-boxes", type=int, default=8,
                    help="at least this many cells per (setting, Z′) run, which can take the total above --total-boxes; "
                    "0 = no top-up: exactly --total-boxes cells, split in proportion to p")
    ap.add_argument("--min-boxes-z1", type=int, default=0,
                    help="at least this many cells per Z′ = 1 run only (Z′ = 2 runs keep their share); "
                    "can take the total above --total-boxes. 0 = off")
    ap.add_argument("--site-z2", choices=["both", "pair"], default="both",
                    help="general-position Z′ = 2 cells when the molecule fits a special site: 'both' (default) keeps "
                    "the one-at-a-time and dimer-based cells, 'pair' keeps the dimer-based cells only")
    ap.add_argument("--skip-z2-halls", default="90,290",
                    help="Hall settings whose general-position Z′ = 2 runs are dropped when the predicted p(Hall, Z′ = 2) "
                    "is below --skip-z2-max-p (default C2/c and Pbca: 16 molecules per cell, rare); '' = keep them")
    ap.add_argument("--skip-z2-max-p", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=192)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sage", default="updated", help="force field: updated (updated Sage 2.1, default), 2.1 (published Sage 2.1), or an *.offxml file")
    ap.add_argument("--submit", action="store_true", help="submit one Slurm job array (and its scoring job)")
    ap.add_argument("--chunk-boxes", type=int, default=6, help="boxes per array task (runs are sliced)")
    ap.add_argument("--special-chunk-boxes", type=int, default=2,
                    help="boxes per task for special-site (DFS) runs, whose boxes are slower")
    ap.add_argument("--partition", default="", help="Slurm partition ('' = the cluster's default)")
    ap.add_argument("--constraint", default="",
                    help="Slurm node features, e.g. 'genoa|turin' (AMD Genoa/Turin ran a 6-box task 1.5x faster than "
                    "Intel Cascade Lake, 2.1 vs 3.2 h); '' = any")
    ap.add_argument("--cpus", type=int, default=24, help="measured: 24-CPU tasks keep ~64%% of CPUs busy, 48 only ~38%%")
    ap.add_argument("--mem", default="40G", help="measured peak ~20 GB at 24 CPUs, ~35 GB at 48")
    ap.add_argument("--time", default="2-00:00:00", help="wall time per array task (6 boxes)")
    ap.add_argument("--throttle", type=int, default=4, help="array tasks running at once")
    ap.add_argument("--nice", type=int, default=200, help="below the user's other jobs: fills leftover CPUs")
    args = ap.parse_args()
    polymorphs = [c for c in args.polymorphs.split(",") if c and c != args.code]
    if polymorphs and not args.db:
        sys.exit("--polymorphs needs --db")

    from cellnet.aux_inference import predict_space_groups
    from cellnet.forcefields import resolve_sage

    smiles = args.smiles
    if smiles is None:
        if not args.db:
            sys.exit("give --smiles or --db")
        from cellnet.lattice_conf_pipeline import load_crystal_from_db

        smiles = load_crystal_from_db(args.db, args.code).smiles
    probs = predict_space_groups(args.aux_checkpoint, smiles)
    if args.sg_knn_weight > 0:
        from cellnet.sg_knn import knn_space_groups, mix
        probs = mix(probs, knn_space_groups(smiles, args.sg_knn_k), args.sg_knn_weight)
    if args.groups:
        manual = [(int(g.split(":")[0]), float(g.split(":")[1])) for g in args.groups.split(",")]
        n = max(args.min_boxes, args.total_boxes // len(manual))
        groups = [{"hall": h, "zprime": z, "prob": None, "boxes": n} for h, z in manual]
        cum = float("nan")
    else:
        zps = tuple(float(z) for z in args.zprimes.split(","))
        groups, cum = plan(probs, args.sg_top_p, args.max_halls, args.total_boxes, args.min_boxes,
                           zprimes=zps, z2_share=args.z2_share, min_boxes_z1=args.min_boxes_z1)
    z2_skipped = []
    if args.skip_z2_halls and not args.groups:  # settings given with --groups are run as asked
        groups, z2_skipped = skip_rare_z2(groups, probs, tuple(int(h) for h in args.skip_z2_halls.split(",")),
                                          args.skip_z2_max_p)

    from pyxtal.symmetry import Group

    p_hall = {}
    for hall, _zp, p in probs:
        p_hall[hall] = p_hall.get(hall, 0.0) + p
    # Special-site branch: from the molecule (which site symmetries a conformer can adopt),
    # the Z′ values and the space groups only; never from the CSD entry.
    special_note = "off"
    special = []
    site_fits = False
    if args.special != "off" and not args.only_pair_first:
        fits = SiteFit(smiles)
        sp_zps = [float(z) for z in args.special_zprimes.split(",")]
        # One Hall setting per space group: P2_1/c, P2_1/n and P2_1/a give the same crystals
        # in different cells, so the special-site runs go to the most probable setting only,
        # ranked by the group's probability summed over its settings.
        num = {h: Group(h, use_hall=True).number for h in p_hall}
        p_num, best_hall = {}, {}
        for h, p in p_hall.items():
            p_num[num[h]] = p_num.get(num[h], 0.0) + p
            if num[h] not in best_hall or p > p_hall[best_hall[num[h]]]:
                best_hall[num[h]] = h
        if args.groups:
            halls = list(dict.fromkeys(g["hall"] for g in groups))
        else:
            planned = list(dict.fromkeys(num[g["hall"]] for g in groups))
            halls = [best_hall[n] for n in planned]
        extra = 0
        for n in ([] if args.groups else sorted(p_num, key=lambda n: -p_num[n])):
            if extra >= args.special_groups:
                break
            h = best_hall[n]
            if h not in halls and any(w.multiplicity < len(Group(h, use_hall=True)[0]) and fits(w)
                                      for w in Group(h, use_hall=True)):
                halls.append(h)
                extra += 1
        for h in halls:
            runs = special_site_runs(h, sp_zps, fits, args.special_max_sites)
            for labels, zp, symm in runs[: args.max_special_runs]:
                special.append({"hall": h, "zprime": zp, "prob": round(p_num.get(num.get(h), 0.0), 4),
                                "boxes": args.special_boxes, "wyckoff": ",".join(labels),
                                "site_symmetry": symm, "n_arrangements": len(runs),
                                "tag": f"sg_{h}_site_{''.join(labels)}"})
        ok = sorted(k for k, v in fits.cache.items() if v)
        site_fits = bool(ok)
        special_note = (f"molecule fits site symmetries {ok}" if ok else
                        f"no conformer fits any special site (tested {sorted(fits.cache)})")
    groups = special if args.only_special else groups + special
    if args.only_special:
        cum = float("nan")
    for g in groups:
        g.setdefault("tag", f"sg_{g['hall']}_z{g['zprime']:g}")
    pair_groups = []
    z2_general = [g for g in groups if not g.get("wyckoff") and abs(float(g["zprime"]) - 2.0) < 1e-6]
    if args.pair_first or args.only_pair_first:
        # general-position Z′ = 2 runs only (the pair is the two independent copies), on the same boxes
        pair_groups = [dict(g, tag=g["tag"] + "_pair", pair_first=True) for g in z2_general]
    elif args.z2_split == "halves":
        # each Z′ = 2 cell is searched once: the group's selection (same seed, so the same cells either way) is
        # split by rank, even ranks pair-first and odd ranks one-at-a-time, so both get cells of every selection
        # channel. "select" is the run's selection size, "parity" which ranks it searches (run_pipeline
        # --conf-slice with stride 2).
        for g in z2_general:
            m = g["boxes"]
            pair_groups.append(dict(g, tag=g["tag"] + "_pair", pair_first=True, pair_starts=args.pair_starts,
                                    select=m, parity=0, boxes=len(range(0, m, 2))))
            g.update(select=m, parity=1, boxes=len(range(1, m, 2)))
        groups = [g for g in groups if g["boxes"] > 0]
    elif args.z2_pair_share > 0:
        # split each Z′ = 2 group's effort, not its boxes: pair-first searches EVERY box of the group with
        # --z2-pair-share of the starts per box, and the one-at-a-time run keeps the top (1 - share) of the boxes
        # at full depth. (Giving pair-first only the top share of the boxes lost OSEWEQ: its box was 11th of 12.)
        n_starts = max(args.pair_top, int(round(args.pair_starts * args.z2_pair_share / args.pair_top)) * args.pair_top)
        for g in z2_general:
            pair_groups.append(dict(g, tag=g["tag"] + "_pair", pair_first=True, pair_starts=n_starts))
            g["boxes"] -= max(1, round(g["boxes"] * args.z2_pair_share))
        groups = [g for g in groups if g["boxes"] > 0]
    groups = pair_groups if args.only_pair_first else groups + pair_groups
    if args.site_z2 == "pair" and site_fits:
        # a molecule that fits a special site keeps its dimer-based Z′ = 2 cells only: fitting a site says a
        # symmetric conformer exists, not that the crystal uses it (OSEWEQ fits a 2-fold axis yet is Z′ = 2 on
        # general positions), and UJIRIO02 was found by dimer-based cells only
        groups = [g for g in groups if g.get("wyckoff") or g.get("pair_first") or abs(float(g["zprime"]) - 2.0) > 1e-6]
        special_note += "; one-at-a-time Z′ = 2 dropped (--site-z2 pair)"

    out = Path(args.out).resolve() / args.code
    plan_name = ("blind_plan_special.json" if args.only_special else
                 "blind_plan_pair.json" if args.only_pair_first else "blind_plan.json")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.code}: {smiles}")
    print("space groups given (--groups)" if args.groups else
          f"predicted Hall settings (total p(Hall) {cum:.2f}"
          + (f"; aux mixed with a {args.sg_knn_k}-neighbour vote, w = {args.sg_knn_weight:g}" if args.sg_knn_weight > 0 else "")
          + f"), each run with Z′ = {args.zprimes}:")
    for g in groups:
        g["symbol"] = Group(g["hall"], use_hall=True).symbol
        g.setdefault("tag", f"sg_{g['hall']}_z{g['zprime']:g}")
        ptxt = "given" if g["prob"] is None else f"p(Hall)={g['prob']:.3f}"
        site = (f"  on special sites {g['wyckoff']} (site symmetry {g['site_symmetry']}, "
                f"{g['n_arrangements']} arrangements in this group)" if g.get("wyckoff") else
                f"  pair-first ({args.pair_top} pairs x {g.get('pair_starts', args.pair_starts) // args.pair_top} starts per box)"
                if g.get("pair_first") else "")
        half = (f" ({'even' if g['parity'] == 0 else 'odd'} ranks of {g['select']})" if "parity" in g else "")
        print(f"  {g['symbol']:<12} Hall {g['hall']:<4} Z'={g['zprime']:g}  {ptxt}  boxes={g['boxes']}{half}{site}")
    print(f"special-site branch: {special_note}")
    if z2_skipped:
        print(f"Z′ = 2 skipped in Hall {', '.join(map(str, z2_skipped))} (predicted p(Z′ = 2) < {args.skip_z2_max_p:g}; "
              f"--skip-z2-halls)")
    if args.plan_only:
        return
    (out / plan_name).write_text(json.dumps(
        {"code": args.code, "smiles": smiles, "groups": groups, "total_probability": cum,
         "top10": [[h, z, round(p, 4)] for h, z, p in probs[:10]]}, indent=1))

    tasks = make_tasks(groups, args.chunk_boxes, args.special_chunk_boxes)
    # runtime/ (PyXtal fixes for spawned workers), then --pythonpath if given
    pypath = ":".join([str(ROOT / "runtime")] + ([str(Path(args.pythonpath).resolve())] if args.pythonpath else []))
    pairs_npz = out / "pairs" / "pairs.npz"
    tdir = out / "tasks"
    tdir.mkdir(exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    for k, tk in enumerate(tasks):
        g = groups[tk["run"]]
        cmd = [
            "python", "scripts/run_pipeline.py", "--checkpoint", args.checkpoint,
            "--aux-checkpoint", args.aux_checkpoint, "--random-template",
            "--hall", str(g["hall"]), "--zprime", str(g["zprime"]),
            "--output-dir", str(out), "--tag", tk["tag"], "--sage", args.sage,
            "--k", str(args.k), "--seed", str(args.seed), "--max-conf-runs", str(g.get("select", g["boxes"])),
        ]
        # a --z2-split halves run searches every other rank of its selection: slice j of n is ranks
        # parity + 2j, parity + 2j + 2n, ...
        stride = 2 if "parity" in g else 1
        if tk["n_slices"] > 1 or stride > 1:
            cmd += ["--conf-slice", f"{g.get('parity', 0) + stride * tk['slice']}/{stride * tk['n_slices']}"]
        if g.get("pair_first"):
            cmd += ["--pair-first", str(pairs_npz), "--pair-top", str(args.pair_top),
                    "--pair-starts", str(g.get("pair_starts", args.pair_starts))]
        elif g.get("wyckoff"):
            cmd += ["--wyckoff", g["wyckoff"]]
        elif abs(float(g["zprime"]) - 2.0) < 1e-6:
            # Z′ = 2: give the two copies their own conformers, alternating mirror-image
            # pairs and same-family pairs over the boxes (PyXtal QRS alone puts one
            # conformer on both copies).
            cmd += ["--z2-pairing", "alternate"]
        # the search gets the SMILES only (never --csd-code/--db): the CSD entry is used only by the scoring below
        cmd += ["--smiles", f"'{smiles}'"]
        # pair-first relaxes with the cell free only (no frozen-box pass); --frozen inline takes the frozen
        # structures of a general-position QRS box from its own relaxations instead of a second sweep
        inline = args.frozen == "inline" and not g.get("pair_first") and not g.get("wyckoff")
        cmd += [o for o in PROTOCOL if not ((g.get("pair_first") or inline) and o == "--adaptive-relax")]
        if inline:
            cmd += ["--save-frozen"]
        body = (
            f"# {args.code} task {k}: {g['symbol']} Hall {g['hall']} Z'={g['zprime']:g}"
            + (f" sites {g['wyckoff']}" if g.get("wyckoff") else "")
            + f" slice {tk['slice']}/{tk['n_slices']} of {g['boxes']} boxes\n"
            # PyXtal runtime fix for every process incl. spawn workers (cellnet/pyxtal_patches.py)
            + f"export PYTHONPATH={pypath}${{PYTHONPATH:+:$PYTHONPATH}}\n"
            + f"mkdir -p {out / tk['tag']}\n"
            + " ".join(cmd)
            + " --lattice-qrs-nproc $((NPROC/2)) --conf-nproc $NPROC"
            + f" 2>&1 | tee {out / tk['tag']}/pipeline.log\n")
        if args.db:
            # post-hoc scoring of this task only, after its search has ended (early results);
            # the final scoring job redoes every task and adds the Sage-relaxed references
            for ref in [args.code, *polymorphs]:
                body += (f"python EM/rematch.py {tk['tag']} --dir {out} --nproc $NPROC --cutoff 0.7 "
                         f"--ref {ref} --ref-db {Path(args.db).resolve()} || true\n")
        (tdir / f"task_{k}.sh").write_text(body)
    pair_job = None
    if pair_groups and not pairs_npz.is_file():
        # the pair pool, built once from the SMILES; the array waits for it
        pair_job = out / "pairs_job.sh"
        pair_job.write_text(
            "#!/bin/bash\n"
            + (f"#SBATCH --partition={args.partition}\n" if args.partition else "")
            + "#SBATCH --nodes=1\n#SBATCH --ntasks=1\n"
            f"#SBATCH --cpus-per-task={args.pair_cpus}\n#SBATCH --mem=60G\n"
            + (f"#SBATCH --constraint={args.constraint}\n" if args.constraint else "")
            + f"#SBATCH --time=1-00:00:00\n#SBATCH --job-name=pairs-{args.code}\n#SBATCH --nice={args.nice}\n"
            f"#SBATCH --output={out}/logs/pairs_%j.out\n"
            "set -eo pipefail\n"
            f"cd {ROOT}\n"
            'source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cellnet\n'
            'export PATH="$HOME/CHARMM/bin:$PATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
            f"export PYTHONPATH={pypath}${{PYTHONPATH:+:$PYTHONPATH}}\n"
            f"python -m cellnet.pair_first build --smiles '{smiles}' --out {out / 'pairs'} "
            f"--nproc ${{SLURM_CPUS_PER_TASK:-{args.pair_cpus}}} --n-samples {args.pair_samples} "
            f"--sage {args.sage} --seed {args.seed}\n")
    job = out / "run_array.sh"
    job.write_text(
        "#!/bin/bash\n"
        + (f"#SBATCH --partition={args.partition}\n" if args.partition else "")
        + "#SBATCH --nodes=1\n#SBATCH --ntasks=1\n"
        f"#SBATCH --cpus-per-task={args.cpus}\n#SBATCH --mem={args.mem}\n"
            + (f"#SBATCH --constraint={args.constraint}\n" if args.constraint else "")
            + f"#SBATCH --time={args.time}\n#SBATCH --job-name=bl-{args.code}\n#SBATCH --nice={args.nice}\n"
        f"#SBATCH --array=0-{len(tasks) - 1}%{args.throttle}\n"
        f"#SBATCH --output={out}/logs/%A_%a.out\n"
        "set -o pipefail\n"
        f"cd {ROOT}\n"
        'source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cellnet\n'
        'export PATH="$HOME/CHARMM/bin:$PATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
        f"NPROC=${{SLURM_CPUS_PER_TASK:-{args.cpus}}}\n"
        f"source {tdir}/task_${{SLURM_ARRAY_TASK_ID}}.sh\n")
    print(f"  {len(tasks)} array tasks (at most {args.chunk_boxes} boxes, {args.special_chunk_boxes} for "
          f"special sites), {args.throttle} at a time, {args.cpus} CPUs / {args.mem} each, "
          f"partition {args.partition or '(default)'}")
    plan_out = {"code": args.code, "smiles": smiles, "groups": groups, "tasks": tasks,
                "total_probability": cum, "top10": [[h, z, round(p, 4)] for h, z, p in probs[:10]]}
    if args.submit:
        dep = []
        if pair_job is not None:
            plan_out["pairs_job"] = subprocess.run(["sbatch", "--parsable", str(pair_job)], capture_output=True,
                                                   text=True, check=True).stdout.strip()
            dep = [f"--dependency=afterok:{plan_out['pairs_job']}"]
            print(f"  submitted pair pool {plan_out['pairs_job']} (pairs-{args.code}) -> {pairs_npz}")
        plan_out["array_job"] = subprocess.run(["sbatch", "--parsable", *dep, str(job)], capture_output=True,
                                               text=True, check=True).stdout.strip()
        print(f"  submitted array {plan_out['array_job']} (bl-{args.code})")
        if args.db:
            # Post-hoc scoring against the CSD entry and the Sage-relaxed experiment, after every task ended.
            plan_out["score_job"] = subprocess.run(
                ["sbatch", "--parsable", f"--dependency=afterany:{plan_out['array_job']}",
                 f"--job-name=score-{args.code}", "--nice=0",  # analysis: nice 0
                 *([f"--partition={args.partition}"] if args.partition else []),
                 *([f"--constraint={args.constraint}"] if args.constraint else []),
                 "--time=1-00:00:00", f"--output={out}/score_%j.out",
                 # the Sage-relaxed reference must use the run's force field (its parameters.xml)
                 f"--export=ALL,PYOCSE_OPENFF={resolve_sage(args.sage)},PYTHONPATH={pypath}",
                 str(ROOT / "EM/score_blind.sh"), str(out), args.code, str(Path(args.db).resolve()),
                 *[tk["tag"] for tk in tasks]],
                capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
            print(f"  scoring job {plan_out['score_job']} (after the array): {out}/sg_*/rematch_{args.code}_0.7/ "
                  f"vs experiment, rematch_sagefree_0.7/ and rematch_sagefrozen_0.7/ vs the Sage-relaxed experiment")
            # the other known polymorphs of the molecule: same scoring, own folders (rematch_<POLY>_0.7/,
            # rematch_<POLY>_sagefree_0.7/, ref_sage_<POLY>/)
            plan_out["polymorph_score_jobs"] = {}
            for ref in polymorphs:
                plan_out["polymorph_score_jobs"][ref] = subprocess.run(
                    ["sbatch", "--parsable", f"--dependency=afterany:{plan_out['array_job']}",
                     f"--job-name=score-{ref}", "--nice=0", *([f"--partition={args.partition}"] if args.partition else []),
                     *([f"--constraint={args.constraint}"] if args.constraint else []),
                     "--time=1-00:00:00", f"--output={out}/score_{ref}_%j.out",
                     f"--export=ALL,PYOCSE_OPENFF={resolve_sage(args.sage)},PYTHONPATH={pypath}",
                     str(ROOT / "EM/score_blind.sh"), str(out), ref, str(Path(args.db).resolve()),
                     *[tk["tag"] for tk in tasks]],
                    capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
                print(f"  polymorph scoring job {plan_out['polymorph_score_jobs'][ref]} vs {ref}")
    (out / plan_name).write_text(json.dumps(plan_out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

if __name__ == "__main__":
    main()
