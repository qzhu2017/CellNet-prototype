#!/usr/bin/env python3
"""Pair-first search for Z′ = 2 crystals of one molecule. Blind: only the SMILES is used.

A Z′ = 2 crystal holds two independent copies of the molecule, A and B. The conformational search
places them one at a time (two positions and two orientations, 12 numbers) and both must land close
to their places at once; for OSEWEQ that took ~2,000 starts per hit even in the experimental cell.
Pair-first places a ready-made A-B pair as one rigid unit (6 numbers):

  build  1. conformers: the search's own conformer pool, each conformer relaxed alone in vacuum with
            the search's Sage setup; the distinct minima within --e-window of the lowest (at most
            --n-conf) are kept (every distinct minimum -> <out>/conformers.npz).
         2. pairs: random contact pairs of the kept conformers (B also as its mirror image: the two
            copies may be enantiomeric conformers, as in OSEWEQ), relaxed in vacuum, grouped into
            distinct minima by energy and pair RMSD -> <out>/pairs.npz (lowest energy first),
            species.json, summary.json.
  pack   one box at a time, from run_pipeline --pair-first (run_pair_first_one): the lowest
         --pair-top pairs, each as a rigid unit at uniformly random orientations and positions in
         the box (general position of the space group), redrawn until the start passes the
         search's soft-clash check, relaxed with the cell free. Every relaxed structure goes to
         <box>/pair-openffall.cif with the conformational search's label format, so EM/rematch.py
         and EM/score_blind.sh score both the same way.

    python -m cellnet.pair_first build --smiles 'SMILES' --out EM_blind/OSEWEQ/pairs --nproc 48
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np

warnings.filterwarnings("ignore")
_W: dict = {}  # worker state, set before a pool forks


# ------------------------------------------------------------------ geometry helpers
def unshare_orientations(x):
    """Give every molecular site its own Orientation. PyXtal can hand one Orientation object to all
    sites of a Z′ >= 2 crystal, so rotating one site would silently rotate the others too."""
    for site in x.mol_sites:
        site.orientation = copy.deepcopy(site.orientation)
    return x


def site_mol(site, copy_index=0):
    """Cartesian coordinates and species of one copy of a molecular site."""
    c, sp = site._get_coords_and_species(absolute=True)
    n = len(c) // site.wp.multiplicity
    return c[copy_index * n:(copy_index + 1) * n], list(sp[copy_index * n:(copy_index + 1) * n])


def set_pose(site, lattice, center_cart, rot=None):
    """Rotate a site about its own centre by `rot` (lab frame) and move the centre to `center_cart`."""
    if rot is not None:
        rv = rot.as_rotvec()
        ang = np.degrees(np.linalg.norm(rv))
        if ang > 1e-8:
            site.rotate(ax_vector=rv, angle=ang)
    site.position = np.mod(np.asarray(center_cart) @ np.linalg.inv(lattice), 1.0)


def pair_correspondence(smi):
    """Atom correspondences for comparing two pairs of this molecule. Heavy atoms are in SMILES order
    (pyxtal lists them first, in that order). Terminal groups: the two O of each nitro group, and every set
    of interchangeable terminal heavy atoms on one atom (a graph automorphism fixing that atom swaps them,
    e.g. the three methyl C of a tert-butyl or the three F of CF3). The skeleton is every other heavy atom.
    maps: the graph automorphisms restricted to the skeleton; full: one whole automorphism per map;
    groups: the terminal groups (atom indices), matched by the best permutation after superposition.
    Leaving these atoms out of maps keeps their permutations out of the superposition search: CAYKUJ's
    two tert-butyl groups and its two-fold symmetry give 72 automorphisms but 2 skeleton maps."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    groups = []
    for a in m.GetAtoms():
        o = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetSymbol() == "O" and nb.GetDegree() == 1]
        if a.GetSymbol() == "N" and len(o) == 2:
            groups.append(tuple(o))
    autos = m.GetSubstructMatches(m, uniquify=False, useChirality=False, maxMatches=10 ** 6)
    taken = {i for g in groups for i in g}
    for a in m.GetAtoms():
        p = a.GetIdx()
        term = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetDegree() == 1 and nb.GetIdx() not in taken]
        cls = {i: {i} for i in term}  # interchangeable: some automorphism fixes p and maps one to the other
        for au in autos:
            if au[p] == p:
                for i in term:
                    if au[i] in cls and au[i] != i:
                        cls[i] |= cls[au[i]]
                        for j in cls[i]:
                            cls[j] = cls[i]
        for g in {tuple(sorted(c)) for c in cls.values() if len(c) > 1}:
            groups.append(g)
            taken |= set(g)
    skel = [a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in taken]
    rep = {}
    for au in autos:
        rep.setdefault(tuple(au[i] for i in skel), au)
    keys = sorted(rep)
    return {"nat": m.GetNumAtoms(), "skel": np.array(skel), "maps": np.array(keys),
            "full": np.array([rep[k] for k in keys]), "groups": groups}


def pair_rmsd(P, Q, C, fit=False):
    """Heavy-atom RMSD (A) between two pairs P and Q (rows: one molecule's heavy atoms, then the other's).
    Minimised over which molecule is which, the mirror image (it gives the enantiomorphic crystal, which is
    equally good), each molecule's graph automorphisms and terminal-group permutations. Superposed on the
    skeleton atoms; the terminal groups (nitro O, tert-butyl methyls, ...) are then assigned within each group
    by the best permutation. fit=True also returns the variant v (0 P, 1 -P, 2 P with the molecules exchanged,
    3 its mirror) and the superposition: Q ~ (variant(P) - pc) @ Rk + qc."""
    from itertools import permutations
    n, sk, maps, full = C["nat"], C["skel"], C["maps"], C["full"]
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    QA, QB = Q[:n], Q[n:]
    Qs = np.vstack([QA[sk], QB[sk]])
    qc = Qs.mean(0)
    Q0 = Qs - qc
    k = len(maps)
    variants = []
    for X in (P, np.vstack([P[n:], P[:n]])):
        variants += [X, -X]
    S = np.concatenate([np.concatenate([np.repeat(X[:n][maps], k, 0), np.tile(X[n:][maps], (k, 1, 1))], axis=1)
                        for X in variants])  # index v*k*k + ia*k + ib
    pc = S.mean(1, keepdims=True)
    S0 = S - pc
    U, _, Vt = np.linalg.svd(np.einsum("bij,ik->bjk", S0, Q0))
    D = np.ones((len(S), 3))
    D[:, 2] = np.sign(np.linalg.det(U @ Vt))
    Rk = U @ (D[:, :, None] * Vt)
    ssd = ((S0 @ Rk - Q0) ** 2).sum((1, 2))
    best, arg = np.inf, None
    for b in np.argsort(ssd)[:4]:
        v, rem = divmod(int(b), k * k)
        ia, ib = divmod(rem, k)
        X, tot = variants[v], ssd[b]
        for XH, au, QH in ((X[:n], full[ia], QA), (X[n:], full[ib], QB)):
            for g in C["groups"]:
                a = (XH[au[list(g)]] - pc[b]) @ Rk[b] + qc
                q = QH[list(g)]
                tot += min(((a[list(pm)] - q) ** 2).sum() for pm in permutations(range(len(g))))
        if tot < best:
            best, arg = tot, (v, Rk[b], pc[b, 0], qc)
    r = float(np.sqrt(best / (2 * n)))
    return (r,) + arg if fit else r


def pair_variant(X, v, nf):
    """Apply pair_rmsd's variant v to a pair's coordinates (nf atoms per molecule)."""
    X = np.asarray(X, float)
    if v in (2, 3):
        X = np.vstack([X[nf:], X[:nf]])
    return -X if v in (1, 3) else X


def conformer_rmsd(P, Q, C):
    """Skeleton RMSD (A) of two conformers (heavy atoms, SMILES order), minimised over graph automorphisms,
    mirror image included (a conformer and its mirror image count as one)."""
    sk = C["skel"]
    Q0 = Q[sk] - Q[sk].mean(0)
    best = np.inf
    for m in C["maps"]:
        P0 = P[m] - P[m].mean(0)
        U, _, Vt = np.linalg.svd(P0.T @ Q0)
        best = min(best, float(np.sqrt((((P0 @ (U @ Vt)) - Q0) ** 2).sum(1).mean())))
    return best


def vacuum_box(coords, gap=12.0, image_max=13.5):
    """Edge of the cubic box for molecules in vacuum. CHARMM's PME setup needs an image atom within its
    crystal-build cutoff (14 A, retry 16 A) or it stops with 'IMAGES NEED TO BE PRESENT'. Start at
    extent + gap and shrink until the closest image atom is within image_max (it stays > 13 A away,
    beyond the 12 A vdW cutoff)."""
    import itertools
    from scipy.spatial import cKDTree
    X = np.asarray(coords, float)
    X = X - 0.5 * (X.min(0) + X.max(0))
    tree = cKDTree(X)
    shifts = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)], float)
    ext = float(np.ptp(X, axis=0).max())
    L = ext + gap
    while min(tree.query(X + L * v)[0].min() for v in shifts) > image_max and L > ext + 2.0:
        L -= 0.25
    return L


def rebox(x):
    """Put a P1 pyxtal of one or more molecules in a fresh cubic box (vacuum_box), every molecule the minimum
    image of the first, the group centred."""
    from pyxtal.lattice import Lattice as PLattice
    L = x.lattice.matrix
    cs = [site_mol(s)[0] for s in x.mol_sites]
    ref = cs[0].mean(0)
    allc, cents = [], []
    for s, c in zip(x.mol_sites, cs):
        t = np.round((c.mean(0) - ref) @ np.linalg.inv(L)) @ L
        allc.append(c - t)
        cents.append(s.position @ L - t)
    allc = np.vstack(allc)
    Lb = vacuum_box(allc)
    mid = 0.5 * (allc.min(0) + allc.max(0))
    newlat = PLattice.from_para(Lb, Lb, Lb, 90, 90, 90, ltype="cubic")
    x.lattice = newlat
    for s, c in zip(x.mol_sites, cents):
        s.lattice = newlat
        s.position = (c - mid + Lb / 2) / Lb


def vacuum_relax(x, tag, calc, info):
    """The search's Sage relaxation in vacuum: the CHARMM stages of PyXtal's optimizer with the cell fixed
    ([1000], [500] if not converged, [2000], [2000]), same rtf/prm, the box redone before every stage (the
    molecules change shape as they relax; with a fixed box the closest image could drift beyond CHARMM's
    build cutoff)."""
    from pyxtal.interface.charmm import CHARMM
    cwd = os.getcwd()
    os.chdir(calc)
    try:
        run = None
        for steps in ([1000], [500], [2000], [2000]):
            if steps == [500] and run.optimized:
                continue
            rebox(x)
            run = CHARMM(x, tag, steps=steps, atom_info=info)
            run.run()
            if run.error:
                return None
            x = run.structure
        x.resort()
        return {"xtal": x, "energy": run.structure.energy}
    finally:
        os.chdir(cwd)


def vacuum_crystal(smi, coords_list, species_list):
    """P1 pyxtal holding these molecules (all atoms, Cartesian, PyXtal atom order) in a cubic vacuum box."""
    from pymatgen.core import Lattice, Structure
    from pyxtal import pyxtal
    allc = np.vstack(coords_list)
    sp = [s for spl in species_list for s in spl]
    Lb = vacuum_box(allc)
    shift = Lb / 2 - 0.5 * (allc.min(0) + allc.max(0))
    st = Structure(Lattice.cubic(Lb), sp, allc + shift, coords_are_cartesian=True)
    x = pyxtal(molecular=True)
    x.from_seed(st, molecules=[smi + ".smi"])
    return x


def vacuum_template(smi, n):
    """P1 pyxtal with n molecules of the SMILES (PyXtal atom order), to be filled by boxed()."""
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice
    from pyxtal.molecule import pyxtal_molecule
    x = pyxtal(molecular=True)
    x.from_random(dim=3, group=1, species=[pyxtal_molecule(smi + ".smi", fix=True)], numIons=[n],
                  lattice=Lattice.from_para(80.0, 80.0, 80.0, 90, 90, 90, ltype="triclinic"), seed=0)
    return unshare_orientations(x)


def boxed(template, coords_list, species_list):
    """The template's molecules put at these all-atom coordinates (PyXtal atom order), in a cubic vacuum box.
    Unlike vacuum_crystal() it does not re-identify the molecules from bond distances, which rejects some
    conformers ("This molecule cannot be matched to the reference"). None if the atom order differs."""
    from pyxtal.lattice import Lattice
    if len(coords_list) != len(template.mol_sites):
        return None
    for site, sp in zip(template.mol_sites, species_list):
        if [str(e) for e in site_mol(site)[1]] != [str(e) for e in sp]:
            return None
    allc = np.vstack(coords_list)
    L = vacuum_box(allc)
    lat = Lattice.from_para(L, L, L, 90, 90, 90, ltype="triclinic")
    x = unshare_orientations(template.copy())
    x.lattice = lat
    for site in x.mol_sites:
        site.lattice = lat
    t = 0.5 * L * np.ones(3) - 0.5 * (allc.min(0) + allc.max(0))
    for site, Q in zip(x.mol_sites, coords_list):
        place_molecule(site, np.asarray(Q, float) + t)
    for site, Q in zip(x.mol_sites, coords_list):           # placement check: same coordinates, same order
        if np.abs(site_mol(site)[0] - (np.asarray(Q, float) + t)).max() > 1e-3:
            return None
    return x


def place_molecule(site, Q):
    """Make site's copy 0 sit exactly at the all-atom coordinates Q (same atom order): the molecule takes Q's
    conformation, then is rotated and moved onto Q."""
    from scipy.spatial.transform import Rotation as R
    mol = site.molecule.copy()
    Q = np.asarray(Q, float)
    # centred the way pyxtal centres its molecules, so the site position is the molecule's centre
    mol.reset_positions(Q - mol.get_center(Q))
    site.molecule = mol
    site.orientation.r = R.identity()
    site.orientation.matrix = np.eye(3)
    P, _ = site_mol(site)
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    Rk = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    rv = R.from_matrix(Rk.T).as_rotvec()
    if np.linalg.norm(rv) > 1e-9:
        site.rotate(ax_vector=rv, angle=np.degrees(np.linalg.norm(rv)))
    P, _ = site_mol(site)
    site.translate(Q.mean(0) - P.mean(0), absolute=True)


def place_pair(x0, QA, QB, centre=False):
    """x0 with its two sites holding the molecules at QA and QB (all atoms). centre=True first moves the pair so
    its middle is the cell centre, so neither site position wraps and the pair moves rigidly."""
    x = unshare_orientations(x0.copy())
    QA, QB = np.asarray(QA, float), np.asarray(QB, float)
    if centre:
        t = 0.5 * np.ones(3) @ x.lattice.matrix - 0.5 * (QA.mean(0) + QB.mean(0))
        QA, QB = QA + t, QB + t
    place_molecule(x.mol_sites[0], QA)
    place_molecule(x.mol_sites[1], QB)
    return x


def setup_forcefield(smi, calc_dir):
    """The search's Sage setup for one molecule type, as PyXtal's QRS builds it (pyocse
    ForceFieldParameters, style openff, initial parameters, CHARMM files <calc_dir>/pyxtal.rtf/prm).
    The OpenFF file follows PYOCSE_OPENFF (run_pipeline --sage)."""
    from pyocse.parameters import ForceFieldParameters
    calc_dir = Path(calc_dir)
    calc_dir.mkdir(parents=True, exist_ok=True)
    params = ForceFieldParameters([smi], style="openff", ncpu=1)
    ff = params.get_ase_charmm(params.params_init)
    cwd = os.getcwd()
    os.chdir(calc_dir)
    try:
        ff.write_charmmfiles(base="pyxtal")
    finally:
        os.chdir(cwd)
    return ff.get_atom_info(), str(calc_dir.resolve())


# ------------------------------------------------------------------ build: conformers + vacuum pairs
def _relax_conformer(k):
    coords, species = _W["pool"][k]
    try:
        x = boxed(_W["tmpl1"], [coords], [species]) or vacuum_crystal(_W["smi"], [coords], [species])
        res = vacuum_relax(x, f"cf{k}", _W["calc"], _W["info"])
    except Exception as e:  # noqa: BLE001
        return {"k": k, "error": str(e)[:200]}
    if res is None or len(res["xtal"].mol_sites) != 1:
        return {"k": k, "error": "relaxation failed"}
    c, sp = site_mol(res["xtal"].mol_sites[0])
    return {"k": k, "energy": float(res["energy"]), "coords": c - c.mean(0), "species": sp}


def _relax_pair(job):
    """One random contact pair: A and B drawn from the kept conformers (B mirrored half of the time), B at a
    uniformly random orientation, moved in along a random direction until heavy atoms touch (< 3.3 A),
    then relaxed in vacuum."""
    from scipy.spatial.transform import Rotation as R
    k, seed = job
    rng = np.random.default_rng(seed)
    confs = _W["confs"]
    ia, ib = int(rng.integers(len(confs))), int(rng.integers(len(confs)))
    mirror = bool(rng.random() < 0.5)
    A, spA = confs[ia]
    B, spB = confs[ib]
    B = B * np.array([-1.0, 1.0, 1.0]) if mirror else B
    B = R.random(random_state=int(rng.integers(1 << 31))).apply(B - B.mean(0))
    A = A - A.mean(0)
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    hA = [i for i, s in enumerate(spA) if s != "H"]
    hB = [i for i, s in enumerate(spB) if s != "H"]
    prev = None
    for d in np.arange(24.0, 2.0, -0.25):
        if np.min(np.linalg.norm(A[hA][:, None] - (B[hB] + u * d)[None], axis=2)) < 3.3:
            break
        prev = d
    if prev is None:
        return {"k": k, "error": "no contact geometry"}
    try:
        x = boxed(_W["tmpl2"], [A, B + u * prev], [spA, spB]) or vacuum_crystal(_W["smi"], [A, B + u * prev], [spA, spB])
        if len(x.mol_sites) != 2:
            return {"k": k, "error": "pair not recognised"}
        res = vacuum_relax(x, f"pr{k}", _W["calc"], _W["info"])
    except Exception as e:  # noqa: BLE001
        return {"k": k, "error": str(e)[:200]}
    if res is None or len(res["xtal"].mol_sites) != 2:
        return {"k": k, "error": "relaxation failed"}
    xr = res["xtal"]
    L = xr.lattice.matrix
    (ca, sa), (cb, sb) = (site_mol(s) for s in xr.mol_sites)
    cb = cb - np.round((cb.mean(0) - ca.mean(0)) @ np.linalg.inv(L)) @ L
    n = _W["C"]["nat"]
    return {"k": k, "conf": [ia, ib, mirror], "energy": float(res["energy"]), "heavy": np.vstack([ca[:n], cb[:n]]),
            "coords": np.vstack([ca, cb]), "species": sa + sb}


def _error_counts(rows):
    """{error message (first 80 characters): count} of the failed rows."""
    out = {}
    for r in rows:
        if "error" in r:
            out[r["error"][:80]] = out.get(r["error"][:80], 0) + 1
    return out


def build(args):
    """Blind pair pool: conformers of the molecule, then its distinct vacuum pair minima (lowest first)."""
    from cellnet.forcefields import resolve_sage
    os.environ["PYOCSE_OPENFF"] = resolve_sage(args.sage)
    from cellnet.lattice_conf_pipeline import _pregen_component_pool, set_random_seed
    from pyxtal.symmetry import Group
    t0 = perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    smi = args.smiles.strip()
    set_random_seed(args.seed)
    pool, kind = _pregen_component_pool(smi, [Group(1, use_hall=True)[0]])
    info, calc = setup_forcefield(smi, out / "calc")
    C = pair_correspondence(smi)
    n = C["nat"]
    _W.update(smi=smi, info=info, calc=calc, C=C, tmpl1=vacuum_template(smi, 1), tmpl2=vacuum_template(smi, 2),
              pool=[(m.mol.cart_coords.copy(), [str(s) for s in m.mol.species]) for m in pool])
    print(f"{len(pool)} conformers in the search's pool ({kind}); relaxing each alone in vacuum", flush=True)
    with mp.get_context("fork").Pool(args.nproc) as p:
        call = list(p.imap_unordered(_relax_conformer, range(len(pool))))
    crows = sorted([r for r in call if "energy" in r], key=lambda r: r["energy"])
    cerr = _error_counts(call)
    if cerr:
        print(f"  conformer relaxations failed: {cerr}", flush=True)
    if not crows:
        raise SystemExit("no conformer relaxed")
    distinct = []
    for r in crows:
        if all(abs(r["energy"] - d["energy"]) > args.e_tol
               or conformer_rmsd(r["coords"][:n], d["coords"][:n], C) > args.same_tol for d in distinct):
            distinct.append(r)
    e0 = distinct[0]["energy"]
    kept = [d for d in distinct if d["energy"] - e0 <= args.e_window][: args.n_conf]
    print(f"{len(crows)} relaxed -> {len(distinct)} distinct conformers; kept {len(kept)} within "
          f"{args.e_window} kcal/mol: dE {[round(d['energy'] - e0, 2) for d in kept]}", flush=True)
    _W["confs"] = [(d["coords"], d["species"]) for d in kept]
    np.savez_compressed(out / "conformers.npz", energy=np.array([d["energy"] for d in distinct]),
                        coords=np.array([d["coords"] for d in distinct]), n_kept=len(kept))
    rows = []
    with mp.get_context("fork").Pool(args.nproc) as p:
        for r in p.imap_unordered(_relax_pair, [(k, args.seed * 100003 + k) for k in range(args.n_samples)],
                                  chunksize=2):
            rows.append(r)
            if len(rows) % 1000 == 0:
                print(f"  {len(rows)}/{args.n_samples} pairs relaxed, {sum('error' in q for q in rows)} failed",
                      flush=True)
    ok = sorted([r for r in rows if "energy" in r], key=lambda r: r["energy"])
    perr = _error_counts(rows)
    if perr:
        print(f"  pair relaxations failed: {perr}", flush=True)
    if not ok:
        raise SystemExit("no pair relaxed")
    # distinct minima: same energy (within e_tol), centre distance and pair RMSD (< same_tol)
    dab = [float(np.linalg.norm(r["heavy"][:n].mean(0) - r["heavy"][n:].mean(0))) for r in ok]
    reps, member = [], []
    for i, r in enumerate(ok):
        hit = None
        for ri in range(len(reps) - 1, -1, -1):
            j = reps[ri]
            if r["energy"] - ok[j]["energy"] > args.e_tol:
                break
            if abs(dab[i] - dab[j]) < 0.5 and pair_rmsd(r["heavy"], ok[j]["heavy"], C) < args.same_tol:
                hit = ri
                break
        if hit is None:
            reps.append(i)
            hit = len(reps) - 1
        member.append(hit)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(ok)} pairs grouped, {len(reps)} distinct minima, "
                  f"{(perf_counter() - t0) / 60:.0f} min", flush=True)
    pop = np.bincount(member, minlength=len(reps))
    E = np.array([ok[j]["energy"] for j in reps])
    np.savez_compressed(out / "pairs.npz", energy=E, population=pop,
                        coords=np.array([ok[j]["coords"] for j in reps]), heavy=np.array([ok[j]["heavy"] for j in reps]),
                        conf=np.array([ok[j]["conf"] for j in reps], dtype=int))
    (out / "species.json").write_text(json.dumps(ok[0]["species"]))
    summary = {
        "smiles": smi, "openff": args.sage, "openff_file": os.environ["PYOCSE_OPENFF"], "seed": args.seed,
        "conformer_pool": f"{len(pool)} ({kind})", "conformers_relaxed": len(crows), "conformer_errors": cerr,
        "distinct_conformers": len(distinct), "kept_conformers": len(kept),
        "kept_dE": [round(d["energy"] - e0, 3) for d in kept],
        "pair_samples": args.n_samples, "pairs_relaxed": len(ok), "pairs_failed": len(rows) - len(ok), "pair_errors": perr,
        "distinct_pair_minima": len(reps),
        "lowest_pairs": [{"rank": i + 1, "dE": round(float(E[i] - E[0]), 3), "samples": int(pop[i]),
                          "conformers": [int(v) for v in ok[reps[i]]["conf"]]} for i in range(min(10, len(reps)))],
        "same_minimum": {"e_tol_kcal": args.e_tol, "rmsd_tol_A": args.same_tol},
        "time_min": round((perf_counter() - t0) / 60, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


# ------------------------------------------------------------------ pack: rigid pairs in one box
def _start(x0, rng):
    """One start: the pair moved as a unit to a uniformly random orientation and position."""
    from scipy.spatial.transform import Rotation as R
    x = unshare_orientations(x0.copy())
    L = x.lattice.matrix
    cs = [s.position @ L for s in x.mol_sites]
    rot = R.random(random_state=int(rng.integers(1 << 31)))
    c = np.mean(cs, axis=0)
    new_c = rng.random(3) @ L
    for s, ci in zip(x.mol_sites, cs):
        set_pose(s, L, rot.apply(ci - c) + new_c, rot)
    return x


def _pack_one(job):
    """Draw starts of pair j until one passes the search's soft-clash check, then relax it (cell free)."""
    from pyxtal.optimize.common import optimizer
    from pyxtal.optimize.QRS import _has_soft_clash
    k, j, seed = job
    rng = np.random.default_rng(seed)
    draws = 0
    while True:
        x = _start(_W["starts"][j], rng)
        draws += 1
        if not _has_soft_clash(x, buffer=_W["buffer"]):
            break
        if draws >= _W["max_draws"]:
            return {"k": k, "pair": j, "error": "no clash-free start", "draws": draws}
    base = {"k": k, "pair": j, "draws": draws}
    try:
        res = optimizer(x, _W["info"], _W["calc"], tag=f"{_W['tag']}_{k}", opt_lat=True, skip_mlp=True)
    except Exception as e:  # noqa: BLE001
        return base | {"error": str(e)[:200]}
    if res is None:
        return base | {"error": "relaxation failed"}
    xr = res["xtal"]
    e = float(res["energy"]) / sum(xr.numMols)
    try:
        dens = float(xr.get_density())
    except Exception:  # noqa: BLE001
        dens = 0.0
    label = f"{_W['tag']}-g0-p{k}-Pair{j}-d{dens:.3f}-spg{xr.group.number}-e{abs(e):.3f}"
    return base | {"e_per_mol": e, "cif": xr.to_file(header=label)}


def run_pair_first_one(dedup_idx, smiles, hall_number, cellpar, workdir, *, pairs_npz, top=4, n_starts=2000,
                       nproc=1, seed=0, calc_cache=None, selection_channel=None, restart=1, max_draws=50000):
    """Pair-first search in one box (see the module docstring). Writes <workdir>/pair-openffall.cif (every
    relaxed structure, appended as it finishes), pair_rows.json and pair_summary.json; returns a
    ConfQRSRecord like the conformational search (success_rate None: no reference is used)."""
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice
    from pyxtal.molecule import pyxtal_molecule
    from pyxtal.symmetry import Group
    from cellnet.lattice_conf_pipeline import ConfQRSRecord
    from cellnet.symmetry import crystal_system_from_hall
    from cellnet.qrs_conf import select_soft_clash_buffer

    t0 = perf_counter()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    smi = smiles.strip()
    pairs_npz = Path(pairs_npz)
    Z = np.load(pairs_npz)
    nf = len(json.loads((pairs_npz.parent / "species.json").read_text())) // 2
    n_pairs = min(int(top), len(Z["energy"]))
    calc_cache = {} if calc_cache is None else calc_cache
    if "info" not in calc_cache:
        calc_cache["info"], calc_cache["calc"] = setup_forcefield(smi, workdir.parent / "pair_calc")
    grp = Group(hall_number, use_hall=True)
    gp = grp[0]
    a, b, c, al, be, ga = (float(v) for v in cellpar)
    system = crystal_system_from_hall(hall_number)
    lat = Lattice.from_para(a, b, c, al, be, ga, ltype=system, force_symmetry=True)
    roomy = Lattice.from_para(a * 1.6, b * 1.6, c * 1.6, al, be, ga, ltype=system, force_symmetry=True)
    mol = pyxtal_molecule(smi + ".smi", fix=True)
    template = pyxtal(molecular=True)
    template.from_random(dim=3, group=hall_number, species=[mol], numIons=[2 * len(gp)],
                         sites=[[gp.get_label(), gp.get_label()]], lattice=roomy, use_hall=True,
                         seed=seed, max_count=30)
    template.lattice = lat
    for s in template.mol_sites:
        s.lattice = lat
    starts = [place_pair(template, Z["coords"][j][:nf], Z["coords"][j][nf:], centre=True) for j in range(n_pairs)]
    buffer, _ = select_soft_clash_buffer([[mol]], lat, [2])
    _W.update(starts=starts, buffer=buffer, info=calc_cache["info"], calc=calc_cache["calc"], tag=workdir.name,
              max_draws=max_draws)
    jobs = [(k, k % n_pairs, int(seed) * 100003 + k) for k in range(int(n_starts))]
    cif = workdir / "pair-openffall.cif"
    cif.write_text("")
    print(f"  pair-first: {n_pairs} vacuum pairs x {n_starts // n_pairs} rigid starts in "
          f"a={a:.3f} b={b:.3f} c={c:.3f} ({grp.symbol}), soft-clash buffer {buffer}", flush=True)
    rows = []
    with mp.get_context("fork").Pool(nproc) as p:
        for r in p.imap_unordered(_pack_one, jobs, chunksize=1):
            if "cif" in r:
                with cif.open("a") as f:
                    f.write(r.pop("cif"))
            rows.append(r)
    rows.sort(key=lambda r: r["k"])
    okr = [r for r in rows if "error" not in r]
    draws = sum(r.get("draws", 0) for r in rows)
    summary = {"pairs_npz": str(pairs_npz), "pairs": n_pairs, "starts": len(rows), "relaxed": len(okr),
               "failed": len(rows) - len(okr), "draws": draws, "acceptance": round(len(rows) / max(1, draws), 5),
               "lowest_e_per_mol": min((r["e_per_mol"] for r in okr), default=None),
               "lowest_by_pair": {str(j): min((r["e_per_mol"] for r in okr if r["pair"] == j), default=None)
                                  for j in range(n_pairs)},
               "time_min": round((perf_counter() - t0) / 60, 2)}
    (workdir / "pair_rows.json").write_text(json.dumps(rows, indent=0))
    (workdir / "pair_summary.json").write_text(json.dumps(summary, indent=1))
    return ConfQRSRecord(
        dedup_idx=dedup_idx, cellpar=[float(v) for v in cellpar], success_rate=None,
        time_min=(perf_counter() - t0) / 60.0, workdir=str(workdir), n_conformers=n_pairs,
        error=None if okr else "pair-first: no structure relaxed", restart=restart, seed=seed,
        selection_channel=selection_channel, reference_matching_enabled=False, relax_lattice=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="blind pair pool: conformers, then vacuum pair minima")
    b.add_argument("--smiles", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--nproc", type=int, default=24)
    b.add_argument("--n-samples", type=int, default=12000, help="random contact pairs relaxed in vacuum")
    b.add_argument("--n-conf", type=int, default=4, help="most conformers kept for the pairs")
    b.add_argument("--e-window", type=float, default=5.0, help="kept conformers: within this of the lowest (kcal/mol)")
    b.add_argument("--e-tol", type=float, default=0.3, help="same minimum: energies within this (kcal/mol)")
    b.add_argument("--same-tol", type=float, default=0.3, help="same minimum: RMSD below this (A)")
    b.add_argument("--sage", default="updated", help="updated (updated Sage 2.1, default), 2.1, or an *.offxml file (sets PYOCSE_OPENFF)")
    b.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    {"build": build}[args.cmd](args)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
