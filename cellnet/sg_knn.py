"""Nearest-neighbour space-group prior, to mix with the auxiliary model's p(Hall, Z' | molecule).

The auxiliary model (scripts/train_aux.py) learns p(Hall, Z') from the molecular graph and stays close to the
base rate of the molecule's broad class. Some shapes are not captured: C/H-only molecules with >= 4 aryl-aryl
bonds crystallise in Pna2_1 9.6% of the time against 2.1% without them, and the model gave MIVDEC (Pna2_1) 1.3%. This module votes with the most similar molecules of the same training set:

    p_knn(Hall, Z') = sum over the k most similar training molecules of  sim * [class of that molecule]
                      (Morgan radius 2, 2048 bits, Tanimoto; a molecule known in several (Hall, Z') -- polymorphs --
                      spreads its vote evenly over them, as the auxiliary model's target does)
    p = (1 - w) * p_aux + w * p_knn

The target's own molecule (same first InChIKey block, i.e. the same skeleton) is never a neighbour: a blind
prediction must not look the answer up.

The fingerprint table of the training molecules ships as checkpoints/sg_knn/joint_z12_train_fp.npz (fingerprints,
InChIKey first blocks and (Hall, Z') classes; no SMILES). After retraining on a rebuilt joint-z12 set:
    python -m cellnet.sg_knn build          # outputs/sg_knn/joint_z12_train_fp.npz from datasets/joint-z12/train.csv
    python -m cellnet.sg_knn CODE|SMILES    # aux, kNN and mixed top 10 (CODE from PyXtal's test.db)
"""
from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "datasets/joint-z12/train.csv"   # the auxiliary model's training crystals
BUILD = ROOT / "outputs/sg_knn/joint_z12_train_fp.npz"           # written by build()
SHIPPED = ROOT / "checkpoints/sg_knn/joint_z12_train_fp.npz"     # the table of the shipped auxiliary model
CACHE = BUILD if BUILD.is_file() else SHIPPED
NBITS = 2048
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def _fp_key(smi):
    """(packed Morgan bits, InChIKey first block) of one SMILES, or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    bits = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS).GetFingerprintAsNumPy(m).astype(bool)
    try:
        key = Chem.MolToInchiKey(m).split("-")[0]
    except Exception:  # noqa: BLE001
        key = ""
    return np.packbits(bits), key


def build(nproc=24):
    """Fingerprint every distinct training molecule once; classes = its (Hall, Z') set."""
    from multiprocessing import Pool
    mols = {}
    for r in csv.DictReader(open(TRAIN)):
        mols.setdefault(r["smiles"], set()).add((int(r["hall_number"]), float(r["zprime"])))
    smiles = list(mols)
    with Pool(nproc) as p:
        res = p.map(_fp_key, smiles, chunksize=500)
    keep = [i for i, x in enumerate(res) if x is not None]
    classes = sorted({c for s in smiles for c in mols[s]})
    cidx = {c: i for i, c in enumerate(classes)}
    # each molecule's classes as (molecule index, class index) pairs
    pairs = np.array([(j, cidx[c]) for j, i in enumerate(keep) for c in sorted(mols[smiles[i]])], dtype=np.int32)
    BUILD.parent.mkdir(parents=True, exist_ok=True)
    tmp = BUILD.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, fp=np.stack([res[i][0] for i in keep]), key=np.array([res[i][1] for i in keep]),
                        smiles=np.array([smiles[i] for i in keep]), classes=np.array(classes, dtype=float),
                        pairs=pairs)
    tmp.replace(BUILD)
    print(f"{len(keep):,} molecules ({len(smiles) - len(keep)} unparsable), {len(classes)} (Hall, Z') classes "
          f"-> {BUILD}")


@lru_cache(maxsize=1)
def _load():
    if not CACHE.is_file():
        raise FileNotFoundError(f"{CACHE} missing: run  python -m cellnet.sg_knn build")
    z = np.load(CACHE)
    pairs = z["pairs"]
    n_cls = np.bincount(pairs[:, 0], minlength=len(z["fp"]))
    smiles = z["smiles"] if "smiles" in z.files else np.full(len(z["fp"]), "")  # the shipped table has none
    return z["fp"], z["key"], smiles, [(int(h), float(zp)) for h, zp in z["classes"]], pairs, n_cls


def neighbours(smiles: str, k: int = 50):
    """[(similarity, training SMILES, [(Hall, Z')...])] of the k most similar training molecules, the target's own
    skeleton (InChIKey first block) excluded."""
    fp, key, smis, classes, pairs, _ = _load()
    q = _fp_key(smiles)
    if q is None:
        return []
    t, own = q
    inter = _POP[fp & t].sum(1, dtype=np.int32)
    union = _POP[fp].sum(1, dtype=np.int32) + int(_POP[t].sum()) - inter
    sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    if own:
        sim[key == own] = -1.0
    top = np.argsort(-sim)[:k]
    by_mol = {}
    for m, c in pairs[np.isin(pairs[:, 0], top)]:
        by_mol.setdefault(int(m), []).append(classes[c])
    return [(float(sim[i]), str(smis[i]), by_mol.get(int(i), [])) for i in top if sim[i] >= 0]


def knn_space_groups(smiles: str, k: int = 50) -> list[tuple[int, float, float]]:
    """(Hall, Z', p) from the similarity-weighted vote of the k nearest training molecules, most probable first."""
    vote = {}
    for s, _smi, cls in neighbours(smiles, k):
        for c in cls:
            vote[c] = vote.get(c, 0.0) + s / len(cls)
    tot = sum(vote.values())
    if tot <= 0:
        return []
    return sorted(((h, z, v / tot) for (h, z), v in vote.items()), key=lambda r: -r[2])


def mix(probs_aux, probs_knn, w: float) -> list[tuple[int, float, float]]:
    """(1 - w) * p_aux + w * p_knn over (Hall, Z'), most probable first. w = 0 returns p_aux unchanged."""
    if w <= 0 or not probs_knn:
        return list(probs_aux)
    p = {(h, float(z)): (1.0 - w) * q for h, z, q in probs_aux}
    for h, z, q in probs_knn:
        p[(h, float(z))] = p.get((h, float(z)), 0.0) + w * q
    return sorted(((h, z, q) for (h, z), q in p.items()), key=lambda r: -r[2])


def _main():
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build()
        return
    arg = sys.argv[1]
    smi = arg
    if arg.isalnum() and arg.upper() == arg:
        import os

        import pyxtal
        from pyxtal.db import database
        db = os.path.join(os.path.dirname(pyxtal.__file__), "database", "test.db")
        smi = database(db).get_pyxtal(arg).molecules[0].smile
    from cellnet.aux_inference import predict_space_groups
    aux_ckpt = next((p for p in (ROOT / "checkpoints/aux_sg_density/best.pt", ROOT / "outputs/aux_sg_density/best.pt")
                     if p.is_file()), ROOT / "checkpoints/aux_sg_density/best.pt")
    aux = predict_space_groups(str(aux_ckpt), smi)
    knn = knn_space_groups(smi, 50)
    for name, pr in (("aux", aux), ("kNN k=50", knn), ("mixed w=0.5", mix(aux, knn, 0.5))):
        print(name + ": " + ", ".join(f"{h}/{z:g} {p:.3f}" for h, z, p in pr[:10]))


if __name__ == "__main__":
    _main()
