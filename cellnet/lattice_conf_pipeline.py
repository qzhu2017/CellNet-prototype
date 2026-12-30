"""Lattice-flow → lattice QRS → dedup → PyXtal conformational QRS pipeline."""

from __future__ import annotations

import warnings

# Noisy third-party import warnings (repeat per spawn worker)
warnings.filterwarnings(
    "ignore",
    message=r"You are using `torch.load` with `weights_only=False`",
    category=FutureWarning,
)
warnings.filterwarnings("ignore", category=UserWarning, module=r"torch_geometric\.typing")

import copy
import csv
import json
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cellnet import pyxtal_patches as _pyxtal_patches

_pyxtal_patches.apply()  # PyXtal to_pyxtal shadowing bug (cocrystal A.B.B); see the module

from cellnet.hybrid_qrs import (
    ConflictResolutionConfig,
    apply_lambda_volume_constraint,
    target_volume_from_density,
)
from cellnet.packing import cellpar_in_predicted_volume_range
from cellnet.inference import (
    _prepare_batch,
    denorm_log_density,
    load_flow_qrs_model,
)
from cellnet.qrs import QRSConfig, _config_to_dict, qrs_search_cellpar
from cellnet.sequential import (
    compute_log_reciprocal_successive_minima,
    compute_log_successive_minima,
    denorm_log_lambda,
    denorm_log_reciprocal_lambda,
    denorm_selling_log1p,
    sample_k_given_hz_conditional_lattice_flow,
    split_lattice_flow_norm,
)
from cellnet.symmetry import (
    AXIS_PERMUTATIONS,
    align_orthorhombic_cellpar_to_axis_ranks,
    align_cellpar_to_reference,
    angle_mae_deg,
    apply_cellpar_constraints,
    canonicalize_cellpar_for_comparison,
    crystal_system_from_hall,
    optimize_lattice_cellpar,
    select_axis_rank_permutation,
    zprime_to_Z,
)


ROOT = Path(__file__).resolve().parents[1]

# Triclinic QRS seeds when no reference cell is available (α, β, γ in degrees).
_TRICLINIC_ANGLE_GUESSES: tuple[tuple[float, float, float], ...] = (
    (90.0, 90.0, 90.0),
    (85.0, 95.0, 90.0),
    (95.0, 85.0, 90.0),
    (100.0, 100.0, 90.0),
    (90.0, 100.0, 90.0),
    (100.0, 105.0, 90.0),
)


def set_random_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible flow sampling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def flow_npz_path(out_dir: Path, tag: str, k: int) -> Path:
    return out_dir / f"{tag}_flow_k{k}.npz"


def save_flow_batch(
    flow: FlowSampleBatch,
    path: str | Path,
    *,
    seed: int | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        all_log_lambda=flow.all_log_lambda,
        all_log_lambda_recip=flow.all_log_lambda_recip,
        all_selling=flow.all_selling,
        target_rho=flow.target_rho,
        pred_log_density_norm=flow.pred_log_density_norm,
        hall_number=flow.hall_number,
        zprime=flow.zprime,
        smiles=flow.smiles,
        seed=np.int64(-1 if seed is None else seed),
        axis_rank_permutation=np.asarray(flow.axis_rank_permutation, dtype=np.int64),
        all_axis_rank_permutations=(
            flow.all_axis_rank_permutations
            if flow.all_axis_rank_permutations is not None
            else np.empty((0, 3), dtype=np.int64)
        ),
        axis_permutation_probabilities=(
            flow.axis_permutation_probabilities
            if flow.axis_permutation_probabilities is not None
            else np.empty((0,), dtype=np.float64)
        ),
        axis_permutation_source=flow.axis_permutation_source,
        draw_rho=(
            np.asarray(flow.draw_rho, dtype=np.float64)
            if flow.draw_rho is not None
            else np.empty((0,), dtype=np.float64)
        ),
    )


def load_flow_batch(path: str | Path) -> FlowSampleBatch:
    path = Path(path)
    data = np.load(path, allow_pickle=True)
    smiles = str(data["smiles"])
    if hasattr(smiles, "item"):
        smiles = smiles.item()
    k = int(len(data["all_log_lambda"]))
    return FlowSampleBatch(
        smiles=smiles,
        hall_number=int(data["hall_number"]),
        zprime=float(data["zprime"]),
        target_rho=float(data["target_rho"]),
        pred_log_density_norm=float(data["pred_log_density_norm"])
        if "pred_log_density_norm" in data
        else float("nan"),
        all_selling=np.asarray(data["all_selling"]),
        all_log_lambda=np.asarray(data["all_log_lambda"]),
        all_log_lambda_recip=np.asarray(data["all_log_lambda_recip"]),
        k=k,
        axis_rank_permutation=(
            tuple(int(value) for value in data["axis_rank_permutation"])
            if "axis_rank_permutation" in data
            else (0, 1, 2)
        ),
        all_axis_rank_permutations=(
            np.asarray(data["all_axis_rank_permutations"], dtype=np.int64)
            if "all_axis_rank_permutations" in data
            and data["all_axis_rank_permutations"].size
            else None
        ),
        axis_permutation_probabilities=(
            np.asarray(data["axis_permutation_probabilities"], dtype=np.float64)
            if "axis_permutation_probabilities" in data
            and data["axis_permutation_probabilities"].size
            else None
        ),
        axis_permutation_source=(
            str(data["axis_permutation_source"].item())
            if "axis_permutation_source" in data
            else "legacy"
        ),
        draw_rho=(
            np.asarray(data["draw_rho"], dtype=np.float64)
            if "draw_rho" in data and data["draw_rho"].size
            else None
        ),
    )


@dataclass
class FlowSampleBatch:
    smiles: str
    hall_number: int
    zprime: float
    target_rho: float
    pred_log_density_norm: float
    all_selling: np.ndarray
    all_log_lambda: np.ndarray
    all_log_lambda_recip: np.ndarray
    k: int
    axis_rank_permutation: tuple[int, int, int] = (0, 1, 2)
    all_axis_rank_permutations: np.ndarray | None = None
    axis_permutation_probabilities: np.ndarray | None = None
    axis_permutation_source: str = "default"
    # Per-draw densities (g/cm³) from the auxiliary density mixture; None = every draw
    # uses target_rho (the flow model's single deterministic density).
    draw_rho: np.ndarray | None = None

    def rho_for_draw(self, flow_idx: int) -> float:
        if self.draw_rho is not None:
            return float(self.draw_rho[flow_idx])
        return float(self.target_rho)

    def axis_ranks_for_draw(self, flow_idx: int) -> tuple[int, int, int]:
        if self.all_axis_rank_permutations is not None:
            return tuple(
                int(value) for value in self.all_axis_rank_permutations[flow_idx]
            )
        return self.axis_rank_permutation


@dataclass
class LatticeQRSRecord:
    flow_idx: int
    cellpar: np.ndarray
    qrs_loss: float
    density: float
    lambda_mse: float
    lambda_recip_mse: float
    source: str = "qrs"


@dataclass
class LatticeQRSCellparMatch:
    flow_idx: int
    length_mape_pct: float
    mape_a_pct: float
    mape_b_pct: float
    mape_c_pct: float
    angle_mae_deg: float
    angle_errs_deg: np.ndarray
    aligned_cellpar: np.ndarray
    raw_cellpar: np.ndarray
    qrs_loss: float

    @property
    def beta_mae_deg(self) -> float:
        """Backward-compatible alias (monoclinic β error)."""
        return self.angle_mae_deg


def _format_angle_err_summary(match: LatticeQRSCellparMatch, hall_number: int) -> str:
    system = crystal_system_from_hall(hall_number)
    if system == "monoclinic":
        return f"β err={match.angle_mae_deg:.1f}°"
    if system == "triclinic":
        al, be, ga = match.angle_errs_deg
        return (
            f"angle MAE={match.angle_mae_deg:.1f}° "
            f"(α {al:.1f}°, β {be:.1f}°, γ {ga:.1f}°)"
        )
    return f"angle MAE={match.angle_mae_deg:.1f}°"


def _lattice_match_sort_key(
    match: LatticeQRSCellparMatch,
    hall_number: int,
) -> tuple[float, float, float]:
    """Rank lattice matches; triclinic weights angles equally with lengths."""
    if crystal_system_from_hall(hall_number) == "triclinic":
        return (
            match.length_mape_pct + match.angle_mae_deg,
            match.length_mape_pct,
            match.angle_mae_deg,
        )
    return (match.length_mape_pct, match.angle_mae_deg, 0.0)


@dataclass
class UniqueCellRecord:
    dedup_idx: int
    source_flow_indices: list[int]
    cellpar: np.ndarray
    sources: list[str] = field(default_factory=list)


@dataclass
class ConfQRSRecord:
    dedup_idx: int
    cellpar: list[float]
    success_rate: float | None
    time_min: float
    workdir: str
    n_conformers: int
    error: str | None = None
    restart: int = 1
    seed: int | None = None
    selection_channel: str | None = None
    reference_matching_enabled: bool = True
    relax_lattice: bool = False


@dataclass
class PipelineResult:
    tag: str
    smiles: str
    hall_number: int
    zprime: float
    true_cellpar: np.ndarray | None
    flow: FlowSampleBatch
    lattice_qrs: list[LatticeQRSRecord] = field(default_factory=list)
    unique_cells: list[UniqueCellRecord] = field(default_factory=list)
    conf_qrs: list[ConfQRSRecord] = field(default_factory=list)
    top_lattice_matches: list[LatticeQRSCellparMatch] = field(default_factory=list)
    # Populated only by --adaptive-relax runs; see summarize_adaptive_sweeps().
    adaptive_relax: dict | None = None


def _dedupe_cellpar_candidates(candidates: list[np.ndarray]) -> list[np.ndarray]:
    """Drop near-duplicate initial cells (same lengths/angles within tolerance)."""
    unique: list[np.ndarray] = []
    for candidate in candidates:
        cp = np.asarray(candidate, dtype=np.float64)
        if any(
            np.allclose(cp[:3], seen[:3], rtol=1e-4, atol=1e-3)
            and np.allclose(cp[3:], seen[3:], atol=0.25)
            for seen in unique
        ):
            continue
        unique.append(cp)
    return unique


def reference_lattice_match_score(
    cellpar: np.ndarray,
    true_cellpar: np.ndarray,
    hall_number: int,
) -> tuple[float, float, float]:
    """
    Return (length MAPE %, angle MAE °, combined score) vs a reference cell.

    Triclinic combined score weights angles equally with lengths because conf QRS
    is sensitive to both; other systems use length MAPE only.
    """
    true = np.asarray(true_cellpar, dtype=np.float64)
    raw = np.asarray(cellpar, dtype=np.float64)
    aligned = align_cellpar_to_reference(raw, true, hall_number)
    rel = np.abs(aligned[:3] - true[:3]) / np.clip(true[:3], 1e-6, None)
    length_mape = float(np.mean(rel) * 100.0)
    ang_mae, _ = angle_mae_deg(raw, true, hall_number, length_aligned_pred=aligned)
    system = crystal_system_from_hall(hall_number)
    if system == "triclinic":
        combined = length_mape + ang_mae
    else:
        combined = length_mape
    return length_mape, ang_mae, combined


# Public alias used by the pipeline runner and tests.
reference_match_score = reference_lattice_match_score


def init_cellpar_candidates_from_log_lambda(
    log_lambda: np.ndarray,
    hall_number: int,
    *,
    beta_guess: float = 95.0,
    axis_rank_permutation: tuple[int, int, int] | np.ndarray | None = None,
    reference_cellpar: np.ndarray | None = None,
    selling: np.ndarray | None = None,
) -> list[np.ndarray]:
    """
    Build QRS initial cells from sorted successive minima λ₁ ≤ λ₂ ≤ λ₃.

    λ_k are not crystallographic axis lengths; assignments differ by crystal system.
    Monoclinic (unique axis b): fix b ← λ₁, try both orderings of λ₂/λ₃ on a/c.
    Orthorhombic: use the flow sample's predicted conventional-axis ranks.
    Triclinic: all axis permutations.

    When a flow Selling vector is provided, reconstruct a Delaunay cell and use
    its angles (target-free). ``reference_cellpar`` is optional benchmark-only
    and is not inserted as a QRS seed.
    """
    from itertools import permutations

    from cellnet.lattice_invariants import cellpar_from_selling

    lam = np.exp(np.asarray(log_lambda, dtype=np.float64).reshape(3))
    system = crystal_system_from_hall(hall_number)

    selling_cellpar: np.ndarray | None = None
    selling_angles: tuple[float, float, float] | None = None
    if selling is not None:
        try:
            selling_cellpar = cellpar_from_selling(selling, hall_number)
            selling_cellpar = _finalize_lattice_qrs_cellpar(
                selling_cellpar,
                hall_number,
                axis_rank_permutation,
            )
            if _cellpar_init_is_valid(selling_cellpar):
                selling_angles = (
                    float(selling_cellpar[3]),
                    float(selling_cellpar[4]),
                    float(selling_cellpar[5]),
                )
            else:
                selling_cellpar = None
        except Exception:
            selling_cellpar = None
            selling_angles = None

    ref_angles: tuple[float, float, float] | None = None
    if reference_cellpar is not None:
        ref = apply_cellpar_constraints(reference_cellpar, hall_number)
        try:
            ref = optimize_lattice_cellpar(ref, hall_number)
        except Exception:
            pass
        ref = apply_cellpar_constraints(ref, hall_number)
        ref_angles = (float(ref[3]), float(ref[4]), float(ref[5]))

    candidates: list[np.ndarray] = []
    if selling_cellpar is not None:
        candidates.append(selling_cellpar)

    if system == "monoclinic":
        beta = (
            selling_angles[1]
            if selling_angles is not None
            else (ref_angles[1] if ref_angles is not None else beta_guess)
        )
        candidates.extend(
            [
                np.array([lam[1], lam[0], lam[2], 90.0, beta, 90.0], dtype=np.float64),
                np.array([lam[2], lam[0], lam[1], 90.0, beta, 90.0], dtype=np.float64),
            ]
        )
        return _dedupe_cellpar_candidates(candidates)
    if system == "orthorhombic":
        ranks = (
            tuple(int(value) for value in np.asarray(axis_rank_permutation).reshape(3))
            if axis_rank_permutation is not None
            else (0, 1, 2)
        )
        if ranks not in AXIS_PERMUTATIONS:
            raise ValueError(f"Invalid axis-rank permutation: {ranks}")
        lengths = lam[list(ranks)]
        candidates.append(np.array([*lengths, 90.0, 90.0, 90.0], dtype=np.float64))
        return _dedupe_cellpar_candidates(candidates)
    if system == "triclinic":
        if selling_angles is not None:
            angle_guesses: tuple[tuple[float, float, float], ...] = (selling_angles,)
        elif ref_angles is not None:
            angle_guesses = (ref_angles,) + _TRICLINIC_ANGLE_GUESSES
        else:
            angle_guesses = _TRICLINIC_ANGLE_GUESSES
        candidates.extend(
            np.array([lam[i], lam[j], lam[k], alpha, beta, gamma], dtype=np.float64)
            for i, j, k in permutations((0, 1, 2))
            for alpha, beta, gamma in angle_guesses
        )
        return _dedupe_cellpar_candidates(candidates)
    if system == "tetragonal":
        a = float(np.sqrt(lam[0] * lam[1]))
        candidates.append(np.array([a, a, lam[2], 90.0, 90.0, 90.0], dtype=np.float64))
        return _dedupe_cellpar_candidates(candidates)
    if system in ("trigonal", "hexagonal"):
        a = float(np.sqrt(lam[0] * lam[1]))
        candidates.append(np.array([a, a, lam[2], 90.0, 90.0, 120.0], dtype=np.float64))
        return _dedupe_cellpar_candidates(candidates)
    if system == "cubic":
        a = float(lam[0] ** (1.0 / 3.0) * (6.0 / np.pi) ** (1.0 / 3.0))
        candidates.append(np.array([a, a, a, 90.0, 90.0, 90.0], dtype=np.float64))
        return _dedupe_cellpar_candidates(candidates)
    candidates.append(np.array([lam[0], lam[1], lam[2], 90.0, 90.0, 90.0], dtype=np.float64))
    return _dedupe_cellpar_candidates(candidates)


def _finalize_lattice_qrs_cellpar(
    cellpar: np.ndarray,
    hall_number: int,
    axis_rank_permutation: tuple[int, int, int] | np.ndarray | None = None,
) -> np.ndarray:
    cp = apply_cellpar_constraints(cellpar, hall_number)
    try:
        cp = optimize_lattice_cellpar(cp, hall_number)
    except Exception:
        pass
    cp = apply_cellpar_constraints(cp, hall_number)
    if axis_rank_permutation is not None:
        cp = align_orthorhombic_cellpar_to_axis_ranks(
            cp,
            axis_rank_permutation,
            hall_number,
        )
    return cp


def _cellpar_init_is_valid(cellpar: np.ndarray) -> bool:
    """Reject non-finite or geometrically illegal QRS seeds."""
    cp = np.asarray(cellpar, dtype=np.float64).reshape(-1)
    if cp.size != 6 or not np.all(np.isfinite(cp)):
        return False
    if np.any(cp[:3] < 1.5) or np.any(cp[:3] > 80.0):
        return False
    if np.any(cp[3:] < 35.0) or np.any(cp[3:] > 145.0):
        return False
    return True


def _search_lattice_qrs_one(
    flow_idx: int,
    *,
    smiles: str,
    hall_number: int,
    zprime: float,
    target_rho: float,
    log_lambda: np.ndarray,
    log_lambda_recip: np.ndarray,
    target_selling: np.ndarray | None,
    cfg: QRSConfig,
    use_selling: bool,
    axis_rank_permutation: tuple[int, int, int] | np.ndarray | None = None,
    reference_cellpar: np.ndarray | None = None,
    verbose: bool = False,
) -> LatticeQRSRecord:
    effective_selling = target_selling if use_selling else None
    inits = [
        init
        for init in init_cellpar_candidates_from_log_lambda(
            log_lambda,
            hall_number,
            axis_rank_permutation=axis_rank_permutation,
            reference_cellpar=reference_cellpar,
            selling=effective_selling,
        )
        if _cellpar_init_is_valid(init)
    ]
    if not inits:
        inits = [
            init
            for init in init_cellpar_candidates_from_log_lambda(
                log_lambda,
                hall_number,
                axis_rank_permutation=axis_rank_permutation,
            )
            if _cellpar_init_is_valid(init)
        ]
    best_qrs = None
    last_error: Exception | None = None
    for init_idx, init in enumerate(inits):
        try:
            qrs = qrs_search_cellpar(
                smiles=smiles,
                hall_number=hall_number,
                zprime=zprime,
                target_rho=target_rho,
                config=cfg,
                target_selling=effective_selling,
                target_log_lambdas=log_lambda,
                target_log_lambdas_recip=log_lambda_recip,
                initial_cellpar=init,
                verbose=verbose and init_idx == 0,
            )
        except Exception as exc:
            last_error = exc
            continue
        if best_qrs is None or qrs.loss < best_qrs.loss:
            best_qrs = qrs

    if best_qrs is None:
        raise RuntimeError(
            f"QRS found no valid candidates for flow {flow_idx}"
            + (f": {last_error}" if last_error is not None else "")
        )
    cellpar = _finalize_lattice_qrs_cellpar(
        best_qrs.cellpar,
        hall_number,
        axis_rank_permutation,
    )
    pred_lam = compute_log_successive_minima(cellpar)
    pred_lam_r = compute_log_reciprocal_successive_minima(cellpar)
    lam_mse = float(np.mean((pred_lam - log_lambda) ** 2))
    lam_r_mse = float(np.mean((pred_lam_r - log_lambda_recip) ** 2))
    return LatticeQRSRecord(
        flow_idx=flow_idx,
        cellpar=cellpar,
        qrs_loss=float(best_qrs.loss),
        density=float(best_qrs.density),
        lambda_mse=lam_mse,
        lambda_recip_mse=lam_r_mse,
        source="qrs",
    )


@torch.no_grad()
def sample_flow_batch(
    checkpoint: str | Path,
    smiles: str,
    hall_number: int,
    zprime: float,
    k: int = 100,
    device: torch.device | None = None,
    seed: int | None = None,
    aux_checkpoint: str | Path | None = None,
) -> FlowSampleBatch:
    """K flow draws. With ``aux_checkpoint`` each draw gets its own density sampled from the
    auxiliary density mixture p(ρ | molecule, Hall, Z′) and is rescaled to that volume;
    otherwise all draws share the flow model's single predicted density."""
    if seed is not None:
        set_random_seed(seed)

    model, stats, model_args, kind = load_flow_qrs_model(checkpoint, device)
    if kind != "lattice_flow":
        raise ValueError(f"Expected lattice_flow checkpoint, got {kind}")

    dev = device or next(model.parameters()).device
    batch, hall_t, zprime_t = _prepare_batch(stats, smiles, hall_number, zprime, dev)
    samples_norm, pred_ld = sample_k_given_hz_conditional_lattice_flow(
        model, batch, hall_t, zprime_t, k=k
    )

    pred_ld_norm = float(pred_ld.squeeze(0).cpu().numpy())
    target_rho = float(denorm_log_density(pred_ld_norm, stats))
    flow_norm = samples_norm.squeeze(0).cpu().numpy()
    pred_s_norm, pred_l_norm, pred_lr_norm = split_lattice_flow_norm(flow_norm, stats)
    all_selling = np.stack(
        [denorm_selling_log1p(pred_s_norm[j], stats) for j in range(k)], axis=0
    )
    all_log_lambda = denorm_log_lambda(pred_l_norm, stats)
    all_log_lambda_recip = denorm_log_reciprocal_lambda(pred_lr_norm, stats)

    cr_cfg = ConflictResolutionConfig(lambda_volume_constraint=True)
    draw_rho = None
    if aux_checkpoint is not None:
        from cellnet.aux_inference import sample_densities

        draw_rho = sample_densities(aux_checkpoint, smiles, hall_number, zprime, k, seed=seed)
        target_rho = float(np.median(draw_rho))  # reference for the selection's density channel
        rows = []
        for j in range(k):
            v_j = target_volume_from_density(float(draw_rho[j]), smiles, zprime, hall_number)
            adj, _, _ = apply_lambda_volume_constraint(all_log_lambda[j : j + 1], v_j, cr_cfg, stats=stats)
            rows.append(adj[0])
        all_log_lambda = np.stack(rows, axis=0)
    else:
        target_volume = target_volume_from_density(target_rho, smiles, zprime, hall_number)
        all_log_lambda, _, _ = apply_lambda_volume_constraint(
            all_log_lambda, target_volume, cr_cfg, stats=stats
        )

    axis_logits = getattr(model, "_last_axis_permutation_logits", None)
    if axis_logits is not None:
        raw_axis_probs = torch.softmax(axis_logits, dim=-1).squeeze(0).cpu().numpy()
        axis_source = "neural"
    else:
        prior = np.asarray(
            stats.axis_permutation_priors.get(hall_number, []),
            dtype=np.float64,
        )
        if prior.size == len(AXIS_PERMUTATIONS):
            axis_source = "hall_prior"
        else:
            prior = np.zeros(len(AXIS_PERMUTATIONS), dtype=np.float64)
            prior[0] = 1.0
            axis_source = "default"
        raw_axis_probs = np.repeat(prior[np.newaxis, :], k, axis=0)
    selected_axis = [
        select_axis_rank_permutation(probabilities, hall_number)
        for probabilities in raw_axis_probs
    ]
    all_axis_ranks = np.asarray(
        [ranks for ranks, _ in selected_axis],
        dtype=np.int64,
    )
    axis_probs = np.stack(
        [probabilities for _, probabilities in selected_axis],
        axis=0,
    )
    axis_ranks = tuple(int(value) for value in all_axis_ranks[0])
    return FlowSampleBatch(
        smiles=smiles,
        hall_number=hall_number,
        zprime=zprime,
        target_rho=target_rho,
        pred_log_density_norm=pred_ld_norm,
        all_selling=all_selling,
        all_log_lambda=all_log_lambda,
        all_log_lambda_recip=all_log_lambda_recip,
        k=k,
        axis_rank_permutation=axis_ranks,
        all_axis_rank_permutations=all_axis_ranks,
        axis_permutation_probabilities=axis_probs,
        axis_permutation_source=axis_source,
        draw_rho=draw_rho,
    )


def _lattice_qrs_record(
    flow_idx: int,
    flow: FlowSampleBatch,
    cfg: QRSConfig,
    *,
    use_selling: bool,
    reference_cellpar: np.ndarray | None = None,
    verbose: bool = False,
) -> LatticeQRSRecord:
    return _search_lattice_qrs_one(
        flow_idx,
        smiles=flow.smiles,
        hall_number=flow.hall_number,
        zprime=flow.zprime,
        target_rho=flow.rho_for_draw(flow_idx),
        log_lambda=flow.all_log_lambda[flow_idx],
        log_lambda_recip=flow.all_log_lambda_recip[flow_idx],
        target_selling=flow.all_selling[flow_idx],
        cfg=cfg,
        use_selling=use_selling,
        axis_rank_permutation=flow.axis_ranks_for_draw(flow_idx),
        reference_cellpar=reference_cellpar,
        verbose=verbose,
    )


def _lattice_qrs_worker(payload: tuple) -> LatticeQRSRecord:
    """ProcessPool entry: one lattice QRS run for a single flow draw."""
    (
        flow_idx,
        smiles,
        hall_number,
        zprime,
        target_rho,
        cfg_dict,
        use_selling,
        target_selling,
        target_log_lambda,
        target_log_lambda_recip,
        axis_rank_permutation,
        reference_cellpar,
    ) = payload
    cfg = QRSConfig(**cfg_dict)
    cfg.n_workers = 1
    ref = None if reference_cellpar is None else np.asarray(reference_cellpar, dtype=np.float64)
    return _search_lattice_qrs_one(
        flow_idx,
        smiles=smiles,
        hall_number=hall_number,
        zprime=zprime,
        target_rho=target_rho,
        log_lambda=target_log_lambda,
        log_lambda_recip=target_log_lambda_recip,
        target_selling=target_selling,
        cfg=cfg,
        use_selling=use_selling,
        axis_rank_permutation=axis_rank_permutation,
        reference_cellpar=ref,
        verbose=False,
    )


def rank_lattice_qrs_by_reference(
    records: list[LatticeQRSRecord],
    true_cellpar: np.ndarray,
    hall_number: int,
) -> list[LatticeQRSCellparMatch]:
    """Rank lattice QRS cells by axis-aligned length MAPE vs a reference cell."""
    true = np.asarray(true_cellpar, dtype=np.float64)
    matches: list[LatticeQRSCellparMatch] = []
    for rec in records:
        raw = np.asarray(rec.cellpar, dtype=np.float64)
        aligned = align_cellpar_to_reference(raw, true, hall_number)
        rel = np.abs(aligned[:3] - true[:3]) / np.clip(true[:3], 1e-6, None)
        mapes = rel * 100.0
        ang_mae, ang_errs = angle_mae_deg(raw, true, hall_number, length_aligned_pred=aligned)
        matches.append(
            LatticeQRSCellparMatch(
                flow_idx=rec.flow_idx,
                length_mape_pct=float(np.mean(mapes)),
                mape_a_pct=float(mapes[0]),
                mape_b_pct=float(mapes[1]),
                mape_c_pct=float(mapes[2]),
                angle_mae_deg=ang_mae,
                angle_errs_deg=ang_errs,
                aligned_cellpar=aligned,
                raw_cellpar=raw,
                qrs_loss=rec.qrs_loss,
            )
        )
    matches.sort(key=lambda m: _lattice_match_sort_key(m, hall_number))
    return matches


def print_top_lattice_qrs_cellpar_matches(
    records: list[LatticeQRSRecord],
    true_cellpar: np.ndarray,
    hall_number: int,
    *,
    top_n: int = 5,
) -> list[LatticeQRSCellparMatch]:
    """Print and return the best lattice QRS matches vs a known reference cell."""
    true = np.asarray(true_cellpar, dtype=np.float64)
    ranked = rank_lattice_qrs_by_reference(records, true, hall_number)
    n = min(top_n, len(ranked))
    if n == 0:
        return ranked

    print(
        f"\n=== Top {n} lattice QRS vs reference "
        f"(a={true[0]:.3f} b={true[1]:.3f} c={true[2]:.3f} "
        f"β={true[4]:.1f}°, symmetry-respecting length MAPE) ===",
        flush=True,
    )
    for rank, match in enumerate(ranked[:n], start=1):
        cp = match.aligned_cellpar
        print(
            f"  #{rank} flow {match.flow_idx + 1}: length MAPE={match.length_mape_pct:.2f}% "
            f"(a {match.mape_a_pct:.1f}%, b {match.mape_b_pct:.1f}%, c {match.mape_c_pct:.1f}%) "
            f"{_format_angle_err_summary(match, hall_number)}  QRS loss={match.qrs_loss:.5f}",
            flush=True,
        )
        print(
            f"      aligned a={cp[0]:.3f} b={cp[1]:.3f} c={cp[2]:.3f} β={cp[4]:.1f}°",
            flush=True,
        )
    return ranked[:n]


def _print_lattice_qrs_record(rec: LatticeQRSRecord, k: int) -> None:
    cp = rec.cellpar
    lam = np.exp(compute_log_successive_minima(cp))
    print(
        f"  lattice QRS {rec.flow_idx + 1}/{k}: loss={rec.qrs_loss:.5f} "
        f"λ=({lam[0]:.2f},{lam[1]:.2f},{lam[2]:.2f}) "
        f"a={cp[0]:.3f} b={cp[1]:.3f} c={cp[2]:.3f} "
        f"β={cp[4]:.1f} λMSE={rec.lambda_mse:.4f}",
        flush=True,
    )


def _lattice_qrs_candidate_indices(
    all_log_lambda: np.ndarray,
    max_lambda_ratio: float | None,
) -> tuple[list[int], list[tuple[int, float]]]:
    """Select QRS draws, excluding pathological successive-minima ratios."""
    n_draws = len(all_log_lambda)
    if max_lambda_ratio is None or max_lambda_ratio <= 0:
        return list(range(n_draws)), []

    lam = np.exp(np.asarray(all_log_lambda, dtype=np.float64))
    ratios = lam.max(axis=1) / np.clip(lam.min(axis=1), 1e-12, None)
    selected = [i for i, ratio in enumerate(ratios) if ratio <= max_lambda_ratio]
    skipped = [
        (i, float(ratio))
        for i, ratio in enumerate(ratios)
        if ratio > max_lambda_ratio
    ]
    return selected, skipped


def run_lattice_qrs_batch(
    flow: FlowSampleBatch,
    *,
    qrs_config: QRSConfig | None = None,
    use_selling: bool = False,
    qrs_seed: int = 42,
    n_proc: int = 1,
    max_lambda_ratio: float | None = None,
    reference_cellpar: np.ndarray | None = None,
    verbose: bool = False,
) -> list[LatticeQRSRecord]:
    cfg = copy.deepcopy(qrs_config) if qrs_config is not None else QRSConfig(
        w_selling=0.0,
        w_lambda=2.0,
        w_lambda_recip=2.0,
        w_density=2.0,
        seed=qrs_seed,
        n_workers=1,
    )
    if use_selling:
        cfg.w_selling = 2.0
    system = crystal_system_from_hall(flow.hall_number)
    if system in ("trigonal", "hexagonal"):
        # In two-DOF hexagonal settings, λ already maps directly to
        # a=sqrt(λ1 λ2), c=λ3. Selling and a full-strength reciprocal-λ
        # objective can drag that good seed into a very elongated cell.
        use_selling = False
        cfg.w_selling = 0.0
        cfg.w_lambda_recip = min(cfg.w_lambda_recip, 0.5)
        cfg.evaluate_initial_candidate = True
        print(
            "  trigonal/hexagonal QRS policy: direct λ seed retained, "
            "Selling disabled, w_λ*=0.5",
            flush=True,
        )
    if n_proc > 1:
        cfg.n_workers = 1

    candidate_indices, skipped = _lattice_qrs_candidate_indices(
        flow.all_log_lambda,
        max_lambda_ratio,
    )
    if skipped:
        skipped_summary = ", ".join(
            f"{idx + 1} ({ratio:.2f}x)" for idx, ratio in skipped
        )
        print(
            f"  skipped {len(skipped)}/{flow.k} extreme lattice QRS draws "
            f"(λmax/λmin > {max_lambda_ratio:g}): {skipped_summary}",
            flush=True,
        )
    if not candidate_indices:
        raise ValueError(
            "All lattice QRS draws exceeded the configured λmax/λmin cutoff"
        )

    if n_proc <= 1:
        records: list[LatticeQRSRecord] = []
        for j in candidate_indices:
            draw_cfg = replace(cfg, seed=qrs_seed + j)
            try:
                rec = _lattice_qrs_record(
                    j,
                    flow,
                    draw_cfg,
                    use_selling=use_selling,
                    reference_cellpar=reference_cellpar,
                    verbose=verbose and j == 0,
                )
            except Exception as exc:
                print(
                    f"  skipped lattice QRS draw {j + 1}/{flow.k}: {exc}",
                    flush=True,
                )
                continue
            records.append(rec)
            if verbose:
                _print_lattice_qrs_record(rec, flow.k)
        if not records:
            raise RuntimeError("All lattice QRS draws failed")
        return records

    cfg_dict = _config_to_dict(cfg)
    ref_payload = (
        None
        if reference_cellpar is None
        else np.asarray(reference_cellpar, dtype=np.float64).tolist()
    )
    payloads = [
        (
            j,
            flow.smiles,
            flow.hall_number,
            flow.zprime,
            flow.rho_for_draw(j),
            {**cfg_dict, "seed": qrs_seed + j},
            use_selling,
            flow.all_selling[j],
            flow.all_log_lambda[j],
            flow.all_log_lambda_recip[j],
            flow.axis_ranks_for_draw(j),
            ref_payload,
        )
        for j in candidate_indices
    ]
    workers = min(n_proc, len(candidate_indices))
    records_by_idx: list[LatticeQRSRecord | None] = [None] * flow.k
    # spawn avoids fork-after-CUDA hangs when step 1 used the GPU in the parent process
    mp_ctx = mp.get_context("spawn")
    print(f"  parallel lattice QRS: {workers} workers (spawn)", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        futures = {pool.submit(_lattice_qrs_worker, payload): payload[0] for payload in payloads}
        failed: list[tuple[int, str]] = []
        for fut in as_completed(futures):
            flow_idx = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                failed.append((flow_idx, str(exc)))
                print(
                    f"  skipped lattice QRS draw {flow_idx + 1}/{flow.k}: {exc}",
                    flush=True,
                )
                continue
            records_by_idx[rec.flow_idx] = rec
            if verbose:
                _print_lattice_qrs_record(rec, flow.k)
    n_ok = sum(1 for i in candidate_indices if records_by_idx[i] is not None)
    print(
        f"  parallel lattice QRS: {n_ok}/{len(candidate_indices)} draws finished"
        + (f" ({len(skipped)} ratio-skipped)" if skipped else "")
        + (f" ({len(failed)} QRS-failed)" if failed else ""),
        flush=True,
    )
    if n_ok == 0:
        raise RuntimeError("All lattice QRS draws failed")
    return [
        records_by_idx[i]
        for i in candidate_indices
        if records_by_idx[i] is not None
    ]


def deduplicate_cellpars(
    records: list[LatticeQRSRecord],
    hall_number: int,
    *,
    length_rtol: float = 0.02,
    length_atol: float = 0.15,
    angle_atol: float = 2.0,
    volume_rtol: float = 0.02,
) -> list[UniqueCellRecord]:
    from cellnet.packing import cell_volume

    unique: list[UniqueCellRecord] = []

    for rec in records:
        cp_a = canonicalize_cellpar_for_comparison(rec.cellpar, hall_number)
        vol = float(cell_volume(cp_a))
        matched: UniqueCellRecord | None = None
        for u in unique:
            u_a = canonicalize_cellpar_for_comparison(u.cellpar, hall_number)
            u_vol = float(cell_volume(u_a))
            if abs(vol - u_vol) / max(vol, u_vol, 1e-6) > volume_rtol:
                continue
            if not np.allclose(cp_a[:3], u_a[:3], rtol=length_rtol, atol=length_atol):
                continue
            if not np.allclose(cp_a[3:], u_a[3:], atol=angle_atol):
                continue
            matched = u
            break
        if matched is None:
            unique.append(
                UniqueCellRecord(
                    dedup_idx=len(unique),
                    source_flow_indices=[rec.flow_idx],
                    cellpar=rec.cellpar.copy(),
                    sources=[getattr(rec, "source", "qrs")],
                )
            )
        else:
            matched.source_flow_indices.append(rec.flow_idx)
            matched.sources.append(getattr(rec, "source", "qrs"))

    return unique


def lattice_records_from_selling(
    flow: FlowSampleBatch,
    *,
    density_ratio_factor: float | None = None,
) -> list[LatticeQRSRecord]:
    """Delaunay reconstruction of each draw's Selling vector.

    Volume must lie in the same density-implied window used to clip flow λ.
    """
    from cellnet.lattice_invariants import cellpar_from_selling, successive_minima

    target_volume = target_volume_from_density(
        flow.target_rho, flow.smiles, flow.zprime, flow.hall_number
    )
    records: list[LatticeQRSRecord] = []
    skipped = 0
    for i in range(flow.k):
        draw_volume = target_volume_from_density(
            flow.rho_for_draw(i), flow.smiles, flow.zprime, flow.hall_number
        )
        try:
            cellpar = cellpar_from_selling(flow.all_selling[i], flow.hall_number)
            cellpar = _finalize_lattice_qrs_cellpar(
                cellpar,
                flow.hall_number,
                flow.axis_ranks_for_draw(i),
            )
            if not _cellpar_init_is_valid(cellpar):
                continue
            rec_lam = successive_minima(cellpar)
            log_rec = np.log(np.clip(rec_lam, 1e-12, None))
            lam_mse = float(np.mean((log_rec - flow.all_log_lambda[i]) ** 2))
        except Exception:
            continue
        cellpar = np.asarray(cellpar, dtype=np.float64)
        if not cellpar_in_predicted_volume_range(
            cellpar,
            draw_volume,
            density_ratio_factor=density_ratio_factor,
        ):
            skipped += 1
            continue
        records.append(
            LatticeQRSRecord(
                flow_idx=i,
                cellpar=cellpar,
                qrs_loss=float("inf"),
                density=float(flow.rho_for_draw(i)),
                lambda_mse=lam_mse,
                lambda_recip_mse=0.0,
                source="selling",
            )
        )
    if skipped:
        print(
            f"  skipped {skipped} Selling reconstructions outside density volume range "
            f"(predicted ρ={flow.target_rho:.4f} g/cm³, V={target_volume:.0f} Å³)",
            flush=True,
        )
    return records


# Source tag for cells derived by moving the monoclinic unique axis b onto
# another edge of a lattice-QRS cell (see ``monoclinic_unique_axis_alternates``).
AXIS_ALTERNATE_SOURCE = "qrs_axis_alt"

# Which of the three cell edges carries the monoclinic unique axis b in the
# SPaDe-CSP training split (73,852 monoclinic cells, unique axis b):
# shortest 45.6 %, middle 24.2 %, longest 30.2 %. The lattice-QRS
# seed puts b on λ₁ and the (λ, λ*, ρ) objective is invariant to the choice, so
# without alternates the sweep tries the b = λ₃ setting in only ~1 % of cells.
MONOCLINIC_UNIQUE_AXIS_RANK_PRIOR: tuple[float, float, float] = (0.456, 0.242, 0.302)


def monoclinic_unique_axis_rank(cellpar: np.ndarray) -> int:
    """Length rank (0 shortest … 2 longest) of the ``b`` edge among ``(a, b, c)``."""
    cp = np.asarray(cellpar, dtype=np.float64).reshape(-1)
    order = np.argsort(cp[:3], kind="stable")
    return int(np.flatnonzero(order == 1)[0])


def monoclinic_unique_axis_alternates(
    cellpar: np.ndarray,
    hall_number: int,
    *,
    length_rtol: float = 0.02,
) -> list[tuple[int, np.ndarray]]:
    """Relabel a monoclinic cell so the unique axis sits on each other edge.

    A monoclinic lattice-QRS cell ``(a, b, c, β)`` with ``b`` on λ₁ has two
    target-free siblings with ``b`` on λ₂ or λ₃: the same three edge lengths and
    the same β between the two remaining edges. They are different lattices
    (a different pair of edges is oblique) with the same λ, λ*, and volume, so
    the lattice QRS cannot rank them and the conformational QRS cannot relax
    from one to another: the 2₁ axis is fixed to ``b`` by the Hall setting.

    Returns ``(b_rank, cellpar)`` pairs ordered by the CSD prior of the new
    ``b`` rank (most common first); ``[]`` for non-monoclinic Hall numbers.
    Relabelings whose new ``b`` equals the current one within ``length_rtol``
    are skipped.
    """
    if crystal_system_from_hall(hall_number) != "monoclinic":
        return []
    cp = apply_cellpar_constraints(cellpar, hall_number)
    lengths = cp[:3]
    beta = float(cp[4])
    own_rank = monoclinic_unique_axis_rank(cp)
    out: list[tuple[int, np.ndarray]] = []
    for axis in (0, 2):
        b_new = float(lengths[axis])
        if np.isclose(b_new, float(lengths[1]), rtol=length_rtol, atol=1e-3):
            continue
        rest = sorted(float(lengths[j]) for j in range(3) if j != axis)
        alt = np.array([rest[0], b_new, rest[1], 90.0, beta, 90.0], dtype=np.float64)
        rank = monoclinic_unique_axis_rank(alt)
        if rank == own_rank or any(existing == rank for existing, _ in out):
            continue
        out.append((rank, alt))
    out.sort(key=lambda item: (-MONOCLINIC_UNIQUE_AXIS_RANK_PRIOR[item[0]], item[0]))
    return out


def _lambda_consistency_score(record: LatticeQRSRecord) -> float:
    score = float(record.lambda_mse) + float(record.lambda_recip_mse)
    return score if np.isfinite(score) else float("inf")


def lattice_records_from_unique_axis_alternates(
    flow: FlowSampleBatch,
    lattice_records: list[LatticeQRSRecord],
    *,
    n_top: int = 6,
) -> list[LatticeQRSRecord]:
    """Unique-axis alternates of the ``n_top`` most λ-consistent QRS cells.

    Monoclinic only (returns ``[]`` otherwise). Parents are ranked by
    ``lambda_mse + lambda_recip_mse`` exactly like the λ-consistency selection
    channel, so the alternates cover the settings of the cells the pipeline
    already trusts most. Each alternate keeps its parent's ``flow_idx`` and QRS
    loss, recomputes its own λ / λ* errors, and is tagged
    ``AXIS_ALTERNATE_SOURCE`` so the selection channels can tell it apart.
    """
    if crystal_system_from_hall(flow.hall_number) != "monoclinic":
        return []
    n_top = max(int(n_top), 0)
    parents = [
        rec
        for rec in lattice_records
        if _record_source(rec) not in ("selling", AXIS_ALTERNATE_SOURCE)
        and np.isfinite(_lambda_consistency_score(rec))
    ]
    parents.sort(key=lambda rec: (_lambda_consistency_score(rec), int(rec.flow_idx)))
    records: list[LatticeQRSRecord] = []
    for rec in parents[:n_top]:
        idx = int(rec.flow_idx)
        for _rank, alt in monoclinic_unique_axis_alternates(rec.cellpar, flow.hall_number):
            if not _cellpar_init_is_valid(alt):
                continue
            try:
                pred_lam = compute_log_successive_minima(alt)
                pred_lam_r = compute_log_reciprocal_successive_minima(alt)
            except Exception:
                continue
            lam_mse = float(np.mean((pred_lam - flow.all_log_lambda[idx]) ** 2))
            lam_r_mse = float(np.mean((pred_lam_r - flow.all_log_lambda_recip[idx]) ** 2))
            records.append(
                LatticeQRSRecord(
                    flow_idx=idx,
                    cellpar=alt,
                    qrs_loss=float(rec.qrs_loss),
                    density=float(rec.density),
                    lambda_mse=lam_mse,
                    lambda_recip_mse=lam_r_mse,
                    source=AXIS_ALTERNATE_SOURCE,
                )
            )
    return records


SELLING_DISAGREE_ANGLE_MAE_DEG = 3.0


def _record_source(record: LatticeQRSRecord) -> str:
    return getattr(record, "source", "qrs") or "qrs"


def _unique_cell_sources(cell: UniqueCellRecord) -> list[str]:
    sources = list(getattr(cell, "sources", []) or [])
    n = len(cell.source_flow_indices)
    if len(sources) == n:
        return sources
    return ["qrs"] * n


def unique_cell_is_qrs_origin(cell: UniqueCellRecord) -> bool:
    sources = _unique_cell_sources(cell)
    return (not sources) or any(src != "selling" for src in sources)


def unique_cell_is_sell_only(cell: UniqueCellRecord) -> bool:
    sources = _unique_cell_sources(cell)
    return bool(sources) and all(src == "selling" for src in sources)


def unique_cell_is_axis_alternate(cell: UniqueCellRecord) -> bool:
    """True when every origin of the cell is a relabeled unique-axis alternate."""
    sources = _unique_cell_sources(cell)
    return bool(sources) and all(src == AXIS_ALTERNATE_SOURCE for src in sources)


def _origin_records_for_unique_cell(
    cell: UniqueCellRecord,
    lattice_records: list[LatticeQRSRecord],
) -> list[LatticeQRSRecord]:
    wanted = set(zip(cell.source_flow_indices, _unique_cell_sources(cell)))
    matched = [
        rec
        for rec in lattice_records
        if (rec.flow_idx, _record_source(rec)) in wanted
    ]
    if matched:
        return matched
    return [rec for rec in lattice_records if rec.flow_idx in set(cell.source_flow_indices)]


def _selling_angle_mae(
    cellpar: np.ndarray,
    source_flow_indices: list[int],
    all_selling: np.ndarray,
    hall_number: int,
) -> float:
    from cellnet.lattice_invariants import cellpar_from_selling
    from cellnet.symmetry import angle_mae_deg

    best = float("inf")
    for idx in source_flow_indices:
        if idx < 0 or idx >= len(all_selling):
            continue
        try:
            selling_cell = cellpar_from_selling(all_selling[idx], hall_number)
            mae, _ = angle_mae_deg(cellpar, selling_cell, hall_number)
        except Exception:
            continue
        if mae < best:
            best = float(mae)
    return best


def _cellpar_angle_mae(cell_a: np.ndarray, cell_b: np.ndarray, hall_number: int) -> float:
    from cellnet.symmetry import angle_mae_deg

    try:
        mae, _ = angle_mae_deg(cell_a, cell_b, hall_number)
    except Exception:
        return float("inf")
    return float(mae)


def qrs_origin_unique_cells(unique_cells: list[UniqueCellRecord]) -> list[UniqueCellRecord]:
    """QRS-origin cells, excluding pure unique-axis alternates (derived, not searched)."""
    qrs_cells = [
        cell
        for cell in unique_cells
        if unique_cell_is_qrs_origin(cell) and not unique_cell_is_axis_alternate(cell)
    ]
    return qrs_cells or list(unique_cells)


def posterior_effective_mode_count(
    unique_cells: list[UniqueCellRecord],
    lattice_records: list[LatticeQRSRecord],
) -> float:
    """Target-free count of how many QRS cells share the posterior mass.

    Weight unique QRS-origin cells by ``1 / λ-MSE``. If a few cells reconstruct
    the predicted λ much better than the rest, ``n_eff`` is small (tight
    posterior → fewer conf runs). If many cells are similarly good, ``n_eff``
    is large (spread posterior → more conf runs).
    """
    # Unique-axis alternates are relabelings of searched cells, not new draws.
    lattice_records = [
        rec for rec in lattice_records if _record_source(rec) != AXIS_ALTERNATE_SOURCE
    ]
    mses: list[float] = []
    for cell in qrs_origin_unique_cells(unique_cells):
        origin = _origin_records_for_unique_cell(cell, lattice_records)
        if not origin:
            continue
        mses.append(min(float(r.lambda_mse) for r in origin))
    if len(mses) < 2:
        return 1.0
    weights = 1.0 / np.clip(np.asarray(mses, dtype=np.float64), 1e-12, None)
    weights /= float(weights.sum())
    return float(1.0 / np.sum(weights * weights))


def dynamic_conf_run_count(
    n_eff: float,
    *,
    n_min: int = 12,
    n_max: int = 48,
    n_ref: float = 8.0,
    n_base: int = 24,
) -> int:
    """Map ``n_eff`` to a conf budget. ``n_eff == n_ref`` → ``n_base`` cells."""
    n_min = max(int(n_min), 1)
    n_max = max(int(n_max), n_min)
    n_ref = max(float(n_ref), 1e-6)
    n = int(round(float(n_base) * float(n_eff) / n_ref))
    return int(min(max(n, n_min), n_max))


def scaled_conf_elite(n_elite: int, n_conf: int, *, n_ref: int = 24) -> int:
    """Keep elite at ~1/4 of the conf budget, at least 3."""
    n_conf = max(int(n_conf), 1)
    n_ref = max(int(n_ref), 1)
    scaled = int(round(int(n_elite) * n_conf / n_ref))
    return int(min(max(scaled, 3), n_conf))


def append_disagreeing_selling_cells(
    selected: list[UniqueCellRecord],
    unique_cells: list[UniqueCellRecord],
    qrs_records: list[LatticeQRSRecord],
    selling_records: list[LatticeQRSRecord],
    hall_number: int,
    *,
    angle_mae_min: float = SELLING_DISAGREE_ANGLE_MAE_DEG,
    target_volume: float | None = None,
    density_ratio_factor: float | None = None,
) -> list[UniqueCellRecord]:
    """After QRS draw selection, add Selling cells that disagree with those draws."""
    selected_ids = {getattr(cell, "dedup_idx") for cell in selected}
    selected_flows = {idx for cell in selected for idx in cell.source_flow_indices}
    qrs_by_flow = {rec.flow_idx: rec for rec in qrs_records}
    sell_by_flow = {rec.flow_idx: rec for rec in selling_records}
    extra: list[UniqueCellRecord] = []
    skipped_density = 0
    for flow_idx in sorted(selected_flows):
        qrs = qrs_by_flow.get(flow_idx)
        sell = sell_by_flow.get(flow_idx)
        if qrs is None or sell is None:
            continue
        if _cellpar_angle_mae(qrs.cellpar, sell.cellpar, hall_number) < angle_mae_min:
            continue
        cell = next(
            (
                unique
                for unique in unique_cells
                if unique_cell_is_sell_only(unique) and flow_idx in unique.source_flow_indices
            ),
            None,
        )
        if cell is None or getattr(cell, "dedup_idx") in selected_ids:
            continue
        if not cellpar_in_predicted_volume_range(
            cell.cellpar,
            target_volume,
            density_ratio_factor=density_ratio_factor,
        ):
            skipped_density += 1
            continue
        extra.append(cell)
        selected_ids.add(getattr(cell, "dedup_idx"))
    if extra:
        print(
            f"  +{len(extra)} Selling cells disagree with selected QRS "
            f"(angle MAE ≥ {angle_mae_min:g}°)",
            flush=True,
        )
    if skipped_density:
        print(
            f"  skipped {skipped_density} Selling extras outside density volume range",
            flush=True,
        )
    return list(selected) + extra


def _cell_uid(cell: UniqueCellRecord) -> int:
    return int(getattr(cell, "dedup_idx"))


def lowest_lambda_mse_draw_indices(
    qrs_records: list[LatticeQRSRecord],
    n_pool: int,
) -> list[int]:
    recs = [rec for rec in qrs_records if _record_source(rec) != "selling"]
    recs.sort(key=lambda rec: float(rec.lambda_mse))
    n_pool = max(int(n_pool), 0)
    return [int(rec.flow_idx) for rec in recs[:n_pool]]


def selling_kcenter_draw_indices(
    all_selling: np.ndarray,
    n_clusters: int,
    *,
    subset: list[int] | None = None,
) -> list[int]:
    """Farthest-point cluster centers on sorted Selling vectors (target-free).

    If ``subset`` is given, cluster only those draw indices (used to ignore
    high-λ-MSE reconstructions, which otherwise dominate as geometric outliers).
    """
    from cellnet.lattice_invariants import sort_selling_parameters

    selling = np.asarray(all_selling, dtype=np.float64)
    if selling.ndim != 2 or len(selling) == 0:
        return []
    if subset is not None:
        subset = [int(i) for i in subset if 0 <= int(i) < len(selling)]
        if not subset:
            return []
        local = selling_kcenter_draw_indices(
            selling[np.asarray(subset)],
            n_clusters,
            subset=None,
        )
        return [subset[i] for i in local]
    n_clusters = int(min(max(int(n_clusters), 1), len(selling)))
    features = np.stack([sort_selling_parameters(row) for row in selling])
    scale = np.std(features, axis=0)
    scale[scale < 1e-6] = 1.0
    z = (features - np.mean(features, axis=0)) / scale
    centers = [int(np.argmin(np.linalg.norm(z - z.mean(axis=0), axis=1)))]
    while len(centers) < n_clusters:
        delta = z[:, None, :] - z[np.asarray(centers)][None, :, :]
        dmin = np.sqrt(np.min(np.sum(delta * delta, axis=2), axis=1))
        dmin[np.asarray(centers)] = -np.inf
        centers.append(int(np.argmax(dmin)))
    return centers


def merge_selling_cluster_representatives(
    selected: list[UniqueCellRecord],
    unique_cells: list[UniqueCellRecord],
    all_selling: np.ndarray,
    *,
    n_clusters: int,
    max_cells: int,
    n_elite: int,
    qrs_records: list[LatticeQRSRecord] | None = None,
    n_pool: int = 32,
) -> list[UniqueCellRecord]:
    """Replace diversity-tail QRS cells with Selling-space cluster representatives.

    Elite prefix is kept. K-centers run only on the ``n_pool`` lowest-λ-MSE
    QRS draws so pathological reconstructions cannot occupy the outlier slots.
    """
    if n_clusters <= 0 or max_cells <= 0 or all_selling is None:
        return list(selected)
    qrs_cells = qrs_origin_unique_cells(unique_cells)
    subset = None
    if qrs_records:
        n_pool = max(int(n_pool), int(n_clusters))
        subset = lowest_lambda_mse_draw_indices(qrs_records, n_pool)
    centers = selling_kcenter_draw_indices(all_selling, n_clusters, subset=subset)
    reps: list[UniqueCellRecord] = []
    seen: set[int] = set()
    for draw in centers:
        cell = next(
            (
                unique
                for unique in qrs_cells
                if int(draw) in unique.source_flow_indices
            ),
            None,
        )
        if cell is None:
            continue
        uid = _cell_uid(cell)
        if uid in seen:
            continue
        reps.append(cell)
        seen.add(uid)
    n_elite_keep = min(max(int(n_elite), 0), len(selected), max_cells)
    out: list[UniqueCellRecord] = list(selected[:n_elite_keep])
    have = {_cell_uid(cell) for cell in out}
    for cell in reps:
        uid = _cell_uid(cell)
        if uid in have:
            continue
        out.append(cell)
        have.add(uid)
        if len(out) >= max_cells:
            break
    if len(out) < max_cells:
        for cell in selected[n_elite_keep:]:
            uid = _cell_uid(cell)
            if uid in have:
                continue
            out.append(cell)
            have.add(uid)
            if len(out) >= max_cells:
                break
    print(
        f"  Selling k-centers: {len(centers)} draws → {len(reps)} QRS reps"
        f"{'' if subset is None else f' (pool={len(subset)} low-λ-MSE)'}; "
        f"{len(out)} QRS-origin cells after merge (elite={n_elite_keep})",
        flush=True,
    )
    return out


def append_disagreement_channel(
    selected: list[UniqueCellRecord],
    unique_cells: list[UniqueCellRecord],
    qrs_records: list[LatticeQRSRecord],
    selling_records: list[LatticeQRSRecord],
    hall_number: int,
    *,
    n_max: int = 12,
    angle_mae_min: float = SELLING_DISAGREE_ANGLE_MAE_DEG,
    allowed_flows: set[int] | None = None,
    target_volume: float | None = None,
    density_ratio_factor: float | None = None,
) -> list[UniqueCellRecord]:
    """Add QRS+Selling unique cells for draws with the largest QRS–Selling angle MAE.

    Unlike ``append_disagreeing_selling_cells``, this does **not** require the
    QRS draw to already be selected. Cap ``n_max`` pairs so ACSALA cannot explode.
    Selling reconstructions outside the density-implied volume window are skipped.
    """
    if n_max <= 0:
        return list(selected)
    qrs_by_flow = {rec.flow_idx: rec for rec in qrs_records}
    sell_by_flow = {rec.flow_idx: rec for rec in selling_records}

    def _match(flow_idx: int, source: str) -> UniqueCellRecord | None:
        for unique in unique_cells:
            sources = _unique_cell_sources(unique)
            for src_flow, src_name in zip(unique.source_flow_indices, sources):
                if int(src_flow) == int(flow_idx) and src_name == source:
                    return unique
        return None

    ranked: list[tuple[float, int]] = []
    for flow_idx, qrs in qrs_by_flow.items():
        sell = sell_by_flow.get(flow_idx)
        if sell is None:
            continue
        if allowed_flows is not None and int(flow_idx) not in allowed_flows:
            continue
        mae = _cellpar_angle_mae(qrs.cellpar, sell.cellpar, hall_number)
        qrs_cell = _match(flow_idx, "qrs")
        sell_cell = _match(flow_idx, "selling")
        distinct = (
            qrs_cell is not None
            and sell_cell is not None
            and _cell_uid(qrs_cell) != _cell_uid(sell_cell)
        )
        if not distinct and (not np.isfinite(mae) or mae < angle_mae_min):
            continue
        score = float(mae) if np.isfinite(mae) else 0.0
        if distinct:
            score = max(score, float(angle_mae_min))
        ranked.append((score, int(flow_idx)))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    ranked = ranked[: int(n_max)]

    out = list(selected)
    have = {_cell_uid(cell) for cell in out}
    added_flows: list[int] = []
    skipped_density = 0
    for mae, flow_idx in ranked:
        added_this = False
        for source in ("qrs", "selling"):
            cell = _match(flow_idx, source)
            if cell is None:
                continue
            uid = _cell_uid(cell)
            if uid in have:
                continue
            if source == "selling" and not cellpar_in_predicted_volume_range(
                cell.cellpar,
                target_volume,
                density_ratio_factor=density_ratio_factor,
            ):
                skipped_density += 1
                continue
            out.append(cell)
            have.add(uid)
            added_this = True
        if added_this:
            added_flows.append(flow_idx)
    if added_flows:
        print(
            f"  disagreement channel: +{len(added_flows)} draws "
            f"(angle MAE ≥ {angle_mae_min:g}°, cap={n_max}); flows={added_flows}",
            flush=True,
        )
    if skipped_density:
        print(
            f"  skipped {skipped_density} disagreement Selling cells "
            "outside density volume range",
            flush=True,
        )
    return out


def select_conf_unique_cells(
    unique_cells: list[UniqueCellRecord],
    qrs_records: list[LatticeQRSRecord],
    selling_records: list[LatticeQRSRecord],
    max_cells: int,
    hall_number: int,
    *,
    n_elite: int = 6,
    all_selling: np.ndarray | None = None,
    n_clusters: int = 12,
    n_disagree: int = 12,
    target_volume: float | None = None,
    density_ratio_factor: float | None = None,
) -> list[UniqueCellRecord]:
    """Originelite QRS selection, then Selling k-centers, then disagreement extras."""
    qrs_unique = qrs_origin_unique_cells(unique_cells)
    selected = select_diverse_unique_cells(
        qrs_unique,
        qrs_records,
        max_cells,
        hall_number=hall_number,
        n_elite=n_elite,
        all_selling=all_selling,
    )
    pool = set(lowest_lambda_mse_draw_indices(qrs_records, max(32, n_clusters)))
    if n_clusters > 0 and all_selling is not None:
        selected = merge_selling_cluster_representatives(
            selected,
            unique_cells,
            all_selling,
            n_clusters=n_clusters,
            max_cells=max_cells,
            n_elite=n_elite,
            qrs_records=qrs_records,
            n_pool=max(32, n_clusters),
        )
    selected = append_disagreeing_selling_cells(
        selected,
        unique_cells,
        qrs_records,
        selling_records,
        hall_number,
        target_volume=target_volume,
        density_ratio_factor=density_ratio_factor,
    )
    selected = append_disagreement_channel(
        selected,
        unique_cells,
        qrs_records,
        selling_records,
        hall_number,
        n_max=n_disagree,
        allowed_flows=pool if n_disagree > 0 else None,
        target_volume=target_volume,
        density_ratio_factor=density_ratio_factor,
    )
    return selected


def select_multichannel_unique_cells(
    unique_cells: list[UniqueCellRecord],
    qrs_records: list[LatticeQRSRecord],
    selling_records: list[LatticeQRSRecord],
    max_cells: int,
    hall_number: int,
    *,
    target_rho: float | None = None,
    target_volume: float | None = None,
    lambda_quota: int = 6,
    qrs_loss_quota: int = 6,
    density_quota: int = 4,
    disagreement_quota: int = 4,
    qrs_origin_only: bool = False,
    density_ratio_factor: float | None = None,
    axis_alternate_quota: int = 0,
) -> tuple[list[UniqueCellRecord], dict[int, str]]:
    """Select fixed, target-free channels followed by shape-space k-centers.

    The API intentionally has no reference-cell or match-result input. A cell is
    assigned to the first channel that selects it; unfilled channel capacity is
    recovered by the final diversity channel.

    ``axis_alternate_quota`` > 0 adds a ``unique_axis_alternate`` channel that
    takes relabeled monoclinic cells (source ``AXIS_ALTERNATE_SOURCE``; see
    ``lattice_records_from_unique_axis_alternates``) ranked by their parent's
    λ-consistency and the CSD prior of the new ``b`` rank. Alternates never
    enter the λ, QRS-loss, density, or disagreement channels, and their shape
    features coincide with their parent's, so the k-centers channel does not
    pick them while the parent is selected.
    """
    from cellnet.lattice_invariants import successive_minima
    from cellnet.packing import cell_volume

    max_cells = max(int(max_cells), 0)
    if max_cells == 0:
        return [], {}

    qrs_origin_pool = [cell for cell in unique_cells if unique_cell_is_qrs_origin(cell)]
    qrs_pool = (
        [cell for cell in qrs_origin_pool if not unique_cell_is_axis_alternate(cell)]
        if qrs_origin_only
        else qrs_origin_unique_cells(unique_cells)
    )
    qrs_cells = sorted(qrs_pool, key=_cell_uid)
    # Pure unique-axis alternates stay eligible for their own channel and for
    # the shape-diversity fill even when the selection is QRS-origin only.
    eligible_cells = (
        sorted(qrs_origin_pool, key=_cell_uid) if qrs_origin_only else list(unique_cells)
    )
    qrs_by_flow = {
        int(record.flow_idx): record
        for record in qrs_records
        if _record_source(record) not in ("selling", AXIS_ALTERNATE_SOURCE)
    }
    sell_by_flow = {int(record.flow_idx): record for record in selling_records}
    selected: list[UniqueCellRecord] = []
    provenance: dict[int, str] = {}
    selected_ids: set[int] = set()

    def _take_ranked(
        ranked: list[UniqueCellRecord],
        quota: int,
        channel: str,
    ) -> None:
        n_added = 0
        for cell in ranked:
            if len(selected) >= max_cells or n_added >= max(int(quota), 0):
                break
            uid = _cell_uid(cell)
            if uid in selected_ids:
                continue
            selected.append(cell)
            selected_ids.add(uid)
            provenance[uid] = channel
            n_added += 1

    def _origins(cell: UniqueCellRecord) -> list[LatticeQRSRecord]:
        return [
            qrs_by_flow[flow_idx]
            for flow_idx in sorted(set(int(i) for i in cell.source_flow_indices))
            if flow_idx in qrs_by_flow
        ]

    def _lambda_key(cell: UniqueCellRecord) -> tuple[float, float, int]:
        scores = [
            float(record.lambda_mse) + float(record.lambda_recip_mse)
            for record in _origins(cell)
            if np.isfinite(record.lambda_mse)
            and np.isfinite(record.lambda_recip_mse)
        ]
        score = min(scores, default=float("inf"))
        loss = min(
            (float(record.qrs_loss) for record in _origins(cell)),
            default=float("inf"),
        )
        return score, loss, _cell_uid(cell)

    lambda_ranked = [cell for cell in qrs_cells if np.isfinite(_lambda_key(cell)[0])]
    lambda_ranked.sort(key=_lambda_key)
    _take_ranked(lambda_ranked, lambda_quota, "lambda_consistency")

    def _qrs_loss_key(cell: UniqueCellRecord) -> tuple[float, float, int]:
        losses = [
            float(record.qrs_loss)
            for record in _origins(cell)
            if np.isfinite(record.qrs_loss)
        ]
        return min(losses, default=float("inf")), _lambda_key(cell)[0], _cell_uid(cell)

    loss_ranked = [cell for cell in qrs_cells if np.isfinite(_qrs_loss_key(cell)[0])]
    loss_ranked.sort(key=_qrs_loss_key)
    _take_ranked(loss_ranked, qrs_loss_quota, "qrs_loss")

    def _density_key(cell: UniqueCellRecord) -> tuple[float, float, int]:
        terms: list[float] = []
        if target_rho is not None and np.isfinite(target_rho) and target_rho > 0:
            density_errors = [
                abs(np.log(float(record.density) / float(target_rho)))
                for record in _origins(cell)
                if np.isfinite(record.density) and record.density > 0
            ]
            if density_errors:
                terms.append(min(density_errors))
        if target_volume is not None and np.isfinite(target_volume) and target_volume > 0:
            try:
                volume = float(cell_volume(cell.cellpar))
            except Exception:
                volume = float("nan")
            if np.isfinite(volume) and volume > 0:
                terms.append(abs(np.log(volume / float(target_volume))))
        score = float(sum(terms)) if terms else float("inf")
        return score, _lambda_key(cell)[0], _cell_uid(cell)

    density_ranked = [cell for cell in qrs_cells if np.isfinite(_density_key(cell)[0])]
    density_ranked.sort(key=_density_key)
    _take_ranked(density_ranked, density_quota, "density_volume")

    disagreement_scores: dict[int, float] = {}
    for flow_idx, qrs_record in qrs_by_flow.items():
        selling_record = sell_by_flow.get(flow_idx)
        if selling_record is None:
            continue
        score = _cellpar_angle_mae(qrs_record.cellpar, selling_record.cellpar, hall_number)
        if not np.isfinite(score):
            continue
        for cell in eligible_cells:
            if flow_idx not in cell.source_flow_indices:
                continue
            if unique_cell_is_axis_alternate(cell):
                # Relabelings inherit the parent's draw; the parent carries the
                # disagreement, the alternates have their own channel.
                continue
            if unique_cell_is_sell_only(cell) and not cellpar_in_predicted_volume_range(
                cell.cellpar,
                target_volume,
                density_ratio_factor=density_ratio_factor,
            ):
                continue
            uid = _cell_uid(cell)
            disagreement_scores[uid] = max(disagreement_scores.get(uid, -float("inf")), score)
    disagreement_ranked = [
        cell for cell in sorted(eligible_cells, key=_cell_uid)
        if _cell_uid(cell) in disagreement_scores
    ]
    disagreement_ranked.sort(
        key=lambda cell: (-disagreement_scores[_cell_uid(cell)], _cell_uid(cell))
    )
    _take_ranked(disagreement_ranked, disagreement_quota, "qrs_selling_disagreement")

    if int(axis_alternate_quota) > 0 and crystal_system_from_hall(hall_number) == "monoclinic":

        def _axis_alternate_key(cell: UniqueCellRecord) -> tuple[float, float, int]:
            parent_score = min(
                (_lambda_consistency_score(record) for record in _origins(cell)),
                default=float("inf"),
            )
            prior = MONOCLINIC_UNIQUE_AXIS_RANK_PRIOR[monoclinic_unique_axis_rank(cell.cellpar)]
            return parent_score, -prior, _cell_uid(cell)

        alternate_ranked = [
            cell
            for cell in eligible_cells
            if unique_cell_is_axis_alternate(cell)
            and np.isfinite(_axis_alternate_key(cell)[0])
        ]
        alternate_ranked.sort(key=_axis_alternate_key)
        _take_ranked(alternate_ranked, axis_alternate_quota, "unique_axis_alternate")

    diversity_pool = sorted(eligible_cells, key=_cell_uid)
    features: dict[int, np.ndarray] = {}
    for cell in diversity_pool:
        if unique_cell_is_sell_only(cell) and not cellpar_in_predicted_volume_range(
            cell.cellpar,
            target_volume,
            density_ratio_factor=density_ratio_factor,
        ):
            continue
        try:
            lam = successive_minima(cell.cellpar)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
        log_lam = np.log(np.clip(lam, 1e-12, None))
        angles = np.asarray(cell.cellpar[3:6], dtype=np.float64) / 180.0
        feature = np.concatenate(
            ([log_lam[1] - log_lam[0], log_lam[2] - log_lam[0]], angles)
        )
        if np.all(np.isfinite(feature)):
            features[_cell_uid(cell)] = feature

    if features and len(selected) < max_cells:
        feature_ids = sorted(features)
        matrix = np.stack([features[uid] for uid in feature_ids])
        scale = np.std(matrix, axis=0)
        scale[scale < 1e-6] = 1.0
        mean = np.mean(matrix, axis=0)
        normalized = {uid: (features[uid] - mean) / scale for uid in feature_ids}
        candidates = [
            cell for cell in diversity_pool
            if _cell_uid(cell) in normalized and _cell_uid(cell) not in selected_ids
        ]
        while candidates and len(selected) < max_cells:
            if selected_ids & normalized.keys():
                def _distance_key(cell: UniqueCellRecord) -> tuple[float, int]:
                    uid = _cell_uid(cell)
                    distance = min(
                        float(np.linalg.norm(normalized[uid] - normalized[other]))
                        for other in selected_ids
                        if other in normalized
                    )
                    return -distance, uid
            else:
                def _distance_key(cell: UniqueCellRecord) -> tuple[float, int]:
                    uid = _cell_uid(cell)
                    return float(np.linalg.norm(normalized[uid])), uid

            best = min(candidates, key=_distance_key)
            uid = _cell_uid(best)
            selected.append(best)
            selected_ids.add(uid)
            provenance[uid] = "shape_diversity"
            candidates.remove(best)

    # Invalid shape features should not make the requested fixed budget shrink.
    _take_ranked(
        [cell for cell in diversity_pool if _cell_uid(cell) not in selected_ids],
        max_cells - len(selected),
        "deterministic_fallback",
    )
    return selected, provenance


def _scaled_selling_channel_quotas(quota: int) -> tuple[int, int, int, int]:
    """Scale the 8/8/4/4 channel allocation with deterministic largest remainders."""
    quota = max(int(quota), 0)
    weights = np.asarray([8, 8, 4, 4], dtype=np.float64) / 24.0
    raw = weights * quota
    counts = np.floor(raw).astype(int)
    remainder = quota - int(counts.sum())
    order = sorted(range(4), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[:remainder]:
        counts[i] += 1
    return tuple(int(value) for value in counts)


def select_target_free_quota_unique_cells(
    unique_cells: list[UniqueCellRecord],
    qrs_records: list[LatticeQRSRecord],
    selling_records: list[LatticeQRSRecord],
    n_select: int,
    hall_number: int,
    *,
    selling_quota: int | None = None,
    target_rho: float | None = None,
    target_volume: float | None = None,
    density_ratio_factor: float | None = None,
    lambda_quota: int = 6,
    qrs_loss_quota: int = 6,
    density_quota: int = 4,
    disagreement_quota: int = 4,
    axis_alternate_quota: int = 0,
) -> tuple[list[UniqueCellRecord], dict[int, str]]:
    """Select separate QRS and Selling budgets without reference-cell information."""
    from cellnet.lattice_invariants import successive_minima

    n_select = max(int(n_select), 0)
    if selling_quota is None:
        selling_quota = int(round(n_select / 3.0))
    selling_quota = min(max(int(selling_quota), 0), n_select)
    qrs_quota = n_select - selling_quota

    qrs_selected, provenance = select_multichannel_unique_cells(
        unique_cells,
        qrs_records,
        selling_records,
        qrs_quota,
        hall_number,
        target_rho=target_rho,
        target_volume=target_volume,
        lambda_quota=lambda_quota,
        qrs_loss_quota=qrs_loss_quota,
        density_quota=density_quota,
        disagreement_quota=disagreement_quota,
        qrs_origin_only=True,
        density_ratio_factor=density_ratio_factor,
        axis_alternate_quota=axis_alternate_quota,
    )

    selling_cells = [
        cell
        for cell in sorted(unique_cells, key=_cell_uid)
        if unique_cell_is_sell_only(cell)
        and cellpar_in_predicted_volume_range(
            cell.cellpar,
            target_volume,
            density_ratio_factor=density_ratio_factor,
        )
    ]
    qrs_by_flow = {
        int(record.flow_idx): record
        for record in qrs_records
        if _record_source(record) != "selling"
    }
    sell_by_flow = {int(record.flow_idx): record for record in selling_records}
    selected_selling: list[UniqueCellRecord] = []
    selected_ids: set[int] = set()

    def _take(
        ranked: list[UniqueCellRecord],
        quota: int,
        channel: str,
    ) -> None:
        added = 0
        for cell in ranked:
            if len(selected_selling) >= selling_quota or added >= quota:
                break
            uid = _cell_uid(cell)
            if uid in selected_ids:
                continue
            selected_selling.append(cell)
            selected_ids.add(uid)
            provenance[uid] = channel
            added += 1

    disagreement_scores: dict[int, float] = {}
    for cell in selling_cells:
        scores = []
        for flow_idx in sorted(set(int(i) for i in cell.source_flow_indices)):
            qrs = qrs_by_flow.get(flow_idx)
            selling = sell_by_flow.get(flow_idx)
            if qrs is not None and selling is not None:
                score = _cellpar_angle_mae(qrs.cellpar, selling.cellpar, hall_number)
                if np.isfinite(score):
                    scores.append(float(score))
        disagreement_scores[_cell_uid(cell)] = max(scores, default=-float("inf"))
    disagreement_ranked = sorted(
        selling_cells,
        key=lambda cell: (-disagreement_scores[_cell_uid(cell)], _cell_uid(cell)),
    )

    disagree_n, shape_n, lambda_n, fallback_n = _scaled_selling_channel_quotas(
        selling_quota
    )
    _take(
        [
            cell
            for cell in disagreement_ranked
            if np.isfinite(disagreement_scores[_cell_uid(cell)])
        ],
        disagree_n,
        "selling_angle_disagreement",
    )

    features: dict[int, np.ndarray] = {}
    for cell in selling_cells:
        if _cell_uid(cell) in selected_ids:
            continue
        try:
            lam = successive_minima(cell.cellpar)
            log_lam = np.log(np.clip(lam, 1e-12, None))
            feature = np.concatenate(
                (
                    [log_lam[1] - log_lam[0], log_lam[2] - log_lam[0]],
                    np.asarray(cell.cellpar[3:6], dtype=np.float64) / 180.0,
                )
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
        if np.all(np.isfinite(feature)):
            features[_cell_uid(cell)] = feature
    if features and shape_n > 0:
        ids = sorted(features)
        matrix = np.stack([features[uid] for uid in ids])
        scale = np.std(matrix, axis=0)
        scale[scale < 1e-6] = 1.0
        normalized = {
            uid: (features[uid] - np.mean(matrix, axis=0)) / scale for uid in ids
        }
        candidates = [
            cell
            for cell in selling_cells
            if _cell_uid(cell) in normalized and _cell_uid(cell) not in selected_ids
        ]
        ranked_shape: list[UniqueCellRecord] = []
        anchors = set(selected_ids) & set(normalized)
        while candidates and len(ranked_shape) < shape_n:
            if anchors:
                best = min(
                    candidates,
                    key=lambda cell: (
                        -min(
                            float(
                                np.linalg.norm(
                                    normalized[_cell_uid(cell)] - normalized[anchor]
                                )
                            )
                            for anchor in anchors
                        ),
                        _cell_uid(cell),
                    ),
                )
            else:
                best = min(
                    candidates,
                    key=lambda cell: (
                        -float(np.linalg.norm(normalized[_cell_uid(cell)])),
                        _cell_uid(cell),
                    ),
                )
            ranked_shape.append(best)
            anchors.add(_cell_uid(best))
            candidates.remove(best)
        _take(ranked_shape, shape_n, "selling_shape_diversity")

    def _parent_lambda_key(cell: UniqueCellRecord) -> tuple[float, int]:
        scores = [
            float(qrs_by_flow[idx].lambda_mse)
            + float(qrs_by_flow[idx].lambda_recip_mse)
            for idx in sorted(set(int(i) for i in cell.source_flow_indices))
            if idx in qrs_by_flow
            and np.isfinite(qrs_by_flow[idx].lambda_mse)
            and np.isfinite(qrs_by_flow[idx].lambda_recip_mse)
        ]
        return min(scores, default=float("inf")), _cell_uid(cell)

    lambda_ranked = sorted(
        [
            cell
            for cell in selling_cells
            if _cell_uid(cell) not in selected_ids
            and np.isfinite(_parent_lambda_key(cell)[0])
        ],
        key=_parent_lambda_key,
    )
    _take(lambda_ranked, lambda_n, "selling_parent_lambda_consistency")
    _take(
        [cell for cell in selling_cells if _cell_uid(cell) not in selected_ids],
        fallback_n + max(selling_quota - disagree_n - shape_n - lambda_n - fallback_n, 0),
        "selling_deterministic_fallback",
    )
    # Recover unused channel capacity deterministically while retaining its own provenance.
    _take(
        [cell for cell in selling_cells if _cell_uid(cell) not in selected_ids],
        selling_quota - len(selected_selling),
        "selling_deterministic_fallback",
    )
    deficit = n_select - len(qrs_selected) - len(selected_selling)
    if deficit > 0:
        selling_provenance = {
            _cell_uid(cell): provenance[_cell_uid(cell)]
            for cell in selected_selling
        }
        qrs_selected, qrs_provenance = select_multichannel_unique_cells(
            unique_cells,
            qrs_records,
            selling_records,
            qrs_quota + deficit,
            hall_number,
            target_rho=target_rho,
            target_volume=target_volume,
            lambda_quota=lambda_quota,
            qrs_loss_quota=qrs_loss_quota,
            density_quota=density_quota,
            disagreement_quota=disagreement_quota,
            qrs_origin_only=True,
            density_ratio_factor=density_ratio_factor,
        )
        provenance = dict(qrs_provenance)
        provenance.update(selling_provenance)
    return qrs_selected + selected_selling, provenance


def select_diverse_unique_cells(
    unique_cells: list[UniqueCellRecord],
    lattice_records: list[LatticeQRSRecord],
    max_cells: int,
    *,
    true_cellpar: np.ndarray | None = None,
    hall_number: int | None = None,
    reference_weight: float = 0.0,
    n_elite: int = 6,
    all_selling: np.ndarray | None = None,
) -> list[UniqueCellRecord]:
    """
    Select a diverse QRS-origin subset for conf QRS without the ground-truth cell.

    Elite slots (first ``n_elite``) use only QRS-origin cells, at most one per
    flow draw, ranked by:
      * lowest flow-to-cell λ MSE
      * lowest angle MAE vs the same draw's Selling reconstruction

    Remaining slots maximize diversity in successive-minima ratio space among
    QRS-origin cells. Selling reconstructions are not part of this pool;
    add them afterward with ``append_disagreeing_selling_cells``.
    ``true_cellpar`` is ignored here.
    """
    del true_cellpar, reference_weight
    unique_cells = qrs_origin_unique_cells(unique_cells)
    if max_cells <= 0:
        return []
    if len(unique_cells) <= max_cells:
        return list(unique_cells)

    from cellnet.lattice_invariants import successive_minima

    features: list[np.ndarray] = []
    losses: list[float] = []
    lam_mses: list[float] = []
    sell_angs: list[float] = []
    supports: list[float] = []
    valid_cells: list[UniqueCellRecord] = []
    use_selling_agree = all_selling is not None and hall_number is not None
    for cell in unique_cells:
        try:
            lam = successive_minima(cell.cellpar)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
        log_lam = np.log(np.clip(lam, 1e-12, None))
        features.append(
            np.array(
                [
                    log_lam.mean(),
                    log_lam[1] - log_lam[0],
                    log_lam[2] - log_lam[0],
                ],
                dtype=np.float64,
            )
        )
        origin = _origin_records_for_unique_cell(cell, lattice_records)
        losses.append(min(r.qrs_loss for r in origin) if origin else float("inf"))
        lam_mses.append(min(r.lambda_mse for r in origin) if origin else float("inf"))
        if use_selling_agree:
            sell_angs.append(
                _selling_angle_mae(
                    cell.cellpar,
                    cell.source_flow_indices,
                    all_selling,
                    hall_number,
                )
            )
        supports.append(float(len(cell.source_flow_indices)))
        valid_cells.append(cell)

    if not valid_cells:
        return list(unique_cells[:max_cells])

    x = np.stack(features)
    scale = np.std(x, axis=0)
    scale[scale < 1e-6] = 1.0
    x = (x - np.mean(x, axis=0)) / scale

    loss_arr = np.asarray(losses, dtype=np.float64)
    lam_arr = np.asarray(lam_mses, dtype=np.float64)
    loss_order = np.argsort(np.argsort(loss_arr))
    quality = 1.0 - loss_order / max(len(valid_cells) - 1, 1)
    support = np.log1p(np.asarray(supports, dtype=np.float64))
    support /= max(float(support.max()), 1e-12)

    n_keep = min(max(int(n_elite), 0), max_cells, len(valid_cells))
    # Leave at least one diversity slot when elite would consume the whole budget.
    if max_cells > 1 and n_keep >= max_cells:
        n_keep = max_cells - 1
    n_lam = n_keep if not use_selling_agree else (n_keep + 1) // 2
    n_agree = n_keep - n_lam
    used_flows: set[int] = set()

    def _take_ranked(order: np.ndarray, n_take: int, start: list[int]) -> list[int]:
        elite = list(start)
        for idx in order:
            idx = int(idx)
            if idx in elite:
                continue
            flows = set(valid_cells[idx].source_flow_indices)
            if flows & used_flows:
                continue
            elite.append(idx)
            used_flows.update(flows)
            if len(elite) >= n_take:
                break
        return elite

    elite = _take_ranked(np.lexsort((loss_arr, lam_arr)), n_lam, [])
    elite_mode = "lambda-mse"
    if n_agree:
        ang_arr = np.asarray(sell_angs, dtype=np.float64)
        elite = _take_ranked(np.lexsort((lam_arr, ang_arr)), n_lam + n_agree, elite)
        elite_mode = "lambda-mse+selling-agree"
    selected = list(dict.fromkeys(int(i) for i in elite))
    elite_ids = [getattr(valid_cells[i], "dedup_idx") for i in selected]
    elite_flows = [valid_cells[i].source_flow_indices for i in selected]
    print(
        f"  elite ({elite_mode}, n={len(selected)}): unique={elite_ids} flows={elite_flows}",
        flush=True,
    )
    remaining = set(range(len(valid_cells))) - set(selected)
    while remaining and len(selected) < max_cells:
        best_idx = None
        best_score = -float("inf")
        for idx in remaining:
            min_distance = min(float(np.linalg.norm(x[idx] - x[j])) for j in selected)
            score = min_distance + 0.20 * float(quality[idx]) + 0.10 * float(support[idx])
            if score > best_score:
                best_idx = idx
                best_score = score
        assert best_idx is not None
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [valid_cells[idx] for idx in selected]


def _import_qrs_conf_helpers():
    from cellnet import qrs_conf

    return qrs_conf


@dataclass
class DbCrystalInfo:
    csd_code: str
    smiles: str
    hall_number: int
    zprime: float
    cellpar: np.ndarray
    space_group_number: int
    db_path: str


def _pyxtal_db_paths(extra: str | Path | None = None) -> list[Path]:
    import pyxtal

    paths: list[Path] = []
    if extra is not None:
        paths.append(Path(extra))
    paths.extend(
        [
            ROOT / "datasets" / "test.db",
            Path(pyxtal.__file__).resolve().parent / "database" / "test.db",
        ]
    )
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def load_crystal_from_db(
    db_path: str | Path, csd_code: str, *, keep_special: bool = False
) -> DbCrystalInfo:
    """Load SMILES, symmetry, Z′, and cell parameters from a PyXtal ASE database.

    By default a molecule on a special position is moved to a subgroup where it sits on a
    general position (e.g. Fdd2 Z′ = 0.5 -> A1n1 Z′ = 1). With ``keep_special`` the
    crystal's own group and site are kept, so Z′ can be fractional (0.5, 0.25, ...).
    """
    from pyxtal.db import database

    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"PyXtal database not found: {db_path}")

    db = database(str(db_path))
    if csd_code not in db.get_all_codes():
        raise ValueError(f"CSD code not found in {db_path}: {csd_code}")

    row = db.get_row(code=csd_code)
    xtal = db.get_pyxtal(code=csd_code)
    if xtal.has_special_site() and not keep_special:
        xtal = xtal.to_subgroup()

    zprime_vals = xtal.get_zprime()
    if isinstance(zprime_vals, (list, tuple, np.ndarray)):
        zprime = float(zprime_vals[0]) if len(zprime_vals) == 1 else float(row.Zprime)
    else:
        zprime = float(row.Zprime)

    return DbCrystalInfo(
        csd_code=csd_code,
        smiles=str(row.mol_smi).strip(),
        hall_number=int(xtal.group.hall_number),
        zprime=zprime,
        cellpar=np.array(xtal.lattice.get_para(degree=True), dtype=np.float64),
        space_group_number=int(xtal.group.number),
        db_path=str(db_path.resolve()),
    )


def _load_pyxtal_from_db(
    csd_code: str, db_path: str | Path | None = None, *, keep_special: bool = False
):
    from pyxtal.db import database

    for path in _pyxtal_db_paths(db_path):
        try:
            db = database(str(path))
            if csd_code not in db.get_all_codes():
                continue
            xtal = db.get_pyxtal(code=csd_code)
            if xtal.has_special_site() and not keep_special:
                xtal = xtal.to_subgroup()
            return xtal
        except Exception:
            continue
    return None


def _site_needs_inversion(wps) -> bool:
    """True if any of these Wyckoff sites has an inversion centre in its site symmetry."""
    for wp in wps or []:
        for op in wp.get_site_symm_wo_translation():
            if np.allclose(op.rotation_matrix, -np.eye(3)):
                return True
    return False


def _centrosymmetric_conformers(smi: str, wps, *, n_seeds: int = 10, n_embed: int = 30,
                                max_keep: int = 30, e_window: float = 20.0, tol: float = 0.5, seeds=None):
    """Build conformers with an exact inversion centre (point group Ci or higher).

    ETKDG + MMFF rarely lands exactly on a centrosymmetric conformer (HMX: none in 67, the
    nearest 0.97 Å RMS away, although β-HMX sits on an inversion centre). Here every
    fixed-point-free involution of the molecular graph (an atom pairing i <-> p(i)) is
    tried as the inversion: each embedded conformer is projected onto x_i = -x_p(i)
    (average of the conformer and its inverted copy), then MMFF-minimised; MMFF is
    invariant under the pairing, so the minimisation keeps the inversion centre. Kept only if
    the stereochemistry still matches the SMILES (an enantiopure chiral molecule never
    passes; a meso molecule does), the MMFF energy is within ``e_window`` kcal/mol of the
    lowest, and the conformer fits ``wps``. Uses the SMILES alone.

    ``seeds``: further starting conformers (Cartesian coordinates in RDKit's AddHs atom order),
    projected the same way. Seeding with the general-position pool carries its coverage over to
    the inversion site (YOKBIK: only the general pool held the all-trans octyl chains).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from pyxtal.molecule import pyxtal_molecule

    heavy_mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(heavy_mol)  # the heavy atoms keep their indices; the H atoms are appended
    n, nh = mol.GetNumAtoms(), heavy_mol.GetNumAtoms()
    ref = Chem.MolToSmiles(heavy_mol)
    ident = np.arange(n)
    # Involutions of the heavy-atom graph, each extended to the H atoms (an atom's H go to its partner's H;
    # other H pairings within one heavy pairing give the same geometry after minimisation). Matching with
    # the H atoms included enumerates every H permutation: YOKBIK's two octyl chains give ~1.2 M
    # automorphisms, and the first 20,000 matches were all H shuffles with the heavy atoms fixed, so no
    # involution was found (also SITJUC, six methyl groups).
    invols = []
    for match in heavy_mol.GetSubstructMatches(heavy_mol, uniquify=False, useChirality=False, maxMatches=20000):
        q = np.asarray(match)
        if not (np.all(q[q] == ident[:nh]) and np.all(q != ident[:nh])):
            continue
        p = ident.copy()
        p[:nh] = q
        for i in range(nh):
            hi = sorted(a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors() if a.GetAtomicNum() == 1)
            hj = sorted(a.GetIdx() for a in mol.GetAtomWithIdx(int(q[i])).GetNeighbors() if a.GetAtomicNum() == 1)
            if len(hi) != len(hj):
                break
            p[hi] = hj
        else:
            if np.all(p[p] == ident) and np.all(p != ident):
                invols.append(p)
    if not invols:
        return []
    m0 = pyxtal_molecule(smi + ".smi", fix=True)
    cands = []

    def project(work, props, x0):
        x0 = x0 - x0.mean(0)
        for p in invols:
            xs = 0.5 * (x0 - x0[p])
            if np.abs(xs - x0).max() > 2.0:  # too far from this pairing to be worth relaxing
                continue
            trial = Chem.Mol(work)
            trial.RemoveAllConformers()
            conf = Chem.Conformer(n)
            for i in range(n):
                conf.SetAtomPosition(i, xs[i].tolist())
            trial.AddConformer(conf, assignId=True)
            ff = AllChem.MMFFGetMoleculeForceField(trial, props)
            if ff is None:
                continue
            ff.Minimize(maxIts=2000)
            x1 = trial.GetConformer().GetPositions()
            x1 = x1 - x1.mean(0)
            if np.abs(x1 + x1[p]).max() > 0.05:
                continue
            x1 = 0.5 * (x1 - x1[p])
            for i in range(n):
                trial.GetConformer().SetAtomPosition(i, x1[i].tolist())
            Chem.AssignStereochemistryFrom3D(trial)
            if Chem.MolToSmiles(Chem.RemoveHs(trial)) != ref:
                continue
            cands.append((ff.CalcEnergy(), trial))

    for seed in range(n_seeds):
        work = Chem.Mol(mol)
        ps = AllChem.ETKDGv3()
        ps.randomSeed = 1000 + seed
        cids = list(AllChem.EmbedMultipleConfs(work, n_embed, ps))
        if not cids:
            continue
        AllChem.MMFFOptimizeMoleculeConfs(work)
        props = AllChem.MMFFGetMoleculeProperties(work)
        for cid in cids:
            project(work, props, work.GetConformer(cid).GetPositions())
    if seeds is not None and len(seeds):
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is not None:
            for xyz in seeds:
                xyz = np.asarray(xyz, float)
                if xyz.shape == (n, 3):
                    project(mol, props, xyz)
    if not cands:
        return []
    cands.sort(key=lambda t: t[0])
    e_min = cands[0][0]
    out = []
    for e, trial in cands:
        if e > e_min + e_window or len(out) >= max_keep:
            break
        m = m0.copy()
        xyz = m.align(trial.GetConformer())
        m.reset_positions(xyz)
        try:
            m.get_symmetry(symmetrize=True)
        except Exception:
            continue
        m.energy = e
        if not m.get_orientations_in_wps(wps)[1]:
            continue
        if any(ref_m.get_rmsd2(xyz, ref_m.mol.cart_coords)[0] < tol for ref_m in out):
            continue
        out.append(m)
    return out


def _pool_augment_enabled() -> bool:
    """CELLNET_POOL_AUGMENT=1: add rotamer variants (_rotamer_variants) to every conformer pool and seed the
    centrosymmetric conformers of an inversion site with the general-position pool. Default off."""
    return os.environ.get("CELLNET_POOL_AUGMENT", "0").strip().lower() in ("1", "on", "true", "yes")


_ROTATABLE = "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]"


def _rotor_classes(heavy):
    """Rotatable torsions of a heavy-atom RDKit molecule, grouped by graph symmetry.

    Returns {class key: (kind, [(a, b, c, d), ...])}. The end atoms a and d are the highest-ranked
    neighbours, so symmetry-equivalent torsions are defined alike. kind: "ar-ar" (biaryl; relaxation
    flattens these, so they are not varied), "sp3-sp3" (alkyl), "other" (a conjugated aryl-X bond, an
    aryl-S/O/CH2 bond, ...)."""
    from rdkit import Chem

    rank = list(Chem.CanonicalRankAtoms(heavy, breakTies=False))
    sp3 = Chem.rdchem.HybridizationType.SP3

    def end(x, other):
        nb = [n.GetIdx() for n in heavy.GetAtomWithIdx(x).GetNeighbors() if n.GetIdx() != other]
        return max(nb, key=lambda i: (rank[i], -i))

    classes = {}
    for b, c in heavy.GetSubstructMatches(Chem.MolFromSmarts(_ROTATABLE)):
        ab, ac = heavy.GetAtomWithIdx(b), heavy.GetAtomWithIdx(c)
        if ab.GetIsAromatic() and ac.GetIsAromatic():
            kind = "ar-ar"
        elif ab.GetHybridization() == sp3 and ac.GetHybridization() == sp3:
            kind = "sp3-sp3"
        else:
            kind = "other"
        if rank[b] > rank[c]:
            b, c = c, b
        key = (kind, rank[b], rank[c])
        classes.setdefault(key, (kind, []))[1].append((end(b, c), b, c, end(c, b)))
    return classes


def _rotamer_variants(smi: str, pool, wps, *, max_base: int = 6, max_new: int = 96, e_window: float = 15.0,
                      dup_deg: float = 20.0):
    """Conformers that set one class of symmetry-equivalent rotatable torsions of a pool conformer to a
    canonical value, plus one fully extended conformer (every alkyl torsion trans) per base conformer.

    ETKDG + MMFF in vacuum and PyXtal's 90-degree torsion grid miss crystal rotamers: an aryl-S-CH3 group
    turned 90-130 degrees from every pool conformer (FIQSEG, JUFRIO), an aryl-NO2/NH/C=O twist 33-51 degrees
    off (QAXMEH53, XAFPAY, XAFPAY03), and fully extended alkyl chains (YOKBIK). Values: alkyl torsions 60,
    180, 300; every other non-biaryl torsion a 30-degree grid. Equivalent torsions get the same value, or
    alternating +/- values (an inversion centre maps a torsion to its negative). Each variant is
    MMFF-minimised with those torsions held, kept within ``e_window`` kcal/mol of the lowest base energy,
    and dropped if every varied-class torsion is within ``dup_deg`` of a conformer already kept. Bases: the
    first ``max_base`` // 2 pool conformers and the most extended ones. Returns pyxtal_molecule objects that
    fit ``wps``, lowest energy first, at most ``max_new``."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms
    from pyxtal.molecule import pyxtal_molecule

    if not pool:
        return []
    heavy = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(heavy)
    n = mol.GetNumAtoms()
    classes = {k: v for k, v in _rotor_classes(heavy).items() if v[0] != "ar-ar"}
    if not classes:
        return []
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        return []
    quads = [q for _, qs in classes.values() for q in qs]

    def with_coords(xyz):
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        conf = Chem.Conformer(n)
        for i, p in enumerate(xyz):
            conf.SetAtomPosition(i, [float(v) for v in p])
        m.AddConformer(conf, assignId=True)
        return m

    def energy(m):
        ff = AllChem.MMFFGetMoleculeForceField(m, props)
        return ff.CalcEnergy() if ff is not None else float("inf")

    def tors(m):
        conf = m.GetConformer()
        return np.array([rdMolTransforms.GetDihedralDeg(conf, *q) for q in quads])

    def held(m, settings):
        """Minimise with these (quad, value) torsions held; None if MMFF cannot set it up."""
        ff = AllChem.MMFFGetMoleculeForceField(m, props)
        if ff is None:
            return None
        for (a, b, c, d), v in settings:
            ff.MMFFAddTorsionConstraint(a, b, c, d, False, v, v, 1000.0)
        ff.Minimize(maxIts=500)
        return m

    good = [m for m in pool if np.asarray(m.mol.cart_coords).shape == (n, 3)]
    if not good:
        return []
    extent = [float(np.linalg.norm(np.asarray(m.mol.cart_coords) - np.asarray(m.mol.cart_coords).mean(0), axis=1).max())
              for m in good]
    order = list(range(min(max_base // 2, len(good))))
    order += [i for i in np.argsort(extent)[::-1] if i not in order][: max_base - len(order)]
    bases = [with_coords(good[i].mol.cart_coords) for i in order]
    e_min = min(energy(b) for b in bases)

    def circ(x):
        return np.abs((x + 180.0) % 360.0 - 180.0)

    seen = [tors(with_coords(m.mol.cart_coords)) for m in good]
    cands = []
    for base in bases:
        jobs = []
        chain = [q for kind, qs in classes.values() if kind == "sp3-sp3" for q in qs]
        if chain:
            jobs.append([(q, 180.0) for q in chain])
        for kind, qs in classes.values():
            grid = (60.0, 180.0, 300.0) if kind == "sp3-sp3" else tuple(range(0, 360, 30))
            for v in grid:
                jobs.append([(q, float(v)) for q in qs])
                if len(qs) > 1:
                    jobs.append([(q, float(v if k % 2 == 0 else -v)) for k, q in enumerate(qs)])
        for settings in jobs:
            m = Chem.Mol(base)
            conf = m.GetConformer()
            try:
                for (a, b, c, d), v in settings:
                    rdMolTransforms.SetDihedralDeg(conf, a, b, c, d, v)
            except Exception:  # noqa: BLE001  (a torsion that cannot be set, e.g. a strained bond)
                continue
            if held(m, settings) is None:
                continue
            e = energy(m)
            if not e <= e_min + e_window:
                continue
            t = tors(m)
            if any(circ(t - s).max() < dup_deg for s in seen):
                continue
            seen.append(t)
            cands.append((e, m))
    cands.sort(key=lambda x: x[0])
    m0 = pyxtal_molecule(smi + ".smi", fix=True)
    out = []
    for e, m in cands:
        if len(out) >= max_new:
            break
        pm = m0.copy()
        xyz = pm.align(m.GetConformer())
        pm.reset_positions(xyz)
        try:
            pm.get_symmetry(symmetrize=True)
        except Exception:  # noqa: BLE001
            try:
                pm.get_symmetry(symmetrize=False)
            except Exception:  # noqa: BLE001
                pass
        pm.energy = e
        if pm.get_orientations_in_wps(wps)[1]:
            out.append(pm)
    return out


def _pregen_component_pool(smi: str, wps, *, n_iter: int = 20, n_conf: int = 200):
    """Mirror qrs_conf.pregen_component_pool without version-specific kwargs.

    For a site with an inversion centre the pool also gets conformers built with an exact
    inversion centre (_centrosymmetric_conformers), which ETKDG alone often misses. With
    CELLNET_POOL_AUGMENT=1 the pool also gets rotamer variants (_rotamer_variants), and the
    inversion-centre conformers are also built from the general-position pool."""
    pool, kind = _pregen_component_pool_base(smi, wps, n_iter=n_iter, n_conf=n_conf)
    augment = _pool_augment_enabled() and smi not in _single_smiles()
    if augment and pool:
        try:
            rot = _rotamer_variants(smi.strip(), list(pool), wps)
        except Exception as exc:  # keep the ETKDG pool
            print(f"  rotamer variants failed ({exc})", flush=True)
            rot = []
        if rot:
            pool = list(pool) + rot
            kind = f"{kind}+rot{len(rot)}"
    if _site_needs_inversion(wps) and smi not in _single_smiles():
        seeds = None
        if augment:
            # seed the inversion-site pool with the (augmented) general-position pool
            from pyxtal.symmetry import Group

            gp = [Group(1, use_hall=True)[0]]
            try:
                gen, _ = _pregen_component_pool_base(smi, gp, n_iter=n_iter, n_conf=n_conf)
                gen = list(gen or [])
                gen += _rotamer_variants(smi.strip(), gen, gp)
                seeds = [m.mol.cart_coords for m in gen]
            except Exception as exc:  # keep the unseeded build
                print(f"  general-pool seeds failed ({exc})", flush=True)
        try:
            extra = _centrosymmetric_conformers(smi.strip(), wps, seeds=seeds)
        except Exception as exc:  # keep the ETKDG pool
            print(f"  centrosymmetric conformer build failed ({exc})", flush=True)
            extra = []
        if extra:
            pool = list(pool or []) + extra
            kind = f"{kind}+ci{len(extra)}"
    pool, n_bad = _drop_broken_conformers(pool)
    if n_bad:
        kind = f"{kind}-broken{n_bad}"
        print(f"  dropped {n_bad} broken conformers (atoms on top of each other)", flush=True)
    return pool, kind


def _drop_broken_conformers(pool, factor: float = 1.2):
    """Drop conformers with atoms on top of each other. PyXtal's torsion-grid extras (generate_molecules) set
    torsions on a 90-degree grid without a clash check: for OSEWEQ 40 of 132 conformers had H atoms 0.93 A
    apart; they cannot be relaxed (CHARMM stops) and only waste samples. A conformer is kept when its
    distance-based bonds (d < factor x the covalent-radius sum) are the bonds most of the pool has and no two
    unbonded atoms are closer than half their van der Waals radii summed; all members of a pool share one atom
    order. PyXtal now rejects such extras itself (pyxtal/molecule.py _is_intact, patched 2026-11-28); this is the
    second line of defence."""
    if not pool or len(pool) < 2:
        return pool, 0
    from collections import Counter

    from ase.data import covalent_radii
    from pymatgen.core import Element

    def bonds(m):
        X = np.asarray(m.mol.cart_coords, float)
        r = np.array([covalent_radii[Element(str(e)).Z] for e in m.mol.species])
        d = np.linalg.norm(X[:, None] - X[None], axis=-1)
        i, j = np.where(np.triu(d < factor * (r[:, None] + r[None]), 1))
        return frozenset(zip(i.tolist(), j.tolist()))

    try:
        sets = [bonds(m) for m in pool]
    except Exception as exc:  # unexpected molecule object: keep the pool as it is
        print(f"  broken-conformer check skipped ({exc})", flush=True)
        return pool, 0
    ref = Counter(sets).most_common(1)[0][0]
    from ase.data import vdw_radii

    def clash_free(m, bset):
        # no two unbonded atoms closer than half their van der Waals radii summed (H-H 0.93 A is
        # not a "bond" by the covalent test, so overlap is checked on its own)
        X = np.asarray(m.mol.cart_coords, float)
        v = np.nan_to_num(vdw_radii[[Element(str(e)).Z for e in m.mol.species]], nan=2.0)
        lim = 0.5 * (v[:, None] + v[None])
        np.fill_diagonal(lim, 0.0)
        for i, j in bset:
            lim[i, j] = lim[j, i] = 0.0
        return not (np.linalg.norm(X[:, None] - X[None], axis=-1) < lim).any()

    kept = [m for m, b in zip(pool, sets) if b == ref and clash_free(m, b)]
    return kept, len(pool) - len(kept)


def _single_smiles():
    from pyxtal.constants import single_smiles

    return single_smiles


def _pregen_component_pool_base(smi: str, wps, *, n_iter: int = 20, n_conf: int = 200):
    from pyxtal.constants import single_smiles
    from pyxtal.molecule import generate_molecules, pyxtal_molecule

    if smi in single_smiles:
        m0 = pyxtal_molecule(smi + ".smi", fix=True)
        _, valid = m0.get_orientations_in_wps(wps)
        if not valid:
            return None, "single-species"
        return [m0], "single-species"

    m0 = pyxtal_molecule(smi + ".smi", fix=True)
    if not m0.torsionlist:
        _, valid = m0.get_orientations_in_wps(wps)
        if not valid:
            return None, "rigid"
        return [m0], "rigid"

    # CELLNET_CHARGE_RULE: "atom" (PyXtal's rule: any atom with a formal charge makes the molecule "charged",
    # so every nitro compound, N+/O- with net charge 0, gets raw torsion extras without MMFF refinement) or
    # "net" (charged only if the net formal charge is nonzero; nitro compounds then follow the neutral rules).
    rule = os.environ.get("CELLNET_CHARGE_RULE", "atom").strip().lower()
    import pyxtal.molecule as _pm

    orig = _pm._is_charged_smiles
    if rule == "net":
        _pm._is_charged_smiles = _net_charged_smiles
    try:
        pool = generate_molecules(
            smi,
            wps=wps,
            N_iter=n_iter,
            N_conf=n_conf,
            tol=0.5,
        )
    finally:
        _pm._is_charged_smiles = orig
    return pool, "flexible" + ("+netq" if rule == "net" else "")


def _net_charged_smiles(smile: str) -> bool:
    """True only if the molecule's net formal charge is nonzero (nitro N+/O- pairs do not count)."""
    try:
        from rdkit import Chem

        m = Chem.MolFromSmiles(smile)
        if m is not None:
            return sum(a.GetFormalCharge() for a in m.GetAtoms()) != 0
    except Exception:
        pass
    from pyxtal.molecule import _is_charged_smiles

    return _is_charged_smiles(smile)


def _component_pool_cache_key(smi: str, wps) -> tuple:
    """Build a stable key for a molecule and its required Wyckoff positions."""
    return (
        smi,
        tuple(
            (
                getattr(wp, "hall_number", None),
                getattr(wp, "index", None),
                getattr(wp, "letter", None),
                getattr(wp, "multiplicity", None),
            )
            for wp in wps
        ),
    )


def _get_component_pool(smi: str, wps, qrs_conf, cache: dict | None = None):
    """Generate/filter a conformer pool once and return isolated copies on reuse."""
    key = _component_pool_cache_key(smi, wps)
    if cache is not None and key in cache:
        print(f"Reusing cached conformer pool ({len(cache[key])} conformers)", flush=True)
        return copy.deepcopy(cache[key]), "cached"

    started = perf_counter()
    pool, pool_kind = _pregen_component_pool(smi, wps)
    if pool is None or len(pool) == 0:
        return pool, pool_kind
    pool = qrs_conf.filter_similar_molecules(pool, rmsd_tol=0.5)
    if cache is not None:
        cache[key] = copy.deepcopy(pool)
    print(
        f"Generated conformer pool ({len(pool)} conformers) in "
        f"{(perf_counter() - started) / 60.0:.1f} min",
        flush=True,
    )
    return pool, pool_kind


def _forcefield_cache_key(smiles: str, ff_style: str = "openff") -> tuple[str, str]:
    """Force-field atom typing depends on chemistry/style, not the lattice cell."""
    return smiles.strip(), ff_style


def _get_cached_forcefield_info(
    cache: dict | None,
    smiles: str,
    ff_style: str = "openff",
):
    if cache is None:
        return None
    entry = cache.get(_forcefield_cache_key(smiles, ff_style))
    if isinstance(entry, dict) and entry.get("_cellnet_forcefield_bundle"):
        info = entry["atom_info"]
    else:
        info = entry
    return copy.deepcopy(info) if info is not None else None


def _materialize_cached_forcefield_files(
    cache: dict | None,
    smiles: str,
    calc_dir: str | Path,
    ff_style: str = "openff",
) -> None:
    """Restore CHARMM topology/parameter files skipped by cached QRS setup."""
    if cache is None:
        return
    entry = cache.get(_forcefield_cache_key(smiles, ff_style))
    if not (
        isinstance(entry, dict)
        and entry.get("_cellnet_forcefield_bundle")
        and entry.get("calc_files")
    ):
        return
    calc_dir = Path(calc_dir)
    calc_dir.mkdir(parents=True, exist_ok=True)
    for name, contents in entry["calc_files"].items():
        (calc_dir / name).write_bytes(contents)


def _store_forcefield_info(
    cache: dict | None,
    smiles: str,
    info,
    calc_dir: str | Path | None = None,
    ff_style: str = "openff",
) -> None:
    if cache is not None and info is not None:
        calc_files: dict[str, bytes] = {}
        if calc_dir is not None:
            calc_path = Path(calc_dir)
            for name in ("pyxtal.rtf", "pyxtal.prm"):
                path = calc_path / name
                if path.is_file():
                    calc_files[name] = path.read_bytes()
        cache[_forcefield_cache_key(smiles, ff_style)] = {
            "_cellnet_forcefield_bundle": True,
            "atom_info": copy.deepcopy(info),
            "calc_files": calc_files,
        }


def _mirror_molecule(m):
    """Exact mirror image (x -> -x) of a pyxtal_molecule conformer, same atom order."""
    m2 = m.copy()
    m2.reset_positions(-np.asarray(m.mol.cart_coords))
    try:
        m2.get_symmetry(symmetrize=False)
    except Exception:
        pass
    return m2


def _cluster_conformers(pool, per_cluster: int = 12) -> list[list]:
    """Split a conformer pool into groups of similar conformers (farthest-point leaders,
    each conformer to its nearest leader, heavy-atom-aligned RMSD), largest first."""
    n = len(pool)
    k = max(1, int(np.ceil(n / per_cluster)))
    if k == 1:
        return [list(pool)]
    xyz = [np.asarray(m.mol.cart_coords) for m in pool]

    def rms(i, j):
        return float(pool[i].get_rmsd2(xyz[j], xyz[i])[0])

    energies = [getattr(m, "energy", 0.0) or 0.0 for m in pool]
    leaders = [int(np.argmin(energies))]
    dmin = np.array([rms(leaders[0], j) for j in range(n)])
    while len(leaders) < k:
        nxt = int(np.argmax(dmin))
        leaders.append(nxt)
        dmin = np.minimum(dmin, [rms(nxt, j) for j in range(n)])
    groups = [[] for _ in leaders]
    for j in range(n):
        groups[int(np.argmin([rms(li, j) for li in leaders]))].append(pool[j])
    out = []
    for g in groups:
        # keep every cluster small: copy 1 x copy 2 combinations grow as size^2
        out.extend(_cluster_conformers(g, per_cluster) if len(g) > 2 * per_cluster and len(g) < n else [g])
    return sorted((g for g in out if g), key=len, reverse=True)


def split_components(smiles: str) -> tuple[list[str], list[int]]:
    """Formula-unit SMILES -> distinct components (first-appearance order) and their counts.
    'HMX.CL20.CL20' -> (['HMX', 'CL20'], [1, 2]). A single molecule gives ([smi], [1])."""
    comps, counts = [], []
    for part in (p.strip() for p in str(smiles).split(".")):
        if not part:
            continue
        if part in comps:
            counts[comps.index(part)] += 1
        else:
            comps.append(part)
            counts.append(1)
    return comps, counts


def parse_component_wyckoff(wyckoff: str) -> list[list[str]]:
    """Cocrystal site specification, one ';'-separated group per component (same order as
    split_components): '4e;2a' -> [['4e'], ['2a']]; '4e,4e;1a' -> [['4e', '4e'], ['1a']]."""
    return [parse_wyckoff_labels(part) for part in str(wyckoff).split(";")]


def _build_multicomponent_template(smiles, hall_number, lattice, cellpar, system, wyckoff, site_species, seed):
    """Random packing for a cocrystal: each component on its own listed Wyckoff sites."""
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice
    from pyxtal.molecule import pyxtal_molecule
    from pyxtal.symmetry import Group

    comps, _ = split_components(smiles)
    per = parse_component_wyckoff(wyckoff)
    if len(per) != len(comps):
        raise ValueError(f"--wyckoff {wyckoff!r} has {len(per)} site groups for {len(comps)} components")
    grp = Group(hall_number, use_hall=True)
    num = [sum(grp.get_wyckoff_position(lab).multiplicity for lab in labs) for labs in per]
    species = [
        (site_species[i] if site_species and site_species[i] is not None
         else pyxtal_molecule(c + ".smi", fix=True))
        for i, c in enumerate(comps)
    ]
    a, b, c, alpha, beta, gamma = cellpar
    roomy = Lattice.from_para(a * 1.6, b * 1.6, c * 1.6, alpha, beta, gamma, ltype=system, force_symmetry=True)
    xtal = pyxtal(molecular=True)
    xtal.from_random(dim=3, group=hall_number, species=species, numIons=num, sites=per,
                     lattice=roomy, use_hall=True, seed=seed, max_count=30)
    xtal.lattice = lattice
    return xtal


def parse_wyckoff_labels(wyckoff: str) -> list[str]:
    """'8a' -> ['8a']; '2b,2c' -> ['2b', '2c'] (one molecule on each listed site)."""
    labels = [w.strip() for w in str(wyckoff).split(",") if w.strip()]
    if not labels:
        raise ValueError(f"empty Wyckoff specification {wyckoff!r}")
    return labels


def build_pyxtal_template(
    smiles: str,
    hall_number: int,
    zprime: float,
    cellpar: np.ndarray,
    seed: int = 0,
    *,
    csd_code: str | None = None,
    db_path: str | Path | None = None,
    keep_special: bool = False,
    wyckoff: str | None = None,
    site_species=None,
):
    """PyXtal template that fixes the group, Wyckoff sites and lattice for the conf QRS.

    ``keep_special`` keeps a molecule on a special position instead of moving it to a
    subgroup. ``wyckoff`` (random-packing path only, e.g. "8a") puts every molecule on
    that site; ``site_species`` is then a pyxtal_molecule whose symmetry fits the site.
    """
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice
    from pyxtal.molecule import pyxtal_molecule

    a, b, c, alpha, beta, gamma = cellpar
    system = crystal_system_from_hall(hall_number)
    lattice = Lattice.from_para(
        a,
        b,
        c,
        alpha,
        beta,
        gamma,
        ltype=system,
        force_symmetry=True,
    )

    if csd_code:
        ref = _load_pyxtal_from_db(csd_code, db_path=db_path, keep_special=keep_special)
        if ref is not None and ref.group.hall_number != hall_number:
            # Run asked for another setting of the same group (--hall), e.g. A 1 n 1 -> C 1 c 1.
            ref.optimize_lattice(standard=True)
            if ref.group.hall_number != hall_number:
                raise ValueError(
                    f"CSD template {csd_code!r} is in Hall {ref.group.hall_number}, "
                    f"run requested Hall {hall_number}"
                )
        if ref is not None:
            ref.lattice = lattice
            if ref.has_special_site() and not keep_special:
                ref = ref.to_subgroup()
            return ref
        # A random packing is a different experiment from a CSD template
        # (different conformer, different Wyckoff assignment); never do it quietly.
        print(
            f"  Warning: CSD template {csd_code!r} not found in any PyXtal database; "
            "falling back to a random packing for the conf-QRS template",
            flush=True,
        )

    if (wyckoff and ";" in str(wyckoff)) or len(split_components(smiles)[0]) > 1:
        if not wyckoff:
            raise ValueError("a cocrystal run needs --wyckoff with one site group per component, e.g. '4e;4e'")
        return _build_multicomponent_template(smiles, hall_number, lattice, cellpar, system, wyckoff,
                                              site_species, seed)
    z_mols = int(round(zprime_to_Z(zprime, hall_number)))
    mol = site_species if site_species is not None else pyxtal_molecule(smiles.strip() + ".smi", fix=True)
    sites = None
    if wyckoff:
        from pyxtal.symmetry import Group

        grp = Group(hall_number, use_hall=True)
        labels = parse_wyckoff_labels(wyckoff)
        if len(labels) == 1:
            mult = grp.get_wyckoff_position(labels[0]).multiplicity
            if z_mols % mult:
                raise ValueError(
                    f"Z = {z_mols} (Z′ {zprime:g}) is not a multiple of site {wyckoff} "
                    f"(multiplicity {mult}) in Hall {hall_number}"
                )
            sites = [labels * (z_mols // mult)]
        else:
            # Several different sites, one molecule on each, e.g. "2b,2c" in P2_1/c: two
            # half-molecules on two different inversion centres (Z′ = 1 in total).
            mults = [grp.get_wyckoff_position(lab).multiplicity for lab in labels]
            if sum(mults) != z_mols:
                raise ValueError(
                    f"sites {wyckoff} hold {sum(mults)} molecules per cell, but Z′ {zprime:g} "
                    f"in Hall {hall_number} needs Z = {z_mols}"
                )
            sites = [labels]
    elif float(zprime).is_integer() and zprime >= 1:
        # Whole molecules on the general position, Z′ copies (otherwise PyXtal may pick
        # special sites and the run would silently end up in a subgroup).
        from pyxtal.symmetry import Group

        gp = Group(hall_number, use_hall=True)[0]
        sites = [[gp.get_label()] * int(zprime)]
    # The template only fixes the Wyckoff sites; the search receives the real cell through
    # template.lattice. Random placement at a realistic density often fails PyXtal's attempt
    # limit, so place the molecules in an enlarged cell (edges x1.6) and then swap in the
    # real lattice, as the CSD-template path does (ref.lattice = lattice).
    roomy = Lattice.from_para(a * 1.6, b * 1.6, c * 1.6, alpha, beta, gamma, ltype=system, force_symmetry=True)
    xtal = pyxtal(molecular=True)
    xtal.from_random(
        dim=3,
        group=hall_number,
        species=[mol],
        numIons=[z_mols],
        sites=sites,
        lattice=roomy,
        use_hall=True,
        seed=seed,
        max_count=30,
    )
    xtal.lattice = lattice
    if xtal.has_special_site() and not keep_special:
        xtal = xtal.to_subgroup()
    return xtal


class BoxGiveUp(BaseException):
    """Raised in the main thread when a box stops producing structures (see BoxWatchdog).
    A BaseException, so PyXtal's ``except Exception`` handlers cannot swallow it."""


_WATCHDOG = None  # the BoxWatchdog guarding the box that is running in this process


def _sigusr1_box_give_up(signum, frame):
    w = _WATCHDOG
    if w is not None and w.active and w.reason:
        raise BoxGiveUp(w.reason)


def count_box_structures(workdir: Path) -> int:
    """Structures PyXtal has written to the box's ``*all.cif`` files (the header has no data_ line)."""
    n = 0
    for f in Path(workdir).glob("*all.cif"):
        try:
            data = f.read_bytes()
        except OSError:
            continue
        n += data.count(b"\ndata_") + data.startswith(b"data_")
    return n


class BoxWatchdog:
    """Give up on one box when it stops producing structures.

    PyXtal has no limit of its own here:
    - QRS searches a too-small box's whole grid (~1e17 points) for a valid candidate.
    - DFS waits on a worker whose batch timeout was swallowed.
    Either way one box blocks a task until the Slurm limit kills it.

    A thread polls the box's CIF. When no structure has appeared ``first_min`` minutes after
    the start, or no new structure for ``stall_min`` minutes, it sends SIGUSR1 to this
    process every 10 s. The handler raises BoxGiveUp in the main thread, and resending makes
    sure a bare ``except:`` inside PyXtal cannot keep it.

    Structures already written stay in the CIF, so EM/rematch.py still sees them.
    Without the main thread (signals need it), or with both limits off, it does nothing.
    """

    def __init__(self, workdir: Path, first_min: float | None, stall_min: float | None,
                 poll_s: float = 60.0, resend_s: float = 10.0):
        self.workdir = Path(workdir)
        self.first_min = float(first_min) if first_min else 0.0
        self.stall_min = float(stall_min) if stall_min else 0.0
        self.poll_s, self.resend_s = float(poll_s), float(resend_s)
        self.active = False
        self.reason: str | None = None
        self._stop = None
        self._thread = None

    def __enter__(self):
        import signal
        import threading

        global _WATCHDOG
        if not (self.first_min or self.stall_min) or threading.current_thread() is not threading.main_thread():
            return self
        if signal.getsignal(signal.SIGUSR1) is not _sigusr1_box_give_up:
            signal.signal(signal.SIGUSR1, _sigusr1_box_give_up)  # stays installed; inert when idle
        self._stop = threading.Event()
        self.active = True
        _WATCHDOG = self
        self._thread = threading.Thread(target=self._watch, name="box-watchdog", daemon=True)
        self._thread.start()
        return self

    def _watch(self):
        import os
        import signal
        import time

        t0 = time.time()
        last_n = count_box_structures(self.workdir)  # 0 for a fresh box
        last_change = t0
        while not self._stop.wait(self.poll_s):
            n = count_box_structures(self.workdir)
            now = time.time()
            if n > last_n:
                last_n, last_change = n, now
            if last_n == 0 and self.first_min and now - t0 > 60.0 * self.first_min:
                self.reason = f"no structure after {self.first_min:g} min"
            elif last_n > 0 and self.stall_min and now - last_change > 60.0 * self.stall_min:
                self.reason = f"no new structure for {self.stall_min:g} min ({last_n} written)"
            if self.reason:
                print(f"    box watchdog: {self.reason}; giving up on this box", flush=True)
                while not self._stop.is_set():
                    os.kill(os.getpid(), signal.SIGUSR1)
                    self._stop.wait(self.resend_s)
                return

    def __exit__(self, exc_type, exc, tb):
        global _WATCHDOG
        if self._stop is None:
            return False
        for _ in range(1000):
            try:  # a resent signal may land here; retry until the handler is inert
                self.active = False
                break
            except BoxGiveUp:
                continue
        self._stop.set()
        self._thread.join(timeout=30)
        if _WATCHDOG is self:
            _WATCHDOG = None
        return False


def stop_box_workers(exc: BaseException | None = None) -> None:
    """Terminate the worker processes a box left behind. PyXtal never closes its spawn Pool
    (it relies on garbage collection), and a hung worker would keep a CPU busy into the next
    box. The pools are found in the frames of ``exc``'s traceback; any other multiprocessing
    children of this process are terminated too (boxes run one at a time, so all belong to
    the box)."""
    import multiprocessing.pool as mpp

    tb = exc.__traceback__ if exc is not None else None
    while tb is not None:
        for v in list(tb.tb_frame.f_locals.values()):
            try:
                if isinstance(v, mpp.Pool):
                    v.terminate()
                elif isinstance(v, ProcessPoolExecutor):
                    v.shutdown(wait=False, cancel_futures=True)
            except Exception:  # noqa: BLE001
                pass
        tb = tb.tb_next
    children = mp.active_children()
    for p in children:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    for p in children:
        p.join(10)
        if p.is_alive():
            p.kill()
            p.join(5)


def run_conf_qrs_one(
    dedup_idx: int,
    smiles: str,
    hall_number: int,
    zprime: float,
    cellpar: np.ndarray,
    workdir: Path,
    *,
    csd_code: str | None = None,
    db_path: str | Path | None = None,
    ref_pmg=None,
    ngen: int = 100,
    npop: int = 48,
    nproc: int = 1,
    seed: int = 0,
    restart: int = 1,
    selection_channel: str | None = None,
    component_pool_cache: dict | None = None,
    forcefield_info_cache: dict | None = None,
    min_matches: int = 3,
    relax_lattice: bool = False,
    check_stable: bool = True,
    enable_reference_matching: bool = True,
    keep_special: bool = False,
    wyckoff: str | None = None,
    z2_pairing: str | None = None,
    pair_box: int = 0,
    first_timeout_min: float | None = 300.0,
    stall_timeout_min: float | None = 300.0,
    save_frozen: bool = False,
) -> ConfQRSRecord:
    """One conformational search (PyXtal QRS, or DFS for special sites) in one box.

    ``save_frozen`` (QRS with ``relax_lattice``): PyXtal also writes each trial's fixed-lattice
    minimum, the first coordinates-only CHARMM call of its relaxation, to QRS-frozen-openffall.cif
    under the trial's own label, so no separate frozen-lattice sweep is needed. Needs a PyXtal
    with QRS(save_frozen=...).

    ``first_timeout_min`` / ``stall_timeout_min``: give up on the box when it has written no
    structure that long after the start, or no new one for that long (BoxWatchdog; None or 0
    turns a limit off). A box that gives up returns a record whose ``error`` starts with
    "gave up:". Structures it already wrote stay in its CIF.
    """
    qrs_conf = _import_qrs_conf_helpers()
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pyxtal.optimize import QRS

    set_random_seed(seed)
    workdir.mkdir(parents=True, exist_ok=True)
    site_species = None
    comps, _ = split_components(smiles)
    multi = len(comps) > 1 or bool(wyckoff and ";" in str(wyckoff))
    if multi:
        # Cocrystal: each component goes on its own sites; a component on special sites
        # needs a conformer that already has that site symmetry.
        from pyxtal.symmetry import Group

        if not wyckoff:
            raise ValueError("a cocrystal run needs --wyckoff with one site group per component, e.g. '4e;4e'")
        grp = Group(hall_number, use_hall=True)
        site_species = []
        for comp, labs in zip(comps, parse_component_wyckoff(wyckoff)):
            wps = [grp.get_wyckoff_position(lab) for lab in labs]
            special = [w for w in wps if w.multiplicity < len(grp[0])]
            if not special:
                site_species.append(None)
                continue
            symms = {w.get_site_symmetry_object().name for w in special}
            if len(special) != len(wps) or len(symms) > 1:
                raise ValueError(f"component {comp}: sites {labs} mix site symmetries {sorted(symms)} / general")
            pool, _ = _get_component_pool(comp, [special[0]], qrs_conf, component_pool_cache)
            if not pool:
                raise RuntimeError(f"No conformer of {comp} fits site {labs[0]} in Hall {hall_number}")
            site_species.append(pool[0])
    elif wyckoff and not csd_code:
        # The random packing needs a conformer that already has the site symmetry.
        from pyxtal.symmetry import Group

        grp = Group(hall_number, use_hall=True)
        site_wps = [grp.get_wyckoff_position(lab) for lab in parse_wyckoff_labels(wyckoff)]
        symms = {wp.get_site_symmetry_object().name for wp in site_wps}
        if len(symms) > 1:
            # One molecule species is placed on every listed site, so they must share the
            # site symmetry (e.g. all inversion centres).
            raise ValueError(f"sites {wyckoff} have different site symmetries {sorted(symms)}")
        site_wp = site_wps[0]
        site_pool, _ = _get_component_pool(
            smiles.strip(), [site_wp], qrs_conf, component_pool_cache
        )
        if not site_pool:
            raise RuntimeError(
                f"No conformer of {smiles.strip()} fits site {wyckoff} "
                f"(site symmetry {site_wp.site_symm}) in Hall {hall_number}"
            )
        site_species = site_pool[0]
    # Z′ = 2 conformer pairing. PyXtal's QRS puts the same conformer on every site of one
    # molecule type, so with one type the two copies are always identical (same
    # handedness). OSEWEQ needs a (+,+) and a (-,-) propeller. Here the copies become two
    # molecule types with the same SMILES: copy 1 takes one cluster of similar conformers,
    # copy 2 the same cluster ("twin": different conformers, same family) or its exact
    # mirror images ("mirror"). The cluster cycles with pair_box so all are covered.
    pair_pools = None
    if (z2_pairing in ("mirror", "twin") and not multi and not wyckoff and not csd_code
            and abs(float(zprime) - 2.0) < 1e-6):
        from pyxtal.symmetry import Group

        grp = Group(hall_number, use_hall=True)
        gp = grp[0]
        full, _ = _get_component_pool(smiles.strip(), [gp], qrs_conf, component_pool_cache)
        if not full:
            raise RuntimeError(f"No conformer pool for {smiles.strip()}")
        ckey = ("clusters", smiles.strip())
        if component_pool_cache is not None and ckey in component_pool_cache:
            clusters = component_pool_cache[ckey]
        else:
            clusters = _cluster_conformers(full)
            if component_pool_cache is not None:
                component_pool_cache[ckey] = clusters
        k = int(pair_box) % len(clusters)
        pool0 = [m.copy() for m in clusters[k]]
        pool1 = [_mirror_molecule(m) for m in clusters[k]] if z2_pairing == "mirror" else [m.copy() for m in clusters[k]]
        pair_pools = [pool0, pool1]
        print(f"Z′=2 pairing '{z2_pairing}': conformer cluster {k + 1}/{len(clusters)} "
              f"({len(pool0)} conformers) for copy 1, {'mirror images' if z2_pairing == 'mirror' else 'same cluster'} "
              f"for copy 2", flush=True)
        from pyxtal import pyxtal as _pyxtal
        from pyxtal.lattice import Lattice

        a, b, c, alpha, beta, gamma = cellpar
        system = crystal_system_from_hall(hall_number)
        lat = Lattice.from_para(a, b, c, alpha, beta, gamma, ltype=system, force_symmetry=True)
        roomy = Lattice.from_para(a * 1.6, b * 1.6, c * 1.6, alpha, beta, gamma, ltype=system, force_symmetry=True)
        template = _pyxtal(molecular=True)
        template.from_random(dim=3, group=hall_number, species=[pool0[0], pool1[0]],
                             numIons=[len(gp), len(gp)], sites=[[gp.get_label()], [gp.get_label()]],
                             lattice=roomy, use_hall=True, seed=seed, max_count=30)
        template.lattice = lat
    if pair_pools is None:
        template = build_pyxtal_template(
            smiles,
            hall_number,
            zprime,
            cellpar,
            seed=seed,
            csd_code=csd_code,
            db_path=db_path,
            keep_special=keep_special or bool(wyckoff),
            wyckoff=wyckoff,
            site_species=site_species,
        )

    type_wps: list[list] = [[] for _ in range(len(template.numMols))]
    for site in template.mol_sites:
        type_wps[site.type].append(site.wp)

    molecules = []
    smi = smiles.strip()
    for type_idx, wps in enumerate([] if pair_pools is not None else type_wps):
        pool, _pool_kind = _get_component_pool(
            comps[type_idx] if multi else smi, wps, qrs_conf, component_pool_cache
        )
        if pool is None or len(pool) == 0:
            raise RuntimeError(f"No conformer pool for component {type_idx} ({smi})")
        if not pool:
            raise RuntimeError(f"All conformers filtered for component {type_idx}")
        molecules.append(pool)

    if pair_pools is not None:
        molecules = pair_pools
    sites = qrs_conf.build_sites_from_reference(template)

    n_conformers = sum(len(p) for p in molecules)
    # PyXtal's QRS reads composition as the number of sites per molecule type (it loops
    # range(count) over sites). That equals Z′ for general positions, but a molecule on a
    # special position is one site carrying a fraction of a molecule (Fdd2 8a: Z′ = 0.5),
    # so count sites rather than taking int(Z′), which would give 0.
    composition = [len(wps) for wps in type_wps]
    has_special_site = any(
        wp.multiplicity < len(template.group[0]) for wps in type_wps for wp in wps
    )
    # PyXtal's QRS searches general positions only: it discards any candidate on a special
    # site and samples all three rotation angles, which a symmetric site does not allow.
    # Special-site runs therefore use PyXtal's DFS, whose random generator puts the molecule
    # on the site with an allowed orientation (then relaxes it in a subgroup). DFS reads
    # composition as Z′ (molecules per asymmetric unit), e.g. [0.5] for Fdd2 8a.
    dfs_composition = [float(z) for z in template.get_zprime()]
    selected_deltas = qrs_conf.select_delta_angle(molecules, composition)
    soft_clash_buffer, _ = qrs_conf.select_soft_clash_buffer(
        molecules, template.lattice, composition
    )

    matcher = StructureMatcher(ltol=0.3, stol=0.3, angle_tol=5.0)
    param_xml = workdir / "parameters.xml"
    if param_xml.exists():
        param_xml.unlink()

    if multi:
        # PyXtal takes one SMILES per molecule type; the formula-unit multiplicity is in
        # the composition (site counts), not in repeated SMILES.
        smiles = ".".join(comps)
    elif pair_pools is not None:
        smiles = f"{smi}.{smi}"  # two molecule types, same molecule
    qrs_kwargs = {
        "smiles": smiles,
        "workdir": str(workdir),
        "sg": template.group.hall_number,
        "tag": workdir.name,
        "use_hall": True,
        "lattice": template.lattice,
        "composition": composition,
        "molecules": molecules,
        "sites": sites,
        "N_gen": ngen,
        "N_pop": npop,
        "N_cpu": nproc,
        "random_state": seed,
        "cif": "all.cif",
        "skip_mlp": True,
        "verbose": False,
        "delta_length": 1.1,
        "delta_angle": selected_deltas,
        "matcher": matcher,
        "check_stable": check_stable,
    }
    cached_forcefield_info = _get_cached_forcefield_info(
        forcefield_info_cache, smiles
    )
    if cached_forcefield_info is not None:
        qrs_kwargs["info"] = cached_forcefield_info
        _materialize_cached_forcefield_files(
            forcefield_info_cache, smiles, workdir / "calc"
        )
    import inspect

    if has_special_site:
        from pyxtal.optimize import DFS

        optimizer_cls = DFS
        qrs_kwargs["composition"] = dfs_composition
        print(
            f"Special site {sites} (Z′ {dfs_composition}): conformer search with PyXtal DFS",
            flush=True,
        )
    else:
        optimizer_cls = QRS
    supported = set(inspect.signature(optimizer_cls.__init__).parameters) - {"self"}
    optional = {
        "soft_clash_check": True,
        "soft_clash_buffer": soft_clash_buffer,
        "close_grid_cutoff": "0",
        "N_min_matches": min_matches,
        "opt_lat": relax_lattice,
    }
    if save_frozen and relax_lattice and optimizer_cls is QRS:
        if "save_frozen" not in supported:
            raise RuntimeError("--save-frozen needs a PyXtal whose QRS takes save_frozen (this one does not)")
        optional["save_frozen"] = True
    qrs_kwargs.update({k: v for k, v in optional.items() if k in supported})
    setup_started = perf_counter()
    qrs = optimizer_cls(**{k: v for k, v in qrs_kwargs.items() if k in supported})
    if hasattr(qrs, "N_torsion"):
        # PyXtal sizes its torsion buffer (used only by the Gaussian energy bias,
        # base._apply_gaussian) as n_torsions x int(max(Z′, 1)) per molecule type. It
        # writes n_torsions values per molecule record but advances by n_torsions + 1, and
        # DFS relaxes in a subgroup where one site can split into several records (P2_1/n
        # HMX on 2a + DMDNMDA on 4e -> 3 records in P2_1), so the buffer overflows for
        # special sites and cocrystals. Size it for every molecule in the cell (the P1
        # worst case, as the HTOCSP cocrystal scripts do); extra slots stay zero.
        # (The shared PyXtal install is not edited.)
        n_cell_records = sum(wp.multiplicity for wps in type_wps for wp in wps)
        n_tor = max((len(getattr(pool[0], "torsionlist", None) or []) for pool in molecules), default=0)
        qrs.N_torsion = max(int(qrs.N_torsion), n_cell_records * (n_tor + 1))
    setup_time_min = (perf_counter() - setup_started) / 60.0
    if cached_forcefield_info is None:
        _store_forcefield_info(
            forcefield_info_cache,
            smiles,
            qrs.atom_info,
            workdir / "calc",
        )
        setup_kind = "generated"
    else:
        setup_kind = "reused"
    print(
        f"Force-field atom info {setup_kind} in {setup_time_min:.2f} min",
        flush=True,
    )
    if relax_lattice and "opt_lat" not in supported:
        # A supplied lattice makes QRS default to fixed-cell CHARMM runs.
        # Retain compatibility with older PyXtal versions lacking the public
        # opt_lat constructor option.
        qrs.opt_lat = True

    t0 = perf_counter()
    gave_up = None
    try:
        with BoxWatchdog(workdir, first_timeout_min, stall_timeout_min):
            if enable_reference_matching and ref_pmg is not None:
                success_rate = qrs.run(ref_pmg=ref_pmg, max_rmsd=0.3)
            else:
                success_rate = qrs.run(max_rmsd=0.3)
    except BoxGiveUp as exc:
        stop_box_workers(exc)
        gave_up, success_rate = f"gave up: {exc}", None
    except ValueError as exc:
        # PyXtal's gen_summary takes np.min of an empty energy list when every batch of
        # generation 0 timed out, i.e. the box could not be built at all.
        stop_box_workers(exc)
        if "zero-size array" in str(exc) and count_box_structures(workdir) == 0:
            gave_up, success_rate = "gave up: no structure in generation 0 (every batch timed out)", None
        else:
            raise
    except BaseException as exc:
        stop_box_workers(exc)
        raise
    time_min = (perf_counter() - t0) / 60.0
    if gave_up:
        print(f"    {gave_up} ({count_box_structures(workdir)} structures kept, {time_min:.1f} min)", flush=True)

    return ConfQRSRecord(
        dedup_idx=dedup_idx,
        cellpar=cellpar.tolist(),
        success_rate=float(success_rate) if success_rate is not None else None,
        time_min=time_min,
        workdir=str(workdir),
        n_conformers=n_conformers,
        error=gave_up,
        restart=restart,
        seed=seed,
        selection_channel=selection_channel,
        reference_matching_enabled=enable_reference_matching,
        relax_lattice=relax_lattice,
    )


def conf_sweep_had_hit(records: list[ConfQRSRecord]) -> bool:
    """
    True when any conformational-QRS record in a sweep matched the reference.

    A sweep that finishes every selected cell with no match at all triggers the
    frozen-lattice fallback: in the benchmark, QAXMEH53, XAFPAY, XULDUD01 and
    OBEQUJ each completed all 72 lattice-free cells with zero hits. ``success_rate is None`` marks a run
    that raised, and counts as no hit.
    """
    return any(
        record.success_rate is not None and float(record.success_rate) > 0.0
        for record in records
    )


def conf_sweep_all_errored(records: list[ConfQRSRecord]) -> bool:
    """
    True when every record in a non-empty sweep raised instead of finishing.

    A sweep like this says nothing about the lattice: a broken force-field
    install, a missing CHARMM binary or a bad conformer pool fails identically
    with the lattice free or frozen. The adaptive fallback skips it rather than
    spending a second sweep reproducing the same error.
    """
    return bool(records) and all(record.error for record in records)


def summarize_adaptive_sweeps(
    *,
    enabled: bool,
    primary_relax_lattice: bool,
    primary: list[ConfQRSRecord],
    fallback: list[ConfQRSRecord] | None,
    fallback_root: str | None,
    skipped_reason: str | None = None,
) -> dict:
    """
    Machine-readable account of an adaptive-relax run for the pipeline summary.

    ``conf_qrs`` in the summary JSON holds both passes back to back, so a
    consumer that counts any positive success rate would silently credit
    fallback hits as lattice-free coverage.
    This block keeps the two passes countable on their own.
    """

    def _hits(records: list[ConfQRSRecord]) -> int:
        return sum(
            1
            for r in records
            if r.success_rate is not None and float(r.success_rate) > 0.0
        )

    primary_hit = conf_sweep_had_hit(primary)
    block = {
        "enabled": bool(enabled),
        "primary_relax_lattice": bool(primary_relax_lattice),
        "primary_n_runs": len(primary),
        "primary_n_hit": _hits(primary),
        "primary_all_errored": conf_sweep_all_errored(primary),
        "fallback_ran": fallback is not None,
        "fallback_relax_lattice": (not primary_relax_lattice) if fallback is not None else None,
        "fallback_root": fallback_root,
        "fallback_n_runs": len(fallback) if fallback is not None else 0,
        "fallback_n_hit": _hits(fallback) if fallback is not None else 0,
        "fallback_skipped_reason": skipped_reason,
    }
    block["recovered_by_fallback"] = (
        not primary_hit and fallback is not None and conf_sweep_had_hit(fallback)
    )
    return block


def conf_restart_seed(
    base_seed: int,
    dedup_idx: int,
    restart: int,
    seed_stride: int = 100_000,
) -> int:
    """Return a deterministic one-based restart seed (restart 1 uses base_seed + dedup_idx)."""
    if restart < 1:
        raise ValueError("restart must be >= 1")
    if seed_stride < 1:
        raise ValueError("seed_stride must be >= 1")
    return int(base_seed) + int(dedup_idx) + (int(restart) - 1) * int(seed_stride)


def conf_restart_workdir(
    out_dir: str | Path,
    dedup_idx: int,
    restart: int,
    n_restarts: int,
) -> Path:
    """Return collision-free restart paths; a single restart uses conf_qrs_<idx>."""
    if restart < 1 or n_restarts < 1 or restart > n_restarts:
        raise ValueError("restart must be in [1, n_restarts]")
    root = Path(out_dir)
    legacy = root / f"conf_qrs_{int(dedup_idx):03d}"
    if n_restarts == 1:
        return legacy
    return root / f"{legacy.name}_restart_{int(restart):02d}"


def conf_restart_schedule(
    out_dir: str | Path,
    dedup_idx: int,
    n_restarts: int,
    base_seed: int,
    seed_stride: int = 100_000,
) -> list[tuple[int, int, Path]]:
    """Materialize every fixed restart before execution."""
    if n_restarts < 1:
        raise ValueError("n_restarts must be >= 1")
    return [
        (
            restart,
            conf_restart_seed(base_seed, dedup_idx, restart, seed_stride),
            conf_restart_workdir(out_dir, dedup_idx, restart, n_restarts),
        )
        for restart in range(1, int(n_restarts) + 1)
    ]


def save_pipeline_artifacts(
    result: PipelineResult,
    out_dir: Path,
    *,
    flow_seed: int | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = result.tag

    save_flow_batch(
        result.flow,
        flow_npz_path(out_dir, tag, result.flow.k),
        seed=flow_seed,
    )

    lat_path = out_dir / f"{tag}_lattice_qrs.csv"
    with lat_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "flow_idx",
                "lambda1",
                "lambda2",
                "lambda3",
                "a",
                "b",
                "c",
                "alpha",
                "beta",
                "gamma",
                "qrs_loss",
                "density",
                "lambda_mse",
                "lambda_recip_mse",
                "source",
            ]
        )
        for r in result.lattice_qrs:
            cp = r.cellpar
            lam = np.exp(compute_log_successive_minima(cp))
            w.writerow(
                [
                    r.flow_idx,
                    *lam.tolist(),
                    *cp.tolist(),
                    r.qrs_loss,
                    r.density,
                    r.lambda_mse,
                    r.lambda_recip_mse,
                    getattr(r, "source", "qrs"),
                ]
            )

    dedup_path = out_dir / f"{tag}_unique_cells.csv"
    with dedup_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dedup_idx",
                "n_sources",
                "source_flow_indices",
                "sources",
                "a",
                "b",
                "c",
                "alpha",
                "beta",
                "gamma",
            ]
        )
        for u in result.unique_cells:
            cp = u.cellpar
            w.writerow(
                [
                    u.dedup_idx,
                    len(u.source_flow_indices),
                    ";".join(str(i) for i in u.source_flow_indices),
                    ";".join(_unique_cell_sources(u)),
                    *cp.tolist(),
                ]
            )

    conf_path = out_dir / f"{tag}_conf_qrs.csv"
    with conf_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dedup_idx",
                "a",
                "b",
                "c",
                "alpha",
                "beta",
                "gamma",
                "success_rate",
                "time_min",
                "n_conformers",
                "workdir",
                "error",
                "restart",
                "seed",
                "selection_channel",
            ]
        )
        for c in result.conf_qrs:
            cp = c.cellpar
            w.writerow(
                [
                    c.dedup_idx,
                    *cp,
                    c.success_rate if c.success_rate is not None else "",
                    c.time_min,
                    c.n_conformers,
                    c.workdir,
                    c.error or "",
                    getattr(c, "restart", 1),
                    getattr(c, "seed", None) if getattr(c, "seed", None) is not None else "",
                    getattr(c, "selection_channel", None) or "",
                ]
            )

    summary = {
        "tag": result.tag,
        "smiles": result.smiles,
        "hall_number": result.hall_number,
        "zprime": result.zprime,
        "true_cellpar": result.true_cellpar.tolist() if result.true_cellpar is not None else None,
        "k_flow": result.flow.k,
        "n_lattice_qrs": len(result.lattice_qrs),
        "n_unique_cells": len(result.unique_cells),
        "top_lattice_matches": [
            {
                "rank": i + 1,
                "flow_idx": m.flow_idx,
                "length_mape_pct": m.length_mape_pct,
                "mape_a_pct": m.mape_a_pct,
                "mape_b_pct": m.mape_b_pct,
                "mape_c_pct": m.mape_c_pct,
                "angle_mae_deg": m.angle_mae_deg,
                "angle_errs_deg": [
                    None if np.isnan(x) else float(x) for x in m.angle_errs_deg
                ],
                "beta_mae_deg": m.angle_mae_deg,
                "aligned_cellpar": m.aligned_cellpar.tolist(),
                "raw_cellpar": m.raw_cellpar.tolist(),
                "qrs_loss": m.qrs_loss,
            }
            for i, m in enumerate(result.top_lattice_matches)
        ],
        "conf_qrs": [
            {
                "dedup_idx": c.dedup_idx,
                "cellpar": c.cellpar,
                "success_rate": c.success_rate,
                "time_min": c.time_min,
                "workdir": c.workdir,
                "n_conformers": c.n_conformers,
                "error": c.error,
                "restart": getattr(c, "restart", 1),
                "seed": getattr(c, "seed", None),
                "selection_channel": getattr(c, "selection_channel", None),
                "relax_lattice": getattr(c, "relax_lattice", False),
                "reference_matching_enabled": getattr(
                    c, "reference_matching_enabled", True
                ),
            }
            for c in result.conf_qrs
        ],
        "adaptive_relax": result.adaptive_relax,
    }
    (out_dir / f"{tag}_pipeline_summary.json").write_text(json.dumps(summary, indent=2))
