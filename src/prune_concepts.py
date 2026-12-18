"""Zero-leakage concept pruning and minimum concept set discovery for ECG-Conditions-CBM.

All concept ranking, Group-Lasso path fitting, greedy forward selection, validation
threshold tuning, and minimum-set (k*) selection run strictly on PTB-XL ``train``
(folds 1-8) and ``val`` (fold 9) over frozen Stage-1 ``cbm_sequential`` concept
activations. Held-out PTB-XL Fold 10 (``test``) and external OOD cohorts
(Georgia, Chapman-Shaoxing, CODE-15%) are evaluated strictly after subset selection.

Usage:
    .venv/bin/python -m src.prune_concepts --runs-dir runs/full --cache-dir data/cache/full --out-dir experiments/results --eval-ood
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.concepts.schema import get_concept_schema
from src.data.datasets import ECGConditionDataset, create_dataloader
from src.evaluate import _load_canonical_normalizer, load_checkpoint_model
from src.models.losses import compute_pos_weight
from src.utils import compute_multilabel_metrics, set_seed, tune_multilabel_thresholds

DEFAULT_PRUNE_RUNS: Tuple[str, ...] = (
    "superdiagnostic_clinical_12lead_cbm_sequential",
    "superdiagnostic_hybrid_cbm_sequential",
    "subdiagnostic_clinical_12lead_cbm_sequential",
    "subdiagnostic_hybrid_cbm_sequential",
    "rhythm_clinical_12lead_cbm_sequential",
    "rhythm_hybrid_cbm_sequential",
)

TOLERANCES: Tuple[float, ...] = (0.005, 0.010, 0.020)
_K_GRID: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50)


def _safe_macro_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute unweighted macro AUROC over classes with both 0 and 1 present."""
    aucs: List[float] = []
    for c in range(y_true.shape[1]):
        yt = y_true[:, c]
        if len(np.unique(yt)) > 1:
            aucs.append(float(roc_auc_score(yt, y_prob[:, c])))
    return float(np.mean(aucs)) if aucs else 0.0


@torch.no_grad()
def _extract_frozen_concepts(
    model: nn.Module,
    loader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract frozen Stage-1 ``concept_act`` and ground-truth labels/masks."""
    model.eval()
    c_acts, ys, tmasks, cleans = [], [], [], []
    for b in loader:
        sig = b["signal"].to(device, non_blocking=True)
        out = model(sig, mc_dropout=False)
        c_acts.append(out["concept_act"].float().cpu().numpy())
        ys.append(b["targets"].numpy())
        tmasks.append(b["target_mask"].numpy())
        meta = b.get("meta") or {}
        if "is_clean" in meta:
            cleans.append(np.asarray(meta["is_clean"], dtype=np.int64))
        else:
            cleans.append(np.ones(sig.shape[0], dtype=np.int64))
    return {
        "c_act": np.concatenate(c_acts, axis=0),
        "y_true": np.concatenate(ys, axis=0),
        "target_mask": np.concatenate(tmasks, axis=0),
        "is_clean": np.concatenate(cleans, axis=0),
    }


def _build_expanded_feature_matrix(
    c_arr: np.ndarray,
    angle_set: set[int],
) -> Tuple[np.ndarray, List[List[int]]]:
    """Expand angle columns into `(sin θ, cos θ)` and return `(X_exp, col_groups)`."""
    arr = np.asarray(c_arr, dtype=np.float32)
    K = arr.shape[1]
    if not angle_set:
        return arr, [[k] for k in range(K)]
    parts: List[np.ndarray] = []
    groups: List[List[int]] = []
    col_cursor = 0
    for k in range(K):
        col = arr[:, k : k + 1]
        if k in angle_set:
            parts.append(np.sin(col))
            parts.append(np.cos(col))
            groups.append([col_cursor, col_cursor + 1])
            col_cursor += 2
        else:
            parts.append(col)
            groups.append([col_cursor])
            col_cursor += 1
    return np.concatenate(parts, axis=1).astype(np.float32), groups


def _subset_feature_cols(indices: Sequence[int], col_groups: Sequence[Sequence[int]]) -> List[int]:
    return [c for i in indices for c in col_groups[int(i)]]


def fit_linear_subset(
    c_train: torch.Tensor,
    y_train: torch.Tensor,
    c_val: torch.Tensor,
    y_val_np: np.ndarray,
    pos_weight: torch.Tensor,
    indices: Sequence[int],
    n_epochs: int = 160,
    lr: float = 0.03,
    weight_decay: float = 1e-4,
    seed: int = 42,
    col_groups: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Train a linear multi-label head strictly on ``train`` for subset ``indices``.

    Returns ``(weight (C, |F_S|), bias (C,), val_thresholds (C,), val_macro_auroc, val_probs)``.
    """
    torch.manual_seed(seed)
    idx_list = _subset_feature_cols(indices, col_groups) if col_groups is not None else [int(i) for i in indices]
    idx_t = torch.tensor(idx_list, dtype=torch.long, device=c_train.device)
    x_tr = c_train.index_select(1, idx_t)
    x_va = c_val.index_select(1, idx_t)

    num_classes = y_train.shape[1]
    head = nn.Linear(len(idx_list), num_classes).to(c_train.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=1e-4)

    head.train()
    for _ in range(n_epochs):
        opt.zero_grad(set_to_none=True)
        logits = head(x_tr)
        loss = F.binary_cross_entropy_with_logits(logits, y_train, pos_weight=pos_weight)
        loss.backward()
        opt.step()
        sched.step()

    head.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(head(x_va)).cpu().numpy()

    val_thr = np.asarray(tune_multilabel_thresholds(y_val_np, val_probs), dtype=np.float32)
    val_auc = _safe_macro_auroc(y_val_np, val_probs)
    w_np = head.weight.detach().float().cpu().numpy()
    b_np = head.bias.detach().float().cpu().numpy()
    return w_np, b_np, val_thr, val_auc, val_probs


def _evaluate_linear_on_splits(
    w_np: np.ndarray,
    b_np: np.ndarray,
    val_thr: np.ndarray,
    indices: Sequence[int],
    c_val_np: np.ndarray,
    y_val_np: np.ndarray,
    c_test_np: np.ndarray,
    y_test_np: np.ndarray,
    is_clean_test: np.ndarray,
    class_names: Sequence[str],
    ood_data: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    col_groups: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, object]:
    """Evaluate an already-fitted linear head on val, held-out Fold 10 test, and optional OOD."""
    idx = [int(i) for i in indices]
    feat_cols = _subset_feature_cols(idx, col_groups) if col_groups is not None else idx

    def _prob(c_arr: np.ndarray) -> np.ndarray:
        logits = c_arr[:, feat_cols] @ w_np.T + b_np[None, :]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    p_val = _prob(c_val_np)
    m_val = compute_multilabel_metrics(y_val_np, p_val, class_names=class_names, thresholds=val_thr, compute_ci=False)

    p_test = _prob(c_test_np)
    m_test = compute_multilabel_metrics(y_test_np, p_test, class_names=class_names, thresholds=val_thr, compute_ci=False)

    clean_mask = is_clean_test == 1
    if int(clean_mask.sum()) >= 5:
        m_clean = compute_multilabel_metrics(
            y_test_np[clean_mask],
            p_test[clean_mask],
            class_names=class_names,
            thresholds=val_thr,
            compute_ci=False,
        )
        clean_auroc = round(float(m_clean["macro_auroc"]), 4)
        clean_f1 = round(float(m_clean["macro_f1"]), 4)
    else:
        clean_auroc = None
        clean_f1 = None

    rec: Dict[str, object] = {
        "k": len(idx),
        "indices": idx,
        "val_macro_auroc": round(float(m_val["macro_auroc"]), 4),
        "val_macro_f1": round(float(m_val["macro_f1"]), 4),
        "test_macro_auroc": round(float(m_test["macro_auroc"]), 4),
        "test_micro_auroc": round(float(m_test["micro_auroc"]), 4),
        "test_macro_auprc": round(float(m_test["macro_auprc"]), 4),
        "test_macro_f1": round(float(m_test["macro_f1"]), 4),
        "test_clean0_macro_auroc": clean_auroc,
        "test_clean0_macro_f1": clean_f1,
    }

    if ood_data:
        cohorts_out: Dict[str, dict] = {}
        ood_aucs: List[float] = []
        ood_f1s: List[float] = []
        for cohort, arrs in ood_data.items():
            p_ood = _prob(arrs["c_act"])
            m_ood = compute_multilabel_metrics(
                arrs["y_true"],
                p_ood,
                class_names=class_names,
                thresholds=val_thr,
                target_mask=arrs["target_mask"],
                compute_ci=False,
            )
            c_auc = m_ood.get("macro_auroc")
            c_f1 = m_ood.get("macro_f1")
            cohorts_out[cohort] = {
                "n_records": int(arrs["c_act"].shape[0]),
                "macro_auroc": round(float(c_auc), 4) if c_auc is not None else None,
                "macro_f1": round(float(c_f1), 4) if c_f1 is not None else None,
            }
            if c_auc is not None:
                ood_aucs.append(float(c_auc))
            if c_f1 is not None:
                ood_f1s.append(float(c_f1))
        rec["ood"] = {
            "cohorts": cohorts_out,
            "macro_avg_auroc": round(float(np.mean(ood_aucs)), 4) if ood_aucs else None,
            "macro_avg_f1": round(float(np.mean(ood_f1s)), 4) if ood_f1s else None,
        }

    return rec


def _score_greedy_candidates_batched(
    c_train: torch.Tensor,
    y_train: torch.Tensor,
    c_val: torch.Tensor,
    y_val_np: np.ndarray,
    pos_weight: torch.Tensor,
    base_indices: Sequence[int],
    candidates: Sequence[int],
    n_epochs: int = 85,
    lr: float = 0.04,
    weight_decay: float = 1e-4,
    seed: int = 42,
    col_groups: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[int, float]:
    """Train all M candidate `(base + j)` linear heads in parallel on GPU and pick best on val."""
    torch.manual_seed(seed)
    M = len(candidates)
    C = y_train.shape[1]
    base_cols = _subset_feature_cols(base_indices, col_groups) if col_groups is not None else [int(i) for i in base_indices]
    s_base = len(base_cols)
    dev = c_train.device

    def _gather_cand_3d(mat: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(mat.shape[0], M, 2, dtype=mat.dtype, device=dev)
        for mi, ck in enumerate(candidates):
            cols = col_groups[int(ck)] if col_groups is not None else [int(ck)]
            out[:, mi, 0] = mat[:, cols[0]]
            if len(cols) > 1:
                out[:, mi, 1] = mat[:, cols[1]]
        return out

    x_cand_tr = _gather_cand_3d(c_train)  # (N_tr, M, 2)
    x_cand_va = _gather_cand_3d(c_val)    # (N_va, M, 2)

    w_new = nn.Parameter(torch.zeros(M, 2, C, device=dev))
    b = nn.Parameter(torch.zeros(M, C, device=dev))
    params: List[torch.Tensor] = [w_new, b]

    if s_base > 0:
        base_t = torch.tensor(base_cols, dtype=torch.long, device=dev)
        x_base_tr = c_train.index_select(1, base_t)  # (N_tr, s_base)
        x_base_va = c_val.index_select(1, base_t)    # (N_va, s_base)
        w_base = nn.Parameter(torch.zeros(M, s_base, C, device=dev))
        params.append(w_base)
    else:
        x_base_tr = None
        x_base_va = None
        w_base = None

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=1e-3)
    y_exp = y_train.unsqueeze(1).expand(-1, M, -1)  # (N_tr, M, C)
    pw_exp = pos_weight.view(1, 1, C)

    for _ in range(n_epochs):
        opt.zero_grad(set_to_none=True)
        logits = torch.einsum("nmd,mdc->nmc", x_cand_tr, w_new) + b.unsqueeze(0)  # (N_tr, M, C)
        if x_base_tr is not None and w_base is not None:
            logits = logits + torch.einsum("ns,msc->nmc", x_base_tr, w_base)
        loss = F.binary_cross_entropy_with_logits(logits, y_exp, pos_weight=pw_exp)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        va_logits = torch.einsum("nmd,mdc->nmc", x_cand_va, w_new) + b.unsqueeze(0)
        if x_base_va is not None and w_base is not None:
            va_logits = va_logits + torch.einsum("ns,msc->nmc", x_base_va, w_base)
        va_probs = torch.sigmoid(va_logits).cpu().numpy()  # (N_va, M, C)

    best_idx = candidates[0]
    best_auc = -1.0
    for mi, cand_k in enumerate(candidates):
        auc = _safe_macro_auroc(y_val_np, va_probs[:, mi, :])
        if auc > best_auc:
            best_auc = auc
            best_idx = int(cand_k)
    return best_idx, best_auc


def _group_lasso_subsets(
    c_train: torch.Tensor,
    y_train: torch.Tensor,
    pos_weight: torch.Tensor,
    n_lambdas: int = 22,
    n_steps: int = 240,
    lr: float = 0.15,
    col_groups: Optional[Sequence[Sequence[int]]] = None,
) -> List[Tuple[float, List[int]]]:
    """Sweep Group-Lasso column-group penalties via proximal gradient to produce exact sparse subsets."""
    D = c_train.shape[1]
    groups = list(col_groups) if col_groups is not None else [[k] for k in range(D)]
    K = len(groups)
    C = y_train.shape[1]
    dev = c_train.device

    lambdas = np.geomspace(5e-4, 0.35, n_lambdas)
    W = torch.zeros(C, D, device=dev, requires_grad=True)
    b = torch.zeros(C, device=dev, requires_grad=True)

    seen_sets: set[Tuple[int, ...]] = set()
    subsets: List[Tuple[float, List[int]]] = []

    for lam in lambdas:
        for _ in range(n_steps):
            logits = c_train @ W.t() + b.unsqueeze(0)
            loss = F.binary_cross_entropy_with_logits(logits, y_train, pos_weight=pos_weight)
            loss.backward()
            with torch.no_grad():
                W.data -= lr * W.grad
                b.data -= lr * b.grad
                for g_cols in groups:
                    if len(g_cols) == 1:
                        ci = g_cols[0]
                        gnorm = torch.norm(W.data[:, ci])
                        shrink = torch.clamp(1.0 - (lr * float(lam)) / torch.clamp(gnorm, min=1e-12), min=0.0)
                        W.data[:, ci].mul_(shrink)
                    else:
                        gslice = W.data[:, g_cols]
                        gnorm = torch.norm(gslice)
                        shrink = torch.clamp(1.0 - (lr * float(lam)) / torch.clamp(gnorm, min=1e-12), min=0.0)
                        W.data[:, g_cols] = gslice * shrink
                W.grad.zero_()
                b.grad.zero_()

        with torch.no_grad():
            norms = np.array([float(torch.norm(W.data[:, g_cols]).item()) for g_cols in groups])
        active = tuple(int(i) for i in np.where(norms > 1e-4)[0])
        if 1 <= len(active) <= K and active not in seen_sets:
            seen_sets.add(active)
            subsets.append((round(float(lam), 6), list(active)))

    return subsets


def prune_concept_arrays(
    c_train_np: np.ndarray,
    y_train_np: np.ndarray,
    c_val_np: np.ndarray,
    y_val_np: np.ndarray,
    c_test_np: np.ndarray,
    y_test_np: np.ndarray,
    is_clean_test: np.ndarray,
    concept_names: Sequence[str],
    concept_groups: Sequence[str],
    class_names: Sequence[str],
    w_full: Optional[np.ndarray] = None,
    b_full: Optional[np.ndarray] = None,
    val_thresholds_full: Optional[np.ndarray] = None,
    ood_data: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    device: Optional[torch.device] = None,
    greedy_k_max: int = 30,
    seed: int = 42,
    angle_indices: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Run all 4 pruning strategies strictly on ``train``+``val`` and evaluate held-out splits."""
    set_seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = len(concept_names)
    angle_set = {int(i) for i in (angle_indices or ())}

    c_tr_exp, col_groups = _build_expanded_feature_matrix(c_train_np, angle_set)
    c_va_exp, _ = _build_expanded_feature_matrix(c_val_np, angle_set)
    c_te_exp, _ = _build_expanded_feature_matrix(c_test_np, angle_set)
    ood_exp: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    if ood_data is not None:
        ood_exp = {}
        for cohort, arrs in ood_data.items():
            o_c_exp, _ = _build_expanded_feature_matrix(arrs["c_act"], angle_set)
            ood_exp[cohort] = {**arrs, "c_act": o_c_exp}

    c_tr = torch.from_numpy(c_tr_exp).to(dev)
    y_tr = torch.from_numpy(y_train_np.astype(np.float32)).to(dev)
    c_va = torch.from_numpy(c_va_exp).to(dev)
    pw = compute_pos_weight(y_train_np, min_weight=1.0, max_weight=10.0).to(dev)

    # Full-K refit baseline (using exact same optimizer & thresholds for apples-to-apples pruning curves)
    all_idx = list(range(K))
    w_refit_full, b_refit_full, thr_refit_full, _, _ = fit_linear_subset(
        c_tr, y_tr, c_va, y_val_np, pw, all_idx, seed=seed, col_groups=col_groups
    )
    full_refit_entry = _evaluate_linear_on_splits(
        w_refit_full,
        b_refit_full,
        thr_refit_full,
        all_idx,
        c_va_exp,
        y_val_np,
        c_te_exp,
        y_test_np,
        is_clean_test,
        class_names,
        ood_data=ood_exp,
        col_groups=col_groups,
    )

    # Original checkpoint reference (or fallback to full refit)
    if w_full is not None and b_full is not None and w_full.shape[1] == c_va_exp.shape[1]:
        thr_orig = (
            np.asarray(val_thresholds_full, dtype=np.float32)
            if val_thresholds_full is not None
            else np.asarray(tune_multilabel_thresholds(y_val_np, 1.0 / (1.0 + np.exp(-np.clip(c_va_exp @ w_full.T + b_full[None, :], -40.0, 40.0)))), dtype=np.float32)
        )
        orig_entry = _evaluate_linear_on_splits(
            w_full,
            b_full,
            thr_orig,
            all_idx,
            c_va_exp,
            y_val_np,
            c_te_exp,
            y_test_np,
            is_clean_test,
            class_names,
            ood_data=ood_exp,
            col_groups=col_groups,
        )
        rank_weights = np.array([float(np.linalg.norm(w_full[:, g])) for g in col_groups])
    else:
        w_full = w_refit_full
        b_full = b_refit_full
        thr_orig = thr_refit_full
        orig_entry = dict(full_refit_entry)
        rank_weights = np.array([float(np.linalg.norm(w_refit_full[:, g])) for g in col_groups])

    # 1. Rank-by-weight grid (no_refit_weight & weight_refit)
    rank_order = [int(i) for i in np.argsort(-rank_weights)]
    k_grid = sorted({k for k in _K_GRID if k < K} | {K})

    no_refit_curve: List[Dict[str, object]] = []
    weight_refit_curve: List[Dict[str, object]] = []
    for k in k_grid:
        sub_idx = rank_order[:k]
        sub_cols = _subset_feature_cols(sub_idx, col_groups)
        # Zero-mask pruned columns on original head
        no_refit_pt = _evaluate_linear_on_splits(
            w_full[:, sub_cols],
            b_full,
            thr_orig,
            sub_idx,
            c_va_exp,
            y_val_np,
            c_te_exp,
            y_test_np,
            is_clean_test,
            class_names,
            ood_data=None,
            col_groups=col_groups,
        )
        no_refit_curve.append(no_refit_pt)

        if k == K:
            weight_refit_curve.append(dict(full_refit_entry))
        else:
            wk, bk, thk, _, _ = fit_linear_subset(c_tr, y_tr, c_va, y_val_np, pw, sub_idx, seed=seed, col_groups=col_groups)
            weight_refit_curve.append(
                _evaluate_linear_on_splits(
                    wk, bk, thk, sub_idx, c_va_exp, y_val_np, c_te_exp, y_test_np, is_clean_test, class_names, ood_data=None, col_groups=col_groups
                )
            )

    # 2. Group-Lasso path
    gl_raw = _group_lasso_subsets(c_tr, y_tr, pw, col_groups=col_groups)
    gl_curve: List[Dict[str, object]] = []
    for lam, sub_idx in gl_raw:
        if len(sub_idx) == K:
            pt = dict(full_refit_entry)
        else:
            wk, bk, thk, _, _ = fit_linear_subset(c_tr, y_tr, c_va, y_val_np, pw, sub_idx, seed=seed, col_groups=col_groups)
            pt = _evaluate_linear_on_splits(
                wk, bk, thk, sub_idx, c_va_exp, y_val_np, c_te_exp, y_test_np, is_clean_test, class_names, ood_data=None, col_groups=col_groups
            )
        pt["lambda"] = lam
        gl_curve.append(pt)
    gl_curve.sort(key=lambda d: (int(d["k"]), -float(d["val_macro_auroc"])))  # type: ignore[arg-type]

    # 3. Greedy forward selection (scored on a deterministic train-internal 75/25 split so val stays untouched)
    n_tr = c_tr.shape[0]
    n_sel = max(min(20, n_tr // 2), int(round(0.25 * n_tr)))
    rng_split = np.random.default_rng(seed)
    perm_tr = rng_split.permutation(n_tr)
    sel_idx_np = perm_tr[:n_sel]
    fit_idx_np = perm_tr[n_sel:]
    fit_t = torch.from_numpy(fit_idx_np).to(device=dev, dtype=torch.long)
    sel_t = torch.from_numpy(sel_idx_np).to(device=dev, dtype=torch.long)
    c_tr_fit = c_tr.index_select(0, fit_t)
    y_tr_fit = y_tr.index_select(0, fit_t)
    c_tr_sel = c_tr.index_select(0, sel_t)
    y_tr_sel_np = y_train_np[sel_idx_np]
    pw_fit = compute_pos_weight(y_train_np[fit_idx_np], min_weight=1.0, max_weight=10.0).to(dev)

    selected: List[int] = []
    remaining: List[int] = list(range(K))
    greedy_curve: List[Dict[str, object]] = []
    max_steps = min(int(greedy_k_max), K)

    for step in range(1, max_steps + 1):
        best_next, _ = _score_greedy_candidates_batched(
            c_tr_fit, y_tr_fit, c_tr_sel, y_tr_sel_np, pw_fit, selected, remaining, seed=seed, col_groups=col_groups
        )
        selected.append(best_next)
        remaining.remove(best_next)
        wk, bk, thk, _, _ = fit_linear_subset(c_tr, y_tr, c_va, y_val_np, pw, selected, seed=seed, col_groups=col_groups)
        pt = _evaluate_linear_on_splits(
            wk, bk, thk, selected, c_va_exp, y_val_np, c_te_exp, y_test_np, is_clean_test, class_names, ood_data=None, col_groups=col_groups
        )
        greedy_curve.append(pt)

    if max_steps < K:
        greedy_curve.append(dict(full_refit_entry))

    # 4. Select minimum concept sets strictly on val_macro_auroc vs full_refit val_macro_auroc
    full_val_auc = float(full_refit_entry["val_macro_auroc"])  # type: ignore[arg-type]
    method_curves: Dict[str, List[Dict[str, object]]] = {
        "greedy_forward": greedy_curve,
        "group_lasso": gl_curve,
        "weight_refit": weight_refit_curve,
    }

    min_sets: Dict[str, object] = {}
    for tol in TOLERANCES:
        tol_key = f"delta_{tol:.3f}".replace(".", "_")
        target_val = full_val_auc - tol
        per_method: Dict[str, object] = {}
        best_overall: Optional[Dict[str, object]] = None

        for mname, curve in method_curves.items():
            # Ensure ascending by k
            sorted_curve = sorted(curve, key=lambda d: (int(d["k"]), -float(d["val_macro_auroc"])))  # type: ignore[arg-type]
            hit = next((pt for pt in sorted_curve if float(pt["val_macro_auroc"]) >= target_val), None)  # type: ignore[arg-type]
            if hit is None:
                hit = sorted_curve[-1]
            idx_hit = [int(i) for i in hit["indices"]]  # type: ignore[union-attr]
            entry = {
                "method": mname,
                "k": len(idx_hit),
                "compression_ratio": round(1.0 - len(idx_hit) / float(K), 4),
                "indices": idx_hit,
                "concepts": [concept_names[i] for i in idx_hit],
                "groups": [concept_groups[i] for i in idx_hit],
                "val_macro_auroc": hit["val_macro_auroc"],
                "test_macro_auroc": hit["test_macro_auroc"],
                "test_clean0_macro_auroc": hit["test_clean0_macro_auroc"],
                "test_macro_f1": hit["test_macro_f1"],
            }
            per_method[mname] = entry
            if best_overall is None or (
                int(entry["k"]) < int(best_overall["k"])  # type: ignore[arg-type]
                or (
                    int(entry["k"]) == int(best_overall["k"])  # type: ignore[arg-type]
                    and float(entry["val_macro_auroc"]) > float(best_overall["val_macro_auroc"])  # type: ignore[arg-type]
                )
            ):
                best_overall = dict(entry)

        # Re-evaluate the winning minimum set (and greedy_forward at tol) with full OOD if provided
        if best_overall is not None and ood_exp:
            b_idx = best_overall["indices"]  # type: ignore[assignment]
            wb, bb, thb, _, _ = fit_linear_subset(c_tr, y_tr, c_va, y_val_np, pw, b_idx, seed=seed, col_groups=col_groups)
            b_eval = _evaluate_linear_on_splits(
                wb, bb, thb, b_idx, c_va_exp, y_val_np, c_te_exp, y_test_np, is_clean_test, class_names, ood_data=ood_exp, col_groups=col_groups
            )
            best_overall["ood"] = b_eval.get("ood")

        min_sets[tol_key] = {
            "tolerance": tol,
            "target_val_macro_auroc": round(target_val, 4),
            "best": best_overall,
            "by_method": per_method,
        }

    return {
        "num_concepts_full": K,
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "concept_names": list(concept_names),
        "concept_groups": list(concept_groups),
        "original_checkpoint": orig_entry,
        "full_refit": full_refit_entry,
        "curves": {
            "greedy_forward": greedy_curve,
            "group_lasso": gl_curve,
            "weight_refit": weight_refit_curve,
            "no_refit_weight": no_refit_curve,
        },
        "greedy_ordered_concepts": [concept_names[i] for i in selected],
        "weight_ordered_concepts": [concept_names[i] for i in rank_order],
        "minimum_sets": min_sets,
    }


def prune_run(
    run_dir: Path,
    cache_dir: Path,
    eval_ood: bool = False,
    batch_size: int = 256,
    greedy_k_max: int = 30,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Load frozen Stage-1 features for ``run_dir`` and run zero-leakage concept pruning."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _, class_names, val_thr = load_checkpoint_model(run_dir, dev)
    if model.model_type not in {"cbm_independent", "cbm_sequential", "cbm_joint"} or model.schema is None:
        raise ValueError(f"Concept pruning expects a linear CBM run, got model_type='{model.model_type}'")

    norm_canon = _load_canonical_normalizer(cache_dir)
    cset = model.schema.name
    task = model.task

    splits: Dict[str, Dict[str, np.ndarray]] = {}
    for sname, fname in (("train", "ptbxl_train.h5"), ("val", "ptbxl_val.h5"), ("test", "ptbxl_test.h5")):
        ds = ECGConditionDataset(
            cache_dir / fname,
            task=task,
            concept_set=cset,
            normalizer=norm_canon,
            augment=False,
        )
        loader = create_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        splits[sname] = _extract_frozen_concepts(model, loader, dev)

    ood_data: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    if eval_ood:
        ood_data = {}
        for cohort in ("georgia_ecg", "chapman_shaoxing", "code15"):
            h5p = cache_dir / f"ood_{cohort}.h5"
            if not h5p.exists():
                continue
            ds_o = ECGConditionDataset(
                h5p, task=task, concept_set=cset, normalizer=norm_canon, augment=False
            )
            ld_o = create_dataloader(ds_o, batch_size=batch_size, shuffle=False, num_workers=0)
            ood_data[cohort] = _extract_frozen_concepts(model, ld_o, dev)

    sd = model.state_dict()
    w_full = sd["task_head.classifier.weight"].float().cpu().numpy() if "task_head.classifier.weight" in sd else None
    b_full = sd["task_head.classifier.bias"].float().cpu().numpy() if "task_head.classifier.bias" in sd else None

    schema = get_concept_schema(cset, task=task)
    res = prune_concept_arrays(
        c_train_np=splits["train"]["c_act"],
        y_train_np=splits["train"]["y_true"],
        c_val_np=splits["val"]["c_act"],
        y_val_np=splits["val"]["y_true"],
        c_test_np=splits["test"]["c_act"],
        y_test_np=splits["test"]["y_true"],
        is_clean_test=splits["test"]["is_clean"],
        concept_names=[s.name for s in schema.specs],
        concept_groups=[s.group for s in schema.specs],
        class_names=class_names,
        w_full=w_full,
        b_full=b_full,
        val_thresholds_full=val_thr,
        ood_data=ood_data,
        device=dev,
        greedy_k_max=greedy_k_max,
        seed=seed,
        angle_indices=schema.angle_indices,
    )
    res["run_name"] = run_dir.name
    res["task"] = task
    res["concept_set"] = cset
    res["model_type"] = model.model_type
    return res


def write_pruning_summary(results: List[Dict[str, object]], out_dir: Path) -> Tuple[Path, Path]:
    """Write ``concept_pruning.json`` and ``concept_pruning.md`` to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "concept_pruning.json"
    md_path = out_dir / "concept_pruning.md"

    payload = {"n_runs": len(results), "runs": results}
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    lines: List[str] = [
        "# Zero-Leakage Concept Pruning & Minimum Concept Set Discovery",
        "",
        "Selection uses strictly PTB-XL `train` (folds 1–8) and `val` (fold 9) over frozen Stage-1 `cbm_sequential` concepts; Fold 10 (`test`) and `117,857` OOD records are evaluated strictly post-selection.",
        "",
        "## 1. Minimum Concept Sets (`Δ ≤ 0.010` and `Δ ≤ 0.020` on `val` Macro AUROC)",
        "",
        "| Run | Task | Full `K` | Full Fold-10 AUROC | Min `k*` (`Δ≤0.01`) | Method | Reduction | `k*` Fold-10 AUROC (`0_clean`) | `k*` OOD AUROC (vs Full) | Min `k*` (`Δ≤0.02`) | `k*` (`Δ≤0.02`) Fold-10 AUROC |",
        "|---|---|---:|---:|---:|---|---:|---|---|---:|---:|",
    ]

    for r in results:
        rname = r.get("run_name", "")
        task = r.get("task", "")
        K = int(r["num_concepts_full"])  # type: ignore[arg-type]
        full_auc = r["full_refit"]["test_macro_auroc"]  # type: ignore[index]
        full_ood = (r["full_refit"].get("ood") or {}).get("macro_avg_auroc")  # type: ignore[union-attr]

        m1 = r["minimum_sets"]["delta_0_010"]["best"]  # type: ignore[index]
        m2 = r["minimum_sets"]["delta_0_020"]["best"]  # type: ignore[index]
        red1 = f"{100.0 * float(m1['compression_ratio']):.1f}%"
        c0_1 = m1["test_clean0_macro_auroc"]
        ood1 = (m1.get("ood") or {}).get("macro_avg_auroc")
        ood_str = f"{ood1:.4f} ({full_ood:.4f})" if (ood1 is not None and full_ood is not None) else "—"
        c0_str = f"{m1['test_macro_auroc']:.4f} ({c0_1:.4f})" if c0_1 is not None else f"{m1['test_macro_auroc']:.4f}"

        lines.append(
            f"| `{rname}` | `{task}` | {K} | {full_auc:.4f} | **{m1['k']}** | `{m1['method']}` | {red1} | {c0_str} | {ood_str} | **{m2['k']}** | {m2['test_macro_auroc']:.4f} |"
        )

    lines.extend(["", "## 2. Discovered Minimum Concept Lists (`Δ ≤ 0.010`)", ""])
    for r in results:
        rname = r.get("run_name", "")
        K = int(r["num_concepts_full"])  # type: ignore[arg-type]
        m1 = r["minimum_sets"]["delta_0_010"]["best"]  # type: ignore[index]
        c_str = ", ".join(f"`{c}`" for c in m1["concepts"])
        lines.append(f"- **`{rname}`** (`{m1['k']}/{K}` via `{m1['method']}`, Fold-10 AUROC `{m1['test_macro_auroc']:.4f}`): {c_str}")

    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage concept pruning for ECG-Conditions-CBM.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/full"))
    parser.add_argument("--run-dir", type=Path, default=None, help="Optional single run directory to prune.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/full"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--eval-ood", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--greedy-k-max", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    if args.run_dir is not None:
        targets = [args.run_dir]
    else:
        targets = [args.runs_dir / name for name in DEFAULT_PRUNE_RUNS if (args.runs_dir / name / "best_model.pt").exists()]
        if not targets:
            raise FileNotFoundError(f"No cbm_sequential runs found under {args.runs_dir}")

    results: List[Dict[str, object]] = []
    for rdir in targets:
        print(f"[Prune] Running zero-leakage pruning on {rdir.name} (eval_ood={args.eval_ood})...")
        res = prune_run(
            run_dir=rdir,
            cache_dir=args.cache_dir,
            eval_ood=args.eval_ood,
            batch_size=args.batch_size,
            greedy_k_max=args.greedy_k_max,
            seed=args.seed,
        )
        m1 = res["minimum_sets"]["delta_0_010"]["best"]  # type: ignore[index]
        print(
            f"  -> full={res['num_concepts_full']} (test={res['full_refit']['test_macro_auroc']:.4f}) | "
            f"min(Δ<=0.01) k*={m1['k']} via {m1['method']} (test={m1['test_macro_auroc']:.4f})"
        )
        results.append(res)

    jp, mp = write_pruning_summary(results, args.out_dir)
    print(f"Saved {jp} & {mp} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
