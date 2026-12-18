"""PTB-XL Fold-10 evaluation suite: multi-label metrics, uncertainty, interventions, counterfactuals, and leakage probes.

Usage:
    .venv/bin/python -m src.evaluate --run-dir runs/dev/superdiagnostic_clinical_12lead_cbm_sequential --cache-dir data/cache/dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    f1_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.concepts.schema import (
    ConceptNormalizer,
    ConceptSchema,
    expand_linear_features_np,
    get_concept_schema,
)
from src.data.datasets import ECGConditionDataset, create_dataloader
from src.models.cbm import ECGConditionModel, build_model, normalize_model_type
from src.utils import compute_multilabel_metrics as _utils_compute_multilabel_metrics


def _clean_float(val: object, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return round(f, digits)


def load_checkpoint_model(
    run_dir: Path, device: torch.device
) -> Tuple[ECGConditionModel, dict, Optional[ConceptNormalizer], List[str], np.ndarray]:
    """Load a trained checkpoint using the unified ECG-Conditions-CBM checkpoint contract."""
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model_type = normalize_model_type(str(ckpt.get("model_type") or cfg["model"]["type"]))
    task = str(ckpt.get("task") or cfg["training"]["task"])
    concept_set = str(ckpt.get("concept_set") or cfg["concepts"]["concept_set"])
    input_sr = int(ckpt.get("input_sr") or cfg.get("data", {}).get("sampling_rate", 100))
    class_names = list(ckpt["class_names"])

    schema = None if model_type == "blackbox" else get_concept_schema(concept_set, task)
    model = build_model(cfg, schema, num_classes=len(class_names), input_sr=input_sr).to(device)
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "model_state"
    model.load_state_dict(ckpt[state_key])
    model.eval()

    norm_state = ckpt.get("normalizer_state")
    normalizer = ConceptNormalizer.from_dict(norm_state) if norm_state else None

    raw_thr = ckpt.get("val_thresholds")
    if raw_thr is not None and len(raw_thr) == len(class_names):
        val_thresholds = np.asarray(raw_thr, dtype=np.float32)
    else:
        val_thresholds = np.full(len(class_names), 0.5, dtype=np.float32)

    return model, cfg, normalizer, class_names, val_thresholds


def _load_canonical_normalizer(cache_dir: Path) -> ConceptNormalizer:
    """Locate the canonical train-fit ConceptNormalizer in ``cache_dir``."""
    for fname in ("normalizer_91.json", "normalizer_64.json", "normalizer_canonical.json", "normalizer.json"):
        cand = cache_dir / fname
        if cand.exists():
            return ConceptNormalizer.load(cand)
    raise FileNotFoundError(
        f"No canonical normalizer JSON found in {cache_dir} "
        "(checked normalizer_91.json, normalizer_64.json, normalizer_canonical.json, normalizer.json)"
    )


def _point_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    mask: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Optional[float]]:
    """Fast point-estimate wrapper around ``src.utils.compute_multilabel_metrics``."""
    c_num = y_true.shape[1]
    names = list(class_names) if class_names is not None else [f"c{i}" for i in range(c_num)]
    res = _utils_compute_multilabel_metrics(
        y_true, y_prob, class_names=names, thresholds=thresholds, target_mask=mask, compute_ci=False
    )
    return {
        "macro_auroc": _clean_float(res.get("macro_auroc")),
        "micro_auroc": _clean_float(res.get("micro_auroc")),
        "macro_auprc": _clean_float(res.get("macro_auprc")),
        "micro_auprc": _clean_float(res.get("micro_auprc")),
        "macro_f1": _clean_float(res.get("macro_f1")),
        "micro_f1": _clean_float(res.get("micro_f1")),
        "mean_ece": _clean_float(res.get("macro_ece")),
        "mean_brier": _clean_float(res.get("macro_brier")),
    }


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    thresholds: Optional[np.ndarray] = None,
    target_mask: Optional[np.ndarray] = None,
    epistemic_std: Optional[np.ndarray] = None,
    aleatoric_std: Optional[np.ndarray] = None,
    predictive_entropy: Optional[np.ndarray] = None,
    mutual_information: Optional[np.ndarray] = None,
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute per-class, Macro/Micro AUROC, AUPRC, F1, ECE, Brier, 95% record-level CIs, and uncertainty."""
    yt = np.asarray(y_true, dtype=np.float32)
    yp = np.asarray(y_prob, dtype=np.float32)
    N, C = yt.shape
    thr = (
        np.asarray(thresholds, dtype=np.float32)
        if thresholds is not None
        else np.full(C, 0.5, dtype=np.float32)
    )
    if target_mask is None:
        mask = np.ones((N, C), dtype=np.float32)
    else:
        mask = np.asarray(target_mask, dtype=np.float32)
        if mask.ndim == 1:
            mask = np.broadcast_to(mask[:, None], (N, C)).copy()

    raw = _utils_compute_multilabel_metrics(
        yt,
        yp,
        class_names=class_names,
        thresholds=thr,
        target_mask=mask,
        compute_ci=(N >= 2 and n_boot > 0),
        n_boot=n_boot,
        seed=seed,
    )

    out: Dict[str, object] = {"n_records": int(N)}
    ci_95 = raw.get("ci_95", {}) if isinstance(raw.get("ci_95"), dict) else {}

    agg_map = (
        ("macro_auroc", "macro_auroc"),
        ("micro_auroc", "micro_auroc"),
        ("macro_auprc", "macro_auprc"),
        ("micro_auprc", "micro_auprc"),
        ("macro_f1", "macro_f1"),
        ("micro_f1", "micro_f1"),
        ("mean_ece", "macro_ece"),
        ("mean_brier", "macro_brier"),
    )
    for out_k, src_k in agg_map:
        out[out_k] = _clean_float(raw.get(src_k))
        ci_trip = ci_95.get(src_k)
        if ci_trip is not None and len(ci_trip) == 3 and np.isfinite(ci_trip[1]) and np.isfinite(ci_trip[2]):
            out[f"{out_k}_ci95"] = [round(float(ci_trip[1]), 4), round(float(ci_trip[2]), 4)]
        else:
            out[f"{out_k}_ci95"] = None

    out["micro_ece"] = _clean_float(raw.get("micro_ece"))
    out["micro_brier"] = _clean_float(raw.get("micro_brier"))

    raw_pc = raw.get("per_class", {})
    per_class: Dict[str, Dict[str, object]] = {}
    for cname in class_names:
        info = raw_pc.get(cname, {})  # type: ignore[union-attr]
        n_eval = int(info.get("n_valid", 0))
        if n_eval == 0:
            per_class[cname] = {"mapped": False, "n_eval": 0}
            continue
        cls_ci = info.get("ci_95", {}) if isinstance(info.get("ci_95"), dict) else {}

        def _fmt_cls_ci(mkey: str) -> Optional[List[float]]:
            trip = cls_ci.get(mkey)
            if trip is not None and len(trip) == 3 and np.isfinite(trip[1]) and np.isfinite(trip[2]):
                return [round(float(trip[1]), 4), round(float(trip[2]), 4)]
            return None

        per_class[cname] = {
            "mapped": True,
            "n_eval": n_eval,
            "n_pos": int(info.get("n_pos", 0)),
            "prevalence": _clean_float(info.get("prevalence")),
            "threshold": _clean_float(info.get("threshold")),
            "auroc": _clean_float(info.get("auroc")),
            "auroc_ci95": _fmt_cls_ci("auroc"),
            "auprc": _clean_float(info.get("auprc")),
            "auprc_ci95": _fmt_cls_ci("auprc"),
            "f1": _clean_float(info.get("f1")),
            "f1_ci95": _fmt_cls_ci("f1"),
            "ece": _clean_float(info.get("ece")),
            "brier": _clean_float(info.get("brier")),
        }
    out["per_class"] = per_class

    # Uncertainty & error-detection AUROC
    if predictive_entropy is not None or epistemic_std is not None:
        pred_bin = (yp >= thr[None, :]).astype(int)
        wrong_mat = (pred_bin != yt.astype(int)).astype(int)
        valid_flat = mask > 0.5
        unc_block: Dict[str, object] = {}

        if aleatoric_std is not None and valid_flat.any():
            unc_block["aleatoric_std_mean"] = round(float(np.mean(aleatoric_std[valid_flat])), 5)
        if epistemic_std is not None and valid_flat.any():
            unc_block["epistemic_std_mean"] = round(float(np.mean(epistemic_std[valid_flat])), 5)
        if predictive_entropy is not None and valid_flat.any():
            unc_block["predictive_entropy_mean"] = round(float(np.mean(predictive_entropy[valid_flat])), 5)
        if mutual_information is not None and valid_flat.any():
            unc_block["mutual_information_mean"] = round(float(np.mean(mutual_information[valid_flat])), 5)

        def _err_det_stats(score_mat: np.ndarray, prefix: str) -> None:
            cls_aucs = []
            for c in range(C):
                m = mask[:, c] > 0.5
                if int(m.sum()) == 0:
                    continue
                wc = wrong_mat[m, c]
                if len(np.unique(wc)) > 1:
                    cls_aucs.append(float(roc_auc_score(wc, score_mat[m, c])))
            if cls_aucs:
                unc_block[f"{prefix}_err_det_auroc_macro"] = round(float(np.mean(cls_aucs)), 4)
            w_flat = wrong_mat[valid_flat]
            if len(np.unique(w_flat)) > 1:
                unc_block[f"{prefix}_err_det_auroc_micro"] = round(
                    float(roc_auc_score(w_flat, score_mat[valid_flat])), 4
                )

        if predictive_entropy is not None:
            _err_det_stats(predictive_entropy, "predictive")
        if epistemic_std is not None:
            _err_det_stats(epistemic_std, "epistemic")

        out["uncertainty"] = unc_block

    return out


def compute_concept_metrics(
    schema: ConceptSchema,
    normalizer: ConceptNormalizer,
    c_act: np.ndarray,
    c_gt_norm: np.ndarray,
    c_gt_raw: np.ndarray,
    c_mask: np.ndarray,
) -> Dict[str, object]:
    """Evaluate predicted concepts against GT across presence, binary SCP, continuous, and angle_deg."""
    c_pred_raw = normalizer.inverse_transform(c_act)
    pres_maes, pres_f1s, pres_aucs = [], [], []
    bin_maes, bin_f1s, bin_aucs = [], [], []
    cont_maes, cont_r2s, cont_rs = [], [], []
    ang_maes = []
    per_c: Dict[str, Dict[str, Optional[float]]] = {}

    for k, spec in enumerate(schema.specs):
        m = c_mask[:, k] > 0.5
        if int(m.sum()) < 5:
            continue
        if spec.kind in {"presence", "binary"}:
            gt_b = (c_gt_norm[m, k] >= 0.5).astype(int)
            pr_v = np.clip(c_act[m, k], 0.0, 1.0)
            mae = float(np.mean(np.abs(pr_v - c_gt_norm[m, k])))
            f1 = float(f1_score(gt_b, (pr_v >= 0.5).astype(int), zero_division=0))
            auc = float(roc_auc_score(gt_b, pr_v)) if len(np.unique(gt_b)) > 1 else None
            if spec.kind == "presence":
                pres_maes.append(mae)
                pres_f1s.append(f1)
                if auc is not None:
                    pres_aucs.append(auc)
            else:
                bin_maes.append(mae)
                bin_f1s.append(f1)
                if auc is not None:
                    bin_aucs.append(auc)
            per_c[spec.name] = {
                "kind": spec.kind,  # type: ignore[dict-item]
                "mae": round(mae, 4),
                "f1": round(f1, 4),
                "auroc": round(auc, 4) if auc is not None else None,
            }
        elif spec.kind == "angle_deg":
            diff = np.abs(((c_pred_raw[m, k] - c_gt_raw[m, k] + 180.0) % 360.0) - 180.0)
            mae_deg = float(np.mean(diff))
            ang_maes.append(mae_deg)
            per_c[spec.name] = {"kind": spec.kind, "mae_deg": round(mae_deg, 2)}  # type: ignore[dict-item]
        else:
            z_mae = float(np.mean(np.abs(c_act[m, k] - c_gt_norm[m, k])))
            raw_mae = float(np.mean(np.abs(c_pred_raw[m, k] - c_gt_raw[m, k])))
            std_gt = float(np.std(c_gt_norm[m, k]))
            std_pr = float(np.std(c_act[m, k]))
            r2 = float(r2_score(c_gt_norm[m, k], c_act[m, k])) if std_gt > 1e-5 else 0.0
            r_val = float(pearsonr(c_gt_norm[m, k], c_act[m, k])[0]) if std_gt > 1e-5 and std_pr > 1e-5 else 0.0
            cont_maes.append(z_mae)
            cont_r2s.append(r2)
            cont_rs.append(r_val)
            per_c[spec.name] = {
                "kind": spec.kind,  # type: ignore[dict-item]
                "z_mae": round(z_mae, 4),
                "raw_mae": round(raw_mae, 4),
                "r2": round(r2, 4),
                "pearson_r": round(r_val, 4),
            }

    return {
        "presence_mae": round(float(np.mean(pres_maes)), 4) if pres_maes else None,
        "presence_f1": round(float(np.mean(pres_f1s)), 4) if pres_f1s else None,
        "presence_auroc": round(float(np.mean(pres_aucs)), 4) if pres_aucs else None,
        "binary_mae": round(float(np.mean(bin_maes)), 4) if bin_maes else None,
        "binary_f1": round(float(np.mean(bin_f1s)), 4) if bin_f1s else None,
        "binary_auroc": round(float(np.mean(bin_aucs)), 4) if bin_aucs else None,
        "continuous_z_mae": round(float(np.mean(cont_maes)), 4) if cont_maes else None,
        "continuous_r2": round(float(np.mean(cont_r2s)), 4) if cont_r2s else None,
        "continuous_r": round(float(np.mean(cont_rs)), 4) if cont_rs else None,
        "angle_mae_deg": round(float(np.mean(ang_maes)), 2) if ang_maes else None,
        "per_concept": per_c,
    }


def _extract_is_clean(batch: dict) -> np.ndarray:
    """Extract boolean/int 0_clean indicator from batch or batch['meta']."""
    N = batch["signal"].shape[0]
    if "is_clean" in batch:
        return np.asarray(batch["is_clean"], dtype=np.int64)
    meta = batch.get("meta")
    if isinstance(meta, dict):
        if "is_clean" in meta:
            return np.asarray(meta["is_clean"], dtype=np.int64)
        for key in ("max_error_severity", "error_severity"):
            if key in meta:
                sev = np.asarray(meta[key], dtype=np.float32)
                return (sev <= 0.5).astype(np.int64)
    return np.ones(N, dtype=np.int64)


@torch.no_grad()
def _collect_predictions(
    model: ECGConditionModel,
    loader,
    device: torch.device,
    n_mc: int = 10,
) -> Dict[str, np.ndarray]:
    """Run deterministic + MC-Dropout passes over ``loader`` and concatenate arrays."""
    model.eval()
    buf: Dict[str, List[np.ndarray]] = {}
    for b in loader:
        sig = b["signal"].to(device, non_blocking=True)
        out_det = model(sig, mc_dropout=False)
        mc = model.predict_with_mc_uncertainty(sig, n_mc=n_mc)

        items: Dict[str, np.ndarray] = {
            "y_true": b["targets"].numpy(),
            "target_mask": b["target_mask"].numpy() if "target_mask" in b else np.ones_like(b["targets"].numpy()),
            "is_clean": _extract_is_clean(b),
            "c_gt_norm": b["concepts_norm"].numpy(),
            "c_gt_raw": b["concepts_raw"].numpy(),
            "c_mask": b["concept_mask"].numpy(),
            "task_probs": torch.sigmoid(out_det["task_logits"].float()).cpu().numpy(),
            "mc_task_probs": mc["task_probs"].cpu().numpy(),
            "task_epistemic_std": mc["task_epistemic_std"].cpu().numpy(),
            "task_aleatoric_std": mc["task_aleatoric_std"].cpu().numpy(),
            "task_predictive_entropy": mc["task_predictive_entropy"].cpu().numpy(),
            "task_mutual_information": mc["task_mutual_information"].cpu().numpy(),
        }
        if "concept_act" in out_det:
            items["c_act"] = out_det["concept_act"].float().cpu().numpy()
            items["c_total_std"] = mc["concept_total_std"].cpu().numpy()
            items["c_epistemic_std"] = mc["concept_epistemic_std"].cpu().numpy()
            items["c_aleatoric_std"] = mc["concept_aleatoric_std"].cpu().numpy()
        if "cem_c_pos" in out_det:
            items["cem_c_pos"] = out_det["cem_c_pos"].float().cpu().numpy()
            items["cem_c_neg"] = out_det["cem_c_neg"].float().cpu().numpy()
            items["cem_mixed"] = out_det["cem_mixed"].float().cpu().numpy()

        for k, v in items.items():
            buf.setdefault(k, []).append(v)

    return {k: np.concatenate(v, axis=0) for k, v in buf.items()}


@torch.no_grad()
def _predict_probs_from_concepts_batched(
    model: ECGConditionModel,
    c_used: np.ndarray,
    c_pos: Optional[np.ndarray],
    c_neg: Optional[np.ndarray],
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Predict condition probabilities from intervened/GT concept arrays via ``predict_from_concepts``."""
    model.eval()
    N = c_used.shape[0]
    probs_out: List[np.ndarray] = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        ca = torch.from_numpy(c_used[start:end]).to(device=device, dtype=torch.float32)
        cp = torch.from_numpy(c_pos[start:end]).to(device=device, dtype=torch.float32) if c_pos is not None else None
        cn = torch.from_numpy(c_neg[start:end]).to(device=device, dtype=torch.float32) if c_neg is not None else None
        logits = model.predict_from_concepts(ca, c_pos=cp, c_neg=cn)
        probs_out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs_out, axis=0)


def run_interventions_and_counterfactuals(
    model: ECGConditionModel,
    preds: Dict[str, np.ndarray],
    class_names: Sequence[str],
    thresholds: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    seed: int = 42,
) -> Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]:
    """Run uncertainty/random/clinical-group interventions, Excess Leakage Delta, and counterfactual matrix."""
    assert model.schema is not None
    schema = model.schema
    K = schema.num_concepts
    N = preds["y_true"].shape[0]
    y_true = preds["y_true"]
    t_mask = preds["target_mask"]
    c_hat = preds["c_act"]
    c_gt = preds["c_gt_norm"]
    c_msk = preds["c_mask"]
    c_std = preds["c_total_std"]
    c_pos = preds.get("cem_c_pos")
    c_neg = preds.get("cem_c_neg")

    fractions = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    rng = np.random.default_rng(seed)

    # 1. Per-sample concept ordering for uncertainty & random
    unc_order = np.argsort(-np.where(c_msk > 0.5, c_std, -1e9), axis=1)
    rand_order = np.argsort(-np.where(c_msk > 0.5, rng.random((N, K)), -1e9), axis=1)

    # 2. Clinical group indices & group ordering by mean uncertainty
    group_to_indices: Dict[str, List[int]] = {}
    for k, spec in enumerate(schema.specs):
        group_to_indices.setdefault(spec.group, []).append(k)
    groups = list(group_to_indices.keys())
    group_unc_means = []
    for g in groups:
        idxs = group_to_indices[g]
        g_m = c_msk[:, idxs] > 0.5
        val = float(np.mean(c_std[:, idxs][g_m])) if g_m.any() else 0.0
        group_unc_means.append(val)
    ordered_groups = [groups[i] for i in np.argsort(-np.asarray(group_unc_means))]

    def _eval_mask_matrix(int_mask: np.ndarray) -> Tuple[Dict[str, Optional[float]], float, int]:
        c_used = np.where(int_mask > 0.5, c_gt, c_hat)
        probs = _predict_probs_from_concepts_batched(model, c_used, c_pos, c_neg, device, batch_size=batch_size)
        pt = _point_multilabel_metrics(y_true, probs, thresholds, t_mask)
        return pt, float(np.mean(int_mask.sum(axis=1))), int(round(float(np.mean(int_mask.sum(axis=1)))))

    curves: Dict[str, object] = {"uncertainty": [], "random": [], "clinical_group": [], "per_group": {}}

    for mode, order in (("uncertainty", unc_order), ("random", rand_order)):
        mode_pts: List[dict] = []
        for frac in fractions:
            k_int = int(round(frac * K))
            int_mask = np.zeros((N, K), dtype=np.float32)
            if k_int > 0:
                rows = np.arange(N)[:, None]
                cols = order[:, :k_int]
                int_mask[rows, cols] = (c_msk[rows, cols] > 0.5).astype(np.float32)
            pt, avg_k, _ = _eval_mask_matrix(int_mask)
            mode_pts.append({
                "fraction": frac,
                "k_intervened": k_int,
                "effective_k": round(avg_k, 2),
                "macro_auroc": round(pt["macro_auroc"], 4) if pt["macro_auroc"] is not None else None,  # type: ignore[arg-type]
                "micro_auroc": round(pt["micro_auroc"], 4) if pt["micro_auroc"] is not None else None,  # type: ignore[arg-type]
                "macro_auprc": round(pt["macro_auprc"], 4) if pt["macro_auprc"] is not None else None,  # type: ignore[arg-type]
                "macro_f1": round(pt["macro_f1"], 4) if pt["macro_f1"] is not None else None,           # type: ignore[arg-type]
            })
        curves[mode] = mode_pts

    # Progressive clinical-group curve
    cg_pts: List[dict] = []
    n_groups = len(ordered_groups)
    for frac in fractions:
        g_int = int(round(frac * n_groups))
        int_mask = np.zeros((N, K), dtype=np.float32)
        for g in ordered_groups[:g_int]:
            for idx in group_to_indices[g]:
                int_mask[:, idx] = (c_msk[:, idx] > 0.5).astype(np.float32)
        pt, avg_k, _ = _eval_mask_matrix(int_mask)
        cg_pts.append({
            "fraction": frac,
            "groups_intervened": g_int,
            "effective_k": round(avg_k, 2),
            "macro_auroc": round(pt["macro_auroc"], 4) if pt["macro_auroc"] is not None else None,  # type: ignore[arg-type]
            "micro_auroc": round(pt["micro_auroc"], 4) if pt["micro_auroc"] is not None else None,  # type: ignore[arg-type]
            "macro_auprc": round(pt["macro_auprc"], 4) if pt["macro_auprc"] is not None else None,  # type: ignore[arg-type]
            "macro_f1": round(pt["macro_f1"], 4) if pt["macro_f1"] is not None else None,           # type: ignore[arg-type]
        })
    curves["clinical_group"] = cg_pts

    # Per-group leave-one-group-intervened impact
    base_pt = curves["uncertainty"][0]  # type: ignore[index]
    per_group: Dict[str, dict] = {}
    for g in ordered_groups:
        int_mask = np.zeros((N, K), dtype=np.float32)
        for idx in group_to_indices[g]:
            int_mask[:, idx] = (c_msk[:, idx] > 0.5).astype(np.float32)
        pt, _, _ = _eval_mask_matrix(int_mask)
        base_auc = base_pt["macro_auroc"]
        g_auc = pt["macro_auroc"]
        delta_auc = round(float(g_auc) - float(base_auc), 4) if (g_auc is not None and base_auc is not None) else None
        per_group[g] = {
            "n_concepts": len(group_to_indices[g]),
            "macro_auroc": round(float(g_auc), 4) if g_auc is not None else None,
            "macro_auroc_delta": delta_auc,
            "macro_f1": round(float(pt["macro_f1"]), 4) if pt["macro_f1"] is not None else None,  # type: ignore[arg-type]
        }
    curves["per_group"] = per_group

    # 3. Excess Leakage Delta: Metric(task_head(c_hat)) - Metric(task_head(c_gt))
    pt_hat = curves["uncertainty"][0]   # type: ignore[index]
    pt_gt = curves["uncertainty"][-1]   # type: ignore[index]
    excess_leakage: Dict[str, object] = {}
    for metric_key in ("macro_auroc", "micro_auroc", "macro_auprc", "macro_f1"):
        v_hat = pt_hat.get(metric_key)
        v_gt = pt_gt.get(metric_key)
        excess_leakage[f"{metric_key}_c_hat"] = v_hat
        excess_leakage[f"{metric_key}_c_gt"] = v_gt
        excess_leakage[f"excess_{metric_key}_delta"] = (
            round(float(v_hat) - float(v_gt), 4) if (v_hat is not None and v_gt is not None) else None
        )

    # 4. Counterfactual condition x concept attribution matrix (up to 256 samples)
    n_cf = min(256, N)
    base_c = c_hat[:n_cf]
    cp_cf = c_pos[:n_cf] if c_pos is not None else None
    cn_cf = c_neg[:n_cf] if c_neg is not None else None
    p_base = _predict_probs_from_concepts_batched(model, base_c, cp_cf, cn_cf, device, batch_size=batch_size)

    C_cls = len(class_names)
    signed_mat = np.zeros((C_cls, K), dtype=np.float64)
    abs_mat = np.zeros((C_cls, K), dtype=np.float64)

    for k, spec in enumerate(schema.specs):
        if spec.kind in {"presence", "binary"}:
            c_lo = base_c.copy()
            c_lo[:, k] = 0.0
            c_hi = base_c.copy()
            c_hi[:, k] = 1.0
            p_lo = _predict_probs_from_concepts_batched(model, c_lo, cp_cf, cn_cf, device, batch_size=batch_size)
            p_hi = _predict_probs_from_concepts_batched(model, c_hi, cp_cf, cn_cf, device, batch_size=batch_size)
            diff = p_hi - p_lo
        else:
            step = 0.5 if spec.kind == "angle_deg" else 1.0
            c_hi = base_c.copy()
            c_hi[:, k] = c_hi[:, k] + step
            p_hi = _predict_probs_from_concepts_batched(model, c_hi, cp_cf, cn_cf, device, batch_size=batch_size)
            diff = p_hi - p_base
        signed_mat[:, k] = np.mean(diff, axis=0)
        abs_mat[:, k] = np.mean(np.abs(diff), axis=0)

    top_drivers: Dict[str, List[Dict[str, object]]] = {}
    for c_idx, cname in enumerate(class_names):
        top_k = np.argsort(-abs_mat[c_idx])[:10]
        top_drivers[cname] = [
            {
                "concept": schema.specs[k].name,
                "delta_prob": round(float(signed_mat[c_idx, k]), 5),
                "abs_delta_prob": round(float(abs_mat[c_idx, k]), 5),
            }
            for k in top_k
        ]

    cf_matrix: Dict[str, object] = {
        "n_samples": int(n_cf),
        "class_names": list(class_names),
        "concept_names": [s.name for s in schema.specs],
        "signed_matrix": np.round(signed_mat, 5).tolist(),
        "abs_matrix": np.round(abs_mat, 5).tolist(),
        "top_drivers_per_condition": top_drivers,
    }
    return curves, excess_leakage, cf_matrix


class _MLPProbe(nn.Module):
    """Lightweight regularized 2-layer MLP for multi-label embedding residual probing."""

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _fit_predict_mlp_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
    epochs: int = 50,
) -> np.ndarray:
    """Fit a deterministic multi-label MLP probe on CPU/GPU and return predicted probabilities."""
    torch.manual_seed(seed)
    model = _MLPProbe(X_tr.shape[1], y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    x_t = torch.from_numpy(X_tr.astype(np.float32))
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_t), y_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_te.astype(np.float32)))).numpy()
    return probs


def compute_leakage_probes(
    model_type: str,
    preds: Dict[str, np.ndarray],
    seed: int = 42,
    schema: Optional[ConceptSchema] = None,
) -> Dict[str, object]:
    """Compute Concept OIS and (for CEM) Linear + MLP Embedding Residual Probes via 5-fold CV."""
    out: Dict[str, object] = {}
    if "c_act" not in preds:
        return out

    c_hat = preds["c_act"]
    c_gt = preds["c_gt_norm"]
    c_msk = preds["c_mask"]
    N, K = c_gt.shape
    if N < 20 or K < 2:
        return out

    # 1. Concept OIS: 5-fold Ridge predicting c_gt[:, j] from c_hat[:, -j] vs c_gt[:, -j]
    kf = KFold(n_splits=min(5, N), shuffle=True, random_state=seed)
    r2_hat_list, r2_gt_list = [], []
    specs = list(schema.specs) if schema is not None and len(schema.specs) == K else None
    for j in range(K):
        obs = c_msk[:, j] > 0.5
        if int(obs.sum()) < 20 or float(np.std(c_gt[obs, j])) < 1e-5:
            continue
        other = [i for i in range(K) if i != j]
        y_j = c_gt[obs, j]
        X_hat = c_hat[obs][:, other]
        X_gt = c_gt[obs][:, other]
        if specs is not None:
            other_specs = [specs[i] for i in other]
            X_hat = expand_linear_features_np(X_hat, other_specs)
            X_gt = expand_linear_features_np(X_gt, other_specs)
        p_hat = np.zeros_like(y_j)
        p_gt = np.zeros_like(y_j)
        for tr, te in kf.split(X_hat):
            p_hat[te] = Ridge(alpha=10.0).fit(X_hat[tr], y_j[tr]).predict(X_hat[te])
            p_gt[te] = Ridge(alpha=10.0).fit(X_gt[tr], y_j[tr]).predict(X_gt[te])
        r2_hat_list.append(float(np.clip(r2_score(y_j, p_hat), -1.0, 1.0)))
        r2_gt_list.append(float(np.clip(r2_score(y_j, p_gt), -1.0, 1.0)))

    if r2_hat_list:
        ois_hat = float(np.mean(r2_hat_list))
        ois_gt = float(np.mean(r2_gt_list))
        out["concept_ois"] = {
            "ois_r2_c_hat": round(ois_hat, 4),
            "ois_r2_c_gt": round(ois_gt, 4),
            "ois_excess": round(ois_hat - ois_gt, 4),
            "n_concepts_evaluated": len(r2_hat_list),
        }

    # 2. Embedding Residual Probe for CEM: predict y_true from c_gt vs [c_gt, cem_mixed]
    if model_type == "cem" and "cem_mixed" in preds:
        emb = preds["cem_mixed"]
        y_true = preds["y_true"]
        t_mask = preds.get("target_mask", np.ones_like(y_true))
        C_cls = y_true.shape[1]

        X_base = expand_linear_features_np(c_gt, specs) if specs is not None else c_gt
        X_full = np.concatenate([X_base, emb], axis=1)

        lin_base = np.zeros_like(y_true, dtype=np.float64)
        lin_full = np.zeros_like(y_true, dtype=np.float64)
        mlp_base = np.zeros_like(y_true, dtype=np.float64)
        mlp_full = np.zeros_like(y_true, dtype=np.float64)

        for fold_idx, (tr, te) in enumerate(kf.split(X_base)):
            sb = StandardScaler().fit(X_base[tr])
            sf = StandardScaler().fit(X_full[tr])
            Xb_tr, Xb_te = sb.transform(X_base[tr]), sb.transform(X_base[te])
            Xf_tr, Xf_te = sf.transform(X_full[tr]), sf.transform(X_full[te])

            for c in range(C_cls):
                yc_tr = y_true[tr, c].astype(int)
                if len(np.unique(yc_tr)) < 2:
                    const_p = float(yc_tr.mean()) if yc_tr.size else 0.0
                    lin_base[te, c] = const_p
                    lin_full[te, c] = const_p
                    continue
                lin_base[te, c] = LogisticRegression(C=0.1, max_iter=500).fit(Xb_tr, yc_tr).predict_proba(Xb_te)[:, 1]
                lin_full[te, c] = LogisticRegression(C=0.05, max_iter=500).fit(Xf_tr, yc_tr).predict_proba(Xf_te)[:, 1]

            mlp_base[te] = _fit_predict_mlp_probe(Xb_tr, y_true[tr], Xb_te, seed=seed + fold_idx)
            mlp_full[te] = _fit_predict_mlp_probe(Xf_tr, y_true[tr], Xf_te, seed=seed + 100 + fold_idx)

        def _auroc_summary(probs_mat: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
            thr_def = np.full(C_cls, 0.5, dtype=np.float32)
            m = _point_multilabel_metrics(y_true, probs_mat, thr_def, t_mask)
            return m["macro_auroc"], m["micro_auroc"]  # type: ignore[return-value]

        lb_mac, lb_mic = _auroc_summary(lin_base)
        lf_mac, lf_mic = _auroc_summary(lin_full)
        mb_mac, mb_mic = _auroc_summary(mlp_base)
        mf_mac, mf_mic = _auroc_summary(mlp_full)

        out["embedding_residual_probe"] = {
            "linear_macro_auroc_c_gt": round(lb_mac, 4) if lb_mac is not None else None,
            "linear_macro_auroc_with_emb": round(lf_mac, 4) if lf_mac is not None else None,
            "linear_residual_gain": round(lf_mac - lb_mac, 4) if (lb_mac is not None and lf_mac is not None) else None,
            "linear_micro_auroc_c_gt": round(lb_mic, 4) if lb_mic is not None else None,
            "linear_micro_auroc_with_emb": round(lf_mic, 4) if lf_mic is not None else None,
            "mlp_macro_auroc_c_gt": round(mb_mac, 4) if mb_mac is not None else None,
            "mlp_macro_auroc_with_emb": round(mf_mac, 4) if mf_mac is not None else None,
            "mlp_residual_gain": round(mf_mac - mb_mac, 4) if (mb_mac is not None and mf_mac is not None) else None,
            "mlp_micro_auroc_c_gt": round(mb_mic, 4) if mb_mic is not None else None,
            "mlp_micro_auroc_with_emb": round(mf_mic, 4) if mf_mic is not None else None,
        }

    return out


def evaluate_run(
    run_dir: Path,
    cache_dir: Path,
    split: str = "test",
    n_mc: int = 10,
    n_boot: int = 200,
    batch_size: int = 256,
    device: Optional[torch.device] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Evaluate a trained checkpoint on PTB-XL ``val`` or ``test`` (Fold 10) across overall and 0_clean strata."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, norm, class_names, val_thresholds = load_checkpoint_model(run_dir, dev)

    norm_canon = _load_canonical_normalizer(cache_dir)
    cset_name = model.schema.name if model.schema is not None else str(cfg["concepts"]["concept_set"])
    ds = ECGConditionDataset(
        cache_dir / f"ptbxl_{split}.h5",
        task=model.task,
        concept_set=cset_name,
        normalizer=norm_canon,
        augment=False,
    )
    loader = create_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    preds = _collect_predictions(model, loader, dev, n_mc=n_mc)

    overall = compute_multilabel_metrics(
        preds["y_true"],
        preds["task_probs"],
        class_names=class_names,
        thresholds=val_thresholds,
        target_mask=preds["target_mask"],
        epistemic_std=preds["task_epistemic_std"],
        aleatoric_std=preds["task_aleatoric_std"],
        predictive_entropy=preds["task_predictive_entropy"],
        mutual_information=preds["task_mutual_information"],
        n_boot=n_boot,
    )

    clean_m = preds["is_clean"] > 0
    clean_0: Dict[str, object] = {}
    if int(clean_m.sum()) >= 5:
        clean_0 = compute_multilabel_metrics(
            preds["y_true"][clean_m],
            preds["task_probs"][clean_m],
            class_names=class_names,
            thresholds=val_thresholds,
            target_mask=preds["target_mask"][clean_m],
            epistemic_std=preds["task_epistemic_std"][clean_m],
            aleatoric_std=preds["task_aleatoric_std"][clean_m],
            predictive_entropy=preds["task_predictive_entropy"][clean_m],
            mutual_information=preds["task_mutual_information"][clean_m],
            n_boot=n_boot,
        )

    result: Dict[str, object] = {
        "run_dir": str(run_dir),
        "split": split,
        "n_records": int(len(ds)),
        "n_clean_0": int(clean_m.sum()),
        "model_type": model.model_type,
        "concept_set": cset_name,
        "task": model.task,
        "input_sr": int(model.input_sr),
        "num_classes": len(class_names),
        "class_names": class_names,
        "val_thresholds": [round(float(t), 4) for t in val_thresholds],
        "overall": overall,
        "clean_0": clean_0,
    }

    if "c_act" in preds and model.schema is not None:
        eval_norm = norm if norm is not None else norm_canon.slice_to_schema(model.schema)
        result["concepts"] = compute_concept_metrics(
            model.schema, eval_norm, preds["c_act"], preds["c_gt_norm"], preds["c_gt_raw"], preds["c_mask"]
        )

    if model.model_type in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"} and model.schema is not None:
        curves, excess_leakage, cf_matrix = run_interventions_and_counterfactuals(
            model, preds, class_names, val_thresholds, dev, batch_size=batch_size
        )
        result["interventions"] = curves
        result["excess_leakage"] = excess_leakage
        result["counterfactual_attributions"] = cf_matrix

    result.update(compute_leakage_probes(model.model_type, preds, schema=model.schema))

    target_out = out_path or (run_dir / f"eval_ptbxl_{split}.json")
    target_out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PTB-XL Fold-10 multi-label model, interventions, and leakage.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--n-mc", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    cache_dir = args.cache_dir or Path(cfg["data"]["cache_dir"])

    res = evaluate_run(
        run_dir=args.run_dir,
        cache_dir=cache_dir,
        split=args.split,
        n_mc=args.n_mc,
        n_boot=args.n_boot,
        batch_size=args.batch_size,
        out_path=args.out,
    )
    ov = res["overall"]
    cl = res["clean_0"]
    print(
        f"Evaluated {args.run_dir} ({args.split}, N={res['n_records']}, 0_clean={res['n_clean_0']}):\n"
        f"  Overall: macro_auroc={ov.get('macro_auroc')}, micro_auroc={ov.get('micro_auroc')}, "  # type: ignore[union-attr]
        f"macro_auprc={ov.get('macro_auprc')}, macro_f1={ov.get('macro_f1')}, ece={ov.get('mean_ece')}\n"  # type: ignore[union-attr]
        f"  0_clean: macro_auroc={cl.get('macro_auroc')}, macro_f1={cl.get('macro_f1')}"  # type: ignore[union-attr]
    )


if __name__ == "__main__":
    main()
