"""Shared utilities: seeding, condition task label vocabularies, multi-label metrics, calibration & bootstrap CIs."""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

CANONICAL_LEADS: Tuple[str, ...] = (
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

TASK_NAMES: Tuple[str, ...] = ("superdiagnostic", "subdiagnostic", "rhythm")

SUPERCLASS_NAMES: List[str] = ["NORM", "MI", "STTC", "CD", "HYP"]

SUBCLASS_NAMES: List[str] = [
    "AMI", "CLBBB", "CRBBB", "ILBBB", "IMI", "IRBBB", "ISCA", "ISCI", "ISC_",
    "IVCD", "LAFB/LPFB", "LAO/LAE", "LMI", "LVH", "NORM", "NST_", "PMI",
    "RAO/RAE", "RVH", "SEHYP", "STTC", "WPW", "_AVB",
]

RHYTHM_NAMES: List[str] = [
    "AFIB", "AFLT", "BIGU", "PACE", "PSVT", "SARRH",
    "SBRAD", "SR", "STACH", "SVARR", "SVTAC", "TRIGU",
]

TASK_CLASS_NAMES: Dict[str, List[str]] = {
    "superdiagnostic": SUPERCLASS_NAMES,
    "subdiagnostic": SUBCLASS_NAMES,
    "rhythm": RHYTHM_NAMES,
}


def get_task_class_names(task: str) -> List[str]:
    """Return the ordered list of target class names for a condition classification task."""
    key = task.strip().lower()
    if key not in TASK_CLASS_NAMES:
        raise ValueError(f"Unknown task '{task}'. Expected one of {TASK_NAMES}")
    return list(TASK_CLASS_NAMES[key])


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set RNG seeds across Python, NumPy, and PyTorch and enable TF32 on Ampere+ GPUs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def parse_sex_is_male(raw: object, source: str) -> Optional[int]:
    """Map dataset-specific sex encodings to harmonized binary ``sex_is_male`` (1=Male, 0=Female)."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    src = source.strip().lower()
    if src == "ptbxl":
        try:
            v = int(float(raw))
        except (TypeError, ValueError):
            return None
        if v == 0:
            return 1
        if v == 1:
            return 0
        return None

    if src == "code15":
        if isinstance(raw, (bool, np.bool_)):
            return 1 if bool(raw) else 0
        s = str(raw).strip().lower()
        if s in {"true", "1", "1.0", "m", "male"}:
            return 1
        if s in {"false", "0", "0.0", "f", "female"}:
            return 0
        return None

    s = str(raw).strip().lower()
    if s in {"m", "male"}:
        return 1
    if s in {"f", "female"}:
        return 0
    return None


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error for binary classification probabilities."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_brier(probs: np.ndarray, targets: np.ndarray) -> float:
    """Brier score (mean squared error of predicted probabilities vs binary targets)."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def tune_multilabel_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_mask: Optional[np.ndarray] = None,
    grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Tune per-class F1-maximizing probability thresholds on validation predictions."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.ndim != 2 or yp.shape != yt.shape:
        raise ValueError(f"Expected matching 2D arrays, got {yt.shape} vs {yp.shape}")
    tm = np.ones_like(yt, dtype=bool) if target_mask is None else (np.asarray(target_mask) > 0.5)
    c_num = yt.shape[1]
    thr_grid = np.linspace(0.05, 0.95, 91) if grid is None else np.asarray(grid, dtype=np.float64)
    best_thrs = np.full(c_num, 0.5, dtype=np.float32)

    for c in range(c_num):
        valid = tm[:, c] & np.isfinite(yt[:, c]) & np.isfinite(yp[:, c])
        if valid.sum() < 2:
            continue
        yc = (yt[valid, c] >= 0.5).astype(np.int64)
        pc = yp[valid, c]
        if yc.sum() == 0 or yc.sum() == len(yc):
            continue
        # Vectorized threshold scan: (G, N_valid)
        preds = pc[None, :] >= thr_grid[:, None]
        tp = np.sum(preds & (yc[None, :] == 1), axis=1).astype(np.float64)
        fp = np.sum(preds & (yc[None, :] == 0), axis=1).astype(np.float64)
        fn = np.sum((~preds) & (yc[None, :] == 1), axis=1).astype(np.float64)
        denom = 2.0 * tp + fp + fn
        f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
        best_idx = int(np.argmax(f1s))
        best_thrs[c] = float(thr_grid[best_idx])

    return best_thrs


def _compute_single_pass_metrics(
    yt: np.ndarray,
    yp: np.ndarray,
    tm: np.ndarray,
    class_names: Sequence[str],
    thrs: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, object]]]:
    """Compute aggregate + per-class metrics without bootstrap resampling."""
    c_num = len(class_names)
    per_class: Dict[str, Dict[str, object]] = {}
    aurocs: List[float] = []
    auprcs: List[float] = []
    f1s: List[float] = []
    eces: List[float] = []
    briers: List[float] = []

    flat_y: List[np.ndarray] = []
    flat_p: List[np.ndarray] = []
    flat_pred: List[np.ndarray] = []

    for c, cname in enumerate(class_names):
        valid = tm[:, c] & np.isfinite(yt[:, c]) & np.isfinite(yp[:, c])
        n_valid = int(valid.sum())
        if n_valid == 0:
            per_class[cname] = {
                "n_valid": 0, "n_pos": 0, "prevalence": None,
                "auroc": None, "auprc": None, "f1": None, "ece": None, "brier": None,
                "threshold": float(thrs[c]),
            }
            continue

        yc = (yt[valid, c] >= 0.5).astype(np.int64)
        pc = np.clip(yp[valid, c], 0.0, 1.0)
        pred_c = (pc >= float(thrs[c])).astype(np.int64)
        n_pos = int(yc.sum())
        prev = float(n_pos / n_valid)

        flat_y.append(yc)
        flat_p.append(pc)
        flat_pred.append(pred_c)

        has_both = (0 < n_pos < n_valid)
        auroc = float(roc_auc_score(yc, pc)) if has_both else None
        auprc = float(average_precision_score(yc, pc)) if n_pos > 0 else None
        f1 = float(f1_score(yc, pred_c, zero_division=0)) if n_pos > 0 else None
        ece = compute_ece(pc, yc)
        brier = compute_brier(pc, yc)

        if auroc is not None:
            aurocs.append(auroc)
        if auprc is not None:
            auprcs.append(auprc)
        if f1 is not None:
            f1s.append(f1)
        eces.append(ece)
        briers.append(brier)

        per_class[cname] = {
            "n_valid": n_valid,
            "n_pos": n_pos,
            "prevalence": prev,
            "auroc": auroc,
            "auprc": auprc,
            "f1": f1,
            "ece": ece,
            "brier": brier,
            "threshold": float(thrs[c]),
        }

    if flat_y:
        fy = np.concatenate(flat_y)
        fp = np.concatenate(flat_p)
        fpred = np.concatenate(flat_pred)
        n_pos_tot = int(fy.sum())
        has_both_tot = (0 < n_pos_tot < len(fy))
        micro_auroc = float(roc_auc_score(fy, fp)) if has_both_tot else float("nan")
        micro_auprc = float(average_precision_score(fy, fp)) if n_pos_tot > 0 else float("nan")
        micro_f1 = float(f1_score(fy, fpred, zero_division=0)) if n_pos_tot > 0 else float("nan")
        micro_ece = compute_ece(fp, fy)
        micro_brier = compute_brier(fp, fy)
    else:
        micro_auroc = micro_auprc = micro_f1 = micro_ece = micro_brier = float("nan")

    agg = {
        "macro_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "macro_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "macro_ece": float(np.mean(eces)) if eces else float("nan"),
        "macro_brier": float(np.mean(briers)) if briers else float("nan"),
        "micro_auroc": micro_auroc,
        "micro_auprc": micro_auprc,
        "micro_f1": micro_f1,
        "micro_ece": micro_ece,
        "micro_brier": micro_brier,
    }
    return agg, per_class


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    thresholds: Optional[np.ndarray] = None,
    target_mask: Optional[np.ndarray] = None,
    compute_ci: bool = False,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute per-class & Macro/Micro AUROC, AUPRC, F1, ECE, Brier with optional 95% record-level bootstrap CIs."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    c_num = len(class_names)
    if yt.ndim != 2 or yp.shape != yt.shape or yt.shape[1] != c_num:
        raise ValueError(f"Expected shape (N, {c_num}), got y_true={yt.shape}, y_prob={yp.shape}")

    tm = np.ones_like(yt, dtype=bool) if target_mask is None else (np.asarray(target_mask) > 0.5)
    thrs = np.full(c_num, 0.5, dtype=np.float64) if thresholds is None else np.asarray(thresholds, dtype=np.float64)

    agg, per_class = _compute_single_pass_metrics(yt, yp, tm, class_names, thrs)
    result: Dict[str, object] = {
        **agg,
        "per_class": per_class,
        "n_records": int(yt.shape[0]),
        "num_classes": int(c_num),
    }

    if compute_ci and yt.shape[0] >= 2 and n_boot > 0:
        rng = np.random.default_rng(seed)
        n = yt.shape[0]
        boot_agg: Dict[str, List[float]] = {k: [] for k in agg}
        boot_cls: Dict[str, Dict[str, List[float]]] = {
            cname: {"auroc": [], "auprc": [], "f1": []} for cname in class_names
        }
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            b_agg, b_pc = _compute_single_pass_metrics(yt[idx], yp[idx], tm[idx], class_names, thrs)
            for k, v in b_agg.items():
                if np.isfinite(v):
                    boot_agg[k].append(float(v))
            for cname in class_names:
                for mkey in ("auroc", "auprc", "f1"):
                    mv = b_pc[cname][mkey]
                    if mv is not None and np.isfinite(mv):
                        boot_cls[cname][mkey].append(float(mv))

        ci_agg: Dict[str, List[float]] = {}
        for k, point in agg.items():
            vals = boot_agg[k]
            if vals and np.isfinite(point):
                lo, hi = np.percentile(vals, [2.5, 97.5])
                ci_agg[k] = [float(point), float(lo), float(hi)]
            else:
                ci_agg[k] = [float(point), float(point), float(point)]
        result["ci_95"] = ci_agg

        for cname in class_names:
            cls_ci: Dict[str, Optional[List[float]]] = {}
            for mkey in ("auroc", "auprc", "f1"):
                pt = per_class[cname][mkey]
                vals = boot_cls[cname][mkey]
                if pt is not None and vals:
                    lo, hi = np.percentile(vals, [2.5, 97.5])
                    cls_ci[mkey] = [float(pt), float(lo), float(hi)]
                else:
                    cls_ci[mkey] = None
            per_class[cname]["ci_95"] = cls_ci

    return result


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute point estimate and 95% record-level percentile bootstrap CI."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    point = float(metric_fn(yt, yp))
    n = len(yt)
    if n < 2 or n_boot <= 0:
        return point, point, point
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(metric_fn(yt[idx], yp[idx]))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if not vals:
        return point, point, point
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)
