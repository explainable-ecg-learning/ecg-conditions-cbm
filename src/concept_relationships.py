"""Empirical, multivariate, and model-aligned Concept-Task Relationship Analysis.

Analyzes the 60-concept ``clinical_12lead`` physiological vocabulary across the 5 PTB-XL
``superdiagnostic`` cardiac conditions (``NORM``, ``MI``, ``STTC``, ``CD``, ``HYP``) on
PTB-XL (``train/val/test``) and external OOD cohorts (Georgia, Chapman-Shaoxing, CODE-15%):
  1. Per-concept univariate condition associations (AUROC, Cohen's d, Mardia circular R
     for frontal axes ``QRS_axis_deg`` / ``T_axis_deg`` / ``QRS_T_angle_deg``).
  2. 11-Group Multivariate Predictive Power (``Standalone`` & ``Leave-One-Group-Out`` [LOGO]
     fitted strictly on PTB-XL Train folds 1-8 with circular ``(sin theta, cos theta)`` expansion
     and evaluated on Fold 10 + Zero-Shot OOD).
  3. Cross-cohort OOD directional sign & effect-profile stability.
  4. ``60 x 60`` pairwise concept collinearity matrix & top correlated pairs.
  5. Trained CBM linear weight alignment (``cbm_independent``, ``cbm_sequential``, ``cbm_joint``
     at ``100 Hz`` & ``500 Hz``) vs. Ground-Truth LogisticRegression + paired 100/500 Hz cosine.

Usage:
    .venv/bin/python -m src.concept_relationships \
        --cache-dir data/cache/full --runs-dir runs/full --out-dir experiments/results
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import h5py
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.concepts.schema import (
    ConceptNormalizer,
    ConceptSchema,
    collapse_linear_weights_to_concepts,
    expand_linear_features_np,
    get_concept_schema,
)
from src.models.cbm import normalize_model_type
from src.utils import SUPERCLASS_NAMES

GROUP_LABELS: Dict[str, str] = {
    "1_wave_presence": "1. Wave Presence",
    "2_wave_durations": "2. Wave Durations",
    "3_intervals": "3. Intervals",
    "4_lead2_u_amps": "4. Lead-II & U Amps",
    "5_precordial_voltages": "5. Precordial Voltages",
    "6_axes_repol": "6. Axes & Repolarization",
    "7_rhythm_hrv": "7. Rhythm & HRV",
    "8_territorial_st_t": "8. Territorial ST / T",
    "9_q_waves": "9. Infarct Q-Waves",
    "10_conduction_hypertrophy": "10. Conduction & Hypertrophy",
    "11_rhythm_voltage": "11. Arrhythmia & Voltage",
}

CLINICAL_GROUP_ORDER: Tuple[str, ...] = (
    "1_wave_presence",
    "2_wave_durations",
    "3_intervals",
    "4_lead2_u_amps",
    "5_precordial_voltages",
    "6_axes_repol",
    "7_rhythm_hrv",
    "8_territorial_st_t",
    "9_q_waves",
    "10_conduction_hypertrophy",
    "11_rhythm_voltage",
)

COHORT_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("ptbxl_train", "PTB-XL Train (Folds 1-8)", "ptbxl_train.h5"),
    ("ptbxl_val", "PTB-XL Val (Fold 9)", "ptbxl_val.h5"),
    ("ptbxl_test", "PTB-XL Fold-10 Test", "ptbxl_test.h5"),
    ("ood_georgia_ecg", "Georgia 12-Lead ECG", "ood_georgia_ecg.h5"),
    ("ood_chapman_shaoxing", "Chapman-Shaoxing", "ood_chapman_shaoxing.h5"),
    ("ood_code15", "CODE-15%", "ood_code15.h5"),
)

OOD_COHORT_KEYS: Tuple[str, ...] = ("ood_georgia_ecg", "ood_chapman_shaoxing", "ood_code15")


def _sf(val: Any, ndigits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _fmt(val: Any, ndigits: int = 4) -> str:
    f = _sf(val, ndigits)
    return "—" if f is None else f"{f:.{ndigits}f}"


def _fmt_signed(val: Any, ndigits: int = 4) -> str:
    f = _sf(val, ndigits)
    return "—" if f is None else f"{f:+.{ndigits}f}"


def _pearsonr_safe(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    denom = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
    if denom <= 1e-12:
        return None
    return float(np.sum(xc * yc) / denom)


def _spearmanr_safe(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None
    rho, _ = stats.spearmanr(x, y)
    if rho is None or not math.isfinite(float(rho)):
        return None
    return float(rho)


def _cosine_safe(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx <= 1e-12 or ny <= 1e-12:
        return None
    return float(np.dot(x, y) / (nx * ny))


def mardia_circular_linear_r(theta_rad: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Compute Mardia's circular-linear correlation R in [0, 1] between angles (rad) and scalar y."""
    if theta_rad.size < 5 or float(np.std(y)) <= 1e-12:
        return None
    sin_t = np.sin(theta_rad)
    cos_t = np.cos(theta_rad)
    rcs = _pearsonr_safe(y, sin_t) or 0.0
    rcc = _pearsonr_safe(y, cos_t) or 0.0
    rsc = _pearsonr_safe(sin_t, cos_t) or 0.0
    denom = 1.0 - rsc * rsc
    if denom <= 1e-9:
        return None
    r2 = (rcc * rcc + rcs * rcs - 2.0 * rcc * rcs * rsc) / denom
    return float(math.sqrt(max(0.0, min(1.0, r2))))


def _load_cohort(
    h5_path: Path, schema: ConceptSchema, norm: ConceptNormalizer
) -> Optional[Dict[str, Any]]:
    if not h5_path.exists():
        return None
    with h5py.File(h5_path, "r") as f:
        raw91 = f["concepts_raw"][:].astype(np.float32)
        msk91 = f["concept_mask"][:].astype(np.float32)
        y_sup = f["y_super"][:].astype(np.float32)
        m_sup = f["mask_super"][:].astype(np.float32)
        is_clean = f["is_clean"][:].astype(np.uint8)
    raw = schema.slice_canonical(raw91)
    mask = schema.slice_canonical(msk91)
    norm_arr = norm.transform(raw, mask)
    return {
        "n": int(raw.shape[0]),
        "raw91": raw91,
        "msk91": msk91,
        "raw": raw,
        "mask": mask,
        "norm": norm_arr,
        "y": y_sup,
        "y_mask": m_sup,
        "is_clean": is_clean,
    }


def _pool_cohorts(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "n": sum(int(d["n"]) for d in items),
        "raw": np.concatenate([d["raw"] for d in items], axis=0),
        "mask": np.concatenate([d["mask"] for d in items], axis=0),
        "norm": np.concatenate([d["norm"] for d in items], axis=0),
        "y": np.concatenate([d["y"] for d in items], axis=0),
        "y_mask": np.concatenate([d["y_mask"] for d in items], axis=0),
        "is_clean": np.concatenate([d["is_clean"] for d in items], axis=0),
    }


def compute_univariate_associations(
    cohort: Dict[str, Any],
    schema: ConceptSchema,
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Compute per-concept x per-class Cohen's d / Mardia R and signed effect matrix (C, K)."""
    K = schema.num_concepts
    C = len(class_names)
    effect_mat = np.zeros((C, K), dtype=np.float64)
    auroc_mat = np.full((C, K), np.nan, dtype=np.float64)
    rows: List[Dict[str, Any]] = []

    raw = cohort["raw"]
    norm = cohort["norm"]
    c_msk = cohort["mask"] > 0.5
    y = cohort["y"] > 0.5
    y_msk = cohort["y_mask"] > 0.5

    for k, spec in enumerate(schema.specs):
        obs_k = c_msk[:, k] & np.isfinite(norm[:, k])
        per_class: Dict[str, Dict[str, Optional[float]]] = {}
        best_c = class_names[0]
        best_score = -1.0

        for ci, cname in enumerate(class_names):
            valid = obs_k & y_msk[:, ci]
            n_val = int(valid.sum())
            if n_val < 15:
                per_class[cname] = {"effect": None, "auroc": None, "n": n_val}
                continue
            yk = y[valid, ci].astype(int)
            if len(np.unique(yk)) < 2:
                per_class[cname] = {"effect": None, "auroc": None, "n": n_val}
                continue

            if spec.kind == "angle_deg":
                theta = norm[valid, k]
                r_mardia = mardia_circular_linear_r(theta, yk.astype(np.float64)) or 0.0
                # Signed sin-component direction for comparability across cohorts
                sin_val = np.sin(theta)
                pos = sin_val[yk == 1]
                neg = sin_val[yk == 0]
                sd = math.sqrt(0.5 * (float(np.var(pos)) + float(np.var(neg))))
                sign_d = 1.0 if (float(np.mean(pos)) - float(np.mean(neg))) >= 0 else -1.0
                eff = sign_d * r_mardia if sd >= 0 else r_mardia
                auc_sin = float(roc_auc_score(yk, sin_val))
                auc_cos = float(roc_auc_score(yk, np.cos(theta)))
                auc = max(auc_sin, 1.0 - auc_sin, auc_cos, 1.0 - auc_cos)
                score = abs(r_mardia)
            else:
                vals = norm[valid, k] if spec.kind == "continuous" else raw[valid, k]
                pos = vals[yk == 1]
                neg = vals[yk == 0]
                pooled_sd = math.sqrt(
                    ((len(pos) - 1) * float(np.var(pos)) + (len(neg) - 1) * float(np.var(neg)))
                    / max(len(pos) + len(neg) - 2, 1)
                )
                eff = (float(np.mean(pos)) - float(np.mean(neg))) / max(pooled_sd, 1e-6)
                raw_auc = float(roc_auc_score(yk, vals))
                auc = max(raw_auc, 1.0 - raw_auc)
                score = abs(eff)

            effect_mat[ci, k] = eff
            auroc_mat[ci, k] = auc
            per_class[cname] = {
                "effect": _sf(eff, 4),
                "auroc": _sf(auc, 4),
                "n": n_val,
            }
            if score > best_score:
                best_score = score
                best_c = cname

        rows.append(
            {
                "name": spec.name,
                "group": spec.group,
                "group_label": GROUP_LABELS.get(spec.group, spec.group),
                "kind": spec.kind,
                "unit": spec.unit,
                "obs_rate": _sf(float(obs_k.mean()), 4),
                "primary_condition": best_c,
                "max_abs_effect": _sf(best_score if best_score >= 0 else None, 4),
                "per_condition": per_class,
            }
        )

    return rows, effect_mat


def _fit_eval_multilabel_logreg(
    train_cohort: Dict[str, Any],
    eval_cohorts: Dict[str, Dict[str, Any]],
    specs: Sequence[Any],
    col_indices: Sequence[int],
    class_names: Sequence[str] = SUPERCLASS_NAMES,
    C_reg: float = 0.25,
    sub_schema_norm: Optional[Tuple[ConceptSchema, ConceptNormalizer]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[np.ndarray]]:
    """Fit 5 binary LogisticRegression models strictly on train_cohort with circular angle expansion."""
    if sub_schema_norm is not None:
        s_sch, s_nrm = sub_schema_norm
        sub_specs = list(s_sch.specs)
        x_tr_raw_norm = s_nrm.transform(s_sch.slice_canonical(train_cohort["raw91"]), s_sch.slice_canonical(train_cohort["msk91"]))
        X_tr = expand_linear_features_np(x_tr_raw_norm, sub_specs)
    else:
        sub_specs = [specs[i] for i in col_indices]
        X_tr = expand_linear_features_np(train_cohort["norm"][:, col_indices], sub_specs)
    y_tr = train_cohort["y"]
    ym_tr = train_cohort["y_mask"] > 0.5

    C_cls = len(class_names)
    clfs: List[Optional[LogisticRegression]] = []
    weights_exp = np.zeros((C_cls, X_tr.shape[1]), dtype=np.float64)

    for ci in range(C_cls):
        tr_ok = ym_tr[:, ci]
        y_c = (y_tr[tr_ok, ci] > 0.5).astype(int)
        if X_tr.shape[1] == 0 or len(np.unique(y_c)) < 2:
            clfs.append(None)
            continue
        clf = LogisticRegression(C=C_reg, max_iter=500, class_weight="balanced", random_state=42)
        clf.fit(X_tr[tr_ok], y_c)
        clfs.append(clf)
        weights_exp[ci] = clf.coef_[0]

    w_collapsed = (
        collapse_linear_weights_to_concepts(weights_exp, sub_specs, signed=True)
        if len(sub_specs) > 0
        else None
    )

    metrics_by_cohort: Dict[str, Dict[str, Any]] = {}
    for ckey, coh in eval_cohorts.items():
        if sub_schema_norm is not None:
            s_sch, s_nrm = sub_schema_norm
            x_ev_raw_norm = s_nrm.transform(s_sch.slice_canonical(coh["raw91"]), s_sch.slice_canonical(coh["msk91"]))
            X_ev = expand_linear_features_np(x_ev_raw_norm, sub_specs)
        else:
            X_ev = expand_linear_features_np(coh["norm"][:, col_indices], sub_specs)
        y_ev = coh["y"]
        ym_ev = coh["y_mask"] > 0.5
        per_class: Dict[str, Optional[float]] = {}
        aucs: List[float] = []
        for ci, cname in enumerate(class_names):
            clf = clfs[ci]
            ev_ok = ym_ev[:, ci]
            if clf is None or int(ev_ok.sum()) < 5:
                per_class[cname] = None
                continue
            y_c = (y_ev[ev_ok, ci] > 0.5).astype(int)
            if len(np.unique(y_c)) < 2:
                per_class[cname] = None
                continue
            prob = clf.predict_proba(X_ev[ev_ok])[:, 1]
            auc = float(roc_auc_score(y_c, prob))
            per_class[cname] = _sf(auc, 4)
            aucs.append(auc)
        metrics_by_cohort[ckey] = {
            "macro_auroc": _sf(float(np.mean(aucs)) if aucs else None, 4),
            "per_class": per_class,
        }

    return metrics_by_cohort, w_collapsed


def compute_group_and_schema_power(
    train_cohort: Dict[str, Any],
    test_cohort: Dict[str, Any],
    ood_cohorts: Dict[str, Dict[str, Any]],
    clinical_schema: ConceptSchema,
    norm91: ConceptNormalizer,
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """Compute Standalone & LOGO predictive power for all 3 concept tiers and physiological groups."""
    eval_map: Dict[str, Dict[str, Any]] = {"ptbxl_test": test_cohort, **ood_cohorts}

    def _pack_summary(m_by_coh: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        ood_vals = [
            float(m_by_coh[ok]["macro_auroc"])
            for ok in OOD_COHORT_KEYS
            if ok in m_by_coh and m_by_coh[ok].get("macro_auroc") is not None
        ]
        return {
            "ptbxl_test_macro_auroc": m_by_coh["ptbxl_test"]["macro_auroc"],
            "ptbxl_test_per_class": m_by_coh["ptbxl_test"]["per_class"],
            "ood_macro_avg_auroc": _sf(float(np.mean(ood_vals)) if ood_vals else None, 4),
            "ood_cohorts": {k: m_by_coh[k]["macro_auroc"] for k in OOD_COHORT_KEYS if k in m_by_coh},
        }

    schemas_out: Dict[str, Any] = {}
    full_weights: Optional[np.ndarray] = None

    for sname in ("minimal", "rich", "clinical_12lead"):
        sub_schema = get_concept_schema(sname, task="superdiagnostic")
        sub_norm = norm91.slice_to_schema(sub_schema)
        m_coh, w_s = _fit_eval_multilabel_logreg(
            train_cohort,
            eval_map,
            clinical_schema.specs,
            [],
            class_names=class_names,
            sub_schema_norm=(sub_schema, sub_norm),
        )
        schemas_out[sname] = {
            "num_concepts": sub_schema.num_concepts,
            **_pack_summary(m_coh),
        }
        if sname == "clinical_12lead":
            full_weights = w_s

    full_ptb_auc = float(schemas_out["clinical_12lead"]["ptbxl_test_macro_auroc"] or 0.0)
    full_ood_auc = float(schemas_out["clinical_12lead"]["ood_macro_avg_auroc"] or 0.0)
    full_pc = schemas_out["clinical_12lead"]["ptbxl_test_per_class"]

    K = clinical_schema.num_concepts
    groups_out: Dict[str, Any] = {}
    for gkey in CLINICAL_GROUP_ORDER:
        g_idxs = [i for i, sp in enumerate(clinical_schema.specs) if sp.group == gkey]
        if not g_idxs:
            continue
        rest_idxs = [i for i in range(K) if i not in set(g_idxs)]

        st_coh, _ = _fit_eval_multilabel_logreg(
            train_cohort, eval_map, clinical_schema.specs, g_idxs, class_names=class_names
        )
        lo_coh, _ = _fit_eval_multilabel_logreg(
            train_cohort, eval_map, clinical_schema.specs, rest_idxs, class_names=class_names
        )
        st_sum = _pack_summary(st_coh)
        lo_sum = _pack_summary(lo_coh)

        lo_ptb = float(lo_sum["ptbxl_test_macro_auroc"] or 0.0)
        lo_ood = float(lo_sum["ood_macro_avg_auroc"] or 0.0)
        per_class_drop: Dict[str, Optional[float]] = {}
        for cn in class_names:
            fc = full_pc.get(cn)
            lc = lo_sum["ptbxl_test_per_class"].get(cn)
            per_class_drop[cn] = _sf(fc - lc, 4) if (fc is not None and lc is not None) else None

        groups_out[gkey] = {
            "group": gkey,
            "label": GROUP_LABELS.get(gkey, gkey),
            "n_concepts": len(g_idxs),
            "concepts": [clinical_schema.specs[i].name for i in g_idxs],
            "standalone": st_sum,
            "logo": lo_sum,
            "logo_macro_auroc_drop": _sf(full_ptb_auc - lo_ptb, 4),
            "logo_ood_macro_auroc_drop": _sf(full_ood_auc - lo_ood, 4) if schemas_out["clinical_12lead"]["ood_macro_avg_auroc"] is not None else None,
            "logo_per_class_drop": per_class_drop,
        }

    return {"schemas": schemas_out, "groups": groups_out}, full_weights


def compute_cross_cohort_stability(
    ptb_test_effects: np.ndarray,
    ood_effects: Dict[str, np.ndarray],
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> Dict[str, Any]:
    """Compare concept->condition signed effect profiles between PTB-XL Fold 10 and OOD cohorts."""
    out: Dict[str, Any] = {}
    for ok, omat in ood_effects.items():
        per_cond: Dict[str, Any] = {}
        corrs: List[float] = []
        signs: List[float] = []
        for ci, cname in enumerate(class_names):
            v_ref = ptb_test_effects[ci]
            v_ood = omat[ci]
            valid = (np.abs(v_ref) > 1e-9) & (np.abs(v_ood) > 1e-9)
            if int(valid.sum()) < 5:
                per_cond[cname] = {"pearson_r": None, "sign_agreement": None, "n_concepts": int(valid.sum())}
                continue
            r = _pearsonr_safe(v_ref[valid], v_ood[valid])
            sa = float(np.mean(np.sign(v_ref[valid]) == np.sign(v_ood[valid])))
            if r is not None:
                corrs.append(r)
            signs.append(sa)
            per_cond[cname] = {
                "pearson_r": _sf(r, 4),
                "sign_agreement": _sf(sa, 4),
                "n_concepts": int(valid.sum()),
            }
        out[ok] = {
            "macro_profile_r": _sf(float(np.mean(corrs)) if corrs else None, 4),
            "macro_sign_agreement": _sf(float(np.mean(signs)) if signs else None, 4),
            "per_condition": per_cond,
        }
    return out


def compute_collinearity(
    cohort: Dict[str, Any], schema: ConceptSchema
) -> Dict[str, Any]:
    """Compute observed 60x60 pairwise Spearman correlations and top correlated pairs."""
    K = schema.num_concepts
    raw = cohort["raw"][:, :K]
    msk = (cohort["mask"][:, :K] > 0.5) & np.isfinite(raw)
    corr = np.eye(K, dtype=np.float64)
    pairs: List[Dict[str, Any]] = []

    for i in range(K):
        for j in range(i + 1, K):
            both = msk[:, i] & msk[:, j]
            n_b = int(both.sum())
            rho = _spearmanr_safe(raw[both, i], raw[both, j]) if n_b >= 10 else None
            val = 0.0 if rho is None else rho
            corr[i, j] = val
            corr[j, i] = val
            if rho is not None:
                pairs.append(
                    {
                        "concept_a": schema.specs[i].name,
                        "concept_b": schema.specs[j].name,
                        "spearman_rho": _sf(rho, 4),
                        "abs_rho": _sf(abs(rho), 4),
                        "n_obs": n_b,
                    }
                )
    pairs.sort(key=lambda d: float(d["abs_rho"] or 0.0), reverse=True)
    return {
        "concept_names": list(schema.names),
        "matrix": [[_sf(corr[i, j], 4) or 0.0 for j in range(K)] for i in range(K)],
        "top_pairs": pairs[:25],
    }


def _extract_model_linear_weights(
    run_dir: Path, clinical_schema: ConceptSchema
) -> Optional[Dict[str, Any]]:
    ckpt_path = run_dir / "best_model.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mtype = normalize_model_type(str(ckpt.get("model_type") or ckpt.get("config", {}).get("model", {}).get("type", "")))
    cset = str(ckpt.get("concept_set") or ckpt.get("config", {}).get("concepts", {}).get("concept_set", ""))
    task = str(ckpt.get("task") or ckpt.get("config", {}).get("training", {}).get("task", ""))
    if task != "superdiagnostic" or cset != "clinical_12lead":
        return None
    if mtype not in {"cbm_independent", "cbm_sequential", "cbm_joint"}:
        return None
    sd = ckpt.get("model_state_dict") or ckpt.get("model_state") or {}
    w_t = sd.get("task_head.classifier.weight")
    if w_t is None:
        return None
    w_np = collapse_linear_weights_to_concepts(w_t.detach().float().cpu().numpy(), clinical_schema.specs, signed=True)
    input_sr = int(ckpt.get("input_sr") or ckpt.get("config", {}).get("data", {}).get("sampling_rate", 100))
    return {
        "run_name": run_dir.name,
        "model_type": mtype,
        "input_sr": input_sr,
        "weights": w_np,
    }


def compute_model_alignment(
    runs_dir: Optional[Path],
    clinical_schema: ConceptSchema,
    gt_weights: Optional[np.ndarray],
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> Dict[str, Any]:
    """Compare trained superdiagnostic/clinical_12lead linear CBMs vs GT LogReg & paired models."""
    if runs_dir is None or not runs_dir.is_dir() or gt_weights is None:
        return {"runs": [], "pairwise": []}

    extracted: List[Dict[str, Any]] = []
    for p in sorted(runs_dir.iterdir()):
        if not p.is_dir():
            continue
        info = _extract_model_linear_weights(p, clinical_schema)
        if info is not None:
            extracted.append(info)

    run_rows: List[Dict[str, Any]] = []
    for item in extracted:
        w_m = item["weights"]
        per_cls_rho: Dict[str, Optional[float]] = {}
        per_cls_cos: Dict[str, Optional[float]] = {}
        rhos, coss = [], []
        for ci, cname in enumerate(class_names):
            r = _spearmanr_safe(w_m[ci], gt_weights[ci])
            co = _cosine_safe(w_m[ci], gt_weights[ci])
            per_cls_rho[cname] = _sf(r, 4)
            per_cls_cos[cname] = _sf(co, 4)
            if r is not None:
                rhos.append(r)
            if co is not None:
                coss.append(co)
        run_rows.append(
            {
                "run_name": item["run_name"],
                "model_type": item["model_type"],
                "input_sr": item["input_sr"],
                "mean_spearman_vs_gt": _sf(float(np.mean(rhos)) if rhos else None, 4),
                "mean_cosine_vs_gt": _sf(float(np.mean(coss)) if coss else None, 4),
                "per_class_spearman_vs_gt": per_cls_rho,
                "per_class_cosine_vs_gt": per_cls_cos,
            }
        )

    by_key = {(x["model_type"], x["input_sr"]): x for x in extracted}
    pairwise: List[Dict[str, Any]] = []
    pair_specs = [
        ("Ind vs Seq (100 Hz)", ("cbm_independent", 100), ("cbm_sequential", 100)),
        ("Ind vs Seq (500 Hz)", ("cbm_independent", 500), ("cbm_sequential", 500)),
        ("Sequential 100 vs 500 Hz", ("cbm_sequential", 100), ("cbm_sequential", 500)),
        ("Independent 100 vs 500 Hz", ("cbm_independent", 100), ("cbm_independent", 500)),
        ("Joint 100 vs 500 Hz", ("cbm_joint", 100), ("cbm_joint", 500)),
    ]
    for label, ka, kb in pair_specs:
        a = by_key.get(ka)
        b = by_key.get(kb)
        if a is None or b is None:
            continue
        coss = [_cosine_safe(a["weights"][ci], b["weights"][ci]) for ci in range(len(class_names))]
        rhos = [_spearmanr_safe(a["weights"][ci], b["weights"][ci]) for ci in range(len(class_names))]
        vc = [x for x in coss if x is not None]
        vr = [x for x in rhos if x is not None]
        pairwise.append(
            {
                "pair": label,
                "run_a": a["run_name"],
                "run_b": b["run_name"],
                "mean_cosine": _sf(float(np.mean(vc)) if vc else None, 4),
                "mean_spearman": _sf(float(np.mean(vr)) if vr else None, 4),
            }
        )

    return {"runs": run_rows, "pairwise": pairwise}


def run_relationship_analysis(
    cache_dir: Path,
    runs_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full empirical, multivariate LOGO, OOD, collinearity, and model-alignment analysis."""
    schema = get_concept_schema("clinical_12lead", task="superdiagnostic")
    norm91 = ConceptNormalizer.load(cache_dir / "normalizer_91.json")
    norm_clin = norm91.slice_to_schema(schema)

    cohorts: Dict[str, Dict[str, Any]] = {}
    for ckey, _, fname in COHORT_SPECS:
        loaded = _load_cohort(cache_dir / fname, schema, norm_clin)
        if loaded is not None:
            cohorts[ckey] = loaded

    if "ptbxl_train" not in cohorts or "ptbxl_test" not in cohorts:
        raise FileNotFoundError(f"Missing ptbxl_train.h5 or ptbxl_test.h5 in {cache_dir}")

    ptb_all = _pool_cohorts([cohorts[k] for k in ("ptbxl_train", "ptbxl_val", "ptbxl_test") if k in cohorts])
    ood_map = {k: cohorts[k] for k in OOD_COHORT_KEYS if k in cohorts}

    uni_rows, ptb_test_effects = compute_univariate_associations(cohorts["ptbxl_test"], schema)
    uni_all_rows, _ = compute_univariate_associations(ptb_all, schema)

    ood_effects: Dict[str, np.ndarray] = {}
    for ok, ocoh in ood_map.items():
        _, oeff = compute_univariate_associations(ocoh, schema)
        ood_effects[ok] = oeff

    power_res, gt_weights = compute_group_and_schema_power(
        cohorts["ptbxl_train"], cohorts["ptbxl_test"], ood_map, schema, norm91
    )
    stability = compute_cross_cohort_stability(ptb_test_effects, ood_effects)
    collinearity = compute_collinearity(cohorts["ptbxl_test"], schema)
    alignment = compute_model_alignment(runs_dir, schema, gt_weights)

    payload: Dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "schema": schema.name,
        "num_concepts": schema.num_concepts,
        "class_names": list(SUPERCLASS_NAMES),
        "cohort_counts": {k: int(v["n"]) for k, v in cohorts.items()},
        "univariate_ptbxl_test": uni_rows,
        "univariate_ptbxl_all": uni_all_rows,
        "predictive_power": power_res,
        "cross_cohort_stability": stability,
        "collinearity": collinearity,
        "model_alignment": alignment,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "concept_task_relationships.json").write_text(json.dumps(payload, indent=2) + "\n")
        _write_markdown(payload, out_dir / "concept_task_relationships.md")

    return payload


def _write_markdown(payload: Dict[str, Any], md_path: Path) -> None:
    lines: List[str] = [
        "# Concept-Task Relationship & 11-Group LOGO Analysis (`clinical_12lead` x `superdiagnostic`)",
        "",
        "Fitted strictly on PTB-XL Train (Folds 1-8) with circular `(sin theta, cos theta)` expansion for axes, and evaluated on PTB-XL Fold 10 and zero-shot OOD cohorts.",
        "",
        "## 1. Schema Tier Predictive Power (Linear LogisticRegression, Train Folds 1-8 -> Fold 10 & OOD)",
        "",
        "| Schema Tier | #C | PTB-XL Fold-10 Macro AUROC | NORM | MI | STTC | CD | HYP | OOD Macro Avg AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sname, entry in payload["predictive_power"]["schemas"].items():
        pc = entry["ptbxl_test_per_class"]
        lines.append(
            f"| `{sname}` | {entry['num_concepts']} | {_fmt(entry['ptbxl_test_macro_auroc'])} | "
            f"{_fmt(pc.get('NORM'))} | {_fmt(pc.get('MI'))} | {_fmt(pc.get('STTC'))} | "
            f"{_fmt(pc.get('CD'))} | {_fmt(pc.get('HYP'))} | {_fmt(entry['ood_macro_avg_auroc'])} |"
        )

    lines.extend([
        "",
        "## 2. 11-Group Standalone vs. Leave-One-Group-Out (LOGO) Drops",
        "",
        "| Physiological Group | #C | Standalone Fold-10 AUROC | Standalone OOD AUROC | LOGO Fold-10 AUROC Drop | LOGO OOD AUROC Drop | Max Per-Class Drop |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for gkey, g in payload["predictive_power"]["groups"].items():
        pcd = g["logo_per_class_drop"]
        best_cls = max(pcd.items(), key=lambda kv: abs(kv[1] or 0.0)) if pcd else ("—", None)
        lines.append(
            f"| {g['label']} | {g['n_concepts']} | {_fmt(g['standalone']['ptbxl_test_macro_auroc'])} | "
            f"{_fmt(g['standalone']['ood_macro_avg_auroc'])} | {_fmt_signed(g['logo_macro_auroc_drop'])} | "
            f"{_fmt_signed(g['logo_ood_macro_auroc_drop'])} | {best_cls[0]} ({_fmt_signed(best_cls[1])}) |"
        )

    lines.extend([
        "",
        "## 3. Cross-Cohort OOD Biomarker Profile Consistency (vs. PTB-XL Fold 10)",
        "",
        "| OOD Cohort | Macro Profile r | Macro Sign Agreement |",
        "|---|---:|---:|",
    ])
    for ok, st in payload["cross_cohort_stability"].items():
        lines.append(f"| `{ok}` | {_fmt(st.get('macro_profile_r'))} | {_fmt(st.get('macro_sign_agreement'))} |")

    if payload["model_alignment"]["runs"]:
        lines.extend([
            "",
            "## 4. Trained Linear CBM Weight Alignment vs. Ground-Truth LogisticRegression",
            "",
            "| Run | Model | SR | Mean Spearman rho vs. GT | Mean Cosine vs. GT |",
            "|---|---|---:|---:|---:|",
        ])
        for rr in payload["model_alignment"]["runs"]:
            lines.append(
                f"| `{rr['run_name']}` | `{rr['model_type']}` | {rr['input_sr']} Hz | "
                f"{_fmt(rr['mean_spearman_vs_gt'])} | {_fmt(rr['mean_cosine_vs_gt'])} |"
            )

    if payload["model_alignment"]["pairwise"]:
        lines.extend([
            "",
            "## 5. Pairwise Model Weight Consistency (`cbm_independent` vs. `cbm_sequential` & `100` vs. `500 Hz`)",
            "",
            "| Pair | Run A | Run B | Mean Cosine | Mean Spearman rho |",
            "|---|---|---|---:|---:|",
        ])
        for pr in payload["model_alignment"]["pairwise"]:
            lines.append(
                f"| {pr['pair']} | `{pr['run_a']}` | `{pr['run_b']}` | "
                f"{_fmt(pr['mean_cosine'])} | {_fmt(pr['mean_spearman'])} |"
            )

    md_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze empirical & model-aligned concept-task relationships.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/full"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/full"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()
    res = run_relationship_analysis(args.cache_dir, runs_dir=args.runs_dir, out_dir=args.out_dir)
    print(
        f"Saved concept_task_relationships -> {args.out_dir} "
        f"(cohorts={len(res['cohort_counts'])}, aligned_models={len(res['model_alignment']['runs'])})"
    )


if __name__ == "__main__":
    main()
