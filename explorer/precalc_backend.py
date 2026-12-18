"""Zero-PyTorch, zero-HDF5 pure-NumPy backend over chunked precalculated Explorer artifacts."""
from __future__ import annotations

import gzip
import json
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import HTTPException

CANONICAL_91_NAMES: Tuple[str, ...] = (
    # 0..5: Wave Presence
    "P_present", "Q_present", "R_present", "S_present", "T_present", "U_present",
    # 6..11: Wave Durations
    "P_dur", "Q_dur", "R_dur", "S_dur", "T_dur", "U_dur",
    # 12..17: Intervals
    "PR_dur", "QRS_dur", "ST_dur", "QT_dur", "QTc_Bazett", "QTc_Fridericia",
    # 18..23: Lead-II + U Amplitudes
    "P_amp_II", "Q_amp_II", "R_amp_II", "S_amp_II", "T_amp_II", "U_amp_V2V3",
    # 24..29: Precordial Voltages
    "R_amp_V5", "S_amp_V1", "Sokolow_Lyon", "Cornell_voltage", "T_amp_V2", "T_amp_V5",
    # 30..34: Axes & Repolarization
    "QRS_axis_deg", "T_axis_deg", "QRS_T_angle_deg", "ST_dev_ant", "T_symmetry",
    # 35..37: Rhythm & HRV
    "HR_bpm", "RR_std_ms", "RMSSD_ms",
    # 38..43: Territorial ST & T-Wave
    "ST_dev_inf", "ST_dev_lat", "ST_dev_max_abs", "T_amp_inf", "T_amp_lat", "T_inv_count",
    # 44..49: Territorial Pathological Q-Waves
    "Q_amp_inf", "Q_amp_ant", "Q_amp_lat", "Q_R_ratio_inf", "Q_R_ratio_ant", "Q_R_ratio_lat",
    # 50..56: Conduction & Hypertrophy Voltages
    "R_amp_V1", "R_S_ratio_V1", "S_amp_V6", "R_amp_aVL", "QRS_net_V1", "QRS_net_V6", "P_term_V1",
    # 57..59: Arrhythmia & Low-Voltage Markers
    "RR_cv", "pNN50", "QRS_rms_limb",
    # 60..63: Extra Interval Presence Fractions
    "PR_present", "QRS_present", "ST_present", "QT_present",
    # 64..78: De-Leaked SCP Form Flags (15)
    "SCP_ABQRS", "SCP_HVOLT", "SCP_INVT", "SCP_LOWT", "SCP_LPR", "SCP_LVOLT", "SCP_NT_",
    "SCP_PAC", "SCP_PRC(S)", "SCP_PVC", "SCP_QWAVE", "SCP_STD_", "SCP_STE_", "SCP_TAB_", "SCP_VCLVH",
    # 79..90: SCP Rhythm Flags (12)
    "SCP_AFIB", "SCP_AFLT", "SCP_BIGU", "SCP_PACE", "SCP_PSVT", "SCP_SARRH",
    "SCP_SBRAD", "SCP_SR", "SCP_STACH", "SCP_SVARR", "SCP_SVTAC", "SCP_TRIGU",
)
CANONICAL_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CANONICAL_91_NAMES)}
CANONICAL_NAME_SET = set(CANONICAL_91_NAMES)

DATASET_ALIASES: Dict[str, str] = {
    "georgia_ecg": "ood_georgia_ecg",
    "chapman_shaoxing": "ood_chapman_shaoxing",
    "code15": "ood_code15",
}

CANONICAL_LEADS: Tuple[str, ...] = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
CONCEPT_SET_NAMES: Tuple[str, ...] = ("minimal", "rich", "clinical_12lead", "hybrid")
TASK_NAMES: Tuple[str, ...] = ("superdiagnostic", "subdiagnostic", "rhythm")
SUPERCLASS_NAMES: Tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
SUBCLASS_NAMES: Tuple[str, ...] = (
    "AMI", "CLBBB", "CRBBB", "ILBBB", "IMI", "IRBBB", "ISCA", "ISCI", "ISC_",
    "IVCD", "LAFB/LPFB", "LAO/LAE", "LMI", "LVH", "NORM", "NST_", "PMI",
    "RAO/RAE", "RVH", "SEHYP", "STTC", "WPW", "_AVB",
)
RHYTHM_NAMES: Tuple[str, ...] = (
    "AFIB", "AFLT", "BIGU", "PACE", "PSVT", "SARRH",
    "SBRAD", "SR", "STACH", "SVARR", "SVTAC", "TRIGU",
)
TASK_CLASS_NAMES: Dict[str, Tuple[str, ...]] = {
    "superdiagnostic": SUPERCLASS_NAMES,
    "subdiagnostic": SUBCLASS_NAMES,
    "rhythm": RHYTHM_NAMES,
}

# Exact parity with src/concepts/interventions.py
WAVE_DEPENDENTS: Dict[str, Tuple[str, ...]] = {
    "P_present": ("P_dur", "P_amp_II", "P_term_V1", "PR_dur", "PR_present"),
    "Q_present": (
        "Q_dur", "Q_amp_II", "Q_amp_inf", "Q_amp_ant", "Q_amp_lat",
        "Q_R_ratio_inf", "Q_R_ratio_ant", "Q_R_ratio_lat",
    ),
    "R_present": (
        "R_dur", "R_amp_II", "R_amp_V5", "R_amp_V1", "R_amp_aVL",
        "R_S_ratio_V1", "QRS_net_V1", "QRS_net_V6", "Sokolow_Lyon", "Cornell_voltage", "QRS_rms_limb",
        "QRS_dur", "QRS_present", "PR_dur", "PR_present", "QT_dur", "QT_present",
    ),
    "S_present": ("S_dur", "S_amp_II", "S_amp_V1", "S_amp_V6"),
    "T_present": (
        "T_dur", "T_amp_II", "T_amp_V2", "T_amp_V5", "T_amp_inf", "T_amp_lat",
        "T_inv_count", "T_symmetry", "ST_dur", "ST_present",
        "QT_dur", "QT_present", "QTc_Bazett", "QTc_Fridericia",
    ),
    "U_present": ("U_dur", "U_amp_V2V3"),
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _sigmoid(x: float) -> float:
    c = _clamp(x, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-c))


def _wrap_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _is_prob_kind(kind: str) -> bool:
    return kind in {"presence", "binary"}


def transform_single(val: float, spec: Dict[str, Any], norm: Optional[Dict[str, Any]], k: int) -> float:
    kind = spec["kind"]
    if _is_prob_kind(kind):
        return _clamp(val, 0.0, 1.0)
    if kind == "angle_deg":
        return _wrap_deg(val) * (math.pi / 180.0)
    if norm is None:
        return float(val)
    lo = float(norm["lo"][k])
    hi = float(norm["hi"][k])
    mean = float(norm["mean"][k])
    std = float(norm["std"][k]) or 1.0
    clip_z = float(norm.get("clip_z", 4.0))
    clipped = _clamp(val, lo, hi)
    return _clamp((clipped - mean) / std, -clip_z, clip_z)


def inverse_transform_single(val_norm: float, spec: Dict[str, Any], norm: Optional[Dict[str, Any]], k: int) -> float:
    kind = spec["kind"]
    if _is_prob_kind(kind):
        return _clamp(val_norm, 0.0, 1.0)
    if kind == "angle_deg":
        return _wrap_deg(float(val_norm) * (180.0 / math.pi))
    if norm is None:
        return _clamp(val_norm, float(spec["clamp_lo"]), float(spec["clamp_hi"]))
    std = float(norm["std"][k]) or 1.0
    mean = float(norm["mean"][k])
    return _clamp(float(val_norm) * std + mean, float(spec["clamp_lo"]), float(spec["clamp_hi"]))


def normalizer_transform_np(
    values_raw: np.ndarray,
    mask: np.ndarray,
    norm: Optional[Dict[str, Any]],
    specs: List[Dict[str, Any]],
) -> np.ndarray:
    K = len(specs)
    out = np.zeros(K, dtype=np.float32)
    for k, spec in enumerate(specs):
        if mask[k] <= 0.5:
            out[k] = 0.0
        else:
            out[k] = transform_single(float(values_raw[k]), spec, norm, k)
    return out


def apply_coupling_np(
    values_raw: np.ndarray,
    mask: np.ndarray,
    overrides_raw: Dict[str, Optional[float]],
    specs: List[Dict[str, Any]],
    preserve_coupling: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy replica of `src.concepts.interventions.apply_intervention`."""
    vals = np.asarray(values_raw, dtype=np.float32).copy()
    msk = np.asarray(mask, dtype=np.float32).copy()
    name_to_idx = {s["name"]: i for i, s in enumerate(specs)}

    clean_overrides = {
        k: float(v)
        for k, v in (overrides_raw or {}).items()
        if v is not None and math.isfinite(float(v)) and k in name_to_idx
    }
    pinned = set(clean_overrides.keys())

    # 1. Explicit overrides clamped to schema bounds
    for name, raw_val in clean_overrides.items():
        idx = name_to_idx[name]
        spec = specs[idx]
        if spec["kind"] == "angle_deg":
            v = _wrap_deg(raw_val)
        else:
            v = _clamp(raw_val, float(spec["clamp_lo"]), float(spec["clamp_hi"]))
        vals[idx] = v
        msk[idx] = 1.0

    # 2. Physiological coupling rules
    if preserve_coupling:
        for pres_name, deps in WAVE_DEPENDENTS.items():
            if pres_name in pinned and pres_name in name_to_idx:
                p_idx = name_to_idx[pres_name]
                if vals[p_idx] < 0.5:
                    for dep in deps:
                        if dep in pinned or dep not in name_to_idx:
                            continue
                        d_idx = name_to_idx[dep]
                        if specs[d_idx]["kind"] == "presence":
                            vals[d_idx] = 0.0
                        else:
                            vals[d_idx] = 0.0
                            msk[d_idx] = 0.0

        # HR_bpm / QT_dur -> QTc_Fridericia & QTc_Bazett
        if ("HR_bpm" in pinned or "QT_dur" in pinned) and "HR_bpm" in name_to_idx and "QT_dur" in name_to_idx:
            hr_idx = name_to_idx["HR_bpm"]
            qt_idx = name_to_idx["QT_dur"]
            hr = _clamp(float(vals[hr_idx]), 35.0, 180.0)
            qt = float(vals[qt_idx])
            rr_s = 60.0 / hr
            valid = (msk[hr_idx] > 0.5) and (msk[qt_idx] > 0.5) and (qt > 0.0)
            if valid and "QTc_Fridericia" in name_to_idx and "QTc_Fridericia" not in pinned:
                idx = name_to_idx["QTc_Fridericia"]
                spec = specs[idx]
                vals[idx] = _clamp(qt / (rr_s ** (1.0 / 3.0)), float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                msk[idx] = 1.0
            if valid and "QTc_Bazett" in name_to_idx and "QTc_Bazett" not in pinned:
                idx = name_to_idx["QTc_Bazett"]
                spec = specs[idx]
                vals[idx] = _clamp(qt / math.sqrt(rr_s), float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                msk[idx] = 1.0

        # Territorial ST -> ST_dev_max_abs
        st_ter = ("ST_dev_ant", "ST_dev_inf", "ST_dev_lat")
        if any(t in pinned for t in st_ter) and "ST_dev_max_abs" in name_to_idx and "ST_dev_max_abs" not in pinned:
            valid_vals = [abs(float(vals[name_to_idx[t]])) for t in st_ter if t in name_to_idx and msk[name_to_idx[t]] > 0.5]
            if valid_vals:
                idx = name_to_idx["ST_dev_max_abs"]
                spec = specs[idx]
                vals[idx] = _clamp(max(valid_vals), float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                msk[idx] = 1.0

        # R_amp_V1 / S_amp_V1 -> R_S_ratio_V1 & QRS_net_V1
        if ("R_amp_V1" in pinned or "S_amp_V1" in pinned) and "R_amp_V1" in name_to_idx and "S_amp_V1" in name_to_idx:
            ri = name_to_idx["R_amp_V1"]
            si = name_to_idx["S_amp_V1"]
            if msk[ri] > 0.5 and msk[si] > 0.5:
                if "R_S_ratio_V1" in name_to_idx and "R_S_ratio_V1" not in pinned:
                    idx = name_to_idx["R_S_ratio_V1"]
                    spec = specs[idx]
                    ratio = float(vals[ri]) / max(abs(float(vals[si])), 0.05)
                    vals[idx] = _clamp(ratio, float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                    msk[idx] = 1.0
                if "QRS_net_V1" in name_to_idx and "QRS_net_V1" not in pinned:
                    idx = name_to_idx["QRS_net_V1"]
                    spec = specs[idx]
                    vals[idx] = _clamp(float(vals[ri]) + float(vals[si]), float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                    msk[idx] = 1.0

        # S_amp_V1 / R_amp_V5 -> Sokolow_Lyon
        if ("S_amp_V1" in pinned or "R_amp_V5" in pinned) and "S_amp_V1" in name_to_idx and "R_amp_V5" in name_to_idx:
            if "Sokolow_Lyon" in name_to_idx and "Sokolow_Lyon" not in pinned:
                si = name_to_idx["S_amp_V1"]
                ri = name_to_idx["R_amp_V5"]
                if msk[si] > 0.5 and msk[ri] > 0.5:
                    idx = name_to_idx["Sokolow_Lyon"]
                    spec = specs[idx]
                    sl = abs(float(vals[si])) + max(float(vals[ri]), 0.0)
                    vals[idx] = _clamp(sl, float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                    msk[idx] = 1.0

    return vals, msk


def _cem_embedding_k_np(
    c_pos_k: np.ndarray,
    c_neg_k: np.ndarray,
    w_cont_k: Optional[np.ndarray],
    kind: str,
    val_norm: float,
) -> np.ndarray:
    if _is_prob_kind(kind):
        gate = float(val_norm)
        return gate * c_pos_k + (1.0 - gate) * c_neg_k
    if kind == "angle_deg":
        theta = float(val_norm)
        gate = 0.5 * (1.0 + math.cos(theta))
        out = gate * c_pos_k + (1.0 - gate) * c_neg_k
        if w_cont_k is not None:
            out = out + math.sin(theta) * w_cont_k
        return out
    gate = _sigmoid(float(val_norm))
    out = gate * c_pos_k + (1.0 - gate) * c_neg_k
    if w_cont_k is not None:
        out = out + float(val_norm) * w_cont_k
    return out


def _expand_linear_features_np(
    c_used: np.ndarray,
    specs: List[Dict[str, Any]],
    expected_dim: Optional[int] = None,
) -> np.ndarray:
    K = len(specs)
    n_angles = sum(1 for s in specs if s.get("kind") == "angle_deg")
    if n_angles == 0 or (expected_dim is not None and expected_dim == K):
        return np.asarray(c_used, dtype=np.float64)
    parts: List[float] = []
    for k, spec in enumerate(specs):
        val = float(c_used[k])
        if spec.get("kind") == "angle_deg":
            parts.append(math.sin(val))
            parts.append(math.cos(val))
        else:
            parts.append(val)
    return np.asarray(parts, dtype=np.float64)


def build_head_input_np(
    model_meta: Dict[str, Any],
    c_used: np.ndarray,
    pred_entry: Dict[str, Any],
) -> Optional[np.ndarray]:
    head = model_meta.get("head") or {}
    kind = head.get("kind")
    if kind == "linear":
        specs = model_meta.get("schema_specs") or []
        task_w = head.get("task_w")
        exp_dim = len(task_w[0]) if (task_w and isinstance(task_w[0], list)) else None
        return _expand_linear_features_np(np.asarray(c_used, dtype=np.float64), specs, expected_dim=exp_dim)
    if kind == "cem_linear":
        c_pos = pred_entry.get("c_pos")
        c_neg = pred_entry.get("c_neg")
        if c_pos is None or c_neg is None:
            return None
        specs = model_meta.get("schema_specs", [])
        E = int(head.get("emb_size") or 16)
        w_cont = head.get("w_cont")
        parts: List[np.ndarray] = []
        for k, spec in enumerate(specs):
            ck = float(c_used[k])
            cp_k = np.asarray(c_pos[k], dtype=np.float64)
            cn_k = np.asarray(c_neg[k], dtype=np.float64)
            wc_k = np.asarray(w_cont[k], dtype=np.float64) if w_cont is not None else None
            parts.append(_cem_embedding_k_np(cp_k, cn_k, wc_k, spec["kind"], ck))
        return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float64)
    return None


def eval_head_np(
    model_meta: Dict[str, Any],
    c_used: np.ndarray,
    pred_entry: Dict[str, Any],
    record: Dict[str, Any],
    is_baseline: bool,
) -> List[Dict[str, Any]]:
    head = model_meta.get("head") or {}
    task = model_meta["task"]
    class_names = list(model_meta.get("class_names") or TASK_CLASS_NAMES.get(task, SUPERCLASS_NAMES))
    thresholds = list(model_meta.get("val_thresholds") or [0.5] * len(class_names))
    base_conds = pred_entry.get("conditions") or []
    true_vec = (record.get("targets") or {}).get(task) or [0] * len(class_names)
    mask_vec = (record.get("target_masks") or {}).get(task) or [1] * len(class_names)

    logits_override: Optional[np.ndarray] = None
    if not is_baseline and head.get("task_w") is not None and head.get("task_b") is not None:
        feat = build_head_input_np(model_meta, c_used, pred_entry)
        if feat is not None:
            w = np.asarray(head["task_w"], dtype=np.float64)
            b = np.asarray(head["task_b"], dtype=np.float64)
            logits_override = w @ feat + b

    conditions_list: List[Dict[str, Any]] = []
    for c_idx, cname in enumerate(class_names):
        b_item = base_conds[c_idx] if c_idx < len(base_conds) else {}
        if logits_override is not None:
            logit = float(logits_override[c_idx])
            prob = _sigmoid(logit)
            epi_std = 0.0
        else:
            prob = float(b_item.get("prob", 0.5))
            logit = float(b_item.get("logit", 0.0))
            epi_std = float(b_item.get("epistemic_std", 0.0)) if is_baseline else 0.0
        ale_std = math.sqrt(max(0.0, prob * (1.0 - prob)))
        tot_std = math.sqrt(epi_std * epi_std + ale_std * ale_std)
        thr = float(thresholds[c_idx]) if c_idx < len(thresholds) else 0.5
        conditions_list.append(
            {
                "name": cname,
                "prob": round(_safe_float(prob), 5),
                "logit": round(_safe_float(logit), 5),
                "epistemic_std": round(_safe_float(epi_std), 5),
                "aleatoric_std": round(_safe_float(ale_std), 5),
                "total_std": round(_safe_float(tot_std), 5),
                "threshold": round(_safe_float(thr, 0.5), 4),
                "pred_positive": bool(prob >= thr),
                "true_label": int(true_vec[c_idx]),
                "target_mask": int(mask_vec[c_idx]),
            }
        )
    return conditions_list


def compute_concept_weights_np(
    model_meta: Dict[str, Any],
    c_act: np.ndarray,
    pred_entry: Dict[str, Any],
) -> Optional[np.ndarray]:
    head = model_meta.get("head") or {}
    specs = model_meta.get("schema_specs") or []
    class_names = model_meta.get("class_names") or []
    K = len(specs)
    C = len(class_names)
    if not K or not C or head.get("task_w") is None or head.get("kind") == "non_bottleneck":
        return None
    W = np.asarray(head["task_w"], dtype=np.float64)
    if head.get("kind") == "linear":
        n_angles = sum(1 for s in specs if s.get("kind") == "angle_deg")
        if W.shape[1] == K:
            return W.T  # (K, C)
        if W.shape[1] == K + n_angles:
            out_lin = np.zeros((K, C), dtype=np.float64)
            col_idx = 0
            for k, spec in enumerate(specs):
                if spec.get("kind") == "angle_deg":
                    ck = float(c_act[k]) if k < len(c_act) else 0.0
                    out_lin[k] = W[:, col_idx] * math.cos(ck) - W[:, col_idx + 1] * math.sin(ck)
                    col_idx += 2
                else:
                    out_lin[k] = W[:, col_idx]
                    col_idx += 1
            return out_lin
        return None

    if head.get("kind") == "cem_linear" and pred_entry.get("c_pos") is not None and pred_entry.get("c_neg") is not None:
        E = int(head.get("emb_size") or 16)
        c_pos = np.asarray(pred_entry["c_pos"], dtype=np.float64)
        c_neg = np.asarray(pred_entry["c_neg"], dtype=np.float64)
        w_cont = np.asarray(head["w_cont"], dtype=np.float64) if head.get("w_cont") is not None else None
        out = np.zeros((K, C), dtype=np.float64)
        for k, spec in enumerate(specs):
            ck = float(c_act[k])
            if _is_prob_kind(spec["kind"]):
                de_dc = c_pos[k] - c_neg[k]
            elif spec["kind"] == "angle_deg":
                de_dc = (-0.5 * math.sin(ck)) * (c_pos[k] - c_neg[k])
                if w_cont is not None:
                    de_dc = de_dc + math.cos(ck) * w_cont[k]
            else:
                g = _sigmoid(ck)
                de_dc = (g * (1.0 - g)) * (c_pos[k] - c_neg[k])
                if w_cont is not None:
                    de_dc = de_dc + w_cont[k]
            out[k] = W[:, k * E : (k + 1) * E] @ de_dc
        return out
    return None


def build_infer_payload_np(
    model_meta: Dict[str, Any],
    record: Dict[str, Any],
    c_used: Optional[np.ndarray],
    is_baseline: bool,
    applied_raw: Optional[np.ndarray] = None,
    applied_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    pred_entry = (record.get("predictions") or {}).get(model_meta["run_name"], {})
    specs = model_meta.get("schema_specs") or []
    norm = model_meta.get("normalizer")
    class_names = list(model_meta.get("class_names") or TASK_CLASS_NAMES.get(model_meta["task"], SUPERCLASS_NAMES))
    c_act_base = np.asarray(pred_entry.get("c_act") or [], dtype=np.float64)
    c_std_base = np.asarray(pred_entry.get("c_total_std") or [], dtype=np.float64)

    c_active = c_used if c_used is not None and len(c_used) == len(specs) else c_act_base
    conditions_list = eval_head_np(model_meta, c_active, pred_entry, record, is_baseline=is_baseline)

    weights_mat = (
        compute_concept_weights_np(model_meta, c_active, pred_entry)
        if len(c_active) == len(specs) and len(specs) > 0
        else None
    )

    raw_91 = record.get("concepts_raw_91") or []
    msk_91 = record.get("concept_mask_91") or []
    concepts_list: List[Dict[str, Any]] = []
    if specs and norm is not None:
        for k, spec in enumerate(specs):
            ci = CANONICAL_INDEX.get(spec["name"])
            gt_raw = float(raw_91[ci]) if ci is not None and ci < len(raw_91) else 0.0
            gt_mask = float(msk_91[ci]) if ci is not None and ci < len(msk_91) else 0.0
            gt_norm = transform_single(gt_raw, spec, norm, k) if gt_mask > 0.5 else 0.0

            act_norm = float(c_active[k]) if k < len(c_active) else 0.0
            act_raw = (
                float(applied_raw[k])
                if applied_raw is not None
                else inverse_transform_single(act_norm, spec, norm, k)
            )
            if is_baseline:
                std_norm = float(c_std_base[k]) if k < len(c_std_base) else 0.0
            else:
                pinned_or_masked = applied_mask is not None and float(applied_mask[k]) > 0.5
                std_norm = 0.0 if pinned_or_masked else (float(c_std_base[k]) if k < len(c_std_base) else 0.0)

            w_row = (
                [round(_safe_float(weights_mat[k, c]), 5) for c in range(len(class_names))]
                if weights_mat is not None
                else None
            )
            concepts_list.append(
                {
                    "name": spec["name"],
                    "kind": spec["kind"],
                    "group": spec["group"],
                    "unit": spec["unit"],
                    "clamp_lo": float(spec["clamp_lo"]),
                    "clamp_hi": float(spec["clamp_hi"]),
                    "pred_raw": _safe_float(act_raw),
                    "pred_norm": _safe_float(act_norm),
                    "gt_raw": _safe_float(gt_raw),
                    "gt_norm": _safe_float(gt_norm),
                    "mask": _safe_float(gt_mask),
                    "std_norm": _safe_float(std_norm),
                    "weights": w_row,
                }
            )

    n_c = max(1, len(conditions_list))
    mean_epi = sum(c["epistemic_std"] for c in conditions_list) / n_c
    mean_ale = sum(c["aleatoric_std"] for c in conditions_list) / n_c
    mean_tot = sum(c["total_std"] for c in conditions_list) / n_c

    return {
        "run_name": model_meta["run_name"],
        "model_type": model_meta["model_type"],
        "concept_set": model_meta.get("concept_set", "none"),
        "task": model_meta["task"],
        "input_sr": int(model_meta.get("input_sr", 100)),
        "num_classes": len(class_names),
        "class_names": class_names,
        "conditions": conditions_list,
        "summary_metrics": {
            "mean_epistemic_std": round(mean_epi, 5),
            "mean_aleatoric_std": round(mean_ale, 5),
            "mean_total_std": round(mean_tot, 5),
            "n_true_positive": sum(1 for c in conditions_list if c["true_label"] > 0 and c["target_mask"] > 0),
            "n_pred_positive": sum(1 for c in conditions_list if c["pred_positive"]),
        },
        "concepts": concepts_list,
    }


def solve_counterfactual_np(
    model_meta: Dict[str, Any],
    record: Dict[str, Any],
    preset: Optional[Dict[str, Any]],
    target_cond: str,
    direction_in: str,
    max_concepts: int = 8,
    minset_only: bool = False,
    allowed_names: Optional[set[str]] = None,
    preserve_coupling: bool = True,
    auto_refine: bool = True,
) -> Dict[str, Any]:
    """Pure-NumPy counterfactual solver matching `explorer/app.py` 1-to-1."""
    pred_entry = (record.get("predictions") or {}).get(model_meta["run_name"], {})
    specs = model_meta.get("schema_specs") or []
    norm = model_meta.get("normalizer")
    class_names = list(model_meta.get("class_names") or TASK_CLASS_NAMES.get(model_meta["task"], SUPERCLASS_NAMES))
    thresholds = list(model_meta.get("val_thresholds") or [0.5] * len(class_names))
    c_act = np.asarray(pred_entry.get("c_act") or [], dtype=np.float32)

    baseline = build_infer_payload_np(model_meta, record, c_act, is_baseline=True)

    if not specs or norm is None or model_meta["model_type"] in {"blackbox", "multitask"}:
        zero_delta = {cname: 0.0 for cname in class_names}
        return {
            "supported": False,
            "reason": f"Model type '{model_meta['model_type']}' has no intervenable concept bottleneck.",
            "preset_id": preset["id"] if preset else None,
            "preset_label": None,
            "target_condition": target_cond,
            "direction": direction_in,
            "threshold": 0.5,
            "prob_before": baseline["conditions"][0]["prob"],
            "prob_after": baseline["conditions"][0]["prob"],
            "flipped": False,
            "reached_goal": False,
            "minset_only": bool(minset_only),
            "overrides_raw": {},
            "steered_concepts": [],
            "baseline": baseline,
            "intervened": baseline,
            "delta": {"probs": zero_delta, "max_abs_delta": 0.0},
            "applied_raw": {},
            "applied_mask": {},
        }

    ci = class_names.index(target_cond)
    thr = float(thresholds[ci]) if ci < len(thresholds) else 0.5
    prob_before = float(baseline["conditions"][ci]["prob"])
    if direction_in == "flip" and preset is None:
        eff_dir = "decrease" if prob_before >= thr else "increase"
    elif direction_in == "flip" and preset is not None:
        eff_dir = str(preset.get("direction", "increase"))
    else:
        eff_dir = direction_in
    sign = 1.0 if eff_dir == "increase" else -1.0
    goal = max(thr + 0.14, 0.70) if sign > 0 else min(thr - 0.14, 0.20)

    K = len(specs)
    name_to_idx = {s["name"]: k for k, s in enumerate(specs)}
    base_raw = np.array(
        [inverse_transform_single(float(c_act[k]), specs[k], norm, k) for k in range(K)],
        dtype=np.float32,
    )
    base_mask = np.ones(K, dtype=np.float32)

    overrides: Dict[str, float] = {}
    source_map: Dict[str, str] = {}
    if preset is not None:
        for cname, raw_val in (preset.get("clinical_overrides") or {}).items():
            if cname in name_to_idx and (allowed_names is None or cname in allowed_names):
                spec = specs[name_to_idx[cname]]
                overrides[cname] = (
                    _wrap_deg(float(raw_val))
                    if spec["kind"] == "angle_deg"
                    else _clamp(float(raw_val), float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                )
                source_map[cname] = "clinical_seed"

    def _eval_state(ov_dict: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        app_raw, app_mask = apply_coupling_np(
            base_raw, base_mask, ov_dict, specs, preserve_coupling=preserve_coupling
        )
        c_norm = normalizer_transform_np(app_raw, app_mask, norm, specs)
        fwd_mask = np.zeros(K, dtype=np.float32)
        c_used = np.empty(K, dtype=np.float32)
        for k, spec in enumerate(specs):
            coupled_ab = app_mask[k] < 0.5 and base_mask[k] > 0.5
            pinned_k = spec["name"] in ov_dict
            changed = abs(float(app_raw[k]) - float(base_raw[k])) > 1e-6 or coupled_ab
            if pinned_k or changed:
                fwd_mask[k] = 1.0
            c_used[k] = 0.0 if coupled_ab else (float(c_norm[k]) if (pinned_k or app_mask[k] > 0.5) else float(c_act[k]))
        conds = eval_head_np(model_meta, c_used, pred_entry, record, is_baseline=(len(ov_dict) == 0))
        return app_raw, app_mask, fwd_mask, c_used, float(conds[ci]["prob"])

    if overrides:
        cur_app_raw, cur_app_mask, cur_fwd_mask, cur_c, cur_p = _eval_state(overrides)
    else:
        cur_app_raw, cur_app_mask = base_raw.copy(), base_mask.copy()
        cur_fwd_mask = np.zeros(K, dtype=np.float32)
        cur_c = c_act.copy()
        cur_p = prob_before

    if auto_refine and not ((sign > 0 and cur_p >= goal) or (sign < 0 and cur_p <= goal)):
        head = model_meta.get("head") or {}
        is_cem = (
            head.get("kind") == "cem_linear"
            and pred_entry.get("c_pos") is not None
            and pred_entry.get("c_neg") is not None
        )
        E = int(head.get("emb_size") or 16)
        w_row = np.asarray((head.get("task_w") or [[]])[ci], dtype=np.float64)
        z_mag = 3.2 if is_cem else 3.0
        c_pos = np.asarray(pred_entry["c_pos"], dtype=np.float64) if is_cem else None
        c_neg = np.asarray(pred_entry["c_neg"], dtype=np.float64) if is_cem else None
        w_cont = np.asarray(head["w_cont"], dtype=np.float64) if (is_cem and head.get("w_cont") is not None) else None

        max_steps = max(1, min(24, int(max_concepts)))
        n_angles = sum(1 for s in specs if s.get("kind") == "angle_deg")
        has_lin_angles = (not is_cem) and n_angles > 0 and len(w_row) == (K + n_angles)
        lin_col_of_k: List[int] = []
        c_pos_idx = 0
        for spec in specs:
            lin_col_of_k.append(c_pos_idx)
            c_pos_idx += 2 if (has_lin_angles and spec.get("kind") == "angle_deg") else 1

        for _step in range(max_steps):
            if (sign > 0 and cur_p >= goal) or (sign < 0 and cur_p <= goal):
                break
            best_gain = 1e-4
            best_name: Optional[str] = None
            best_raw: Optional[float] = None

            for k, spec in enumerate(specs):
                if spec["name"] in overrides:
                    continue
                if allowed_names is not None and spec["name"] not in allowed_names:
                    continue
                if _is_prob_kind(spec["kind"]):
                    cands = [(0.0, 0.0), (1.0, 1.0)]
                elif spec["kind"] == "angle_deg":
                    cands = [(-135.0, -135.0 * math.pi / 180.0), (0.0, 0.0), (135.0, 135.0 * math.pi / 180.0)]
                else:
                    mu_k = float(norm["mean"][k])
                    sd_k = max(float(norm["std"][k]), 1e-6)
                    lo_r = _clamp(mu_k - z_mag * sd_k, float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                    hi_r = _clamp(mu_k + z_mag * sd_k, float(spec["clamp_lo"]), float(spec["clamp_hi"]))
                    cands = [
                        (lo_r, transform_single(lo_r, spec, norm, k)),
                        (hi_r, transform_single(hi_r, spec, norm, k)),
                    ]

                cur_ck = float(cur_c[k])
                if is_cem and c_pos is not None and c_neg is not None:
                    w_slice = w_row[k * E : (k + 1) * E]
                    wc_k = w_cont[k] if w_cont is not None else None
                    e_cur = _cem_embedding_k_np(c_pos[k], c_neg[k], wc_k, spec["kind"], cur_ck)
                    for cand_r, cand_n in cands:
                        e_cand = _cem_embedding_k_np(c_pos[k], c_neg[k], wc_k, spec["kind"], cand_n)
                        gain = sign * float(w_slice @ (e_cand - e_cur))
                        if gain > best_gain:
                            best_gain, best_name, best_raw = gain, spec["name"], cand_r
                elif has_lin_angles and spec.get("kind") == "angle_deg":
                    col_k = lin_col_of_k[k]
                    w_sin = float(w_row[col_k])
                    w_cos = float(w_row[col_k + 1])
                    cur_s, cur_co = math.sin(cur_ck), math.cos(cur_ck)
                    for cand_r, cand_n in cands:
                        gain = sign * (w_sin * (math.sin(cand_n) - cur_s) + w_cos * (math.cos(cand_n) - cur_co))
                        if gain > best_gain:
                            best_gain, best_name, best_raw = gain, spec["name"], cand_r
                else:
                    col_k = lin_col_of_k[k]
                    wk = float(w_row[col_k]) if col_k < len(w_row) else 0.0
                    for cand_r, cand_n in cands:
                        gain = sign * wk * (cand_n - cur_ck)
                        if gain > best_gain:
                            best_gain, best_name, best_raw = gain, spec["name"], cand_r

            if best_name is None or best_raw is None:
                break
            overrides[best_name] = float(best_raw)
            source_map[best_name] = "auto_steer"
            cur_app_raw, cur_app_mask, cur_fwd_mask, cur_c, cur_p = _eval_state(overrides)

    intervened = (
        build_infer_payload_np(
            model_meta, record, cur_c, is_baseline=False, applied_raw=cur_app_raw, applied_mask=cur_fwd_mask
        )
        if overrides
        else baseline
    )
    prob_after = float(intervened["conditions"][ci]["prob"])
    prob_deltas = {
        cname: round(float(intervened["conditions"][c_idx]["prob"] - baseline["conditions"][c_idx]["prob"]), 5)
        for c_idx, cname in enumerate(class_names)
    }
    max_abs = max((abs(v) for v in prob_deltas.values()), default=0.0)
    flipped = (prob_before >= thr) != (prob_after >= thr)
    reached_goal = (sign > 0 and prob_after >= goal) or (sign < 0 and prob_after <= goal)

    steered_concepts: List[Dict[str, Any]] = []
    rounded_overrides: Dict[str, float] = {}
    for cname, to_val in overrides.items():
        k = name_to_idx[cname]
        spec = specs[k]
        r_val = round(float(to_val), 4)
        rounded_overrides[cname] = r_val
        from_val = float(base_raw[k])
        steered_concepts.append(
            {
                "name": cname,
                "unit": spec["unit"],
                "group": spec["group"],
                "from_raw": round(from_val, 4),
                "to_raw": r_val,
                "delta_raw": round(r_val - from_val, 4),
                "source": source_map.get(cname, "auto_steer"),
            }
        )

    return {
        "supported": True,
        "preset_id": preset["id"] if preset else None,
        "preset_label": preset["label"] if preset else None,
        "target_condition": target_cond,
        "direction": eff_dir,
        "threshold": round(thr, 4),
        "prob_before": round(prob_before, 5),
        "prob_after": round(prob_after, 5),
        "flipped": bool(flipped),
        "reached_goal": bool(reached_goal),
        "minset_only": bool(minset_only),
        "overrides_raw": rounded_overrides,
        "steered_concepts": steered_concepts,
        "baseline": baseline,
        "intervened": intervened,
        "delta": {"probs": prob_deltas, "max_abs_delta": round(float(max_abs), 5)},
        "applied_raw": {spec["name"]: _safe_float(cur_app_raw[k]) for k, spec in enumerate(specs)},
        "applied_mask": {spec["name"]: _safe_float(cur_app_mask[k]) for k, spec in enumerate(specs)},
    }


def _record_matches_condition(rec_idx_entry: Dict[str, Any], cond: str, task: str) -> bool:
    c_clean = cond.strip()
    if not c_clean:
        return True
    c_upper = c_clean.upper()
    t = task.strip().lower()
    if t == "superdiagnostic" and c_upper in SUPERCLASS_NAMES:
        return c_upper in (rec_idx_entry.get("superclasses") or [])
    if t == "subdiagnostic" and c_upper in SUBCLASS_NAMES:
        return c_upper in (rec_idx_entry.get("subclasses") or [])
    if t == "rhythm" and c_upper in RHYTHM_NAMES:
        return c_upper in (rec_idx_entry.get("rhythms") or [])
    all_lbls = (
        (rec_idx_entry.get("superclasses") or [])
        + (rec_idx_entry.get("subclasses") or [])
        + (rec_idx_entry.get("rhythms") or [])
    )
    return any(str(lbl).upper() == c_upper for lbl in all_lbls)


def _read_json_maybe_gz(path: Path) -> Optional[Any]:
    """Read `path` if present, or fall back to sibling `<name>.gz` compressed JSON."""
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    gz_path = path.with_name(f"{path.name}.gz")
    if gz_path.is_file():
        return json.loads(gzip.decompress(gz_path.read_bytes()).decode("utf-8"))
    return None


def _resolve_json_or_gz(root_dir: Path, filename: str) -> Optional[Path]:
    """Resolve `filename` or `<filename>.gz` strictly inside `root_dir` (rejecting path traversal)."""
    root = root_dir.resolve()
    for candidate_name in (filename, f"{filename}.gz"):
        cand = (root / candidate_name).resolve()
        if cand.parent == root and cand.is_file():
            return cand
    return None


class PrecalcBackend:
    """FastAPI backend powered strictly by precalculated chunked JSON/.json.gz artifacts (zero PyTorch/HDF5)."""

    def __init__(self, precalc_dir: Path, max_record_cache: int = 64) -> None:
        self.precalc_dir = Path(precalc_dir)
        manifest = _read_json_maybe_gz(self.precalc_dir / "manifest.json")
        if manifest is None:
            raise FileNotFoundError(
                f"Precalculated manifest.json(.gz) not found in: {self.precalc_dir}"
            )
        self.manifest: Dict[str, Any] = manifest
        self.datasets: List[Dict[str, Any]] = self.manifest.get("datasets") or []
        self.dataset_ids: set[str] = {d["id"] for d in self.datasets}
        self.models_light: List[Dict[str, Any]] = self.manifest.get("models") or []
        self.best_models: List[Dict[str, Any]] = self.manifest.get("best_models") or []
        self.counterfactual_presets: Dict[str, List[Dict[str, Any]]] = self.manifest.get("counterfactual_presets") or {}
        self.records_index: List[Dict[str, Any]] = self.manifest.get("records_index") or []

        self._max_record_cache = max(8, int(max_record_cache))
        self._lock = threading.Lock()
        self._benchmarks_cache: Optional[Dict[str, Any]] = None
        self._models_cache: Dict[str, Dict[str, Any]] = {}
        self._records_cache: "OrderedDict[Tuple[str, int], Dict[str, Any]]" = OrderedDict()

    def _resolve_dataset_id(self, raw_dataset: str) -> str:
        raw = raw_dataset.strip()
        ds_id = DATASET_ALIASES.get(raw, raw)
        if ds_id not in self.dataset_ids:
            raise HTTPException(
                status_code=404,
                detail=f"Dataset '{raw_dataset}' not found in precalculated manifest. Available: {sorted(self.dataset_ids)}",
            )
        return ds_id

    def _load_model(
        self,
        run_name: Optional[str] = None,
        task: Optional[str] = None,
        concept_set: Optional[str] = None,
        model_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        if run_name:
            target = next((m for m in self.models_light if m["run_name"] == run_name), None)
            if target is None and "cbm_detached" in run_name:
                alias_name = run_name.replace("cbm_detached", "cbm_sequential")
                target = next((m for m in self.models_light if m["run_name"] == alias_name), None)
            if target is None:
                raise HTTPException(status_code=404, detail=f"Precalculated model '{run_name}' not found.")
        else:
            if model_type == "cbm_detached":
                model_type = "cbm_sequential"
            cands = self.models_light
            if task:
                cands = [m for m in cands if m["task"] == task]
            if concept_set:
                cands = [m for m in cands if m["concept_set"] == concept_set]
            if model_type:
                cands = [m for m in cands if m["model_type"] == model_type]
            if not cands:
                raise HTTPException(
                    status_code=404,
                    detail=f"No precalculated model matching task={task!r}, concept_set={concept_set!r}, model_type={model_type!r}.",
                )
            target = cands[0]

        rname = target["run_name"]
        with self._lock:
            cached = self._models_cache.get(rname)
            if cached is not None:
                return cached
        m_path = _resolve_json_or_gz(self.precalc_dir / "models", f"{rname}.json")
        if m_path is None:
            raise HTTPException(status_code=404, detail=f"Model artifact missing for '{rname}'.")
        data = _read_json_maybe_gz(m_path) if m_path.name.endswith(".json") else json.loads(
            gzip.decompress(m_path.read_bytes()).decode("utf-8")
        )
        with self._lock:
            self._models_cache[rname] = data
        return data

    def _load_record(self, dataset: str, idx: int) -> Dict[str, Any]:
        ds_id = self._resolve_dataset_id(dataset)
        key = (ds_id, int(idx))
        with self._lock:
            cached = self._records_cache.get(key)
            if cached is not None:
                self._records_cache.move_to_end(key)
                return cached
        rec_path = _resolve_json_or_gz(self.precalc_dir / "records", f"{ds_id}__{int(idx)}.json")
        if rec_path is None:
            raise HTTPException(
                status_code=404,
                detail=f"Record index {idx} out of range for dataset '{ds_id}'.",
            )
        data = (
            json.loads(gzip.decompress(rec_path.read_bytes()).decode("utf-8"))
            if rec_path.name.endswith(".gz")
            else json.loads(rec_path.read_text(encoding="utf-8"))
        )
        with self._lock:
            self._records_cache[key] = data
            self._records_cache.move_to_end(key)
            while len(self._records_cache) > self._max_record_cache:
                self._records_cache.popitem(last=False)
        return data

    def get_benchmarks(self) -> Dict[str, Any]:
        with self._lock:
            if self._benchmarks_cache is not None:
                return self._benchmarks_cache
        data = _read_json_maybe_gz(self.precalc_dir / "benchmarks.json")
        if data is None:
            return {
                "summary": None,
                "summary_source": None,
                "zenodo_audit": None,
                "concept_pruning": None,
                "pruning_source": None,
                "sota_baselines": [],
                "concept_relations": [],
                "concept_task_relationships": None,
                "relationships_source": None,
                "figures": [],
            }
        with self._lock:
            self._benchmarks_cache = data
        return data

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "mode": "precalc",
            "precalc_dir": str(self.precalc_dir),
            "cache_dir": str(self.precalc_dir),
            "runs_dir": str(self.precalc_dir),
            "available_datasets": [d["id"] for d in self.datasets],
            "available_models": [m["run_name"] for m in self.models_light],
        }

    def get_datasets(self) -> Dict[str, Any]:
        return {
            "datasets": self.datasets,
            "tasks": list(TASK_NAMES),
            "concept_sets": list(CONCEPT_SET_NAMES),
            "task_classes": {k: list(v) for k, v in TASK_CLASS_NAMES.items()},
            "models": self.models_light,
            "best_models": self.best_models,
            "counterfactual_presets": self.counterfactual_presets,
        }

    def list_records(
        self,
        dataset: str = "ptbxl_test",
        task: str = "superdiagnostic",
        condition: str = "",
        clean_only: bool = False,
        q: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        ds_id = self._resolve_dataset_id(dataset)
        q_clean = q.strip().lower()
        cond_filter = condition.strip()

        matched: List[Dict[str, Any]] = []
        for entry in self.records_index:
            if entry.get("dataset") != ds_id:
                continue
            if clean_only and int(entry.get("is_clean", 0)) != 1:
                continue
            if cond_filter and not _record_matches_condition(entry, cond_filter, task):
                continue
            if q_clean:
                all_lbls = (
                    (entry.get("superclasses") or [])
                    + (entry.get("subclasses") or [])
                    + (entry.get("rhythms") or [])
                )
                hit = (
                    q_clean in str(entry.get("record_id", "")).lower()
                    or q_clean in str(entry.get("patient_id", "")).lower()
                    or q_clean == str(entry.get("idx", ""))
                    or any(q_clean in str(lbl).lower() for lbl in all_lbls)
                )
                if not hit:
                    continue
            matched.append(entry)

        total = len(matched)
        page = matched[offset : offset + limit] if limit > 0 else matched[offset:]
        return {"total": total, "records": page}

    def get_record(self, dataset: str, idx: int) -> Dict[str, Any]:
        rec = self._load_record(dataset, idx)
        raw91 = rec.get("concepts_raw_91") or []
        msk91 = rec.get("concept_mask_91") or []
        return {
            "dataset": rec["dataset"],
            "short_id": rec.get("short_id", rec["dataset"]),
            "idx": int(rec["idx"]),
            "record_id": rec["record_id"],
            "patient_id": rec.get("patient_id", ""),
            "source_dataset": rec.get("source_dataset", rec["dataset"]),
            "fs": rec.get("fs", 100),
            "leads": rec.get("leads", list(CANONICAL_LEADS)),
            "signal": rec["signal"],
            "is_clean": int(rec.get("is_clean", 0)),
            "severity": int(rec.get("severity", 0)),
            "superclasses": rec.get("superclasses", []),
            "subclasses": rec.get("subclasses", []),
            "rhythms": rec.get("rhythms", []),
            "labels": {
                "superdiagnostic": rec.get("superclasses", []),
                "subdiagnostic": rec.get("subclasses", []),
                "rhythm": rec.get("rhythms", []),
            },
            "target_masks": rec.get("target_masks", {}),
            "concepts_raw": {
                name: _safe_float(raw91[k]) if k < len(raw91) else 0.0
                for k, name in enumerate(CANONICAL_91_NAMES)
            },
            "concept_mask": {
                name: _safe_float(msk91[k]) if k < len(msk91) else 0.0
                for k, name in enumerate(CANONICAL_91_NAMES)
            },
        }

    def infer(
        self,
        dataset: str,
        idx: int,
        run_name: Optional[str] = None,
        task: Optional[str] = None,
        concept_set: Optional[str] = None,
        model_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        model_meta = self._load_model(run_name, task, concept_set, model_type)
        record = self._load_record(dataset, idx)
        pred_entry = (record.get("predictions") or {}).get(model_meta["run_name"], {})
        c_act = np.asarray(pred_entry.get("c_act") or [], dtype=np.float32)
        return build_infer_payload_np(model_meta, record, c_act, is_baseline=True)

    def intervene(
        self,
        dataset: str,
        idx: int,
        overrides_raw: Dict[str, Optional[float]],
        run_name: Optional[str] = None,
        task: Optional[str] = None,
        concept_set: Optional[str] = None,
        model_type: Optional[str] = None,
        preserve_coupling: bool = True,
        use_gt_all: bool = False,
    ) -> Dict[str, Any]:
        for k in overrides_raw:
            if k not in CANONICAL_NAME_SET:
                raise HTTPException(status_code=400, detail=f"Unknown concept name '{k}'")

        model_meta = self._load_model(run_name, task, concept_set, model_type)
        record = self._load_record(dataset, idx)
        pred_entry = (record.get("predictions") or {}).get(model_meta["run_name"], {})
        specs = model_meta.get("schema_specs") or []
        norm = model_meta.get("normalizer")
        c_act = np.asarray(pred_entry.get("c_act") or [], dtype=np.float32)

        baseline = build_infer_payload_np(model_meta, record, c_act, is_baseline=True)
        class_names = baseline["class_names"]

        if not specs or norm is None or model_meta["model_type"] in {"blackbox", "multitask"}:
            zero_delta = {cname: 0.0 for cname in class_names}
            raw91 = record.get("concepts_raw_91") or []
            msk91 = record.get("concept_mask_91") or []
            return {
                "baseline": baseline,
                "intervened": baseline,
                "delta": {"probs": zero_delta, "max_abs_delta": 0.0},
                "applied_raw": (
                    {s["name"]: _safe_float(raw91[CANONICAL_INDEX[s["name"]]]) for s in specs}
                    if model_meta["model_type"] == "multitask" and specs and raw91
                    else {}
                ),
                "applied_mask": (
                    {s["name"]: _safe_float(msk91[CANONICAL_INDEX[s["name"]]]) for s in specs}
                    if model_meta["model_type"] == "multitask" and specs and msk91
                    else {}
                ),
            }

        K = len(specs)
        raw91 = record.get("concepts_raw_91") or []
        msk91 = record.get("concept_mask_91") or []
        if use_gt_all:
            base_raw = np.array(
                [float(raw91[CANONICAL_INDEX[s["name"]]]) if s["name"] in CANONICAL_INDEX else 0.0 for s in specs],
                dtype=np.float32,
            )
            base_mask = np.array(
                [float(msk91[CANONICAL_INDEX[s["name"]]]) if s["name"] in CANONICAL_INDEX else 0.0 for s in specs],
                dtype=np.float32,
            )
        else:
            base_raw = np.array([inverse_transform_single(float(c_act[k]), specs[k], norm, k) for k in range(K)], dtype=np.float32)
            base_mask = np.ones(K, dtype=np.float32)

        clean_overrides = {
            k: float(v)
            for k, v in overrides_raw.items()
            if v is not None and math.isfinite(float(v)) and any(s["name"] == k for s in specs)
        }
        app_raw, app_mask = apply_coupling_np(
            base_raw, base_mask, clean_overrides, specs, preserve_coupling=preserve_coupling
        )
        c_norm = normalizer_transform_np(app_raw, app_mask, norm, specs)

        fwd_mask = np.zeros(K, dtype=np.float32)
        c_used = np.empty(K, dtype=np.float32)
        for k, spec in enumerate(specs):
            coupled_ab = app_mask[k] < 0.5 and base_mask[k] > 0.5
            pinned_k = spec["name"] in clean_overrides
            changed = abs(float(app_raw[k]) - float(base_raw[k])) > 1e-6 or coupled_ab
            if use_gt_all:
                fwd_mask[k] = 1.0 if (app_mask[k] > 0.5 or coupled_ab) else 0.0
                if app_mask[k] > 0.5:
                    c_used[k] = float(c_norm[k])
                elif base_mask[k] <= 0.5:
                    app_raw[k] = inverse_transform_single(float(c_act[k]), spec, norm, k)
                    c_used[k] = float(c_act[k])
                else:
                    c_used[k] = 0.0
            else:
                if pinned_k or changed:
                    fwd_mask[k] = 1.0
                c_used[k] = 0.0 if coupled_ab else (float(c_norm[k]) if (pinned_k or app_mask[k] > 0.5) else float(c_act[k]))

        intervened = build_infer_payload_np(
            model_meta, record, c_used, is_baseline=False, applied_raw=app_raw, applied_mask=fwd_mask
        )
        prob_deltas = {
            cname: round(float(intervened["conditions"][c_idx]["prob"] - baseline["conditions"][c_idx]["prob"]), 5)
            for c_idx, cname in enumerate(class_names)
        }
        max_abs = max((abs(v) for v in prob_deltas.values()), default=0.0)
        return {
            "baseline": baseline,
            "intervened": intervened,
            "delta": {"probs": prob_deltas, "max_abs_delta": round(float(max_abs), 5)},
            "applied_raw": {spec["name"]: _safe_float(app_raw[k]) for k, spec in enumerate(specs)},
            "applied_mask": {spec["name"]: _safe_float(app_mask[k]) for k, spec in enumerate(specs)},
        }

    def list_counterfactuals(self) -> Dict[str, Any]:
        return {"presets": self.counterfactual_presets}

    def _get_minset_names(self, task: str, concept_set: str) -> Optional[set[str]]:
        pruning = (self.get_benchmarks() or {}).get("concept_pruning") or {}
        for r in pruning.get("runs") or []:
            if r.get("task") == task and r.get("concept_set") == concept_set:
                c = r.get("minimum_sets", {}).get("delta_0_010", {}).get("best", {}).get("concepts")
                if c:
                    return set(c)
        return None

    def run_counterfactual(
        self,
        dataset: str,
        idx: int,
        run_name: Optional[str] = None,
        task: Optional[str] = None,
        concept_set: Optional[str] = None,
        model_type: Optional[str] = None,
        preset_id: Optional[str] = None,
        target_condition: Optional[str] = None,
        direction: str = "flip",
        max_concepts: int = 8,
        minset_only: bool = False,
        preserve_coupling: bool = True,
        auto_refine: bool = True,
    ) -> Dict[str, Any]:
        dir_in = direction.strip().lower()
        if dir_in not in {"flip", "increase", "decrease"}:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported direction '{direction}'. Expected 'flip', 'increase', or 'decrease'.",
            )
        model_meta = self._load_model(run_name, task, concept_set, model_type)
        record = self._load_record(dataset, idx)
        m_task = model_meta["task"]
        class_names = list(model_meta.get("class_names") or TASK_CLASS_NAMES.get(m_task, SUPERCLASS_NAMES))

        presets_for_task = self.counterfactual_presets.get(m_task, [])
        preset: Optional[Dict[str, Any]] = None
        if preset_id:
            preset = next((p for p in presets_for_task if p["id"] == preset_id), None)
            if preset is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown preset_id '{preset_id}' for task '{m_task}'.",
                )

        target_cond = preset["target_condition"] if preset is not None else (target_condition or class_names[0])
        if model_meta["model_type"] not in {"blackbox", "multitask"} and target_cond not in class_names:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid target_condition '{target_cond}' for task '{m_task}'. Available: {class_names}",
            )

        # Instant fast-path if counterfactual was precalculated
        precalc_entry = (
            (record.get("precalc_counterfactuals") or {})
            .get(model_meta["run_name"], {})
            .get(preset_id or "")
        )
        if (
            precalc_entry is not None
            and preserve_coupling
            and not minset_only
            and auto_refine
            and target_cond == precalc_entry.get("target_condition")
        ):
            int_res = self.intervene(
                dataset=dataset,
                idx=idx,
                overrides_raw=precalc_entry["overrides_raw"],
                run_name=model_meta["run_name"],
                preserve_coupling=True,
                use_gt_all=False,
            )
            return {
                **precalc_entry,
                "minset_only": False,
                "baseline": int_res["baseline"],
                "intervened": int_res["intervened"],
                "delta": int_res["delta"],
                "applied_raw": int_res["applied_raw"],
                "applied_mask": int_res["applied_mask"],
            }

        allowed_names = self._get_minset_names(m_task, model_meta.get("concept_set", "")) if minset_only else None
        return solve_counterfactual_np(
            model_meta=model_meta,
            record=record,
            preset=preset,
            target_cond=target_cond,
            direction_in=dir_in,
            max_concepts=max_concepts,
            minset_only=minset_only,
            allowed_names=allowed_names,
            preserve_coupling=preserve_coupling,
            auto_refine=auto_refine,
        )

    def get_pruning(self) -> Dict[str, Any]:
        b = self.get_benchmarks()
        return {
            "concept_pruning": b.get("concept_pruning"),
            "source": b.get("pruning_source"),
        }
