"""Mask-aware physiological concept interventions and coupling rules."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .schema import ConceptSchema

_WAVE_DEPENDENTS: Dict[str, Tuple[str, ...]] = {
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


def apply_intervention(
    values_raw: np.ndarray,
    mask: np.ndarray,
    overrides_raw: Dict[str, float],
    schema: ConceptSchema,
    preserve_coupling: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply concept overrides in physical units with optional physiological coupling.

    Supports both 1D ``(K,)`` and 2D ``(B, K)`` arrays.
    """
    vals = np.asarray(values_raw, dtype=np.float32).copy()
    msk = np.asarray(mask, dtype=np.float32).copy()
    squeezed = False
    if vals.ndim == 1:
        vals = vals[None, :]
        msk = msk[None, :]
        squeezed = True

    pinned = set(overrides_raw.keys())

    # 1. Apply explicit overrides clamped to schema limits
    for name, raw_val in overrides_raw.items():
        if name not in schema.names:
            raise KeyError(f"Concept '{name}' not in schema '{schema.name}'")
        idx = schema.index(name)
        spec = schema.specs[idx]
        if spec.kind == "angle_deg":
            v = ((float(raw_val) + 180.0) % 360.0) - 180.0
        else:
            v = float(np.clip(raw_val, spec.clamp_lo, spec.clamp_hi))
        vals[:, idx] = v
        msk[:, idx] = 1.0

    # 2. Apply physiological coupling rules
    if preserve_coupling:
        # 2a. Wave presence ablation cascades
        for pres_name, deps in _WAVE_DEPENDENTS.items():
            if pres_name in pinned and pres_name in schema.names:
                p_idx = schema.index(pres_name)
                absent = vals[:, p_idx] < 0.5
                if np.any(absent):
                    for dep in deps:
                        if dep in pinned or dep not in schema.names:
                            continue
                        d_idx = schema.index(dep)
                        if schema.specs[d_idx].kind == "presence":
                            vals[absent, d_idx] = 0.0
                        else:
                            vals[absent, d_idx] = 0.0
                            msk[absent, d_idx] = 0.0

        # 2b. HR_bpm / QT_dur -> QTc_Fridericia & QTc_Bazett
        if ("HR_bpm" in pinned or "QT_dur" in pinned) and (
            "HR_bpm" in schema.names and "QT_dur" in schema.names
        ):
            hr = np.clip(vals[:, schema.index("HR_bpm")], 35.0, 180.0)
            qt = vals[:, schema.index("QT_dur")]
            rr_s = 60.0 / hr
            valid = (msk[:, schema.index("HR_bpm")] > 0.5) & (msk[:, schema.index("QT_dur")] > 0.5) & (qt > 0.0)
            if "QTc_Fridericia" in schema.names and "QTc_Fridericia" not in pinned:
                idx = schema.index("QTc_Fridericia")
                spec = schema.specs[idx]
                qtc_f = np.clip(qt / np.cbrt(rr_s), spec.clamp_lo, spec.clamp_hi)
                vals[valid, idx] = qtc_f[valid]
                msk[valid, idx] = 1.0
            if "QTc_Bazett" in schema.names and "QTc_Bazett" not in pinned:
                idx = schema.index("QTc_Bazett")
                spec = schema.specs[idx]
                qtc_b = np.clip(qt / np.sqrt(rr_s), spec.clamp_lo, spec.clamp_hi)
                vals[valid, idx] = qtc_b[valid]
                msk[valid, idx] = 1.0

        # 2c. Territorial ST deviations -> ST_dev_max_abs
        st_territories = ("ST_dev_ant", "ST_dev_inf", "ST_dev_lat")
        if any(t in pinned for t in st_territories) and (
            "ST_dev_max_abs" in schema.names and "ST_dev_max_abs" not in pinned
        ):
            max_abs = np.zeros(vals.shape[0], dtype=np.float32)
            any_valid = np.zeros(vals.shape[0], dtype=bool)
            for tname in st_territories:
                if tname in schema.names:
                    ti = schema.index(tname)
                    tm = msk[:, ti] > 0.5
                    any_valid |= tm
                    max_abs = np.where(tm, np.maximum(max_abs, np.abs(vals[:, ti])), max_abs)
            m_idx = schema.index("ST_dev_max_abs")
            spec = schema.specs[m_idx]
            vals[any_valid, m_idx] = np.clip(max_abs[any_valid], spec.clamp_lo, spec.clamp_hi)
            msk[any_valid, m_idx] = 1.0

        # 2d. R_amp_V1 / S_amp_V1 -> R_S_ratio_V1 & QRS_net_V1
        if ("R_amp_V1" in pinned or "S_amp_V1" in pinned) and (
            "R_amp_V1" in schema.names and "S_amp_V1" in schema.names
        ):
            ri = schema.index("R_amp_V1")
            si = schema.index("S_amp_V1")
            valid_v1 = (msk[:, ri] > 0.5) & (msk[:, si] > 0.5)
            if "R_S_ratio_V1" in schema.names and "R_S_ratio_V1" not in pinned:
                idx = schema.index("R_S_ratio_V1")
                spec = schema.specs[idx]
                ratio = vals[:, ri] / np.maximum(np.abs(vals[:, si]), 0.05)
                vals[valid_v1, idx] = np.clip(ratio[valid_v1], spec.clamp_lo, spec.clamp_hi)
                msk[valid_v1, idx] = 1.0
            if "QRS_net_V1" in schema.names and "QRS_net_V1" not in pinned:
                idx = schema.index("QRS_net_V1")
                spec = schema.specs[idx]
                net_v1 = vals[:, ri] + vals[:, si]
                vals[valid_v1, idx] = np.clip(net_v1[valid_v1], spec.clamp_lo, spec.clamp_hi)
                msk[valid_v1, idx] = 1.0

        # 2e. S_amp_V1 / R_amp_V5 -> Sokolow_Lyon
        if ("S_amp_V1" in pinned or "R_amp_V5" in pinned) and (
            "S_amp_V1" in schema.names and "R_amp_V5" in schema.names
        ):
            if "Sokolow_Lyon" in schema.names and "Sokolow_Lyon" not in pinned:
                si = schema.index("S_amp_V1")
                ri = schema.index("R_amp_V5")
                valid_sl = (msk[:, si] > 0.5) & (msk[:, ri] > 0.5)
                idx = schema.index("Sokolow_Lyon")
                spec = schema.specs[idx]
                sl = np.abs(vals[:, si]) + np.maximum(vals[:, ri], 0.0)
                vals[valid_sl, idx] = np.clip(sl[valid_sl], spec.clamp_lo, spec.clamp_hi)
                msk[valid_sl, idx] = 1.0

    if squeezed:
        return vals[0], msk[0]
    return vals, msk
