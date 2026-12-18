"""4-tier clinical ECG concept schemas (minimal, rich, clinical_12lead, hybrid) and ConceptNormalizer."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ConceptSpec:
    name: str
    kind: str       # "presence" | "binary" | "continuous" | "angle_deg"
    group: str
    unit: str
    clamp_lo: float
    clamp_hi: float


# 64-feature canonical signal-derived vector:
#   0..37: exact 38 `rich` concepts from ecg-age-sex-cbm
#  38..59: 22 new condition-specific 12-lead concepts (clinical_12lead = 0..59)
#  60..63: 4 interval presence fractions for `minimal`
CANONICAL_SIGNAL_CONCEPTS: Tuple[ConceptSpec, ...] = (
    # Group 1: Wave Presence (0..5)
    ConceptSpec("P_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("Q_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("R_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("S_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("T_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("U_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    # Group 2: Wave Durations (6..11)
    ConceptSpec("P_dur", "continuous", "2_wave_durations", "ms", 40.0, 200.0),
    ConceptSpec("Q_dur", "continuous", "2_wave_durations", "ms", 10.0, 100.0),
    ConceptSpec("R_dur", "continuous", "2_wave_durations", "ms", 20.0, 140.0),
    ConceptSpec("S_dur", "continuous", "2_wave_durations", "ms", 15.0, 140.0),
    ConceptSpec("T_dur", "continuous", "2_wave_durations", "ms", 80.0, 320.0),
    ConceptSpec("U_dur", "continuous", "2_wave_durations", "ms", 40.0, 220.0),
    # Group 3: Intervals (12..17)
    ConceptSpec("PR_dur", "continuous", "3_intervals", "ms", 80.0, 360.0),
    ConceptSpec("QRS_dur", "continuous", "3_intervals", "ms", 50.0, 220.0),
    ConceptSpec("ST_dur", "continuous", "3_intervals", "ms", 30.0, 220.0),
    ConceptSpec("QT_dur", "continuous", "3_intervals", "ms", 240.0, 620.0),
    ConceptSpec("QTc_Bazett", "continuous", "3_intervals", "ms", 300.0, 620.0),
    ConceptSpec("QTc_Fridericia", "continuous", "3_intervals", "ms", 300.0, 600.0),
    # Group 4: Lead-II + Precordial U Amplitudes (18..23)
    ConceptSpec("P_amp_II", "continuous", "4_lead2_u_amps", "mV", -0.5, 0.8),
    ConceptSpec("Q_amp_II", "continuous", "4_lead2_u_amps", "mV", -1.5, 0.0),
    ConceptSpec("R_amp_II", "continuous", "4_lead2_u_amps", "mV", 0.0, 4.0),
    ConceptSpec("S_amp_II", "continuous", "4_lead2_u_amps", "mV", -3.0, 0.0),
    ConceptSpec("T_amp_II", "continuous", "4_lead2_u_amps", "mV", -1.5, 2.0),
    ConceptSpec("U_amp_V2V3", "continuous", "4_lead2_u_amps", "mV", -0.3, 0.6),
    # Group 5: Precordial Voltages (24..29)
    ConceptSpec("R_amp_V5", "continuous", "5_precordial_voltages", "mV", 0.0, 5.0),
    ConceptSpec("S_amp_V1", "continuous", "5_precordial_voltages", "mV", -4.0, 0.0),
    ConceptSpec("Sokolow_Lyon", "continuous", "5_precordial_voltages", "mV", 0.0, 7.0),
    ConceptSpec("Cornell_voltage", "continuous", "5_precordial_voltages", "mV", 0.0, 6.0),
    ConceptSpec("T_amp_V2", "continuous", "5_precordial_voltages", "mV", -1.5, 2.5),
    ConceptSpec("T_amp_V5", "continuous", "5_precordial_voltages", "mV", -1.5, 2.0),
    # Group 6: Axes & Repolarization (30..34)
    ConceptSpec("QRS_axis_deg", "angle_deg", "6_axes_repol", "deg", -180.0, 180.0),
    ConceptSpec("T_axis_deg", "angle_deg", "6_axes_repol", "deg", -180.0, 180.0),
    ConceptSpec("QRS_T_angle_deg", "continuous", "6_axes_repol", "deg", 0.0, 180.0),
    ConceptSpec("ST_dev_ant", "continuous", "6_axes_repol", "mV", -0.8, 1.0),
    ConceptSpec("T_symmetry", "continuous", "6_axes_repol", "ratio", 0.1, 5.0),
    # Group 7: Rhythm & HRV (35..37)
    ConceptSpec("HR_bpm", "continuous", "7_rhythm_hrv", "bpm", 35.0, 180.0),
    ConceptSpec("RR_std_ms", "continuous", "7_rhythm_hrv", "ms", 0.0, 300.0),
    ConceptSpec("RMSSD_ms", "continuous", "7_rhythm_hrv", "ms", 0.0, 300.0),
    # Group 8: Territorial ST & T-Wave Morphology (38..43)
    ConceptSpec("ST_dev_inf", "continuous", "8_territorial_st_t", "mV", -0.8, 1.0),
    ConceptSpec("ST_dev_lat", "continuous", "8_territorial_st_t", "mV", -0.8, 1.0),
    ConceptSpec("ST_dev_max_abs", "continuous", "8_territorial_st_t", "mV", 0.0, 1.2),
    ConceptSpec("T_amp_inf", "continuous", "8_territorial_st_t", "mV", -1.5, 2.0),
    ConceptSpec("T_amp_lat", "continuous", "8_territorial_st_t", "mV", -1.5, 2.0),
    ConceptSpec("T_inv_count", "presence", "8_territorial_st_t", "frac", 0.0, 1.0),
    # Group 9: Territorial Pathological Q-Waves (44..49)
    ConceptSpec("Q_amp_inf", "continuous", "9_q_waves", "mV", -2.0, 0.0),
    ConceptSpec("Q_amp_ant", "continuous", "9_q_waves", "mV", -2.0, 0.0),
    ConceptSpec("Q_amp_lat", "continuous", "9_q_waves", "mV", -2.0, 0.0),
    ConceptSpec("Q_R_ratio_inf", "continuous", "9_q_waves", "ratio", 0.0, 2.0),
    ConceptSpec("Q_R_ratio_ant", "continuous", "9_q_waves", "ratio", 0.0, 2.0),
    ConceptSpec("Q_R_ratio_lat", "continuous", "9_q_waves", "ratio", 0.0, 2.0),
    # Group 10: Conduction & Hypertrophy Voltages (50..56)
    ConceptSpec("R_amp_V1", "continuous", "10_conduction_hypertrophy", "mV", 0.0, 3.0),
    ConceptSpec("R_S_ratio_V1", "continuous", "10_conduction_hypertrophy", "ratio", 0.0, 10.0),
    ConceptSpec("S_amp_V6", "continuous", "10_conduction_hypertrophy", "mV", -3.0, 0.0),
    ConceptSpec("R_amp_aVL", "continuous", "10_conduction_hypertrophy", "mV", 0.0, 3.0),
    ConceptSpec("QRS_net_V1", "continuous", "10_conduction_hypertrophy", "mV", -4.0, 3.0),
    ConceptSpec("QRS_net_V6", "continuous", "10_conduction_hypertrophy", "mV", -3.0, 4.0),
    ConceptSpec("P_term_V1", "continuous", "10_conduction_hypertrophy", "mV", -0.5, 0.3),
    # Group 11: Arrhythmia & Low-Voltage Markers (57..59)
    ConceptSpec("RR_cv", "continuous", "11_rhythm_voltage", "ratio", 0.0, 0.8),
    ConceptSpec("pNN50", "presence", "11_rhythm_voltage", "frac", 0.0, 1.0),
    ConceptSpec("QRS_rms_limb", "continuous", "11_rhythm_voltage", "mV", 0.0, 2.0),
    # Group 12: Extra Interval Presence Fractions for `minimal` (60..63)
    ConceptSpec("PR_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
    ConceptSpec("QRS_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
    ConceptSpec("ST_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
    ConceptSpec("QT_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
)

# De-leaked PTB-XL form statements (15 codes; excludes diagnostic=1 statements DIG, LNGQT, NDT, NST_)
EXCLUDED_LEAKAGE_FORM_CODES: Tuple[str, ...] = ("DIG", "LNGQT", "NDT", "NST_")

DELEAKED_FORM_CODES: Tuple[str, ...] = (
    "ABQRS", "HVOLT", "INVT", "LOWT", "LPR", "LVOLT", "NT_", "PAC",
    "PRC(S)", "PVC", "QWAVE", "STD_", "STE_", "TAB_", "VCLVH",
)

RHYTHM_CONCEPT_CODES: Tuple[str, ...] = (
    "AFIB", "AFLT", "BIGU", "PACE", "PSVT", "SARRH",
    "SBRAD", "SR", "STACH", "SVARR", "SVTAC", "TRIGU",
)

FORM_CONCEPT_SPECS: Tuple[ConceptSpec, ...] = tuple(
    ConceptSpec(f"SCP_{c}", "binary", "12_scp_form", "flag", 0.0, 1.0)
    for c in DELEAKED_FORM_CODES
)

RHYTHM_CONCEPT_SPECS: Tuple[ConceptSpec, ...] = tuple(
    ConceptSpec(f"SCP_{c}", "binary", "13_scp_rhythm", "flag", 0.0, 1.0)
    for c in RHYTHM_CONCEPT_CODES
)

# Full 91-concept canonical vector: 64 signal concepts (0..63) + 15 form SCP (64..78) + 12 rhythm SCP (79..90)
CANONICAL_ALL_CONCEPTS: Tuple[ConceptSpec, ...] = (
    CANONICAL_SIGNAL_CONCEPTS + FORM_CONCEPT_SPECS + RHYTHM_CONCEPT_SPECS
)

_CANONICAL_NAME_TO_IDX: Dict[str, int] = {s.name: i for i, s in enumerate(CANONICAL_ALL_CONCEPTS)}

CONCEPT_SET_NAMES: Tuple[str, ...] = ("minimal", "rich", "clinical_12lead", "hybrid")

_MINIMAL_NAMES: Tuple[str, ...] = (
    "P_present", "Q_present", "R_present", "S_present", "T_present", "U_present",
    "PR_present", "QRS_present", "ST_present", "QT_present",
    "HR_bpm", "QTc_Fridericia",
)


class ConceptSchema:
    """Ordered concept schema with canonical index mapping and typed index masks."""

    def __init__(
        self,
        name: str,
        specs: Sequence[ConceptSpec],
        canonical_indices: Sequence[int],
        task: str = "superdiagnostic",
    ) -> None:
        self.name = name
        self.task = task
        self.specs: Tuple[ConceptSpec, ...] = tuple(specs)
        self.canonical_indices: Tuple[int, ...] = tuple(canonical_indices)
        self.names: Tuple[str, ...] = tuple(s.name for s in self.specs)
        self.kinds: Tuple[str, ...] = tuple(s.kind for s in self.specs)
        self._name_to_idx: Dict[str, int] = {s.name: i for i, s in enumerate(self.specs)}
        self.presence_indices: Tuple[int, ...] = tuple(
            i for i, s in enumerate(self.specs) if s.kind == "presence"
        )
        self.binary_indices: Tuple[int, ...] = tuple(
            i for i, s in enumerate(self.specs) if s.kind == "binary"
        )
        self.continuous_indices: Tuple[int, ...] = tuple(
            i for i, s in enumerate(self.specs) if s.kind == "continuous"
        )
        self.angle_indices: Tuple[int, ...] = tuple(
            i for i, s in enumerate(self.specs) if s.kind == "angle_deg"
        )

    @property
    def num_concepts(self) -> int:
        return len(self.specs)

    def index(self, concept_name: str) -> int:
        return self._name_to_idx[concept_name]

    def slice_canonical(self, arr: np.ndarray) -> np.ndarray:
        """Slice (..., 91) canonical array into (..., K) matching this schema."""
        return arr[..., list(self.canonical_indices)]

    def clamp_raw(self, values_raw: np.ndarray) -> np.ndarray:
        out = np.asarray(values_raw, dtype=np.float32).copy()
        for k, spec in enumerate(self.specs):
            if spec.kind == "angle_deg":
                out[..., k] = ((out[..., k] + 180.0) % 360.0) - 180.0
            else:
                out[..., k] = np.clip(out[..., k], spec.clamp_lo, spec.clamp_hi)
        return out


def get_concept_schema(concept_set: str, task: str = "superdiagnostic") -> ConceptSchema:
    """Return the ConceptSchema for `(concept_set, task)`, enforcing task-specific de-leakage."""
    key = concept_set.strip().lower()
    task_key = task.strip().lower()

    if key == "canonical":
        names = tuple(s.name for s in CANONICAL_ALL_CONCEPTS)
    elif key == "canonical_signal":
        names = tuple(s.name for s in CANONICAL_SIGNAL_CONCEPTS)
    elif key == "minimal":
        names = _MINIMAL_NAMES
    elif key == "rich":
        names = tuple(s.name for s in CANONICAL_SIGNAL_CONCEPTS[:38])
    elif key == "clinical_12lead":
        names = tuple(s.name for s in CANONICAL_SIGNAL_CONCEPTS[:60])
    elif key == "hybrid":
        base = tuple(s.name for s in CANONICAL_SIGNAL_CONCEPTS[:60])
        form = tuple(s.name for s in FORM_CONCEPT_SPECS)
        if task_key == "rhythm":
            names = base + form
        else:
            rhythm = tuple(s.name for s in RHYTHM_CONCEPT_SPECS)
            names = base + form + rhythm
    else:
        raise ValueError(
            f"Unknown concept_set '{concept_set}'. Expected one of {CONCEPT_SET_NAMES} (or canonical/canonical_signal)"
        )

    idxs = [_CANONICAL_NAME_TO_IDX[n] for n in names]
    specs = [CANONICAL_ALL_CONCEPTS[i] for i in idxs]
    return ConceptSchema(key, specs, idxs, task=task_key)


get_schema = get_concept_schema


def wrap_deg(deg: np.ndarray | float) -> np.ndarray | float:
    return ((deg + 180.0) % 360.0) - 180.0


class ConceptNormalizer:
    """Train-only quantile-clipped z-normalizer for continuous concepts, passthrough for presence/binary,
    and degree<->radian conversion for circular frontal-axis angles.
    """

    def __init__(
        self,
        schema: ConceptSchema,
        q_lo: float = 0.01,
        q_hi: float = 0.99,
        clip_z: float = 4.0,
    ) -> None:
        self.schema = schema
        self.q_lo = float(q_lo)
        self.q_hi = float(q_hi)
        self.clip_z = float(clip_z)
        k_num = schema.num_concepts
        self.lo_ = np.array([s.clamp_lo for s in schema.specs], dtype=np.float32)
        self.hi_ = np.array([s.clamp_hi for s in schema.specs], dtype=np.float32)
        self.mean_ = np.zeros(k_num, dtype=np.float32)
        self.std_ = np.ones(k_num, dtype=np.float32)
        self.fitted_ = False

    def fit(self, values_raw: np.ndarray, mask: np.ndarray) -> "ConceptNormalizer":
        vals = np.asarray(values_raw, dtype=np.float64)
        msk = np.asarray(mask, dtype=np.float64) > 0.5
        k_num = self.schema.num_concepts
        if vals.shape[-1] != k_num or msk.shape != vals.shape:
            raise ValueError(f"Expected shape (..., {k_num}), got values={vals.shape}, mask={msk.shape}")

        lo = np.array([s.clamp_lo for s in self.schema.specs], dtype=np.float64)
        hi = np.array([s.clamp_hi for s in self.schema.specs], dtype=np.float64)
        mean = np.zeros(k_num, dtype=np.float64)
        std = np.ones(k_num, dtype=np.float64)

        for k, spec in enumerate(self.schema.specs):
            if spec.kind != "continuous":
                continue
            obs = vals[..., k][msk[..., k]]
            obs = obs[np.isfinite(obs)]
            if obs.size < 10:
                mean[k] = 0.5 * (spec.clamp_lo + spec.clamp_hi)
                std[k] = max(0.25 * (spec.clamp_hi - spec.clamp_lo), 1.0)
                continue
            obs = np.clip(obs, spec.clamp_lo, spec.clamp_hi)
            ql = float(np.quantile(obs, self.q_lo))
            qh = float(np.quantile(obs, self.q_hi))
            if qh <= ql:
                ql, qh = spec.clamp_lo, spec.clamp_hi
            lo[k] = max(spec.clamp_lo, ql)
            hi[k] = min(spec.clamp_hi, qh)
            clipped = np.clip(obs, lo[k], hi[k])
            mean[k] = float(clipped.mean())
            std[k] = float(max(clipped.std(), 1e-6))

        self.lo_ = lo.astype(np.float32)
        self.hi_ = hi.astype(np.float32)
        self.mean_ = mean.astype(np.float32)
        self.std_ = std.astype(np.float32)
        self.fitted_ = True
        return self

    def transform(self, values_raw: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        vals = np.asarray(values_raw, dtype=np.float32)
        out = np.zeros_like(vals, dtype=np.float32)
        for k, spec in enumerate(self.schema.specs):
            col = vals[..., k]
            if spec.kind in ("presence", "binary"):
                out[..., k] = np.clip(col, 0.0, 1.0)
            elif spec.kind == "angle_deg":
                wrapped = wrap_deg(col)
                out[..., k] = wrapped * (math.pi / 180.0)
            else:
                clipped = np.clip(col, self.lo_[k], self.hi_[k])
                z = (clipped - self.mean_[k]) / self.std_[k]
                out[..., k] = np.clip(z, -self.clip_z, self.clip_z)
        if mask is not None:
            m = np.asarray(mask, dtype=np.float32) > 0.5
            out = np.where(m, out, 0.0).astype(np.float32)
        return out

    def inverse_transform(self, values_norm: np.ndarray) -> np.ndarray:
        vals = np.asarray(values_norm, dtype=np.float32)
        out = np.zeros_like(vals, dtype=np.float32)
        for k, spec in enumerate(self.schema.specs):
            col = vals[..., k]
            if spec.kind in ("presence", "binary"):
                out[..., k] = np.clip(col, 0.0, 1.0)
            elif spec.kind == "angle_deg":
                deg = col * (180.0 / math.pi)
                out[..., k] = wrap_deg(deg)
            else:
                raw = col * self.std_[k] + self.mean_[k]
                out[..., k] = np.clip(raw, spec.clamp_lo, spec.clamp_hi)
        return out

    def slice_to_schema(self, target_schema: ConceptSchema) -> "ConceptNormalizer":
        """Create a normalizer for a subset schema (e.g., canonical 91 -> clinical_12lead/hybrid)."""
        idx = [self.schema.index(s.name) for s in target_schema.specs]
        sliced = ConceptNormalizer(target_schema, q_lo=self.q_lo, q_hi=self.q_hi, clip_z=self.clip_z)
        sliced.lo_ = self.lo_[idx].copy()
        sliced.hi_ = self.hi_[idx].copy()
        sliced.mean_ = self.mean_[idx].copy()
        sliced.std_ = self.std_[idx].copy()
        sliced.fitted_ = self.fitted_
        return sliced

    def to_dict(self) -> dict:
        return {
            "schema": self.schema.name,
            "task": self.schema.task,
            "names": list(self.schema.names),
            "q_lo": self.q_lo,
            "q_hi": self.q_hi,
            "clip_z": self.clip_z,
            "lo": self.lo_.tolist(),
            "hi": self.hi_.tolist(),
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "fitted": self.fitted_,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConceptNormalizer":
        schema = get_concept_schema(data["schema"], task=data.get("task", "superdiagnostic"))
        norm = cls(schema, q_lo=data["q_lo"], q_hi=data["q_hi"], clip_z=data["clip_z"])
        norm.lo_ = np.asarray(data["lo"], dtype=np.float32)
        norm.hi_ = np.asarray(data["hi"], dtype=np.float32)
        norm.mean_ = np.asarray(data["mean"], dtype=np.float32)
        norm.std_ = np.asarray(data["std"], dtype=np.float32)
        norm.fitted_ = bool(data.get("fitted", True))
        return norm

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "ConceptNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text()))


def expand_linear_features_np(
    c_arr: np.ndarray,
    specs: Sequence[ConceptSpec],
) -> np.ndarray:
    """Expand `(N, K)` normalized concepts into linear TaskHead features with `(sin θ, cos θ)` for angles."""
    arr = np.asarray(c_arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != len(specs):
        raise ValueError(f"Expected shape (N, {len(specs)}), got {arr.shape}")
    if not any(s.kind == "angle_deg" for s in specs):
        return arr
    parts: List[np.ndarray] = []
    for k, spec in enumerate(specs):
        col = arr[:, k : k + 1]
        if spec.kind == "angle_deg":
            parts.append(np.sin(col))
            parts.append(np.cos(col))
        else:
            parts.append(col)
    return np.concatenate(parts, axis=1).astype(np.float32)


def collapse_linear_weights_to_concepts(
    w_mat: np.ndarray,
    specs: Sequence[ConceptSpec],
    signed: bool = True,
) -> np.ndarray:
    """Collapse linear `(C, K + n_angles)` TaskHead weights back to `(C, K)` per-concept weights."""
    w = np.asarray(w_mat, dtype=np.float64)
    n_angles = sum(1 for s in specs if s.kind == "angle_deg")
    K = len(specs)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    if w.shape[1] == K:
        return w.copy()
    if w.shape[1] != K + n_angles:
        raise ValueError(f"Expected weight width {K} or {K + n_angles}, got {w.shape[1]}")

    out = np.zeros((w.shape[0], K), dtype=np.float64)
    col_idx = 0
    for k, spec in enumerate(specs):
        if spec.kind == "angle_deg":
            w_sin = w[:, col_idx]
            w_cos = w[:, col_idx + 1]
            mag = np.hypot(w_sin, w_cos)
            if signed:
                dom_sign = np.where(np.abs(w_sin) >= 1e-8, np.sign(w_sin), np.where(w_cos < 0, -1.0, 1.0))
                out[:, k] = dom_sign * mag
            else:
                out[:, k] = mag
            col_idx += 2
        else:
            out[:, k] = w[:, col_idx]
            col_idx += 1
    return out
