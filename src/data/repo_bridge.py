"""Read-only bridge to `../ecg-data-repo` (PTB-XL + Combined OOD shards), SCP/SNOMED label parsing, and preprocessing."""
from __future__ import annotations

import ast
import os
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, savgol_filter, sosfiltfilt

from src.concepts.schema import DELEAKED_FORM_CODES, RHYTHM_CONCEPT_CODES
from src.utils import RHYTHM_NAMES, SUBCLASS_NAMES, SUPERCLASS_NAMES


def resolve_ecg_data_repo(path: Optional[str | Path] = None) -> Path:
    """Resolve the read-only `ecg-data-repo` root directory."""
    if path is not None:
        return Path(path).resolve()
    return Path(os.environ.get("ECG_DATA_REPO", "../ecg-data-repo")).resolve()


def resolve_ecg_dataset_dir(repo_root: Path, dataset_name: str) -> Path:
    """Resolve dataset directory inside `ecg-data-repo` (`datasets/<name>` or legacy `<name>`)."""
    cand_new = repo_root / "datasets" / dataset_name
    if cand_new.exists():
        return cand_new
    cand_old = repo_root / dataset_name
    if cand_old.exists():
        return cand_old
    return cand_new


@lru_cache(maxsize=8)
def _bandpass_sos(low_hz: float, high_hz: float, order: int, fs: float) -> np.ndarray:
    nyq = 0.5 * fs
    return butter(order, [low_hz / nyq, min(high_hz / nyq, 0.99)], btype="bandpass", output="sos")


@lru_cache(maxsize=16)
def _notch_ba(f0: float, q: float, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    return iirnotch(w0=f0, Q=q, fs=fs)


def _sanitize_nans(signal: np.ndarray) -> np.ndarray:
    if np.isfinite(signal).all():
        return signal
    out = signal.copy()
    t = np.arange(out.shape[1])
    for ch in range(out.shape[0]):
        fin = np.isfinite(out[ch])
        if not fin.any():
            out[ch] = 0.0
        elif not fin.all():
            out[ch, ~fin] = np.interp(t[~fin], t[fin], out[ch, fin])
    return out


def preprocess_ecg_500hz(signal: np.ndarray, orig_fs: int = 500) -> Optional[np.ndarray]:
    """Match `ecg-data-repo/combined/preprocessing.py` in calibrated physical mV at 500 Hz `(12, 5000)`."""
    if signal.ndim != 2 or signal.shape[0] != 12 or signal.shape[1] < 100:
        return None
    x = _sanitize_nans(signal.astype(np.float64, copy=True))
    x -= np.mean(x, axis=1, keepdims=True)
    if orig_fs != 500:
        g = gcd(int(orig_fs), 500)
        x = resample_poly(x, up=500 // g, down=int(orig_fs) // g, axis=1)
    sos = _bandpass_sos(0.5, 40.0, 4, 500.0)
    if x.shape[1] > 27:
        x = sosfiltfilt(sos, x, axis=1)
    for f0 in (50.0, 60.0):
        b, a = _notch_ba(f0, 30.0, 500.0)
        if x.shape[1] > 30:
            x = filtfilt(b, a, x, axis=1)
    win = 7  # ~14 ms at 500 Hz
    if x.shape[1] > win:
        x = savgol_filter(x, window_length=win, polyorder=3, axis=1)
    target_len = 5000
    cur = x.shape[1]
    if cur > target_len:
        s = (cur - target_len) // 2
        x = x[:, s : s + target_len]
    elif cur < target_len:
        pad = target_len - cur
        x = np.pad(x, ((0, 0), (pad // 2, pad - pad // 2)), mode="constant")
    x = np.clip(x, -20.0, 20.0)
    if not np.isfinite(x).all():
        return None
    return x.astype(np.float32)


def downsample_500_to_100(signal_500hz: np.ndarray) -> np.ndarray:
    """Polyphase anti-aliased downsampling `(12, 5000)` -> `(12, 1000)` preserving calibrated mV."""
    out = resample_poly(signal_500hz.astype(np.float64, copy=False), up=1, down=5, axis=1)
    if out.shape[1] > 1000:
        out = out[:, :1000]
    elif out.shape[1] < 1000:
        out = np.pad(out, ((0, 0), (0, 1000 - out.shape[1])), mode="constant")
    return out.astype(np.float32)


def parse_ptbxl_scp_codes(raw: object) -> Dict[str, float]:
    """Parse PTB-XL ``scp_codes`` string dict, preserving ``0.0`` confirmed statements."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return {}
    try:
        d = ast.literal_eval(str(raw))
        if not isinstance(d, dict):
            return {}
        return {str(k): float(v) for k, v in d.items() if float(v) >= 0.0}
    except Exception:
        return {}


def _compute_ptbxl_label_matrices(
    scp_series: pd.Series,
    scp_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute multi-label target matrices for superdiagnostic, subdiagnostic, rhythm, and de-leaked form SCPs.

    CRITICAL: uses ``likelihood >= 0.0`` because PTB-XL encodes confirmed rhythm/form statements
    (e.g. ``'SR': 0.0``) with likelihood ``0.0``.
    """
    diag_df = scp_df[scp_df["diagnostic"] == 1]
    code_to_super: Dict[str, int] = {}
    code_to_sub: Dict[str, int] = {}
    for code, row in diag_df.iterrows():
        sc = str(row["diagnostic_class"])
        subc = str(row["diagnostic_subclass"])
        if sc in SUPERCLASS_NAMES:
            code_to_super[str(code)] = SUPERCLASS_NAMES.index(sc)
        if subc in SUBCLASS_NAMES:
            code_to_sub[str(code)] = SUBCLASS_NAMES.index(subc)

    rhythm_to_idx = {c: i for i, c in enumerate(RHYTHM_NAMES)}
    form_to_idx = {c: i for i, c in enumerate(DELEAKED_FORM_CODES)}
    rhythm_concept_to_idx = {c: i for i, c in enumerate(RHYTHM_CONCEPT_CODES)}

    n = len(scp_series)
    y_super = np.zeros((n, len(SUPERCLASS_NAMES)), dtype=np.uint8)
    y_sub = np.zeros((n, len(SUBCLASS_NAMES)), dtype=np.uint8)
    y_rhythm = np.zeros((n, len(RHYTHM_NAMES)), dtype=np.uint8)
    scp_form = np.zeros((n, len(DELEAKED_FORM_CODES)), dtype=np.uint8)
    scp_rhythm = np.zeros((n, len(RHYTHM_CONCEPT_CODES)), dtype=np.uint8)

    for i, raw in enumerate(scp_series):
        d = parse_ptbxl_scp_codes(raw)
        for code, likelihood in d.items():
            if likelihood < 0.0:
                continue
            if code in code_to_super:
                y_super[i, code_to_super[code]] = 1
            if code in code_to_sub:
                y_sub[i, code_to_sub[code]] = 1
            if code in rhythm_to_idx:
                y_rhythm[i, rhythm_to_idx[code]] = 1
            if code in form_to_idx:
                scp_form[i, form_to_idx[code]] = 1
            if code in rhythm_concept_to_idx:
                scp_rhythm[i, rhythm_concept_to_idx[code]] = 1

    return y_super, y_sub, y_rhythm, scp_form, scp_rhythm


def load_ptbxl_table(
    repo_root: Path,
    max_error_severity: int = 2,
    exclude_error_flags: Sequence[str] = ("err_longitudinal_demo_conflict",),
) -> pd.DataFrame:
    """Load harmonized PTB-XL metadata (`max_error_severity <= 2`, 20,885 records) with zero split leakage."""
    ptb_root = resolve_ecg_dataset_dir(repo_root, "ptbxl")
    ptb_dir = ptb_root / "data"
    err_csv = ptb_root / "quality" / "error_labels.csv"

    db = pd.read_csv(ptb_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(ptb_dir / "scp_statements.csv", index_col=0)
    err = pd.read_csv(err_csv, index_col="ecg_id")

    sev = err["severity_tier"].astype(str).str.slice(0, 1).astype(int)
    keep = sev <= max_error_severity
    for flag in exclude_error_flags:
        if flag in err.columns:
            keep = keep & (err[flag] == 0)

    df = db.loc[keep].copy()
    df["ecg_id"] = df.index.astype(int)
    df["severity"] = sev.loc[df.index].astype(int)
    df["is_clean"] = (df["severity"] == 0).astype(np.uint8)
    df["source_dataset"] = "ptbxl"
    df["patient_id_str"] = df["patient_id"].astype(int).astype(str)
    df["record_id_str"] = df["ecg_id"].astype(str)
    df["wf_path"] = [str(ptb_dir / fn) for fn in df["filename_hr"]]

    split = np.where(df["strat_fold"] == 10, "test", np.where(df["strat_fold"] == 9, "val", "train"))
    df["split"] = split

    y_super, y_sub, y_rhythm, scp_form, scp_rhythm = _compute_ptbxl_label_matrices(df["scp_codes"], scp)
    df["_y_super"] = list(y_super)
    df["_y_sub"] = list(y_sub)
    df["_y_rhythm"] = list(y_rhythm)
    df["_scp_form"] = list(scp_form)
    df["_scp_rhythm"] = list(scp_rhythm)

    tr_p = set(df.loc[df["split"] == "train", "patient_id_str"])
    va_p = set(df.loc[df["split"] == "val", "patient_id_str"])
    te_p = set(df.loc[df["split"] == "test", "patient_id_str"])
    assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p), "PTB-XL patient leakage detected!"

    return df.reset_index(drop=True)


# Cohort-specific OOD label mappings to PTB-XL tasks.
# CRITICAL: In Chapman-Shaoxing, `AF` = Atrial Flutter (164890007 -> AFLT) and `AFIB` = Atrial Fibrillation (164889003 -> AFIB).
# In Georgia & CODE-15%, `AF` = Atrial Fibrillation (164889003 -> AFIB), and in Georgia `AFL` = Atrial Flutter (AFLT).
_OOD_MAPPINGS: Dict[str, Dict[str, Dict[str, Set[str]]]] = {
    "code15": {
        "superdiagnostic": {
            "NORM": {"NORMAL"},
            "CD": {"1dAVb", "LBBB", "RBBB"},
        },
        "subdiagnostic": {
            "NORM": {"NORMAL"},
            "_AVB": {"1dAVb"},
            "CLBBB": {"LBBB"},
            "CRBBB": {"RBBB"},
        },
        "rhythm": {
            "AFIB": {"AF"},
            "SBRAD": {"SB"},
            "STACH": {"ST"},
        },
    },
    "chapman_shaoxing": {
        "superdiagnostic": {
            "MI": {"MI"},
            "STTC": {"STTC", "STDD", "STE", "STTU", "TWC", "TWO", "QTIE"},
            "CD": {"1AVB", "2AVB", "2AVB1", "3AVB", "AVB", "LBBB", "RBBB", "IDC", "WPW"},
            "HYP": {"LVH", "RVH", "RAH"},
        },
        "subdiagnostic": {
            "_AVB": {"1AVB", "2AVB", "2AVB1", "3AVB", "AVB"},
            "CLBBB": {"LBBB"},
            "CRBBB": {"RBBB"},
            "IVCD": {"IDC"},
            "WPW": {"WPW"},
            "LVH": {"LVH"},
            "RVH": {"RVH"},
            "RAO/RAE": {"RAH"},
            "STTC": {"STTC", "STDD", "STE", "STTU", "TWC", "TWO"},
        },
        "rhythm": {
            "AFIB": {"AFIB"},
            "AFLT": {"AF"},
            "SBRAD": {"SB"},
            "SR": {"SR"},
            "STACH": {"ST"},
            "SARRH": {"SA"},
            "SVTAC": {"SVT", "AT", "AVRT"},
            "BIGU": {"ABI", "VB"},
            "TRIGU": {"VET"},
        },
    },
    "georgia_ecg": {
        "superdiagnostic": {
            "NORM": {"NSR"},
            "MI": {"MI"},
            "STTC": {"NSSTTA", "STC", "STD", "STE", "STIAb", "TAb", "TInv", "LQT", "AnMIs", "IIs", "LIs", "AMIs"},
            "CD": {"IAVB", "IIAVB", "AVB", "CHB", "LBBB", "ILBBB", "RBBB", "CRBBB", "IRBBB", "LAnFB", "LPFB", "NSIVCB", "BBB", "WPW"},
            "HYP": {"LVH", "RVH", "VH", "LAA", "LAE", "RAAb", "AH"},
        },
        "subdiagnostic": {
            "NORM": {"NSR"},
            "_AVB": {"IAVB", "IIAVB", "AVB", "CHB"},
            "CLBBB": {"LBBB"},
            "ILBBB": {"ILBBB"},
            "CRBBB": {"CRBBB", "RBBB"},
            "IRBBB": {"IRBBB"},
            "LAFB/LPFB": {"LAnFB", "LPFB"},
            "IVCD": {"NSIVCB"},
            "WPW": {"WPW"},
            "LVH": {"LVH"},
            "RVH": {"RVH"},
            "LAO/LAE": {"LAA", "LAE"},
            "RAO/RAE": {"RAAb"},
            "ISCA": {"AnMIs"},
            "ISCI": {"IIs"},
            "STTC": {"NSSTTA", "STC", "STD", "STE", "STIAb", "TAb", "TInv"},
        },
        "rhythm": {
            "AFIB": {"AF", "AFAFL"},
            "AFLT": {"AFL", "AFAFL"},
            "SBRAD": {"SB", "Brady"},
            "SR": {"NSR"},
            "STACH": {"STach"},
            "SARRH": {"SA"},
            "SVTAC": {"SVT", "ATach"},
            "PACE": {"AP", "VPP"},
            "BIGU": {"VBig"},
            "TRIGU": {"VTrig"},
        },
    },
}


def map_ood_labels(
    cohort: str,
    raw_labels_series: pd.Series,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Map cohort-specific pipe-delimited ``raw_labels`` to `(targets, target_mask)` per task."""
    if cohort not in _OOD_MAPPINGS:
        raise ValueError(f"Unknown OOD cohort '{cohort}'")
    cmap = _OOD_MAPPINGS[cohort]
    n = len(raw_labels_series)

    task_specs = (
        ("superdiagnostic", SUPERCLASS_NAMES),
        ("subdiagnostic", SUBCLASS_NAMES),
        ("rhythm", RHYTHM_NAMES),
    )

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    label_sets: List[Set[str]] = [
        {p.strip() for p in str(s).split("|") if p.strip()} if pd.notna(s) else set()
        for s in raw_labels_series
    ]

    for task, class_names in task_specs:
        c_num = len(class_names)
        y = np.zeros((n, c_num), dtype=np.uint8)
        m = np.zeros((n, c_num), dtype=np.uint8)
        tmap = cmap[task]
        for c_idx, cname in enumerate(class_names):
            if cname not in tmap:
                continue
            m[:, c_idx] = 1
            pos_tokens = tmap[cname]
            for i, lset in enumerate(label_sets):
                if lset & pos_tokens:
                    y[i, c_idx] = 1
        out[task] = (y, m)
    return out


def load_ood_table(
    repo_root: Path,
    cohorts: Sequence[str] = ("georgia_ecg", "chapman_shaoxing", "code15"),
) -> pd.DataFrame:
    """Load all 0_clean OOD records from `combined/data/metadata.csv.gz` sorted by shard."""
    meta_path = resolve_ecg_dataset_dir(repo_root, "combined") / "data" / "metadata.csv.gz"
    df = pd.read_csv(meta_path, low_memory=False)
    df = df[df["source_dataset"].isin(list(cohorts))].copy()
    df["severity"] = 0
    df["is_clean"] = 1
    df["patient_id_str"] = df["patient_id"].astype(str)
    df["record_id_str"] = df["source_dataset"].astype(str) + ":" + df["source_record_id"].astype(str)
    df = df.sort_values(["source_dataset", "shard_file", "shard_idx"]).reset_index(drop=True)
    return df
