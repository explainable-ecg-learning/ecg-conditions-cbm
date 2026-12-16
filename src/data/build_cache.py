"""Multiprocess cache builder for PTB-XL (train/val/test) and zero-shot OOD cohorts.

Usage:
    .venv/bin/python -m src.data.build_cache --preset dev --workers 16
    .venv/bin/python -m src.data.build_cache --preset full --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import wfdb

from src.concepts.extractor import extract_concepts_500hz
from src.concepts.schema import (
    CANONICAL_ALL_CONCEPTS,
    CANONICAL_SIGNAL_CONCEPTS,
    DELEAKED_FORM_CODES,
    RHYTHM_CONCEPT_CODES,
    ConceptNormalizer,
    get_concept_schema,
)
from src.data.repo_bridge import (
    downsample_500_to_100,
    load_ood_table,
    load_ptbxl_table,
    map_ood_labels,
    preprocess_ecg_500hz,
    resolve_ecg_data_repo,
)
from src.utils import RHYTHM_NAMES, SUBCLASS_NAMES, SUPERCLASS_NAMES

_N_SIGNAL = len(CANONICAL_SIGNAL_CONCEPTS)  # 64
_N_FORM = len(DELEAKED_FORM_CODES)          # 15
_N_RHYTHM = len(RHYTHM_CONCEPT_CODES)       # 12
_N_ALL = len(CANONICAL_ALL_CONCEPTS)        # 91


def _process_ptbxl_row(args: Tuple[int, str]) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    row_i, wf_path = args
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sig, _ = wfdb.rdsamp(wf_path)
        sig500 = preprocess_ecg_500hz(sig.T, orig_fs=500)
        if sig500 is None:
            raise ValueError("Preprocess failed")
        vals, msk = extract_concepts_500hz(sig500, fs=500)
        sig100 = downsample_500_to_100(sig500).astype(np.float16)
    except Exception:
        sig100 = np.zeros((12, 1000), dtype=np.float16)
        vals = np.zeros(_N_SIGNAL, dtype=np.float32)
        msk = np.zeros(_N_SIGNAL, dtype=np.float32)
    return row_i, sig100, vals, msk


def _process_ood_chunk(args: Tuple[str, np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a slice of indices from a single combined HDF5 shard, extract 500 Hz concepts, and downsample."""
    shard_path, out_positions, shard_indices = args
    n = len(shard_indices)
    sigs_100 = np.zeros((n, 12, 1000), dtype=np.float16)
    vals_64 = np.zeros((n, _N_SIGNAL), dtype=np.float32)
    msks_64 = np.zeros((n, _N_SIGNAL), dtype=np.float32)

    with h5py.File(shard_path, "r") as f:
        sigs_500 = f["signals"][shard_indices]

    for j in range(n):
        s500 = sigs_500[j].astype(np.float32)
        v, m = extract_concepts_500hz(s500, fs=500)
        vals_64[j] = v
        msks_64[j] = m
        sigs_100[j] = downsample_500_to_100(s500).astype(np.float16)

    return out_positions, sigs_100, vals_64, msks_64


def _write_h5_cache(
    h5_path: Path,
    signals: np.ndarray,
    concepts_raw: np.ndarray,
    concept_mask: np.ndarray,
    df: pd.DataFrame,
    y_super: np.ndarray,
    mask_super: np.ndarray,
    y_sub: np.ndarray,
    mask_sub: np.ndarray,
    y_rhythm: np.ndarray,
    mask_rhythm: np.ndarray,
) -> None:
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(df)
    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "w") as f:
        f.create_dataset(
            "signals", data=signals, dtype=np.float16,
            chunks=(min(128, max(n, 1)), 12, 1000), compression="lzf",
        )
        f.create_dataset("concepts_raw", data=concepts_raw, dtype=np.float32)
        f.create_dataset("concept_mask", data=concept_mask, dtype=np.float32)
        f.create_dataset("y_super", data=y_super, dtype=np.uint8)
        f.create_dataset("mask_super", data=mask_super, dtype=np.uint8)
        f.create_dataset("y_sub", data=y_sub, dtype=np.uint8)
        f.create_dataset("mask_sub", data=mask_sub, dtype=np.uint8)
        f.create_dataset("y_rhythm", data=y_rhythm, dtype=np.uint8)
        f.create_dataset("mask_rhythm", data=mask_rhythm, dtype=np.uint8)
        is_clean = df["is_clean"].to_numpy(dtype=np.uint8) if "is_clean" in df.columns else np.ones(n, dtype=np.uint8)
        severity = df["severity"].to_numpy(dtype=np.uint8) if "severity" in df.columns else np.zeros(n, dtype=np.uint8)
        f.create_dataset("is_clean", data=is_clean, dtype=np.uint8)
        f.create_dataset("severity", data=severity, dtype=np.uint8)
        f.create_dataset("source_dataset", data=np.array(df["source_dataset"].tolist(), dtype=object), dtype=str_dtype)
        f.create_dataset("patient_id", data=np.array(df["patient_id_str"].tolist(), dtype=object), dtype=str_dtype)
        f.create_dataset("record_id", data=np.array(df["record_id_str"].tolist(), dtype=object), dtype=str_dtype)


def _h5_matches_count(h5_path: Path, expected_n: int) -> bool:
    if not h5_path.exists():
        return False
    try:
        with h5py.File(h5_path, "r") as f:
            return int(f["signals"].shape[0]) == expected_n and int(f["concepts_raw"].shape[1]) == _N_ALL
    except Exception:
        return False


def _sample_dev_df(df: pd.DataFrame, n_target: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n_target:
        return df.reset_index(drop=True)
    return df.sample(n=n_target, random_state=seed).reset_index(drop=True)


def build_cache(
    preset: str,
    out_dir: Path,
    ecg_data_repo: Path,
    workers: int = 16,
    overwrite: bool = False,
    skip_ood: bool = False,
    ood_only: bool = False,
    cohorts: Sequence[str] = ("georgia_ecg", "chapman_shaoxing", "code15"),
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {"preset": preset, "splits": {}, "ood": {}}

    if not ood_only:
        ptb_df = load_ptbxl_table(ecg_data_repo)
        dev_caps = {"train": 600, "val": 150, "test": 150}
        for split_name in ("train", "val", "test"):
            sub = ptb_df[ptb_df["split"] == split_name].reset_index(drop=True)
            if preset == "dev":
                sub = _sample_dev_df(sub, dev_caps[split_name], seed=42)
            h5_path = out_dir / f"ptbxl_{split_name}.h5"
            n = len(sub)
            if not overwrite and _h5_matches_count(h5_path, n):
                print(f"[cache] Reusing existing {h5_path} (n={n})")
            else:
                print(f"[cache] Building PTB-XL {split_name} (n={n}, workers={workers})...")
                signals = np.zeros((n, 12, 1000), dtype=np.float16)
                vals_all = np.zeros((n, _N_ALL), dtype=np.float32)
                msks_all = np.zeros((n, _N_ALL), dtype=np.float32)

                tasks = [(i, p) for i, p in enumerate(sub["wf_path"])]
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for i, s100, v64, m64 in ex.map(_process_ptbxl_row, tasks, chunksize=32):
                        signals[i] = s100
                        vals_all[i, :_N_SIGNAL] = v64
                        msks_all[i, :_N_SIGNAL] = m64

                scp_form = np.stack(sub["_scp_form"].to_list(), axis=0).astype(np.float32)
                scp_rhythm = np.stack(sub["_scp_rhythm"].to_list(), axis=0).astype(np.float32)
                vals_all[:, _N_SIGNAL : _N_SIGNAL + _N_FORM] = scp_form
                vals_all[:, _N_SIGNAL + _N_FORM :] = scp_rhythm
                msks_all[:, _N_SIGNAL:] = 1.0

                y_super = np.stack(sub["_y_super"].to_list(), axis=0).astype(np.uint8)
                y_sub = np.stack(sub["_y_sub"].to_list(), axis=0).astype(np.uint8)
                y_rhythm = np.stack(sub["_y_rhythm"].to_list(), axis=0).astype(np.uint8)

                _write_h5_cache(
                    h5_path=h5_path,
                    signals=signals,
                    concepts_raw=vals_all,
                    concept_mask=msks_all,
                    df=sub,
                    y_super=y_super,
                    mask_super=np.ones_like(y_super, dtype=np.uint8),
                    y_sub=y_sub,
                    mask_sub=np.ones_like(y_sub, dtype=np.uint8),
                    y_rhythm=y_rhythm,
                    mask_rhythm=np.ones_like(y_rhythm, dtype=np.uint8),
                )
            summary["splits"][split_name] = {
                "n": n,
                "n_clean": int(sub["is_clean"].sum()),
                "super_pos": np.stack(sub["_y_super"].to_list(), axis=0).sum(axis=0).tolist(),
            }

        # Fit ConceptNormalizer strictly on ptbxl_train.h5 (`mask == 1`)
        with h5py.File(out_dir / "ptbxl_train.h5", "r") as f:
            tr_vals = f["concepts_raw"][:]
            tr_msks = f["concept_mask"][:]
        norm91 = ConceptNormalizer(get_concept_schema("canonical")).fit(tr_vals, tr_msks)
        norm91.save(out_dir / "normalizer_91.json")

    if not skip_ood:
        ood_df = load_ood_table(ecg_data_repo, cohorts=cohorts)
        combined_dir = ecg_data_repo / "combined" / "data"
        for cohort in cohorts:
            sub = ood_df[ood_df["source_dataset"] == cohort].reset_index(drop=True)
            if preset == "dev":
                sub = _sample_dev_df(sub, 120, seed=42).sort_values(["shard_file", "shard_idx"]).reset_index(drop=True)
            h5_path = out_dir / f"ood_{cohort}.h5"
            n = len(sub)
            if not overwrite and _h5_matches_count(h5_path, n):
                print(f"[cache] Reusing existing {h5_path} (n={n})")
            else:
                print(f"[cache] Building OOD {cohort} (n={n}, workers={workers})...")
                signals = np.zeros((n, 12, 1000), dtype=np.float16)
                vals_all = np.zeros((n, _N_ALL), dtype=np.float32)
                msks_all = np.zeros((n, _N_ALL), dtype=np.float32)

                chunk_tasks: List[Tuple[str, np.ndarray, np.ndarray]] = []
                for shard_name, grp in sub.groupby("shard_file", sort=False):
                    shard_path = str(combined_dir / str(shard_name))
                    pos_arr = grp.index.to_numpy(dtype=np.int64)
                    idx_arr = grp["shard_idx"].to_numpy(dtype=np.int64)
                    for start in range(0, len(pos_arr), 128):
                        chunk_tasks.append((shard_path, pos_arr[start : start + 128], idx_arr[start : start + 128]))

                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for pos_c, s_c, v_c, m_c in ex.map(_process_ood_chunk, chunk_tasks):
                        signals[pos_c] = s_c
                        vals_all[pos_c, :_N_SIGNAL] = v_c
                        msks_all[pos_c, :_N_SIGNAL] = m_c

                mapped = map_ood_labels(cohort, sub["raw_labels"])
                y_super, mask_super = mapped["superdiagnostic"]
                y_sub, mask_sub = mapped["subdiagnostic"]
                y_rhythm, mask_rhythm = mapped["rhythm"]

                _write_h5_cache(
                    h5_path=h5_path,
                    signals=signals,
                    concepts_raw=vals_all,
                    concept_mask=msks_all,
                    df=sub,
                    y_super=y_super,
                    mask_super=mask_super,
                    y_sub=y_sub,
                    mask_sub=mask_sub,
                    y_rhythm=y_rhythm,
                    mask_rhythm=mask_rhythm,
                )
            summary["ood"][cohort] = n

    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100 Hz signal + 500 Hz concept HDF5 caches.")
    parser.add_argument("--preset", choices=("dev", "full"), default="dev")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--ecg-data-repo", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-ood", action="store_true")
    parser.add_argument("--ood-only", action="store_true")
    parser.add_argument("--cohorts", nargs="+", default=["georgia_ecg", "chapman_shaoxing", "code15"])
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"data/cache/{args.preset}")
    repo = resolve_ecg_data_repo(args.ecg_data_repo)
    summary = build_cache(
        preset=args.preset,
        out_dir=out_dir,
        ecg_data_repo=repo,
        workers=args.workers,
        overwrite=args.overwrite,
        skip_ood=args.skip_ood,
        ood_only=args.ood_only,
        cohorts=args.cohorts,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
