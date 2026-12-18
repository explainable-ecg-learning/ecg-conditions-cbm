"""Multiprocess cache builder for PTB-XL (train/val/test) and zero-shot OOD cohorts.

Usage:
    .venv/bin/python -m src.data.build_cache --preset dev --workers 16
    .venv/bin/python -m src.data.build_cache --preset full --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
    resolve_ecg_dataset_dir,
)
from src.utils import RHYTHM_NAMES, SUBCLASS_NAMES, SUPERCLASS_NAMES

_N_SIGNAL = len(CANONICAL_SIGNAL_CONCEPTS)  # 64
_N_FORM = len(DELEAKED_FORM_CODES)          # 15
_N_RHYTHM = len(RHYTHM_CONCEPT_CODES)       # 12
_N_ALL = len(CANONICAL_ALL_CONCEPTS)        # 91


def _decode_str(val: object) -> str:
    return val.decode("utf-8") if isinstance(val, (bytes, np.bytes_)) else str(val)


def _process_ptbxl_row(
    args: Tuple[int, str, int, bool],
) -> Tuple[int, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    row_i, wf_path, sampling_rate, extract_concepts = args
    sig_len = 5000 if int(sampling_rate) == 500 else 1000
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sig, _ = wfdb.rdsamp(wf_path)
        sig500 = preprocess_ecg_500hz(sig.T, orig_fs=500)
        if sig500 is None:
            raise ValueError("Preprocess failed")
        if extract_concepts:
            vals, msk = extract_concepts_500hz(sig500, fs=500)
        else:
            vals, msk = None, None
        sig_out = (
            sig500.astype(np.float16)
            if int(sampling_rate) == 500
            else downsample_500_to_100(sig500).astype(np.float16)
        )
    except Exception:
        sig_out = np.zeros((12, sig_len), dtype=np.float16)
        vals = np.zeros(_N_SIGNAL, dtype=np.float32) if extract_concepts else None
        msk = np.zeros(_N_SIGNAL, dtype=np.float32) if extract_concepts else None
    return row_i, sig_out, vals, msk


def _process_ood_chunk(
    args: Tuple[str, np.ndarray, np.ndarray, int, bool],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Read a slice of indices from a combined HDF5 shard, optionally extract 500 Hz concepts, and format at target SR."""
    shard_path, out_positions, shard_indices, sampling_rate, extract_concepts = args
    n = len(shard_indices)
    sr = int(sampling_rate)
    sig_len = 5000 if sr == 500 else 1000

    with h5py.File(shard_path, "r") as f:
        sigs_500 = f["signals"][shard_indices]

    if sr == 500 and not extract_concepts:
        return out_positions, np.asarray(sigs_500, dtype=np.float16), None, None

    sigs_out = np.zeros((n, 12, sig_len), dtype=np.float16)
    vals_64 = np.zeros((n, _N_SIGNAL), dtype=np.float32) if extract_concepts else None
    msks_64 = np.zeros((n, _N_SIGNAL), dtype=np.float32) if extract_concepts else None

    for j in range(n):
        s500 = sigs_500[j].astype(np.float32)
        if extract_concepts:
            v, m = extract_concepts_500hz(s500, fs=500)
            vals_64[j] = v  # type: ignore[index]
            msks_64[j] = m  # type: ignore[index]
        sigs_out[j] = (
            sigs_500[j].astype(np.float16)
            if sr == 500
            else downsample_500_to_100(s500).astype(np.float16)
        )

    return out_positions, sigs_out, vals_64, msks_64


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
    sampling_rate: int = 100,
) -> None:
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(df)
    sig_len = int(signals.shape[2])
    chunk_n = min(64 if int(sampling_rate) == 500 else 128, max(n, 1))
    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "w") as f:
        f.attrs["sampling_rate"] = int(sampling_rate)
        f.create_dataset(
            "signals", data=signals, dtype=np.float16,
            chunks=(chunk_n, 12, sig_len), compression="lzf",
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


def _h5_matches_count(h5_path: Path, expected_n: int, sampling_rate: int = 100) -> bool:
    if not h5_path.exists():
        return False
    expected_len = 5000 if int(sampling_rate) == 500 else 1000
    try:
        with h5py.File(h5_path, "r") as f:
            return (
                int(f["signals"].shape[0]) == expected_n
                and int(f["signals"].shape[2]) == expected_len
                and int(f["concepts_raw"].shape[1]) == _N_ALL
            )
    except Exception:
        return False


def _sample_dev_df(df: pd.DataFrame, n_target: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n_target:
        return df.reset_index(drop=True)
    return df.sample(n=n_target, random_state=seed).reset_index(drop=True)


def _load_reusable_concepts(
    src_h5: Path, expected_record_ids: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray]:
    if not src_h5.exists():
        raise FileNotFoundError(f"--reuse-concepts-from source file missing: {src_h5}")
    with h5py.File(src_h5, "r") as f:
        src_ids = [_decode_str(x) for x in f["record_id"][:]]
        if src_ids != list(expected_record_ids):
            raise ValueError(
                f"record_id mismatch in {src_h5}: len={len(src_ids)} vs {len(expected_record_ids)}"
            )
        vals = f["concepts_raw"][:].astype(np.float32)
        msks = f["concept_mask"][:].astype(np.float32)
    return vals, msks


def build_cache(
    preset: str,
    out_dir: Path,
    ecg_data_repo: Path,
    workers: int = 16,
    overwrite: bool = False,
    skip_ood: bool = False,
    ood_only: bool = False,
    cohorts: Sequence[str] = ("georgia_ecg", "chapman_shaoxing", "code15"),
    sampling_rate: int = 100,
    reuse_concepts_from: Optional[Path] = None,
) -> Dict[str, object]:
    sr = int(sampling_rate)
    if sr not in (100, 500):
        raise ValueError(f"Unsupported sampling_rate={sr}; expected 100 or 500.")
    sig_len = 5000 if sr == 500 else 1000
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {
        "preset": preset,
        "sampling_rate": sr,
        "reuse_concepts_from": str(reuse_concepts_from) if reuse_concepts_from else None,
        "splits": {},
        "ood": {},
    }

    if not ood_only:
        ptb_df = load_ptbxl_table(ecg_data_repo)
        dev_caps = {"train": 600, "val": 150, "test": 150}
        for split_name in ("train", "val", "test"):
            sub = ptb_df[ptb_df["split"] == split_name].reset_index(drop=True)
            if preset == "dev":
                sub = _sample_dev_df(sub, dev_caps[split_name], seed=42)
            h5_path = out_dir / f"ptbxl_{split_name}.h5"
            n = len(sub)
            if not overwrite and _h5_matches_count(h5_path, n, sampling_rate=sr):
                print(f"[cache] Reusing existing {h5_path} (n={n}, sr={sr})")
            else:
                reused = None
                if reuse_concepts_from is not None:
                    src_h5 = reuse_concepts_from / f"ptbxl_{split_name}.h5"
                    if src_h5.exists():
                        reused = _load_reusable_concepts(src_h5, sub["record_id_str"].tolist())
                extract_flag = reused is None
                print(
                    f"[cache] Building PTB-XL {split_name} (n={n}, sr={sr} Hz, "
                    f"{'reuse concepts' if not extract_flag else 'extract concepts'}, workers={workers})..."
                )
                signals = np.zeros((n, 12, sig_len), dtype=np.float16)
                vals_all = reused[0] if reused is not None else np.zeros((n, _N_ALL), dtype=np.float32)
                msks_all = reused[1] if reused is not None else np.zeros((n, _N_ALL), dtype=np.float32)

                tasks = [(i, p, sr, extract_flag) for i, p in enumerate(sub["wf_path"])]
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for i, sig_arr, v64, m64 in ex.map(_process_ptbxl_row, tasks, chunksize=32):
                        signals[i] = sig_arr
                        if extract_flag and v64 is not None and m64 is not None:
                            vals_all[i, :_N_SIGNAL] = v64
                            msks_all[i, :_N_SIGNAL] = m64

                if extract_flag:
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
                    sampling_rate=sr,
                )
            summary["splits"][split_name] = {
                "n": n,
                "n_clean": int(sub["is_clean"].sum()),
                "super_pos": np.stack(sub["_y_super"].to_list(), axis=0).sum(axis=0).tolist(),
            }

        # Reuse exact train normalizer_91.json when reusing concepts, or fit strictly on ptbxl_train.h5 (`mask == 1`)
        norm_dst = out_dir / "normalizer_91.json"
        if reuse_concepts_from is not None and (reuse_concepts_from / "normalizer_91.json").exists():
            shutil.copy2(reuse_concepts_from / "normalizer_91.json", norm_dst)
        else:
            with h5py.File(out_dir / "ptbxl_train.h5", "r") as f:
                tr_vals = f["concepts_raw"][:]
                tr_msks = f["concept_mask"][:]
            norm91 = ConceptNormalizer(get_concept_schema("canonical")).fit(tr_vals, tr_msks)
            norm91.save(norm_dst)

    if not skip_ood:
        ood_df = load_ood_table(ecg_data_repo, cohorts=cohorts)
        combined_dir = resolve_ecg_dataset_dir(ecg_data_repo, "combined") / "data"
        for cohort in cohorts:
            sub = ood_df[ood_df["source_dataset"] == cohort].reset_index(drop=True)
            if preset == "dev":
                sub = _sample_dev_df(sub, 120, seed=42).sort_values(["shard_file", "shard_idx"]).reset_index(drop=True)
            h5_path = out_dir / f"ood_{cohort}.h5"
            n = len(sub)
            if not overwrite and _h5_matches_count(h5_path, n, sampling_rate=sr):
                print(f"[cache] Reusing existing {h5_path} (n={n}, sr={sr})")
            else:
                reused = None
                if reuse_concepts_from is not None:
                    src_h5 = reuse_concepts_from / f"ood_{cohort}.h5"
                    if src_h5.exists():
                        reused = _load_reusable_concepts(src_h5, sub["record_id_str"].tolist())
                extract_flag = reused is None
                print(
                    f"[cache] Building OOD {cohort} (n={n}, sr={sr} Hz, "
                    f"{'reuse concepts' if not extract_flag else 'extract concepts'}, workers={workers})..."
                )
                signals = np.zeros((n, 12, sig_len), dtype=np.float16)
                vals_all = reused[0] if reused is not None else np.zeros((n, _N_ALL), dtype=np.float32)
                msks_all = reused[1] if reused is not None else np.zeros((n, _N_ALL), dtype=np.float32)

                chunk_tasks: List[Tuple[str, np.ndarray, np.ndarray, int, bool]] = []
                for shard_name, grp in sub.groupby("shard_file", sort=False):
                    shard_path = str(combined_dir / str(shard_name))
                    pos_arr = grp.index.to_numpy(dtype=np.int64)
                    idx_arr = grp["shard_idx"].to_numpy(dtype=np.int64)
                    for start in range(0, len(pos_arr), 128):
                        chunk_tasks.append((
                            shard_path,
                            pos_arr[start : start + 128],
                            idx_arr[start : start + 128],
                            sr,
                            extract_flag,
                        ))

                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for pos_c, s_c, v_c, m_c in ex.map(_process_ood_chunk, chunk_tasks):
                        signals[pos_c] = s_c
                        if extract_flag and v_c is not None and m_c is not None:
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
                    sampling_rate=sr,
                )
            summary["ood"][cohort] = n

    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100 Hz or 500 Hz HDF5 caches.")
    parser.add_argument("--preset", choices=("dev", "full"), default="dev")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--ecg-data-repo", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-ood", action="store_true")
    parser.add_argument("--ood-only", action="store_true")
    parser.add_argument("--cohorts", nargs="+", default=["georgia_ecg", "chapman_shaoxing", "code15"])
    parser.add_argument("--sampling-rate", type=int, choices=(100, 500), default=100)
    parser.add_argument("--reuse-concepts-from", type=Path, default=None)
    args = parser.parse_args()

    default_dir = f"data/cache/{args.preset}_500hz" if args.sampling_rate == 500 else f"data/cache/{args.preset}"
    out_dir = args.out_dir or Path(default_dir)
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
        sampling_rate=args.sampling_rate,
        reuse_concepts_from=args.reuse_concepts_from,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
