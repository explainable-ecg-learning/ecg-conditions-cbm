"""Benchmark the 500 Hz NeuroKit2 concept extractor against PTB-XL Zenodo 7610236 soft segmentations
and audit physiological sanity + clinical condition separation (`CLBBB` vs `CRBBB`, `LVH`, `IMI`, `AFIB`).

Usage:
    .venv/bin/python -m src.concepts.validate_zenodo --n-records 500 --out-dir runs/validation/zenodo_extractor_audit
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, iirnotch, savgol_filter, sosfiltfilt
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

from src.concepts.extractor import extract_concepts_500hz
from src.concepts.schema import CANONICAL_SIGNAL_CONCEPTS
from src.data.repo_bridge import resolve_ecg_dataset_dir

_NAME_TO_IDX = {s.name: i for i, s in enumerate(CANONICAL_SIGNAL_CONCEPTS)}


def _preprocess_500hz(sig: np.ndarray, orig_fs: int = 500) -> np.ndarray:
    """Apply the same 0.5-40 Hz bandpass + 50/60 Hz notch + Savitzky-Golay filter as combined/."""
    x = sig.astype(np.float64, copy=True)
    x -= np.mean(x, axis=1, keepdims=True)
    sos = butter(4, [0.5 / (0.5 * orig_fs), min(40.0 / (0.5 * orig_fs), 0.99)], btype="bandpass", output="sos")
    x = sosfiltfilt(sos, x, axis=1)
    for f0 in (50.0, 60.0):
        b, a = iirnotch(w0=f0, Q=30.0, fs=float(orig_fs))
        x = filtfilt(b, a, x, axis=1)
    win = int(round(14.0 * orig_fs / 1000.0))
    if win % 2 == 0:
        win += 1
    win = max(win, 5)
    if x.shape[1] > win:
        x = savgol_filter(x, window_length=win, polyorder=3, axis=1)
    return np.clip(x, -20.0, 20.0).astype(np.float32)


def _contiguous_spans(mask_1d: np.ndarray, min_len: int = 2) -> List[Tuple[int, int]]:
    idx = np.where(mask_1d)[0]
    if idx.size == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, splits)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups if len(g) >= min_len]


def _extract_zenodo_lead2_reference(seg_1000x12x24: np.ndarray) -> Dict[str, Optional[float]]:
    """Derive wave presence fractions and intervals from Zenodo 7610236 100 Hz Lead II soft masks."""
    u8 = seg_1000x12x24.astype(np.float32)
    probs = u8 / np.maximum(u8.sum(axis=-1, keepdims=True), 1.0)
    lead2 = probs[:, 1, :]

    p_prob = lead2[:, 0:5].sum(axis=-1)
    qrs_prob = lead2[:, 6:15].sum(axis=-1)
    t_prob = lead2[:, 18:23].sum(axis=-1)

    qrs_spans = _contiguous_spans(qrs_prob > 0.5, min_len=3)
    p_spans = _contiguous_spans(p_prob > 0.5, min_len=2)
    t_spans = _contiguous_spans(t_prob > 0.5, min_len=4)

    n_beats = len(qrs_spans)
    if n_beats < 2:
        return {}

    qrs_centers = [0.5 * (a + b) for a, b in qrs_spans]
    rr_s = np.diff(qrs_centers) * 0.01
    rr_valid = rr_s[(rr_s >= 0.30) & (rr_s <= 2.0)]
    med_rr_s = float(np.median(rr_valid)) if rr_valid.size > 0 else 0.85
    hr_bpm = 60.0 / med_rr_s if med_rr_s > 0.2 else None

    p_cnt = t_cnt = pr_cnt = st_cnt = qt_cnt = 0
    p_durs, qrs_durs, t_durs, pr_durs, st_durs, qt_durs = [], [], [], [], [], []

    for i, (qa, qb) in enumerate(qrs_spans):
        q_dur = (qb - qa) * 10.0
        if 40.0 <= q_dur <= 240.0:
            qrs_durs.append(q_dur)

        prev_lim = qrs_spans[i - 1][1] if i > 0 else 0
        cand_p = [sp for sp in p_spans if prev_lim <= sp[0] and sp[1] <= qa + 2 and (qa - sp[0]) <= 40]
        if cand_p:
            pa, pb = cand_p[-1]
            p_cnt += 1
            pd_ms = (pb - pa) * 10.0
            if 20.0 <= pd_ms <= 240.0:
                p_durs.append(pd_ms)
            pr_ms = (qa - pa) * 10.0
            if 60.0 <= pr_ms <= 400.0:
                pr_cnt += 1
                pr_durs.append(pr_ms)

        next_lim = qrs_spans[i + 1][0] if i + 1 < n_beats else 1000
        cand_t = [sp for sp in t_spans if qb - 2 <= sp[0] and sp[1] <= next_lim and (sp[1] - qa) <= 70]
        if cand_t:
            ta, tb = cand_t[0]
            t_cnt += 1
            td_ms = (tb - ta) * 10.0
            if 60.0 <= td_ms <= 350.0:
                t_durs.append(td_ms)
            st_ms = (ta - qb) * 10.0
            if 15.0 <= st_ms <= 250.0:
                st_cnt += 1
                st_durs.append(st_ms)
            qt_ms = (tb - qa) * 10.0
            if 200.0 <= qt_ms <= 660.0:
                qt_cnt += 1
                qt_durs.append(qt_ms)

    qt_med = float(np.median(qt_durs)) if qt_durs else None
    qtc_f = (qt_med / (med_rr_s ** (1.0 / 3.0))) if (qt_med is not None and med_rr_s > 0.2) else None

    return {
        "P_present": p_cnt / float(n_beats),
        "QRS_present": 1.0,
        "T_present": t_cnt / float(n_beats),
        "PR_present": pr_cnt / float(n_beats),
        "ST_present": st_cnt / float(n_beats),
        "QT_present": qt_cnt / float(n_beats),
        "P_dur": float(np.median(p_durs)) if p_durs else None,
        "QRS_dur": float(np.median(qrs_durs)) if qrs_durs else None,
        "T_dur": float(np.median(t_durs)) if t_durs else None,
        "PR_dur": float(np.median(pr_durs)) if pr_durs else None,
        "ST_dur": float(np.median(st_durs)) if st_durs else None,
        "QT_dur": qt_med,
        "HR_bpm": hr_bpm,
        "QTc_Fridericia": qtc_f,
    }


def _worker_extract_ptbxl(args: Tuple[int, str]) -> Tuple[int, np.ndarray, np.ndarray]:
    ecg_id, wf_path = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sig, _ = wfdb.rdsamp(wf_path)
    sig_500 = _preprocess_500hz(sig.T, orig_fs=500)
    vals, msk = extract_concepts_500hz(sig_500, fs=500)
    return ecg_id, vals, msk


def _parse_scp_codes(raw: str) -> set[str]:
    try:
        d = ast.literal_eval(str(raw))
        return {str(k) for k, v in d.items() if float(v) >= 0.0}
    except Exception:
        return set()


def _separation_row(
    mat_v: np.ndarray,
    mat_m: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    concept_name: str,
) -> Optional[Dict[str, object]]:
    cidx = _NAME_TO_IDX[concept_name]
    obs = mat_m[:, cidx] > 0.5
    p_idx = pos_mask & obs
    n_idx = neg_mask & obs
    if p_idx.sum() < 5 or n_idx.sum() < 5:
        return None
    pv = mat_v[p_idx, cidx]
    nv = mat_v[n_idx, cidx]
    y = np.concatenate([np.ones(len(pv)), np.zeros(len(nv))])
    s = np.concatenate([pv, nv])
    auc = float(roc_auc_score(y, s)) if np.std(s) > 1e-8 else 0.5
    return {
        "concept": concept_name,
        "n_pos": int(len(pv)),
        "n_neg": int(len(nv)),
        "pos_mean": round(float(pv.mean()), 4),
        "neg_mean": round(float(nv.mean()), 4),
        "auroc": round(auc, 4),
        "dir_auroc": round(max(auc, 1.0 - auc), 4),
    }


def run_zenodo_audit(
    ecg_data_repo: Path,
    out_dir: Path,
    n_records: int = 500,
    workers: int = 8,
) -> Dict[str, object]:
    ptb_root = resolve_ecg_dataset_dir(ecg_data_repo, "ptbxl")
    ptb_dir = ptb_root / "data"
    err_csv = ptb_root / "quality" / "error_labels.csv"
    seg_zip_path = ptb_dir / "ptbxl_segmentations_8bit.zip"

    db = pd.read_csv(ptb_dir / "ptbxl_database.csv", index_col="ecg_id")
    err = pd.read_csv(err_csv, index_col="ecg_id")
    sev = err["severity_tier"].astype(str).str.slice(0, 1).astype(int)
    valid = (sev <= 2) & (err["err_longitudinal_demo_conflict"] == 0)
    df = db.loc[valid].copy()

    with zipfile.ZipFile(seg_zip_path, "r") as zf:
        member_map: Dict[int, str] = {}
        for info in zf.infolist():
            if not info.is_dir():
                m = re.match(r"^0*(\d+)(?:\..+)?$", Path(info.filename).name)
                if m:
                    member_map[int(m.group(1))] = info.filename

    df = df[df.index.isin(member_map)].copy()
    df["_codes"] = [_parse_scp_codes(s) for s in df["scp_codes"]]

    # Include Fold 10 records + ensure target condition cohorts (CLBBB, CRBBB, LVH, IMI, AFIB) are represented
    target_codes = ("CLBBB", "CRBBB", "LVH", "IMI", "AFIB")
    selected_ids: List[int] = []
    seen: set[int] = set()
    df_f10 = df[df["strat_fold"] == 10]
    for tc in target_codes:
        sub_tc = df[df["_codes"].apply(lambda cs: tc in cs)]
        # Prefer Fold 10 first
        sub_f10_tc = sub_tc[sub_tc["strat_fold"] == 10]
        for eid in list(sub_f10_tc.index[:25]) + list(sub_tc.index[:25]):
            eid_i = int(eid)
            if eid_i not in seen and len(selected_ids) < n_records:
                seen.add(eid_i)
                selected_ids.append(eid_i)
    for eid in list(df_f10.index) + list(df.index):
        eid_i = int(eid)
        if eid_i not in seen and len(selected_ids) < n_records:
            seen.add(eid_i)
            selected_ids.append(eid_i)

    chosen = df.loc[selected_ids]
    tasks = [(int(eid), str(ptb_dir / row["filename_hr"])) for eid, row in chosen.iterrows()]
    ext_vals: Dict[int, np.ndarray] = {}
    ext_mask: Dict[int, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for eid, vals, msk in ex.map(_worker_extract_ptbxl, tasks, chunksize=16):
            ext_vals[eid] = vals
            ext_mask[eid] = msk

    zen_refs: Dict[int, Dict[str, Optional[float]]] = {}
    with zipfile.ZipFile(seg_zip_path, "r") as zf:
        for eid in chosen.index:
            raw = zf.read(member_map[int(eid)])
            arr = np.asarray(np.load(io.BytesIO(raw), allow_pickle=True))
            zen_refs[int(eid)] = _extract_zenodo_lead2_reference(arr)

    # 1. Zenodo-overlapping comparison
    overlap_concepts = [
        "P_present", "QRS_present", "T_present", "PR_present", "ST_present", "QT_present",
        "P_dur", "PR_dur", "QRS_dur", "ST_dur", "T_dur", "QT_dur", "HR_bpm", "QTc_Fridericia",
    ]
    overlap_metrics: Dict[str, Dict[str, object]] = {}
    for cname in overlap_concepts:
        cidx = _NAME_TO_IDX[cname]
        xs, ys = [], []
        for eid in chosen.index:
            eid_i = int(eid)
            zv = zen_refs[eid_i].get(cname)
            if zv is None or ext_mask[eid_i][cidx] < 0.5:
                continue
            xs.append(float(ext_vals[eid_i][cidx]))
            ys.append(float(zv))
        if len(xs) >= 10:
            x_arr, y_arr = np.asarray(xs), np.asarray(ys)
            mae = float(np.mean(np.abs(x_arr - y_arr)))
            bias = float(np.mean(x_arr - y_arr))
            r_val = float(pearsonr(x_arr, y_arr)[0]) if np.std(x_arr) > 1e-6 and np.std(y_arr) > 1e-6 else None
            entry: Dict[str, object] = {
                "n": len(xs),
                "mae": round(mae, 3),
                "bias": round(bias, 3),
                "pearson_r": round(r_val, 4) if r_val is not None else None,
            }
            if cname.endswith("_present"):
                xb = (x_arr >= 0.5).astype(int)
                yb = (y_arr >= 0.5).astype(int)
                tp = int(np.sum((xb == 1) & (yb == 1)))
                fp = int(np.sum((xb == 1) & (yb == 0)))
                fn = int(np.sum((xb == 0) & (yb == 1)))
                f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
                entry["presence_f1"] = round(float(f1), 4)
            overlap_metrics[cname] = entry

    # 2. All-64 coverage & distribution sanity
    mat_v = np.stack([ext_vals[int(eid)] for eid in chosen.index], axis=0)
    mat_m = np.stack([ext_mask[int(eid)] for eid in chosen.index], axis=0)

    sanity_metrics: Dict[str, Dict[str, object]] = {}
    for k, spec in enumerate(CANONICAL_SIGNAL_CONCEPTS):
        obs_mask = mat_m[:, k] > 0.5
        cov = float(obs_mask.mean())
        obs_v = mat_v[obs_mask, k]
        if obs_v.size >= 10:
            sanity_metrics[spec.name] = {
                "coverage": round(cov, 4),
                "mean": round(float(obs_v.mean()), 4),
                "std": round(float(obs_v.std()), 4),
                "q05": round(float(np.quantile(obs_v, 0.05)), 4),
                "q95": round(float(np.quantile(obs_v, 0.95)), 4),
            }
        else:
            sanity_metrics[spec.name] = {"coverage": round(cov, 4)}

    # 3. Clinical condition separation
    codes_list = list(chosen["_codes"])
    is_clbbb = np.array(["CLBBB" in cs for cs in codes_list], dtype=bool)
    is_crbbb = np.array(["CRBBB" in cs for cs in codes_list], dtype=bool)
    is_lvh = np.array(["LVH" in cs for cs in codes_list], dtype=bool)
    is_imi = np.array(["IMI" in cs for cs in codes_list], dtype=bool)
    is_afib = np.array(["AFIB" in cs for cs in codes_list], dtype=bool)
    is_sr = np.array(["SR" in cs for cs in codes_list], dtype=bool)
    is_norm = np.array(["NORM" in cs for cs in codes_list], dtype=bool)

    comparisons = {
        "CLBBB_vs_CRBBB": (is_clbbb & ~is_crbbb, is_crbbb & ~is_clbbb, ["QRS_net_V1", "QRS_net_V6", "R_amp_V1", "R_S_ratio_V1", "S_amp_V6", "QRS_dur"]),
        "LVH_vs_NORM": (is_lvh, is_norm, ["Sokolow_Lyon", "Cornell_voltage", "R_amp_V5", "R_amp_aVL", "S_amp_V1"]),
        "IMI_vs_NORM": (is_imi, is_norm, ["Q_amp_inf", "Q_R_ratio_inf", "ST_dev_inf", "T_amp_inf", "T_inv_count"]),
        "AFIB_vs_SR": (is_afib, is_sr & ~is_afib, ["P_present", "RR_cv", "RMSSD_ms", "pNN50", "RR_std_ms"]),
    }
    clinical_separation: Dict[str, List[Dict[str, object]]] = {}
    for comp_name, (pos_m, neg_m, cnames) in comparisons.items():
        rows = []
        for cn in cnames:
            row = _separation_row(mat_v, mat_m, pos_m, neg_m, cn)
            if row is not None:
                rows.append(row)
        clinical_separation[comp_name] = rows

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_records": len(chosen),
        "zenodo_overlap": overlap_metrics,
        "all_concepts_sanity": sanity_metrics,
        "clinical_separation": clinical_separation,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"# Zenodo 7610236 Concept Extractor Audit (`n = {len(chosen)}` PTB-XL records)",
        "",
        "## 1. Zenodo-Overlapping Concepts (`500 Hz` NeuroKit2 vs `100 Hz` Zenodo Lead II)",
        "",
        "| Concept | N | MAE | Bias | Pearson r | Presence F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cname in overlap_concepts:
        m = overlap_metrics.get(cname, {})
        lines.append(
            f"| `{cname}` | {m.get('n', 0)} | {m.get('mae', '—')} | {m.get('bias', '—')} | "
            f"{m.get('pearson_r', '—')} | {m.get('presence_f1', '—')} |"
        )
    lines.extend([
        "",
        "## 2. Clinical Condition Separation Audit",
        "",
    ])
    for comp_name, rows in clinical_separation.items():
        lines.append(f"### `{comp_name}`")
        lines.append("| Concept | N+ | N- | Mean+ | Mean- | AUROC | Dir AUROC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| `{r['concept']}` | {r['n_pos']} | {r['n_neg']} | "
                f"{r['pos_mean']} | {r['neg_mean']} | {r['auroc']} | {r['dir_auroc']} |"
            )
        lines.append("")

    lines.extend([
        "## 3. All-64 Signal Concepts Coverage & Distribution Sanity",
        "",
        "| Concept | Units | Coverage | Mean | Std | Q05 | Q95 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for spec in CANONICAL_SIGNAL_CONCEPTS:
        m = sanity_metrics.get(spec.name, {})
        lines.append(
            f"| `{spec.name}` | {spec.unit} | {m.get('coverage', 0):.3f} | {m.get('mean', '—')} | "
            f"{m.get('std', '—')} | {m.get('q05', '—')} | {m.get('q95', '—')} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate 500 Hz NeuroKit2 concept extractor against Zenodo 7610236.")
    parser.add_argument("--ecg-data-repo", type=Path, default=Path(os.environ.get("ECG_DATA_REPO", "../ecg-data-repo")))
    parser.add_argument("--n-records", "--max-records", dest="n_records", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/validation/zenodo_extractor_audit"))
    args = parser.parse_args()

    summary = run_zenodo_audit(args.ecg_data_repo, args.out_dir, n_records=args.n_records, workers=args.workers)
    print(f"Audited {summary['n_records']} records -> {args.out_dir}")
    for k in ("P_present", "PR_dur", "QRS_dur", "QT_dur", "HR_bpm", "QTc_Fridericia"):
        print(f"  {k:16s}: {summary['zenodo_overlap'].get(k)}")
    for comp, rows in summary["clinical_separation"].items():
        top = rows[0] if rows else None
        print(f"  {comp:16s}: {top}")


if __name__ == "__main__":
    main()
