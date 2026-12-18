"""
explorer/build_vercel.py — Build a zero-cold-start static Vercel bundle under `explorer/vercel/`.

Selects ~48 curated ECG records (24 PTB-XL Fold 10 stratified across NORM/MI/STTC/CD/HYP/AFIB/CLBBB/CRBBB/LVH
+ 8 Georgia + 8 Chapman-Shaoxing + 8 CODE-15%; or up to available count in `dev` cache), exports exact CBM
linear weights and CEM `(c_pos, c_neg, w_cont)` head parameters so live multi-label interventions run
deterministically in browser JS, self-verifies CBM & CEM linear head math against PyTorch `< 1e-3`, and writes
`explorer/vercel/` (< 50 MB).

Usage:
    .venv/bin/python explorer/build_vercel.py --out-dir explorer/vercel
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPLORER_DIR = REPO_ROOT / "explorer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from explorer.app import (  # noqa: E402
    CONCEPT_SET_RANK,
    COUNTERFACTUAL_PRESETS,
    MODEL_TYPE_RANK,
    PUBLICATION_FIGURES,
    SOTA_BASELINES,
    TASK_RANK,
    compute_best_models,
)
from explorer.precalc_backend import solve_counterfactual_np  # noqa: E402
from src.concepts.schema import ConceptNormalizer, collapse_linear_weights_to_concepts  # noqa: E402
from src.evaluate import load_checkpoint_model  # noqa: E402
from src.utils import (  # noqa: E402
    CANONICAL_LEADS,
    RHYTHM_NAMES,
    SUBCLASS_NAMES,
    SUPERCLASS_NAMES,
    TASK_CLASS_NAMES,
)

DATASET_DEFS: Tuple[Tuple[str, str, bool, str], ...] = (
    ("ptbxl_test", "PTB-XL Fold 10 (Test)", False, "ptbxl_test"),
    ("ood_georgia_ecg", "Georgia 12-Lead ECG (OOD)", True, "georgia_ecg"),
    ("ood_chapman_shaoxing", "Chapman-Shaoxing (OOD)", True, "chapman_shaoxing"),
    ("ood_code15", "CODE-15% (OOD)", True, "code15"),
)


def _auto_detect_cache_dir() -> Path:
    full_dir = REPO_ROOT / "data" / "cache" / "full"
    if (full_dir / "ptbxl_test.h5").exists():
        return full_dir
    return REPO_ROOT / "data" / "cache" / "dev"


def _auto_detect_cache_dir_500hz(base_dir: Path) -> Optional[Path]:
    cand = base_dir.parent / f"{base_dir.name}_500hz"
    if (cand / "ptbxl_test.h5").exists():
        return cand
    return None


def _auto_detect_runs_dir() -> Path:
    for cand in (REPO_ROOT / "runs" / "full", REPO_ROOT / "runs" / "dev", REPO_ROOT / "runs"):
        if cand.is_dir() and any(cand.glob("*/best_model.pt")):
            return cand
    return REPO_ROOT / "runs"


def _discover_run_dirs(runs_dir: Path) -> List[Path]:
    if not runs_dir.is_dir():
        return []
    return sorted(
        p for p in runs_dir.iterdir() if p.is_dir() and (p / "best_model.pt").exists()
    )


def _round_list(arr: np.ndarray | torch.Tensor, decimals: int) -> Any:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr_np = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.round(arr_np, decimals).tolist()


def _select_ptbxl_indices(h5_path: Path, target_n: int) -> List[int]:
    """Select `target_n` PTB-XL Fold 10 records stratified across NORM/MI/STTC/CD/HYP/AFIB/CLBBB/CRBBB/LVH."""
    with h5py.File(h5_path, "r") as f:
        n_total = int(f["is_clean"].shape[0])
        if n_total <= target_n:
            return list(range(n_total))
        is_clean = f["is_clean"][:].astype(int)
        y_super = f["y_super"][:].astype(int)
        y_sub = f["y_sub"][:].astype(int)
        y_rhythm = f["y_rhythm"][:].astype(int)

    pools: List[List[int]] = []
    for cname in ("NORM", "MI", "STTC", "CD", "HYP"):
        j = SUPERCLASS_NAMES.index(cname)
        pools.append([i for i in range(n_total) if y_super[i, j] > 0])
    for cname in ("CLBBB", "CRBBB", "LVH"):
        j = SUBCLASS_NAMES.index(cname)
        pools.append([i for i in range(n_total) if y_sub[i, j] > 0])
    afib_idx = RHYTHM_NAMES.index("AFIB")
    pools.append([i for i in range(n_total) if y_rhythm[i, afib_idx] > 0])

    selected: List[int] = []
    used = set()
    super_counts: Counter[int] = Counter()

    def _score(idx: int) -> Tuple[int, int, int]:
        n_shared = sum(super_counts[j] for j in range(len(SUPERCLASS_NAMES)) if y_super[idx, j] > 0)
        return (0 if is_clean[idx] == 1 else 1, n_shared, idx)

    def _add(idx: int) -> None:
        selected.append(idx)
        used.add(idx)
        for j in range(len(SUPERCLASS_NAMES)):
            if y_super[idx, j] > 0:
                super_counts[j] += 1

    while len(selected) < target_n:
        progressed = False
        for pool in pools:
            if len(selected) >= target_n:
                break
            cands = [i for i in pool if i not in used]
            if not cands:
                continue
            _add(min(cands, key=_score))
            progressed = True
        if not progressed:
            break

    while len(selected) < target_n:
        cands = [i for i in range(n_total) if i not in used]
        if not cands:
            break
        _add(min(cands, key=_score))

    return selected


def _select_ood_indices(h5_path: Path, target_n: int) -> List[int]:
    """Select `target_n` OOD records stratified across mapped conditions (MI/STTC/CD/HYP/NORM/AFIB)."""
    with h5py.File(h5_path, "r") as f:
        n_total = int(f["is_clean"].shape[0])
        if n_total <= target_n:
            return list(range(n_total))
        is_clean = f["is_clean"][:].astype(int)
        y_super = f["y_super"][:].astype(int)
        mask_super = f["mask_super"][:].astype(int)
        y_rhythm = f["y_rhythm"][:].astype(int)
        mask_rhythm = f["mask_rhythm"][:].astype(int)

    pools: List[List[int]] = []
    for j in range(len(SUPERCLASS_NAMES)):
        pool = [i for i in range(n_total) if mask_super[i, j] > 0 and y_super[i, j] > 0]
        if pool:
            pools.append(pool)
    afib_idx = RHYTHM_NAMES.index("AFIB")
    afib_pool = [i for i in range(n_total) if mask_rhythm[i, afib_idx] > 0 and y_rhythm[i, afib_idx] > 0]
    if afib_pool:
        pools.append(afib_pool)

    selected: List[int] = []
    used = set()

    def _score(idx: int) -> Tuple[int, int]:
        return (0 if is_clean[idx] == 1 else 1, idx)

    while len(selected) < target_n and pools:
        progressed = False
        for pool in pools:
            if len(selected) >= target_n:
                break
            cands = [i for i in pool if i not in used]
            if not cands:
                continue
            pick = min(cands, key=_score)
            selected.append(pick)
            used.add(pick)
            progressed = True
        if not progressed:
            break

    while len(selected) < target_n:
        cands = [i for i in range(n_total) if i not in used]
        if not cands:
            break
        pick = min(cands, key=_score)
        selected.append(pick)
        used.add(pick)

    return selected


def _export_head(model: torch.nn.Module) -> Dict[str, Any]:
    """Export linear CBM or CEM head weights for exact in-browser multi-label interventions."""
    mtype = model.model_type
    if mtype in {"multitask", "blackbox"} or model.task_head.hidden_dim != 0:
        return {
            "kind": "non_bottleneck",
            "task_w": None,
            "task_b": None,
            "emb_size": None,
            "w_cont": None,
        }

    w = model.task_head.classifier.weight.detach().cpu().numpy()
    b = model.task_head.classifier.bias.detach().cpu().numpy()

    if mtype == "cem":
        assert model.cem_layer is not None
        return {
            "kind": "cem_linear",
            "task_w": _round_list(w, 6),
            "task_b": _round_list(b, 6),
            "emb_size": int(model.emb_size),
            "w_cont": _round_list(model.cem_layer.w_cont, 6),
        }

    return {
        "kind": "linear",
        "task_w": _round_list(w, 6),
        "task_b": _round_list(b, 6),
        "emb_size": None,
        "w_cont": None,
    }


def _js_eval_head(
    model_meta: Dict[str, Any],
    rec_pred: Dict[str, Any],
    c_vec: np.ndarray,
) -> np.ndarray:
    """Python replica of the exact browser JS linear CBM / CEM multi-label head math."""
    head = model_meta["head"]
    specs = model_meta["schema_specs"]
    K = len(specs)

    if head["kind"] == "cem_linear":
        c_pos = np.asarray(rec_pred["c_pos"], dtype=np.float64)
        c_neg = np.asarray(rec_pred["c_neg"], dtype=np.float64)
        w_cont = np.asarray(head["w_cont"], dtype=np.float64)
        e_parts = []
        for k in range(K):
            val = float(c_vec[k])
            kind_k = specs[k]["kind"]
            if kind_k in {"presence", "binary"}:
                gate = val
                cont = 0.0
            elif kind_k == "angle_deg":
                gate = 0.5 * (1.0 + math.cos(val))
                cont = math.sin(val)
            else:
                gate = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, val))))
                cont = val
            e_k = gate * c_pos[k] + (1.0 - gate) * c_neg[k] + cont * w_cont[k]
            e_parts.append(e_k)
        feat = np.concatenate(e_parts, axis=0)
        w = np.asarray(head["task_w"], dtype=np.float64)
    else:
        w = np.asarray(head["task_w"], dtype=np.float64)
        n_angles = sum(1 for s in specs if s["kind"] == "angle_deg")
        if n_angles > 0 and w.shape[1] == K + n_angles:
            parts: List[float] = []
            for k in range(K):
                val = float(c_vec[k])
                if specs[k]["kind"] == "angle_deg":
                    parts.append(math.sin(val))
                    parts.append(math.cos(val))
                else:
                    parts.append(val)
            feat = np.asarray(parts, dtype=np.float64)
        else:
            feat = np.asarray(c_vec, dtype=np.float64)

    b = np.asarray(head["task_b"], dtype=np.float64)
    logits = w @ feat + b
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    return probs


@torch.no_grad()
def _verify_linear_parity(
    model: torch.nn.Module,
    model_meta: Dict[str, Any],
    rec_signal: np.ndarray,
    rec_pred: Dict[str, Any],
    device: torch.device,
) -> None:
    """Assert exported CBM/CEM linear head math matches PyTorch `model(...)` within `< 1e-3` on record 0."""
    head = model_meta["head"]
    if head["kind"] == "non_bottleneck":
        return

    x = torch.from_numpy(rec_signal[None, ...]).to(device)
    specs = model_meta["schema_specs"]
    K = len(specs)

    # 1. Baseline parity
    pt_base = model(x, mc_dropout=False)
    pt_probs_base = torch.sigmoid(pt_base["task_logits"][0].float()).cpu().numpy()
    c_base = np.asarray(rec_pred["c_act"], dtype=np.float64)
    js_probs_base = _js_eval_head(model_meta, rec_pred, c_base)
    diff_base = float(np.max(np.abs(pt_probs_base - js_probs_base)))
    assert diff_base < 1e-3, f"Baseline parity failed for {model_meta['run_name']}: {diff_base:.6f}"

    # 2. Intervention parity (flip presence/binary + shift continuous concept)
    c_int = c_base.copy()
    mask = np.zeros(K, dtype=np.float32)
    c_int[0] = 0.0 if c_base[0] >= 0.5 else 1.0
    mask[0] = 1.0
    for k, s in enumerate(specs):
        if s["kind"] == "continuous":
            c_int[k] = 1.25 if c_base[k] <= 0.0 else -1.25
            mask[k] = 1.0
            break
    for k, s in enumerate(specs):
        if s["kind"] == "angle_deg":
            c_int[k] = 1.75 if c_base[k] <= 0.0 else -1.75
            mask[k] = 1.0
            break

    int_t = torch.from_numpy(c_int.astype(np.float32)[None, :]).to(device)
    msk_t = torch.from_numpy(mask[None, :]).to(device)
    pt_int = model(x, concept_override=int_t, concept_override_mask=msk_t, mc_dropout=False)
    pt_probs_int = torch.sigmoid(pt_int["task_logits"][0].float()).cpu().numpy()
    js_probs_int = _js_eval_head(model_meta, rec_pred, c_int)
    diff_int = float(np.max(np.abs(pt_probs_int - js_probs_int)))
    assert diff_int < 1e-3, f"Intervened parity failed for {model_meta['run_name']}: {diff_int:.6f}"

    print(
        f"  [Parity OK] {model_meta['run_name']:42s} ({head['kind']:10s}): "
        f"base|Δ|={diff_base:.2e}, int|Δ|={diff_int:.2e}"
    )


@torch.no_grad()
def _infer_batch_for_model(
    model: torch.nn.Module,
    x_all: torch.Tensor,
    class_names: List[str],
    n_mc: int = 10,
) -> List[Dict[str, Any]]:
    """Run one batched deterministic + MC-Dropout pass across all curated records."""
    model.eval()
    out_det = model(x_all, mc_dropout=False)
    mc = model.predict_with_mc_uncertainty(x_all, n_mc=n_mc)

    det_logits_np = out_det["task_logits"].float().cpu().numpy()
    det_probs_np = torch.sigmoid(out_det["task_logits"].float()).cpu().numpy()
    epi_std_np = mc["task_epistemic_std"].float().cpu().numpy()

    has_c = "concept_act" in out_det
    c_act_np = np.round(out_det["concept_act"].float().cpu().numpy(), 4) if has_c else None
    has_std = "concept_total_std" in mc
    c_std_np = np.round(mc["concept_total_std"].float().cpu().numpy(), 4) if has_std else None
    is_cem = model.model_type == "cem" and "cem_c_pos" in out_det and "cem_c_neg" in out_det
    c_pos_np = np.round(out_det["cem_c_pos"].float().cpu().numpy(), 4) if is_cem else None
    c_neg_np = np.round(out_det["cem_c_neg"].float().cpu().numpy(), 4) if is_cem else None

    N = int(det_logits_np.shape[0])
    C = len(class_names)
    entries: List[Dict[str, Any]] = []
    for i in range(N):
        cond_list = [
            {
                "prob": round(float(det_probs_np[i, c_idx]), 5),
                "logit": round(float(det_logits_np[i, c_idx]), 5),
                "epistemic_std": round(float(epi_std_np[i, c_idx]), 5),
            }
            for c_idx in range(C)
        ]
        entry: Dict[str, Any] = {
            "conditions": cond_list,
            "c_act": c_act_np[i].tolist() if c_act_np is not None else None,
            "c_total_std": c_std_np[i].tolist() if c_std_np is not None else None,
        }
        if is_cem and c_pos_np is not None and c_neg_np is not None:
            entry["c_pos"] = c_pos_np[i].tolist()
            entry["c_neg"] = c_neg_np[i].tolist()
        entries.append(entry)
    return entries


def _write_json_compact(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def _refresh_static_shell_and_assets(out_dir: Path) -> List[Dict[str, str]]:
    """Copy HTML, JS, CSS, PNG figures, and Vercel cache rules without touching static/precalc."""
    out_dir.mkdir(parents=True, exist_ok=True)
    static_out = out_dir / "static"
    static_out.mkdir(parents=True, exist_ok=True)
    for fname in ("d3.v7.min.js", "styles.css", "main.js"):
        src_f = EXPLORER_DIR / "static" / fname
        if src_f.exists():
            shutil.copy2(src_f, static_out / fname)
        else:
            print(f"  [warn] Missing {src_f}, skipping copy")

    assets_src = REPO_ROOT / "assets"
    assets_out = out_dir / "assets"
    if assets_out.exists():
        shutil.rmtree(assets_out)
    figures_meta: List[Dict[str, str]] = []
    if assets_src.is_dir():
        assets_out.mkdir(parents=True, exist_ok=True)
        for spec in PUBLICATION_FIGURES:
            src_png = assets_src / spec["filename"]
            if src_png.exists():
                shutil.copy2(src_png, assets_out / spec["filename"])
                figures_meta.append({**spec, "url": f"assets/{spec['filename']}"})

    if (EXPLORER_DIR / "index.html").exists():
        _rewrite_static_html(EXPLORER_DIR / "index.html", out_dir / "index.html")

    vercel_cfg = {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "cleanUrls": True,
        "headers": [
            {
                "source": "/static/d3.v7.min.js",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}],
            },
            {
                "source": "/static/precalc/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=86400, stale-while-revalidate=604800"}],
            },
            {
                "source": "/assets/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=86400, stale-while-revalidate=604800"}],
            },
            {
                "source": "/static/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=3600, stale-while-revalidate=86400"}],
            },
        ],
    }
    (out_dir / "vercel.json").write_text(json.dumps(vercel_cfg, indent=2) + "\n", encoding="utf-8")
    return figures_meta


def _rewrite_static_html(src_html: Path, dst_html: Path) -> None:
    html = src_html.read_text(encoding="utf-8")
    html = html.replace('href="/static/', 'href="static/')
    html = html.replace('src="/static/', 'src="static/')
    static_tag = '<script>window.ECG_STATIC_MODE = true;</script>\n  <script src="static/main.js"></script>'
    if "window.ECG_STATIC_MODE" not in html:
        if '<script src="static/main.js"></script>' in html:
            html = html.replace('<script src="static/main.js"></script>', static_tag, 1)
        elif "</body>" in html:
            html = html.replace("</body>", f"  {static_tag}\n</body>", 1)
    dst_html.write_text(html, encoding="utf-8")


def _load_json_if_exists(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_vercel_bundle(
    cache_dir: Optional[Path] = None,
    cache_dir_500hz: Optional[Path] = None,
    runs_dir: Optional[Path] = None,
    out_dir: Path = REPO_ROOT / "explorer" / "vercel",
    n_ptbxl: int = 24,
    n_ood: int = 8,
    reuse_precalc: bool = False,
    write_relations: bool = False,
    precalc_dir: Optional[Path] = None,
) -> Path:
    t0 = time.perf_counter()
    precalc_out = out_dir / "static" / "precalc"
    if reuse_precalc and (precalc_out / "manifest.json").exists():
        figures_meta = _refresh_static_shell_and_assets(out_dir)
        bmk_path = precalc_out / "benchmarks.json"
        if bmk_path.exists():
            bmk = json.loads(bmk_path.read_text(encoding="utf-8"))
            bmk["figures"] = figures_meta
            _write_json_compact(bmk_path, bmk)
        if precalc_dir is not None:
            from explorer.build_vercel_from_precalc import pack_precalc_gz

            pack_precalc_gz(precalc_out, precalc_dir)
        total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
        total_mb = total_bytes / (1024.0 * 1024.0)
        print(f"Reused {precalc_out} & refreshed shell/assets in {time.perf_counter() - t0:.2f}s | Total size: {total_mb:.2f} MB")
        assert total_mb < 50.0, f"Vercel bundle exceeded 50 MB limit: {total_mb:.2f} MB"
        return out_dir

    cache_dir = cache_dir or _auto_detect_cache_dir()
    cache_dir_500hz = cache_dir_500hz or _auto_detect_cache_dir_500hz(cache_dir)
    runs_dir = runs_dir or _auto_detect_runs_dir()
    run_dirs = _discover_run_dirs(runs_dir)
    if not run_dirs:
        raise FileNotFoundError(f"No trained checkpoints (best_model.pt) found under {runs_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Building Chunked Precalculated Explorer Bundle ===")
    print(f"  cache_dir       : {cache_dir}")
    print(f"  cache_dir_500hz : {cache_dir_500hz}")
    print(f"  runs_dir        : {runs_dir} ({len(run_dirs)} runs)")
    print(f"  out_dir         : {out_dir}")
    print(f"  device          : {device}")

    # 1. Read curated records once and stack (N, 12, 1000) (+ optional 500 Hz (N, 12, 5000)) waveform tensors
    datasets_meta: List[Dict[str, Any]] = []
    records_out: List[Dict[str, Any]] = []
    signals_raw_list: List[np.ndarray] = []
    signals_500_list: List[np.ndarray] = []
    have_all_500 = cache_dir_500hz is not None

    for ds_id, ds_label, is_ood, short_id in DATASET_DEFS:
        h5_path = cache_dir / f"{ds_id}.h5"
        if not h5_path.exists():
            continue
        indices = (
            _select_ood_indices(h5_path, n_ood)
            if is_ood
            else _select_ptbxl_indices(h5_path, n_ptbxl)
        )

        h5_500_file = None
        if have_all_500 and cache_dir_500hz is not None and (cache_dir_500hz / f"{ds_id}.h5").exists():
            h5_500_file = h5py.File(cache_dir_500hz / f"{ds_id}.h5", "r")
        else:
            have_all_500 = False

        try:
            with h5py.File(h5_path, "r") as f:
                n_clean_sel = sum(int(f["is_clean"][i]) == 1 for i in indices)
                datasets_meta.append(
                    {
                        "id": ds_id,
                        "short_id": short_id,
                        "label": ds_label,
                        "n_records": len(indices),
                        "n_clean": n_clean_sel,
                        "is_ood": is_ood,
                    }
                )
                for idx in indices:
                    sig = f["signals"][idx].astype(np.float32)
                    if h5_500_file is not None:
                        signals_500_list.append(h5_500_file["signals"][idx].astype(np.float32))
                    raw91 = f["concepts_raw"][idx].astype(np.float32)
                    msk91 = f["concept_mask"][idx].astype(np.float32)
                    is_clean_val = int(f["is_clean"][idx])
                    severity_val = int(f["severity"][idx])

                    ys_super = f["y_super"][idx].astype(int)
                    ms_super = f["mask_super"][idx].astype(int)
                    ys_sub = f["y_sub"][idx].astype(int)
                    ms_sub = f["mask_sub"][idx].astype(int)
                    ys_rhy = f["y_rhythm"][idx].astype(int)
                    ms_rhy = f["mask_rhythm"][idx].astype(int)

                    rec_id_raw = f["record_id"][idx]
                    rec_id = rec_id_raw.decode("utf-8") if isinstance(rec_id_raw, bytes) else str(rec_id_raw)
                    pat_id = ""
                    if "patient_id" in f:
                        p_raw = f["patient_id"][idx]
                        pat_id = p_raw.decode("utf-8") if isinstance(p_raw, bytes) else str(p_raw)

                    superclasses = [SUPERCLASS_NAMES[j] for j in range(len(SUPERCLASS_NAMES)) if ms_super[j] > 0 and ys_super[j] > 0]
                    subclasses = [SUBCLASS_NAMES[j] for j in range(len(SUBCLASS_NAMES)) if ms_sub[j] > 0 and ys_sub[j] > 0]
                    rhythms = [RHYTHM_NAMES[j] for j in range(len(RHYTHM_NAMES)) if ms_rhy[j] > 0 and ys_rhy[j] > 0]

                    signals_raw_list.append(sig)
                    records_out.append(
                        {
                            "dataset": ds_id,
                            "short_id": short_id,
                            "idx": int(idx),
                            "record_id": rec_id,
                            "patient_id": pat_id,
                            "source_dataset": short_id,
                            "fs": 100,
                            "leads": list(CANONICAL_LEADS),
                            "signal": _round_list(sig, 4),
                            "is_clean": is_clean_val,
                            "severity": severity_val,
                            "superclasses": superclasses,
                            "subclasses": subclasses,
                            "rhythms": rhythms,
                            "targets": {
                                "superdiagnostic": ys_super.tolist(),
                                "subdiagnostic": ys_sub.tolist(),
                                "rhythm": ys_rhy.tolist(),
                            },
                            "target_masks": {
                                "superdiagnostic": ms_super.tolist(),
                                "subdiagnostic": ms_sub.tolist(),
                                "rhythm": ms_rhy.tolist(),
                            },
                            "concepts_raw_91": _round_list(raw91, 4),
                            "concept_mask_91": _round_list(msk91, 1),
                            "predictions": {},
                            "precalc_counterfactuals": {},
                        }
                    )
        finally:
            if h5_500_file is not None:
                h5_500_file.close()

    if not records_out:
        raise RuntimeError(f"No HDF5 datasets found under {cache_dir}")

    x_all = torch.from_numpy(np.stack(signals_raw_list, axis=0)).to(device)
    sig0 = signals_raw_list[0]
    x_all_500 = (
        torch.from_numpy(np.stack(signals_500_list, axis=0)).to(device)
        if have_all_500 and len(signals_500_list) == len(signals_raw_list)
        else None
    )
    sig0_500 = signals_500_list[0] if x_all_500 is not None else None

    # 2. Load each checkpoint one at a time, run one batched pass across all N records, and release VRAM
    canon_norm_path = cache_dir / "normalizer_91.json"
    canon_norm = ConceptNormalizer.load(canon_norm_path) if canon_norm_path.exists() else None
    models_meta: List[Dict[str, Any]] = []
    concept_relations: List[Dict[str, Any]] = []

    for rdir in run_dirs:
        model, cfg, norm, class_names, val_thresholds = load_checkpoint_model(rdir, device)
        model_sr = int(getattr(model, "input_sr", 100))
        if model_sr == 500:
            if x_all_500 is None or sig0_500 is None:
                raise FileNotFoundError(
                    f"Checkpoint '{rdir.name}' requires 500 Hz signals, but --cache-dir-500hz was missing/incomplete."
                )
            x_in, sig0_in = x_all_500, sig0_500
        else:
            x_in, sig0_in = x_all, sig0
        schema = model.schema
        if schema is not None and norm is None and canon_norm is not None:
            norm = canon_norm.slice_to_schema(schema)
        head_dict = _export_head(model)
        cset_name = schema.name if schema is not None else str(cfg.get("concepts", {}).get("concept_set", "none"))
        if (
            model.model_type in {"cbm_sequential", "cbm_independent", "cbm_joint"}
            and model.task_head.hidden_dim == 0
            and schema is not None
        ):
            w_tensor = model.task_head.classifier.weight.detach().float().cpu().numpy()
            n_angles = len(schema.angle_indices)
            if w_tensor.ndim == 2 and w_tensor.shape[1] in {schema.num_concepts, schema.num_concepts + n_angles}:
                w_collapsed = (
                    collapse_linear_weights_to_concepts(w_tensor, schema.specs, signed=True)
                    if w_tensor.shape[1] != schema.num_concepts
                    else w_tensor
                )
                concept_relations.append(
                    {
                        "run_name": rdir.name,
                        "task": model.task,
                        "concept_set": cset_name,
                        "model_type": model.model_type,
                        "input_sr": model_sr,
                        "class_names": list(class_names),
                        "concept_names": [s.name for s in schema.specs],
                        "concept_groups": [s.group for s in schema.specs],
                        "weights": _round_list(w_collapsed, 4),
                    }
                )
        meta = {
            "run_name": rdir.name,
            "model_type": model.model_type,
            "concept_set": cset_name,
            "task": model.task,
            "input_sr": model_sr,
            "num_classes": len(class_names),
            "class_names": list(class_names),
            "val_thresholds": [round(float(t), 4) for t in val_thresholds],
            "normalizer": norm.to_dict() if norm is not None else None,
            "schema_specs": (
                [
                    {
                        "name": s.name,
                        "kind": s.kind,
                        "group": s.group,
                        "unit": s.unit,
                        "clamp_lo": float(s.clamp_lo),
                        "clamp_hi": float(s.clamp_hi),
                    }
                    for s in schema.specs
                ]
                if schema is not None
                else []
            ),
            "head": head_dict,
        }
        batch_preds = _infer_batch_for_model(model=model, x_all=x_in, class_names=class_names, n_mc=10)
        for i, pred_entry in enumerate(batch_preds):
            records_out[i]["predictions"][rdir.name] = pred_entry
        _verify_linear_parity(
            model=model,
            model_meta=meta,
            rec_signal=sig0_in,
            rec_pred=records_out[0]["predictions"][rdir.name],
            device=device,
        )
        models_meta.append(meta)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    models_meta.sort(
        key=lambda m: (
            TASK_RANK.get(m["task"], 9),
            int(m.get("input_sr", 100)),
            CONCEPT_SET_RANK.get(m["concept_set"], 9),
            MODEL_TYPE_RANK.get(m["model_type"], 9),
            m["run_name"],
        )
    )
    concept_relations.sort(
        key=lambda m: (
            TASK_RANK.get(m["task"], 9),
            int(m.get("input_sr", 100)),
            CONCEPT_SET_RANK.get(m["concept_set"], 9),
            MODEL_TYPE_RANK.get(m["model_type"], 9),
            m["run_name"],
        )
    )

    summary_json = _load_json_if_exists(REPO_ROOT / "experiments" / "results" / "summary.json")
    summary_source = "experiments/results/summary.json"
    if summary_json is None:
        summary_json = _load_json_if_exists(REPO_ROOT / "experiments" / "results_dev" / "summary.json")
        summary_source = "experiments/results_dev/summary.json" if summary_json is not None else None

    pruning_json = _load_json_if_exists(REPO_ROOT / "experiments" / "results" / "concept_pruning.json")
    pruning_source = "experiments/results/concept_pruning.json" if pruning_json is not None else None

    relationships_json = _load_json_if_exists(REPO_ROOT / "experiments" / "results" / "concept_task_relationships.json")
    relationships_source = "experiments/results/concept_task_relationships.json"
    if relationships_json is None:
        relationships_json = _load_json_if_exists(REPO_ROOT / "experiments" / "results_dev" / "concept_task_relationships.json")
        relationships_source = (
            "experiments/results_dev/concept_task_relationships.json" if relationships_json is not None else None
        )

    best_models = compute_best_models(models_meta, summary_json)
    models_by_name = {m["run_name"]: m for m in models_meta}

    # 3. Precalculate counterfactual presets for all interpretable best_models
    precalc_runs = [
        bm["run_name"]
        for bm in best_models
        if bm.get("model_type") in {"cbm_sequential", "cbm_independent", "cbm_joint", "cem"} and bm["run_name"] in models_by_name
    ]
    for rname in precalc_runs:
        m_meta = models_by_name[rname]
        presets_for_task = COUNTERFACTUAL_PRESETS.get(m_meta["task"], [])
        max_c = 24 if m_meta["model_type"] == "cem" else 8
        for rec in records_out:
            rec_cf: Dict[str, Any] = {}
            for preset in presets_for_task:
                res = solve_counterfactual_np(
                    model_meta=m_meta,
                    record=rec,
                    preset=preset,
                    target_cond=preset["target_condition"],
                    direction_in="flip",
                    max_concepts=max_c,
                    minset_only=False,
                    allowed_names=None,
                    preserve_coupling=True,
                    auto_refine=True,
                )
                rec_cf[preset["id"]] = {
                    "supported": bool(res["supported"]),
                    "preset_id": res["preset_id"],
                    "preset_label": res["preset_label"],
                    "target_condition": res["target_condition"],
                    "direction": res["direction"],
                    "threshold": res["threshold"],
                    "prob_before": res["prob_before"],
                    "prob_after": res["prob_after"],
                    "flipped": bool(res["flipped"]),
                    "reached_goal": bool(res["reached_goal"]),
                    "overrides_raw": res["overrides_raw"],
                    "steered_concepts": res["steered_concepts"],
                }
            rec["precalc_counterfactuals"][rname] = rec_cf

    # 4. Write chunked precalculated JSON artifacts + lightweight shell
    static_out = out_dir / "static"
    if static_out.exists():
        shutil.rmtree(static_out)
    figures_meta = _refresh_static_shell_and_assets(out_dir)

    precalc_out.mkdir(parents=True, exist_ok=True)
    models_light = [
        {
            "run_name": m["run_name"],
            "concept_set": m["concept_set"],
            "model_type": m["model_type"],
            "task": m["task"],
            "input_sr": int(m.get("input_sr", 100)),
            "num_classes": m["num_classes"],
            "class_names": m["class_names"],
        }
        for m in models_meta
    ]
    records_index = [
        {
            "dataset": r["dataset"],
            "short_id": r["short_id"],
            "idx": r["idx"],
            "record_id": r["record_id"],
            "patient_id": r["patient_id"],
            "source_dataset": r["source_dataset"],
            "is_clean": r["is_clean"],
            "severity": r["severity"],
            "superclasses": r["superclasses"],
            "subclasses": r["subclasses"],
            "rhythms": r["rhythms"],
        }
        for r in records_out
    ]

    manifest = {
        "format": "precalc_v1",
        "datasets": datasets_meta,
        "tasks": list(TASK_CLASS_NAMES.keys()),
        "concept_sets": ["minimal", "rich", "clinical_12lead", "hybrid"],
        "models": models_light,
        "best_models": best_models,
        "counterfactual_presets": COUNTERFACTUAL_PRESETS,
        "records_index": records_index,
    }
    benchmarks = {
        "summary": summary_json,
        "summary_source": summary_source,
        "zenodo_audit": _load_json_if_exists(
            REPO_ROOT / "runs" / "validation" / "zenodo_extractor_audit" / "summary.json"
        ),
        "concept_pruning": pruning_json,
        "pruning_source": pruning_source,
        "sota_baselines": SOTA_BASELINES,
        "concept_relations": concept_relations,
        "concept_task_relationships": relationships_json,
        "relationships_source": relationships_source,
        "figures": figures_meta,
    }
    _write_json_compact(precalc_out / "manifest.json", manifest)
    _write_json_compact(precalc_out / "benchmarks.json", benchmarks)
    for m in models_meta:
        _write_json_compact(precalc_out / "models" / f"{m['run_name']}.json", m)
    for r in records_out:
        _write_json_compact(precalc_out / "records" / f"{r['dataset']}__{r['idx']}.json", r)

    full_runs_dir = (REPO_ROOT / "runs" / "full").resolve()
    if write_relations or runs_dir.resolve() == full_runs_dir:
        rel_out = REPO_ROOT / "experiments" / "results" / "concept_relations.json"
        rel_out.parent.mkdir(parents=True, exist_ok=True)
        rel_out.write_text(
            json.dumps({"n_runs": len(concept_relations), "runs": concept_relations}, indent=2),
            encoding="utf-8",
        )

    if precalc_dir is not None:
        from explorer.build_vercel_from_precalc import pack_precalc_gz

        pack_precalc_gz(precalc_out, precalc_dir)

    manifest_kb = (precalc_out / "manifest.json").stat().st_size / 1024.0
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024.0 * 1024.0)
    print(
        f"\nBuilt {out_dir} in {time.perf_counter() - t0:.1f}s | "
        f"{len(records_out)} records across {len(datasets_meta)} datasets, "
        f"{len(models_meta)} models ({len(precalc_runs)} w/ precalc CFs) | "
        f"Manifest: {manifest_kb:.1f} KB | Total size: {total_mb:.2f} MB"
    )
    assert total_mb < 50.0, f"Vercel bundle exceeded 50 MB limit: {total_mb:.2f} MB"
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build chunked precalculated Explorer & Vercel bundle (< 50 MB).")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--cache-dir-500hz", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "explorer" / "vercel")
    parser.add_argument("--precalc-dir", type=Path, default=None, help="Optional directory to also write compressed *.json.gz chunks.")
    parser.add_argument("--n-ptbxl", type=int, default=24)
    parser.add_argument("--n-ood", type=int, default=8)
    parser.add_argument("--reuse-precalc", action="store_true", help="Refresh HTML/CSS/JS/PNGs without reloading checkpoints.")
    parser.add_argument("--write-relations", action="store_true", help="Write experiments/results/concept_relations.json.")
    args = parser.parse_args()

    build_vercel_bundle(
        cache_dir=args.cache_dir,
        cache_dir_500hz=args.cache_dir_500hz,
        runs_dir=args.runs_dir,
        out_dir=args.out_dir,
        n_ptbxl=args.n_ptbxl,
        n_ood=args.n_ood,
        reuse_precalc=args.reuse_precalc,
        write_relations=args.write_relations,
        precalc_dir=args.precalc_dir,
    )


if __name__ == "__main__":
    main()
