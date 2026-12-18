"""FastAPI backend for the 12-Lead ECG Multi-Label Cardiac Conditions CBM/CEM Explorer."""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from explorer.precalc_backend import (  # noqa: E402
    CANONICAL_91_NAMES,
    CANONICAL_LEADS,
    CANONICAL_NAME_SET,
    CONCEPT_SET_NAMES,
    RHYTHM_NAMES,
    SUBCLASS_NAMES,
    SUPERCLASS_NAMES,
    TASK_CLASS_NAMES,
    TASK_NAMES,
    PrecalcBackend,
)

CANONICAL_NAMES: Tuple[str, ...] = CANONICAL_91_NAMES

try:
    import h5py
    import torch
    import yaml

    from src.concepts.interventions import _WAVE_DEPENDENTS, apply_intervention
    from src.concepts.schema import (
        ConceptNormalizer,
        ConceptSchema,
        collapse_linear_weights_to_concepts,
        get_concept_schema,
    )
    from src.evaluate import load_checkpoint_model
    from src.models.cbm import ECGConditionModel

    _HAS_LIVE_RUNTIME = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _torch_no_grad = torch.no_grad
except ImportError:
    h5py = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    yaml = None  # type: ignore[assignment]
    _WAVE_DEPENDENTS = {}
    apply_intervention = None  # type: ignore[assignment]
    ConceptNormalizer = Any  # type: ignore[misc,assignment]
    ConceptSchema = Any  # type: ignore[misc,assignment]
    collapse_linear_weights_to_concepts = None  # type: ignore[assignment]
    get_concept_schema = None  # type: ignore[assignment]
    load_checkpoint_model = None  # type: ignore[assignment]
    ECGConditionModel = Any  # type: ignore[misc,assignment]
    _HAS_LIVE_RUNTIME = False
    DEVICE = None
    _torch_no_grad = lambda fn: fn  # noqa: E731

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EXPLORER_DIR = Path(__file__).resolve().parent
STATIC_DIR = EXPLORER_DIR / "static"
INDEX_PATH = EXPLORER_DIR / "index.html"
ASSETS_DIR = REPO_ROOT / "assets"

# Published PTB-XL Fold-10 Macro-AUROC baselines (matching src/visualize.py & README.md; kept dependency-free from matplotlib)
SOTA_BASELINES: List[Dict[str, Any]] = [
    {
        "label": "Strodthoff Ensemble (7)",
        "reference": "IEEE JBHI 2021",
        "pretraining": "None",
        "interpretability": "Black-box",
        "tier": "lit_blackbox",
        "superdiagnostic": 0.934,
        "subdiagnostic": 0.935,
        "rhythm": 0.966,
    },
    {
        "label": "xresnet1d101 (Strodthoff)",
        "reference": "IEEE JBHI 2021",
        "pretraining": "None",
        "interpretability": "Black-box",
        "tier": "lit_blackbox",
        "superdiagnostic": 0.929,
        "subdiagnostic": 0.926,
        "rhythm": 0.959,
    },
    {
        "label": "resnet1d_wang (Strodthoff)",
        "reference": "IEEE JBHI 2021",
        "pretraining": "None",
        "interpretability": "Black-box",
        "tier": "lit_blackbox",
        "superdiagnostic": 0.929,
        "subdiagnostic": 0.932,
        "rhythm": 0.943,
    },
    {
        "label": "inception1d (Strodthoff)",
        "reference": "IEEE JBHI 2021",
        "pretraining": "None",
        "interpretability": "Black-box",
        "tier": "lit_blackbox",
        "superdiagnostic": 0.918,
        "subdiagnostic": 0.930,
        "rhythm": 0.953,
    },
    {
        "label": "ECG-JEPA (SSL ViT)",
        "reference": "arXiv:2410.13867",
        "pretraining": "SSL ECGs",
        "interpretability": "Black-box",
        "tier": "ssl_foundation",
        "superdiagnostic": 0.935,
    },
    {
        "label": "ST-MEM (SSL)",
        "reference": "ICLR 2024",
        "pretraining": "SSL ECGs",
        "interpretability": "Black-box",
        "tier": "ssl_foundation",
        "superdiagnostic": 0.933,
    },
    {
        "label": "HuBERT-ECG BASE (9.1M)",
        "reference": "arXiv 2024",
        "pretraining": "SSL ECGs",
        "interpretability": "Black-box",
        "tier": "ssl_foundation",
        "superdiagnostic": 0.911,
        "subdiagnostic": 0.917,
        "rhythm": 0.953,
    },
    {
        "label": "Heartbeat-CEM (20c)",
        "reference": "Sibling ecg-heartbeat-cbm",
        "pretraining": "None",
        "interpretability": "CEM",
        "tier": "sibling_cbm",
        "superdiagnostic": 0.9171,
    },
    {
        "label": "DenseSeg-CBM (fid24 Det.)",
        "reference": "Sibling ecg-heartbeat-cbm",
        "pretraining": "None",
        "interpretability": "Strict CBM",
        "tier": "sibling_cbm",
        "superdiagnostic": 0.8883,
    },
    {
        "label": "Heartbeat-CBM (20c Det.)",
        "reference": "Sibling ecg-heartbeat-cbm",
        "pretraining": "None",
        "interpretability": "Strict CBM",
        "tier": "sibling_cbm",
        "superdiagnostic": 0.8062,
    },
]

PUBLICATION_FIGURES: List[Dict[str, str]] = [
    {
        "filename": "concept_pruning.png",
        "title": "Zero-Leakage Concept Pruning & General Min-Set Performance",
        "category": "Pruning & Compression",
        "caption": "2×2 overview of greedy/lasso/weight pruning curves, minimum concept set sizes across all 6 runs (Mean K: 71.5 → 14.0), PTB-XL Fold-10 AUROC, and 117.9k OOD generalization.",
    },
    {
        "filename": "concept_class_relations.png",
        "title": "Learned Concept → Condition Linear TaskHead Relations",
        "category": "Interpretability",
        "caption": "Bipartite Concept → Condition weight graph (top 18 concepts) and 11-group importance heatmap across NORM, MI, STTC, CD, and HYP.",
    },
    {
        "filename": "sota_comparison.png",
        "title": "Published PTB-XL SOTA & Sibling CBM Comparison",
        "category": "Benchmarks & SOTA",
        "caption": "3-task Macro AUROC comparison against Strodthoff ensembles, SSL foundations (ECG-JEPA, ST-MEM, HuBERT-ECG), and sibling ECG CBMs.",
    },
    {
        "filename": "all_tasks_overview.png",
        "title": "All-Tasks & Clinical Regime Overview",
        "category": "Benchmarks & SOTA",
        "caption": "Unified comparison across superdiagnostic (5), subdiagnostic (23), and rhythm (12), comparing overall Fold-10, 0_clean, and zero-shot OOD.",
    },
    {
        "filename": "benchmark_ptbxl.png",
        "title": "PTB-XL Fold-10 4-Tier Concept Ladder",
        "category": "Benchmarks & SOTA",
        "caption": "Superdiagnostic Macro AUROC and Macro F1 across minimal (12), rich (38), clinical_12lead (60), and hybrid (87) tiers.",
    },
    {
        "filename": "ood_generalization.png",
        "title": "Zero-Shot OOD Generalization (117,857 ECGs)",
        "category": "OOD Validation",
        "caption": "Generalization across Georgia (8,770), Chapman-Shaoxing (29,336), and CODE-15% (79,751) without OOD training or fine-tuning.",
    },
    {
        "filename": "intervention_curves.png",
        "title": "Test-Time Concept Intervention Curves",
        "category": "Interventions",
        "caption": "Uncertainty-guided, random, and clinical-group ground-truth concept interventions across superdiagnostic, subdiagnostic, and rhythm.",
    },
    {
        "filename": "leakage_and_probes.png",
        "title": "Excess Leakage Δ & Embedding Residual Probes",
        "category": "Leakage Audits",
        "caption": "Accuracy vs. Excess Leakage Δ AUROC (c_hat vs c_gt) and CEM residual linear/MLP probes confirming concept sufficiency.",
    },
    {
        "filename": "condition_concept_attributions.png",
        "title": "Condition × Concept Counterfactual Attributions",
        "category": "Interpretability",
        "caption": "Mean signed ΔP(Condition) under controlled physiological concept perturbations across diagnostic classes.",
    },
    {
        "filename": "subdiagnostic_rhythm_breakdown.png",
        "title": "Subdiagnostic (23) & Rhythm (12) Per-Class AUROC",
        "category": "Benchmarks & SOTA",
        "caption": "Fine-grained per-class Fold-10 AUROC breakdown across all 23 subclasses and 12 rhythm classes.",
    },
    {
        "filename": "comparison_100hz_vs_500hz.png",
        "title": "Paired 100 Hz vs. Native 500 Hz Evaluation",
        "category": "500 Hz Native",
        "caption": "Paired comparison across clinical_12lead models at 100 Hz (T=1000) vs. native 500 Hz (T=5000): Fold-10 AUROC, concept r, and zero-shot OOD.",
    },
    {
        "filename": "concept_task_relationships.png",
        "title": "Empirical 11-Group Relationships & LOGO Ablation",
        "category": "Relationships",
        "caption": "11-group Standalone predictive power, Leave-One-Group-Out (LOGO) AUROC drop, and per-class physiological concept importance.",
    },
]

DATASET_META: Dict[str, Tuple[str, bool, str]] = {
    "ptbxl_test": ("PTB-XL Fold 10 (Test)", False, "ptbxl_test"),
    "ood_georgia_ecg": ("Georgia 12-Lead ECG (OOD)", True, "georgia_ecg"),
    "ood_chapman_shaoxing": ("Chapman-Shaoxing (OOD)", True, "chapman_shaoxing"),
    "ood_code15": ("CODE-15% (OOD)", True, "code15"),
}
DATASET_ORDER: Tuple[str, ...] = tuple(DATASET_META.keys())
DATASET_ALIASES: Dict[str, str] = {
    "georgia_ecg": "ood_georgia_ecg",
    "chapman_shaoxing": "ood_chapman_shaoxing",
    "code15": "ood_code15",
}

TASK_RANK = {"superdiagnostic": 0, "subdiagnostic": 1, "rhythm": 2}
CONCEPT_SET_RANK = {"clinical_12lead": 0, "hybrid": 1, "rich": 2, "minimal": 3}
MODEL_TYPE_RANK = {
    "cem": 0,
    "cbm_sequential": 1,
    "cbm_independent": 2,
    "cbm_joint": 3,
    "multitask": 4,
    "blackbox": 5,
}

MAX_MODEL_CACHE = max(1, int(os.environ.get("ECG_MODEL_CACHE_SIZE", "12")))
MAX_RECORD_CACHE = max(8, int(os.environ.get("ECG_RECORD_CACHE_SIZE", "64")))


def _resolve_env_path(*env_keys: str) -> Optional[Path]:
    for key in env_keys:
        raw = os.environ.get(key, "").strip()
        if raw:
            p = Path(raw)
            return p if p.is_absolute() else (REPO_ROOT / p)
    return None


def _detect_cache_dir() -> Path:
    override = _resolve_env_path("CACHE_DIR", "ECG_CACHE_DIR")
    if override is not None:
        return override
    full_dir = REPO_ROOT / "data" / "cache" / "full"
    if (full_dir / "ptbxl_test.h5").exists():
        return full_dir
    return REPO_ROOT / "data" / "cache" / "dev"


def _detect_runs_dir() -> Path:
    override = _resolve_env_path("RUNS_DIR", "ECG_RUNS_DIR")
    if override is not None:
        return override
    for cand in (REPO_ROOT / "runs" / "full", REPO_ROOT / "runs" / "dev", REPO_ROOT / "runs"):
        if cand.exists() and any(cand.glob("*/best_model.pt")):
            return cand
    return REPO_ROOT / "runs"


def _detect_cache_dir_500hz(base_dir: Path) -> Optional[Path]:
    override = _resolve_env_path("CACHE_DIR_500HZ", "ECG_CACHE_DIR_500HZ")
    if override is not None:
        return override if (override / "ptbxl_test.h5").exists() else None
    cand = base_dir.parent / f"{base_dir.name}_500hz"
    if (cand / "ptbxl_test.h5").exists():
        return cand
    return None


CACHE_DIR: Path = _detect_cache_dir()
CACHE_DIR_500HZ: Optional[Path] = _detect_cache_dir_500hz(CACHE_DIR)
RUNS_DIR: Path = _detect_runs_dir()


def _has_precalc_manifest(cand: Path) -> bool:
    return (cand / "manifest.json").exists() or (cand / "manifest.json.gz").exists()


def _detect_precalc_dir() -> Optional[Path]:
    mode = (os.environ.get("EXPLORER_MODE") or os.environ.get("ECG_EXPLORER_MODE") or "").strip().lower()
    if mode == "live":
        return None
    explicit = _resolve_env_path("PRECALC_DIR", "EXPLORER_PRECALC_DIR", "ECG_PRECALC_DIR")
    candidates = [
        p for p in (
            explicit,
            EXPLORER_DIR / "vercel" / "static" / "precalc",
            EXPLORER_DIR / "precalc",
            REPO_ROOT / "precalc",
            Path("/app/precalc"),
        )
        if p is not None
    ]
    if mode == "precalc" or explicit is not None:
        for cand in candidates:
            if _has_precalc_manifest(cand):
                return cand
        if explicit is not None:
            raise FileNotFoundError(f"PRECALC_DIR does not contain manifest.json(.gz): {explicit}")
    if not _HAS_LIVE_RUNTIME or not (CACHE_DIR.exists() and any(CACHE_DIR.glob("*.h5")) and RUNS_DIR.exists() and any(RUNS_DIR.glob("*/best_model.pt"))):
        for cand in candidates:
            if _has_precalc_manifest(cand):
                return cand
    return None


_PRECALC_DIR: Optional[Path] = _detect_precalc_dir()
_PRECALC_BACKEND: Optional[PrecalcBackend] = PrecalcBackend(_PRECALC_DIR) if _PRECALC_DIR is not None else None
if _PRECALC_BACKEND is not None:
    logger.info("Explorer running in precalculated zero-PyTorch mode from %s", _PRECALC_DIR)


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


def _decode_str(val: Any) -> str:
    return val.decode("utf-8") if isinstance(val, (bytes, np.bytes_)) else str(val)


@dataclass
class _DatasetHandle:
    dataset_id: str
    short_id: str
    path: Path
    label: str
    is_ood: bool
    n_records: int
    n_clean: int
    is_clean: np.ndarray
    severity: np.ndarray
    y_super: np.ndarray
    mask_super: np.ndarray
    y_sub: np.ndarray
    mask_sub: np.ndarray
    y_rhythm: np.ndarray
    mask_rhythm: np.ndarray
    record_id: List[str]
    patient_id: List[str]
    source_dataset: List[str]
    super_labels: List[List[str]]
    sub_labels: List[List[str]]
    rhythm_labels: List[List[str]]
    lock: threading.Lock = field(default_factory=threading.Lock)
    h5_file: Optional[h5py.File] = None

    def read_record_arrays(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if idx < 0 or idx >= self.n_records:
            raise HTTPException(
                status_code=404,
                detail=f"Record index {idx} out of range for dataset '{self.dataset_id}' (n={self.n_records})",
            )
        with self.lock:
            if self.h5_file is None:
                self.h5_file = h5py.File(self.path, "r")
            # Preserve calibrated physical mV amplitudes (no per-record z-normalization)
            sig = self.h5_file["signals"][idx].astype(np.float32)
            c_raw = self.h5_file["concepts_raw"][idx].astype(np.float32)
            c_mask = self.h5_file["concept_mask"][idx].astype(np.float32)
        return sig, c_raw, c_mask


_DATASET_CACHE: Dict[Tuple[str, str], _DatasetHandle] = {}
_DATASET_LOCK = threading.Lock()
_RECORD_CACHE: "OrderedDict[Tuple[str, str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
_RECORD_LOCK = threading.Lock()

_MODEL_CACHE: "OrderedDict[Tuple[str, str], Tuple[ECGConditionModel, dict, ConceptNormalizer, List[str], np.ndarray]]" = OrderedDict()
_MODEL_LOCK = threading.Lock()
_RELATIONS_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_RELATIONS_LOCK = threading.Lock()


def _available_dataset_ids() -> List[str]:
    if not CACHE_DIR.exists():
        return []
    found: List[str] = []
    for ds_id in DATASET_ORDER:
        if (CACHE_DIR / f"{ds_id}.h5").exists():
            found.append(ds_id)
    for p in sorted(CACHE_DIR.glob("ood_*.h5")):
        ds_id = p.stem
        if ds_id not in found:
            found.append(ds_id)
    return found


def _extract_label_lists(y_arr: np.ndarray, mask_arr: np.ndarray, class_names: List[str]) -> List[List[str]]:
    out: List[List[str]] = []
    for i in range(y_arr.shape[0]):
        out.append(
            [class_names[j] for j in range(len(class_names)) if mask_arr[i, j] > 0 and y_arr[i, j] > 0]
        )
    return out


def _get_dataset(dataset_id: str) -> _DatasetHandle:
    raw_id = dataset_id.strip()
    ds_id = DATASET_ALIASES.get(raw_id, raw_id)
    available = _available_dataset_ids()
    if ds_id not in available:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{raw_id}' not found in {CACHE_DIR}. Available: {available}",
        )
    h5_path = (CACHE_DIR / f"{ds_id}.h5").resolve()
    if h5_path.parent != CACHE_DIR.resolve() or not h5_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{raw_id}' not found in {CACHE_DIR}. Available: {available}",
        )
    key = (str(CACHE_DIR), ds_id)
    with _DATASET_LOCK:
        handle = _DATASET_CACHE.get(key)
        if handle is not None:
            return handle

        label, is_ood, short_id = DATASET_META.get(
            ds_id, (ds_id, ds_id.startswith("ood_"), ds_id.removeprefix("ood_"))
        )
        with h5py.File(h5_path, "r") as f:
            is_clean = f["is_clean"][:].astype(np.uint8)
            severity = f["severity"][:].astype(np.uint8)
            y_super = f["y_super"][:].astype(np.uint8)
            mask_super = f["mask_super"][:].astype(np.uint8)
            y_sub = f["y_sub"][:].astype(np.uint8)
            mask_sub = f["mask_sub"][:].astype(np.uint8)
            y_rhythm = f["y_rhythm"][:].astype(np.uint8)
            mask_rhythm = f["mask_rhythm"][:].astype(np.uint8)
            record_id = [_decode_str(x) for x in f["record_id"][:]]
            patient_id = [_decode_str(x) for x in f["patient_id"][:]] if "patient_id" in f else [""] * len(record_id)
            source_dataset = (
                [_decode_str(x) for x in f["source_dataset"][:]]
                if "source_dataset" in f
                else [short_id] * len(record_id)
            )

        handle = _DatasetHandle(
            dataset_id=ds_id,
            short_id=short_id,
            path=h5_path,
            label=label,
            is_ood=is_ood,
            n_records=int(len(record_id)),
            n_clean=int((is_clean == 1).sum()),
            is_clean=is_clean,
            severity=severity,
            y_super=y_super,
            mask_super=mask_super,
            y_sub=y_sub,
            mask_sub=mask_sub,
            y_rhythm=y_rhythm,
            mask_rhythm=mask_rhythm,
            record_id=record_id,
            patient_id=patient_id,
            source_dataset=source_dataset,
            super_labels=_extract_label_lists(y_super, mask_super, SUPERCLASS_NAMES),
            sub_labels=_extract_label_lists(y_sub, mask_sub, SUBCLASS_NAMES),
            rhythm_labels=_extract_label_lists(y_rhythm, mask_rhythm, RHYTHM_NAMES),
        )
        _DATASET_CACHE[key] = handle
        return handle


def _load_record_arrays(dataset_id: str, idx: int) -> Tuple[_DatasetHandle, np.ndarray, np.ndarray, np.ndarray]:
    ds = _get_dataset(dataset_id)
    rkey = (str(CACHE_DIR), ds.dataset_id, idx)
    with _RECORD_LOCK:
        cached = _RECORD_CACHE.get(rkey)
        if cached is not None:
            _RECORD_CACHE.move_to_end(rkey)
            return ds, cached[0], cached[1], cached[2]

    arrays = ds.read_record_arrays(idx)
    with _RECORD_LOCK:
        _RECORD_CACHE[rkey] = arrays
        _RECORD_CACHE.move_to_end(rkey)
        while len(_RECORD_CACHE) > MAX_RECORD_CACHE:
            _RECORD_CACHE.popitem(last=False)
    return ds, arrays[0], arrays[1], arrays[2]


_RECORD_500HZ_CACHE: "OrderedDict[Tuple[str, int], np.ndarray]" = OrderedDict()


def _load_signal_for_model(dataset_id: str, idx: int, sig_100: np.ndarray, input_sr: int) -> np.ndarray:
    """Return physical mV waveform matching the model's sampling rate (100 Hz or native 500 Hz)."""
    if int(input_sr) != 500:
        return sig_100
    if CACHE_DIR_500HZ is None or h5py is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model requires 500 Hz signals, but 500 Hz cache directory is unavailable (base={CACHE_DIR}).",
        )
    ds_id = DATASET_ALIASES.get(dataset_id.strip(), dataset_id.strip())
    key = (ds_id, int(idx))
    with _RECORD_LOCK:
        cached = _RECORD_500HZ_CACHE.get(key)
        if cached is not None:
            _RECORD_500HZ_CACHE.move_to_end(key)
            return cached
    h5_500 = (CACHE_DIR_500HZ / f"{ds_id}.h5").resolve()
    if h5_500.parent != CACHE_DIR_500HZ.resolve() or not h5_500.exists():
        raise HTTPException(
            status_code=404,
            detail=f"500 Hz dataset '{ds_id}' not found in {CACHE_DIR_500HZ}.",
        )
    with h5py.File(h5_500, "r") as f:
        sig_500 = f["signals"][idx].astype(np.float32)
    with _RECORD_LOCK:
        _RECORD_500HZ_CACHE[key] = sig_500
        _RECORD_500HZ_CACHE.move_to_end(key)
        while len(_RECORD_500HZ_CACHE) > MAX_RECORD_CACHE:
            _RECORD_500HZ_CACHE.popitem(last=False)
    return sig_500


def _read_model_metadata(rdir: Path) -> Dict[str, Any]:
    cfg_path = rdir / "config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        concept_set = str(cfg.get("concepts", {}).get("concept_set", "clinical_12lead"))
        model_type = str(cfg.get("model", {}).get("type", "cbm_sequential"))
        if model_type == "cbm_detached":
            model_type = "cbm_sequential"
        task = str(cfg.get("training", {}).get("task", "superdiagnostic"))
        input_sr = int(
            cfg.get("data", {}).get(
                "sampling_rate",
                cfg.get("model", {}).get("input_sr", 500 if "_500hz" in rdir.name else 100),
            )
        )
        class_names = list(TASK_CLASS_NAMES.get(task, SUPERCLASS_NAMES))
        return {
            "run_name": rdir.name,
            "concept_set": concept_set,
            "model_type": model_type,
            "task": task,
            "input_sr": input_sr,
            "num_classes": len(class_names),
            "class_names": class_names,
        }

    hist_path = rdir / "train_history.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())
        task = str(hist.get("task", "superdiagnostic"))
        mtype = str(hist.get("model_type", "cbm_sequential"))
        if mtype == "cbm_detached":
            mtype = "cbm_sequential"
        input_sr = int(hist.get("input_sr", 500 if "_500hz" in rdir.name else 100))
        class_names = list(hist.get("class_names") or TASK_CLASS_NAMES.get(task, SUPERCLASS_NAMES))
        return {
            "run_name": rdir.name,
            "concept_set": str(hist.get("concept_set", "clinical_12lead")),
            "model_type": mtype,
            "task": task,
            "input_sr": input_sr,
            "num_classes": len(class_names),
            "class_names": class_names,
        }

    ckpt = torch.load(rdir / "best_model.pt", map_location="cpu", weights_only=False)
    task = str(ckpt.get("task", "superdiagnostic"))
    mtype = str(ckpt.get("model_type", "cbm_sequential"))
    if mtype == "cbm_detached":
        mtype = "cbm_sequential"
    ckpt_cfg = ckpt.get("config") or {}
    input_sr = int(
        ckpt.get(
            "input_sr",
            ckpt_cfg.get("data", {}).get("sampling_rate", 500 if "_500hz" in rdir.name else 100),
        )
    )
    class_names = list(ckpt.get("class_names") or TASK_CLASS_NAMES.get(task, SUPERCLASS_NAMES))
    return {
        "run_name": rdir.name,
        "concept_set": str(ckpt.get("concept_set", "clinical_12lead")),
        "model_type": mtype,
        "task": task,
        "input_sr": input_sr,
        "num_classes": len(class_names),
        "class_names": class_names,
    }


def _discover_models() -> List[Dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for p in RUNS_DIR.iterdir():
        if p.is_dir() and (p / "best_model.pt").exists():
            try:
                entries.append(_read_model_metadata(p))
            except Exception as exc:
                logger.warning("Skipping invalid run directory %s: %s", p, exc)
    entries.sort(
        key=lambda m: (
            TASK_RANK.get(m["task"], 9),
            int(m.get("input_sr", 100)),
            CONCEPT_SET_RANK.get(m["concept_set"], 9),
            MODEL_TYPE_RANK.get(m["model_type"], 9),
            m["run_name"],
        )
    )
    return entries


def _read_json_if_exists(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning("Failed reading JSON %s: %s", path, exc)
        return None


def _load_summary_with_source() -> Tuple[Optional[dict], Optional[str]]:
    full_path = REPO_ROOT / "experiments" / "results" / "summary.json"
    if full_path.exists():
        data = _read_json_if_exists(full_path)
        if data is not None:
            return data, "experiments/results/summary.json"
    dev_path = REPO_ROOT / "experiments" / "results_dev" / "summary.json"
    if dev_path.exists():
        data = _read_json_if_exists(dev_path)
        if data is not None:
            return data, "experiments/results_dev/summary.json"
    return None, None


def _load_pruning_with_source() -> Tuple[Optional[dict], Optional[str]]:
    pruning_path = REPO_ROOT / "experiments" / "results" / "concept_pruning.json"
    if pruning_path.exists():
        data = _read_json_if_exists(pruning_path)
        if data is not None:
            return data, "experiments/results/concept_pruning.json"
    return None, None


def _load_relationships_with_source() -> Tuple[Optional[dict], Optional[str]]:
    for rel_sub in (
        "experiments/results/concept_task_relationships.json",
        "experiments/results_dev/concept_task_relationships.json",
    ):
        cand = REPO_ROOT / rel_sub
        if cand.exists():
            data = _read_json_if_exists(cand)
            if data is not None:
                return data, rel_sub
    return None, None


COUNTERFACTUAL_PRESETS: Dict[str, List[Dict[str, Any]]] = {
    "superdiagnostic": [
        {
            "id": "norm",
            "label": "-> Normal ECG (NORM)",
            "target_condition": "NORM",
            "direction": "increase",
            "description": "Restore normal sinus intervals, upright precordial T-waves, and narrow QRS",
            "clinical_overrides": {
                "HR_bpm": 70.0,
                "QRS_dur": 88.0,
                "PR_dur": 160.0,
                "ST_dev_ant": 0.0,
                "ST_dev_inf": 0.0,
                "ST_dev_lat": 0.0,
                "T_inv_count": 0.0,
                "Q_R_ratio_ant": 0.02,
                "Q_R_ratio_inf": 0.04,
                "Q_R_ratio_lat": 0.02,
            },
        },
        {
            "id": "mi",
            "label": "-> Acute / Prior MI",
            "target_condition": "MI",
            "direction": "increase",
            "description": "Pathological territorial Q-waves, anterior ST elevation, and T-wave inversions",
            "clinical_overrides": {
                "Q_R_ratio_ant": 0.45,
                "Q_R_ratio_inf": 0.35,
                "Q_R_ratio_lat": 0.30,
                "Q_amp_ant": -0.35,
                "ST_dev_ant": 0.25,
                "T_inv_count": 0.45,
            },
        },
        {
            "id": "sttc",
            "label": "-> Ischemic ST-T (STTC)",
            "target_condition": "STTC",
            "direction": "increase",
            "description": "Lateral/anterior T-wave flattening/inversion and ST-segment depression",
            "clinical_overrides": {
                "T_amp_lat": -0.25,
                "T_amp_V5": -0.25,
                "T_amp_II": -0.10,
                "T_inv_count": 0.40,
                "ST_dev_lat": -0.18,
            },
        },
        {
            "id": "cd",
            "label": "-> Conduction Block (CD)",
            "target_condition": "CD",
            "direction": "increase",
            "description": "Prolonged QRS and PR intervals with altered V1 R/S conduction pattern",
            "clinical_overrides": {
                "QRS_dur": 148.0,
                "PR_dur": 225.0,
                "S_dur": 62.0,
                "R_S_ratio_V1": 1.6,
            },
        },
        {
            "id": "hyp",
            "label": "-> LV Hypertrophy (HYP)",
            "target_condition": "HYP",
            "direction": "increase",
            "description": "High precordial Sokolow-Lyon / Cornell voltage and discordant QRS-T strain",
            "clinical_overrides": {
                "R_amp_V5": 2.9,
                "S_amp_V1": -2.4,
                "Sokolow_Lyon": 5.3,
                "Cornell_voltage": 3.4,
                "QRS_T_angle_deg": 135.0,
            },
        },
    ],
    "subdiagnostic": [
        {
            "id": "sub_norm",
            "label": "-> Normal (NORM)",
            "target_condition": "NORM",
            "direction": "increase",
            "description": "Restore normal QRS duration, axis, and repolarization",
            "clinical_overrides": {
                "QRS_dur": 88.0,
                "T_inv_count": 0.0,
                "Q_R_ratio_ant": 0.02,
                "Q_R_ratio_inf": 0.04,
            },
        },
        {
            "id": "sub_ami",
            "label": "-> Anterior MI (AMI)",
            "target_condition": "AMI",
            "direction": "increase",
            "description": "Anterior pathological Q-waves and anterior ST deviation",
            "clinical_overrides": {
                "Q_R_ratio_ant": 0.50,
                "Q_amp_ant": -0.35,
                "ST_dev_ant": 0.28,
            },
        },
        {
            "id": "sub_imi",
            "label": "-> Inferior MI (IMI)",
            "target_condition": "IMI",
            "direction": "increase",
            "description": "Inferior pathological Q-waves (II/III/aVF) and inferior ST/T shift",
            "clinical_overrides": {
                "Q_R_ratio_inf": 0.45,
                "Q_amp_II": -0.25,
                "Q_amp_inf": -0.30,
                "ST_dev_inf": 0.20,
            },
        },
        {
            "id": "sub_clbbb",
            "label": "-> Left Bundle Block (CLBBB)",
            "target_condition": "CLBBB",
            "direction": "increase",
            "description": "Wide QRS, deep negative V1 net deflection, upright V6, wide QRS-T angle",
            "clinical_overrides": {
                "QRS_dur": 152.0,
                "QRS_net_V1": -1.4,
                "QRS_net_V6": 1.4,
                "QRS_T_angle_deg": 145.0,
            },
        },
        {
            "id": "sub_crbbb",
            "label": "-> Right Bundle Block (CRBBB)",
            "target_condition": "CRBBB",
            "direction": "increase",
            "description": "Wide QRS, dominant V1 R/S ratio (rSR'), and terminal S duration",
            "clinical_overrides": {
                "QRS_dur": 145.0,
                "R_amp_V1": 1.2,
                "R_S_ratio_V1": 2.4,
                "S_dur": 68.0,
            },
        },
        {
            "id": "sub_lvh",
            "label": "-> LV Hypertrophy (LVH)",
            "target_condition": "LVH",
            "direction": "increase",
            "description": "Elevated R_V5/aVL voltages, Cornell & Sokolow-Lyon criteria, strain angle",
            "clinical_overrides": {
                "R_amp_V5": 3.0,
                "Sokolow_Lyon": 5.2,
                "Cornell_voltage": 3.4,
                "QRS_T_angle_deg": 135.0,
            },
        },
    ],
    "rhythm": [
        {
            "id": "rhy_sr",
            "label": "-> Sinus Rhythm (SR)",
            "target_condition": "SR",
            "direction": "increase",
            "description": "Normal resting rate (70 bpm), regular RR intervals, clear upright P-waves",
            "clinical_overrides": {
                "HR_bpm": 70.0,
                "P_present": 1.0,
                "P_amp_II": 0.14,
                "RMSSD_ms": 28.0,
                "RR_cv": 0.03,
            },
        },
        {
            "id": "rhy_afib",
            "label": "-> Atrial Fibrillation (AFIB)",
            "target_condition": "AFIB",
            "direction": "increase",
            "description": "Absent P-waves with irregularly irregular beat-to-beat HRV",
            "clinical_overrides": {
                "P_present": 0.0,
                "P_amp_II": 0.0,
                "RMSSD_ms": 140.0,
                "RR_cv": 0.24,
                "pNN50": 0.65,
            },
        },
        {
            "id": "rhy_sbrad",
            "label": "-> Sinus Bradycardia (SBRAD)",
            "target_condition": "SBRAD",
            "direction": "increase",
            "description": "Slow resting heart rate (< 55 bpm) with intact sinus P-waves",
            "clinical_overrides": {
                "HR_bpm": 46.0,
                "P_present": 1.0,
                "P_amp_II": 0.12,
                "RR_cv": 0.03,
            },
        },
        {
            "id": "rhy_stach",
            "label": "-> Sinus Tachycardia (STACH)",
            "target_condition": "STACH",
            "direction": "increase",
            "description": "Fast resting heart rate (> 115 bpm) with intact P-waves and low HRV",
            "clinical_overrides": {
                "HR_bpm": 124.0,
                "P_present": 1.0,
                "P_amp_II": 0.15,
                "RMSSD_ms": 12.0,
                "RR_cv": 0.02,
            },
        },
        {
            "id": "rhy_sarrh",
            "label": "-> Sinus Arrhythmia (SARRH)",
            "target_condition": "SARRH",
            "direction": "increase",
            "description": "Intact sinus P-waves with phasic beat-to-beat RR variability",
            "clinical_overrides": {
                "P_present": 1.0,
                "P_amp_II": 0.13,
                "HR_bpm": 68.0,
                "RMSSD_ms": 95.0,
                "RR_cv": 0.14,
            },
        },
        {
            "id": "rhy_pace",
            "label": "-> Paced Rhythm (PACE)",
            "target_condition": "PACE",
            "direction": "increase",
            "description": "Wide ventricular-paced QRS complex with regular rhythm timing",
            "clinical_overrides": {
                "QRS_dur": 165.0,
                "HR_bpm": 72.0,
                "RR_cv": 0.01,
            },
        },
    ],
}


def _get_minset_names_for_run(task: str, concept_set: str) -> Optional[set[str]]:
    pruning, _ = _load_pruning_with_source()
    if not pruning or not isinstance(pruning.get("runs"), list):
        return None
    match = next(
        (r for r in pruning["runs"] if r.get("task") == task and r.get("concept_set") == concept_set),
        None,
    )
    if match is None:
        return None
    concepts = match.get("minimum_sets", {}).get("delta_0_010", {}).get("best", {}).get("concepts")
    return set(concepts) if concepts else None


def extract_concept_relations(runs_dir: Path) -> List[Dict[str, Any]]:
    """Extract linear Concept -> Condition TaskHead weight matrices (using precalc JSON when matched)."""
    if not runs_dir.exists():
        return []
    cache_key = str(runs_dir.resolve())
    with _RELATIONS_LOCK:
        cached = _RELATIONS_CACHE.get(cache_key)
        if cached is not None:
            return cached

    rel_json = REPO_ROOT / "experiments" / "results" / "concept_relations.json"
    if rel_json.exists():
        pre = _read_json_if_exists(rel_json)
        pre_runs = pre.get("runs") if isinstance(pre, dict) else None
        if isinstance(pre_runs, list) and pre_runs:
            n_linear = 0
            for p in runs_dir.iterdir():
                if p.is_dir() and (p / "best_model.pt").exists():
                    try:
                        if _read_model_metadata(p)["model_type"] in {"cbm_sequential", "cbm_independent", "cbm_joint"}:
                            n_linear += 1
                    except Exception:
                        pass
            if n_linear == len(pre_runs) and all((runs_dir / r["run_name"] / "best_model.pt").exists() for r in pre_runs):
                with _RELATIONS_LOCK:
                    _RELATIONS_CACHE[cache_key] = pre_runs
                return pre_runs

    if not _HAS_LIVE_RUNTIME or torch is None:
        return []

    out: List[Dict[str, Any]] = []
    for p in runs_dir.iterdir():
        ckpt_path = p / "best_model.pt"
        if not (p.is_dir() and ckpt_path.exists()):
            continue
        try:
            meta = _read_model_metadata(p)
            if meta["model_type"] not in {"cbm_sequential", "cbm_independent", "cbm_joint"}:
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ckpt.get("model_state_dict") or ckpt.get("model_state") or {}
            w_tensor = sd.get("task_head.classifier.weight")
            if w_tensor is None:
                continue
            task = str(ckpt.get("task", meta["task"]))
            cset = str(ckpt.get("concept_set", meta["concept_set"]))
            schema = get_concept_schema(cset, task=task)
            w_np = w_tensor.detach().float().cpu().numpy()
            n_angles = len(schema.angle_indices)
            if w_np.ndim != 2 or w_np.shape[1] not in {schema.num_concepts, schema.num_concepts + n_angles}:
                continue
            w_collapsed = (
                collapse_linear_weights_to_concepts(w_np, schema.specs, signed=True)
                if w_np.shape[1] != schema.num_concepts and collapse_linear_weights_to_concepts is not None
                else w_np
            )
            class_names = list(ckpt.get("class_names") or meta["class_names"])
            out.append(
                {
                    "run_name": meta["run_name"],
                    "task": task,
                    "concept_set": cset,
                    "model_type": meta["model_type"],
                    "input_sr": int(meta.get("input_sr", 100)),
                    "class_names": class_names,
                    "concept_names": [s.name for s in schema.specs],
                    "concept_groups": [s.group for s in schema.specs],
                    "weights": np.round(w_collapsed.astype(np.float64), 4).tolist(),
                }
            )
        except Exception as exc:
            logger.warning("Skipping concept relations for %s: %s", p.name, exc)

    out.sort(
        key=lambda m: (
            TASK_RANK.get(m["task"], 9),
            int(m.get("input_sr", 100)),
            CONCEPT_SET_RANK.get(m["concept_set"], 9),
            MODEL_TYPE_RANK.get(m["model_type"], 9),
            m["run_name"],
        )
    )
    with _RELATIONS_LOCK:
        _RELATIONS_CACHE[cache_key] = out
    return out


def _list_available_figures(assets_dir: Path) -> List[Dict[str, str]]:
    if not assets_dir.exists():
        return []
    items: List[Dict[str, str]] = []
    for spec in PUBLICATION_FIGURES:
        if (assets_dir / spec["filename"]).exists():
            items.append({**spec, "url": f"assets/{spec['filename']}"})
    return items


def compute_best_models(
    models: List[Dict[str, Any]],
    summary: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Resolve top-performing models grouped by task (`superdiagnostic`, `subdiagnostic`, `rhythm`)."""
    present = {m["run_name"]: m for m in models}
    if not present:
        return []

    runs_by_name: Dict[str, Dict[str, Any]] = {}
    if summary and isinstance(summary.get("runs"), list):
        for r in summary["runs"]:
            rname = r.get("run_name")
            if rname in present:
                runs_by_name[rname] = r

    # Fallback when summary.json does not cover loaded runs (e.g., unit tests or pre-eval dev checkpoints)
    if not runs_by_name:
        fallback: List[Dict[str, Any]] = []
        for tgroup in TASK_NAMES:
            cands = [m for m in models if m["task"] == tgroup]
            if not cands:
                continue
            for pick in cands[:2]:
                fallback.append(
                    {
                        "id": f"{tgroup}_{pick['model_type']}",
                        "task_group": tgroup,
                        "title": f"{tgroup.title()} · {pick['model_type']}",
                        "badge": pick["model_type"],
                        "run_name": pick["run_name"],
                        "model_type": pick["model_type"],
                        "concept_set": pick["concept_set"],
                        "task": pick["task"],
                        "input_sr": int(pick.get("input_sr", 100)),
                        "metric_summary": f"{pick['concept_set']} · {pick['model_type']} ({pick.get('input_sr', 100)} Hz)",
                        "detail": "Selected from available checkpoints (no summary.json entry).",
                        "is_interpretable": pick["model_type"] in {"cbm_sequential", "cbm_independent", "cbm_joint", "cem"},
                    }
                )
        return fallback

    def _auroc(r: Dict[str, Any]) -> float:
        v = r.get("ptbxl_test", {}).get("overall", {}).get("macro_auroc")
        return float(v) if v is not None else -1.0

    def _clean_auroc(r: Dict[str, Any]) -> Optional[float]:
        v = r.get("ptbxl_test", {}).get("clean_0", {}).get("macro_auroc")
        return float(v) if v is not None else None

    def _f1(r: Dict[str, Any]) -> Optional[float]:
        v = r.get("ptbxl_test", {}).get("overall", {}).get("macro_f1")
        return float(v) if v is not None else None

    def _con_r(r: Dict[str, Any]) -> Optional[float]:
        v = r.get("ptbxl_test", {}).get("concepts", {}).get("continuous_r")
        return float(v) if v is not None else None

    def _ood_auroc(r: Dict[str, Any]) -> Optional[float]:
        v = (r.get("ood") or {}).get("macro_avg", {}).get("macro_auroc")
        return float(v) if v is not None else None

    def _make_entry(
        entry_id: str,
        tgroup: str,
        title: str,
        badge: str,
        run: Dict[str, Any],
    ) -> Dict[str, Any]:
        m = present[run["run_name"]]
        auc = _auroc(run)
        f1 = _f1(run)
        ood_auc = _ood_auroc(run)
        con_r = _con_r(run)
        c_auc = _clean_auroc(run)

        sum_parts = [f"AUROC {auc:.4f}"]
        if f1 is not None:
            sum_parts.append(f"F1 {f1:.3f}")
        if ood_auc is not None:
            sum_parts.append(f"OOD {ood_auc:.4f}")

        det_parts = [f"{m['concept_set']} · {m['model_type']} · {int(m.get('input_sr', 100))} Hz"]
        if c_auc is not None:
            det_parts.append(f"0_clean {c_auc:.4f}")
        if con_r is not None:
            det_parts.append(f"Concept r={con_r:.3f}")

        return {
            "id": entry_id,
            "task_group": tgroup,
            "title": title,
            "badge": badge,
            "run_name": m["run_name"],
            "model_type": m["model_type"],
            "concept_set": m["concept_set"],
            "task": m["task"],
            "input_sr": int(m.get("input_sr", 100)),
            "metric_summary": " · ".join(sum_parts),
            "detail": " · ".join(det_parts),
            "is_interpretable": m["model_type"] in {"cbm_sequential", "cbm_independent", "cbm_joint", "cem"},
        }

    all_runs = list(runs_by_name.values())
    out: List[Dict[str, Any]] = []

    task_titles = {
        "superdiagnostic": "Superclass (5)",
        "subdiagnostic": "Subclass (23)",
        "rhythm": "Rhythm (12)",
    }

    for tgroup in TASK_NAMES:
        t_runs = [r for r in all_runs if r.get("task") == tgroup and _auroc(r) >= 0.0]
        if not t_runs:
            continue
        picked_names: set[str] = set()

        cem_runs = [r for r in t_runs if r.get("model_type") == "cem"]
        if cem_runs:
            best_cem = max(cem_runs, key=_auroc)
            picked_names.add(best_cem["run_name"])
            out.append(_make_entry(f"{tgroup}_cem", tgroup, f"Best {task_titles[tgroup]} CEM", "Top CEM", best_cem))

        seq_runs = [r for r in t_runs if r.get("model_type") == "cbm_sequential"]
        if seq_runs:
            best_seq = max(seq_runs, key=_auroc)
            picked_names.add(best_seq["run_name"])
            out.append(
                _make_entry(
                    f"{tgroup}_cbm_sequential",
                    tgroup,
                    f"Sequential {task_titles[tgroup]} CBM",
                    "Zero Leakage",
                    best_seq,
                )
            )

        ind_runs = [r for r in t_runs if r.get("model_type") == "cbm_independent"]
        if ind_runs:
            best_ind = max(ind_runs, key=_auroc)
            picked_names.add(best_ind["run_name"])
            out.append(
                _make_entry(
                    f"{tgroup}_cbm_independent",
                    tgroup,
                    f"Independent {task_titles[tgroup]} CBM",
                    "GT Stage 2",
                    best_ind,
                )
            )

        bb_runs = [r for r in t_runs if r.get("model_type") == "blackbox"]
        if bb_runs:
            best_bb = max(bb_runs, key=_auroc)
            picked_names.add(best_bb["run_name"])
            out.append(
                _make_entry(
                    f"{tgroup}_blackbox",
                    tgroup,
                    f"{task_titles[tgroup]} Black-Box",
                    "Ceiling",
                    best_bb,
                )
            )

        # Include best OOD CEM/CBM if different from the PTB-XL winner
        ood_cands = [
            r for r in t_runs
            if r.get("model_type") in {"cem", "cbm_sequential", "cbm_independent", "cbm_joint"} and _ood_auroc(r) is not None
        ]
        if ood_cands:
            best_ood = max(ood_cands, key=lambda r: _ood_auroc(r) or -1.0)
            if best_ood["run_name"] not in picked_names:
                picked_names.add(best_ood["run_name"])
                out.append(
                    _make_entry(
                        f"{tgroup}_best_ood",
                        tgroup,
                        f"Best OOD {task_titles[tgroup]}",
                        "Top OOD",
                        best_ood,
                    )
                )

        # Include best 500 Hz interpretable run if present and distinct
        hz500_cands = [
            r for r in t_runs
            if int(r.get("input_sr", present.get(r["run_name"], {}).get("input_sr", 100))) == 500
            and r.get("model_type") in {"cem", "cbm_sequential", "cbm_independent", "cbm_joint"}
        ]
        if hz500_cands:
            best_500 = max(hz500_cands, key=_auroc)
            if best_500["run_name"] not in picked_names:
                picked_names.add(best_500["run_name"])
                out.append(
                    _make_entry(
                        f"{tgroup}_best_500hz",
                        tgroup,
                        f"Best 500 Hz {task_titles[tgroup]}",
                        "500 Hz",
                        best_500,
                    )
                )

    return out


def _resolve_model_entry(
    run_name: Optional[str],
    task: Optional[str],
    concept_set: Optional[str],
    model_type: Optional[str],
) -> Dict[str, Any]:
    models = _discover_models()
    if not models:
        raise HTTPException(status_code=503, detail=f"No trained checkpoints found in {RUNS_DIR}")

    if run_name:
        for m in models:
            if m["run_name"] == run_name:
                return m
        if "cbm_detached" in run_name:
            alias_name = run_name.replace("cbm_detached", "cbm_sequential")
            for m in models:
                if m["run_name"] == alias_name:
                    return m
        raise HTTPException(
            status_code=404,
            detail=f"Model run '{run_name}' not found. Available: {[m['run_name'] for m in models]}",
        )

    if model_type == "cbm_detached":
        model_type = "cbm_sequential"

    filtered = models
    if task:
        filtered = [m for m in filtered if m["task"] == task]
    if concept_set:
        filtered = [m for m in filtered if m["concept_set"] == concept_set]
    if model_type:
        filtered = [m for m in filtered if m["model_type"] == model_type]

    if not filtered:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No model matching task={task!r}, concept_set={concept_set!r}, "
                f"model_type={model_type!r} in {RUNS_DIR}"
            ),
        )
    return filtered[0]


def _load_fallback_normalizer(schema: ConceptSchema) -> ConceptNormalizer:
    for cand in (
        CACHE_DIR / "normalizer_91.json",
        REPO_ROOT / "data" / "cache" / "full" / "normalizer_91.json",
        REPO_ROOT / "data" / "cache" / "dev" / "normalizer_91.json",
    ):
        if cand.exists():
            return ConceptNormalizer.load(cand).slice_to_schema(schema)
    return ConceptNormalizer(schema)


def _get_loaded_model(
    run_name: Optional[str] = None,
    task: Optional[str] = None,
    concept_set: Optional[str] = None,
    model_type: Optional[str] = None,
) -> Tuple[str, ECGConditionModel, dict, Optional[ConceptNormalizer], List[str], np.ndarray]:
    meta = _resolve_model_entry(run_name, task, concept_set, model_type)
    rname = meta["run_name"]
    key = (str(RUNS_DIR), rname)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(key)
            return rname, cached[0], cached[1], cached[2], cached[3], cached[4]

        model, cfg, norm, class_names, val_thresholds = load_checkpoint_model(RUNS_DIR / rname, DEVICE)
        if model.schema is not None and norm is None:
            norm = _load_fallback_normalizer(model.schema)
        _MODEL_CACHE[key] = (model, cfg, norm, class_names, val_thresholds)
        _MODEL_CACHE.move_to_end(key)
        while len(_MODEL_CACHE) > MAX_MODEL_CACHE:
            _MODEL_CACHE.popitem(last=False)
        logger.info(
            "Loaded checkpoint '%s' (%s/%s/%s) on %s",
            rname,
            model.model_type,
            model.schema.name if model.schema is not None else "none",
            model.task,
            DEVICE,
        )
        return rname, model, cfg, norm, class_names, val_thresholds


def _extract_concept_weights(
    model: ECGConditionModel,
    det_out: Dict[str, torch.Tensor],
    c_act_np: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Return `(K, C)` per-concept linear weights or local CEM sensitivities `d(logit_c)/d(c_k)`."""
    if model.schema is None or model.model_type in {"blackbox", "multitask"}:
        return None
    if model.task_head.hidden_dim != 0:
        return None

    K = model.schema.num_concepts
    W = model.task_head.classifier.weight.detach().float().cpu().numpy()  # (C, in_dim)

    if model.model_type in {"cbm_sequential", "cbm_independent", "cbm_joint"}:
        n_angles = len(model.schema.angle_indices)
        if W.shape[1] == K:
            return W.T  # (K, C)
        if W.shape[1] == K + n_angles:
            out_lin = np.zeros((K, model.num_classes), dtype=np.float32)
            col_idx = 0
            for k, spec in enumerate(model.schema.specs):
                if spec.kind == "angle_deg":
                    ck = float(c_act_np[k]) if (c_act_np is not None and k < len(c_act_np)) else 0.0
                    out_lin[k] = W[:, col_idx] * math.cos(ck) - W[:, col_idx + 1] * math.sin(ck)
                    col_idx += 2
                else:
                    out_lin[k] = W[:, col_idx]
                    col_idx += 1
            return out_lin
        return None

    if model.model_type == "cem" and "cem_c_pos" in det_out and "cem_c_neg" in det_out and c_act_np is not None:
        assert model.cem_layer is not None
        E = model.emb_size
        C = model.num_classes
        c_pos = det_out["cem_c_pos"][0].detach().float().cpu().numpy()  # (K, E)
        c_neg = det_out["cem_c_neg"][0].detach().float().cpu().numpy()  # (K, E)
        w_cont = model.cem_layer.w_cont.detach().float().cpu().numpy()  # (K, E)
        out_w = np.zeros((K, C), dtype=np.float32)

        for k, spec in enumerate(model.schema.specs):
            is_prob = spec.kind in {"presence", "binary"}
            ck = float(c_act_np[k])
            if is_prob:
                dgate = 1.0
                de_dc = dgate * (c_pos[k] - c_neg[k])
            elif spec.kind == "angle_deg":
                de_dc = (-0.5 * math.sin(ck)) * (c_pos[k] - c_neg[k]) + math.cos(ck) * w_cont[k]
            else:
                gate = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, ck))))
                dgate = gate * (1.0 - gate)
                de_dc = dgate * (c_pos[k] - c_neg[k]) + w_cont[k]
            w_slice = W[:, k * E : (k + 1) * E]  # (C, E)
            out_w[k] = w_slice @ de_dc
        return out_w

    return None


def _dataset_task_targets(ds: _DatasetHandle, task: str, idx: int) -> Tuple[np.ndarray, np.ndarray]:
    t = task.strip().lower()
    if t == "superdiagnostic":
        return ds.y_super[idx], ds.mask_super[idx]
    if t == "subdiagnostic":
        return ds.y_sub[idx], ds.mask_sub[idx]
    if t == "rhythm":
        return ds.y_rhythm[idx], ds.mask_rhythm[idx]
    raise HTTPException(status_code=400, detail=f"Unsupported task '{task}'")


def _build_infer_payload(
    run_name: str,
    model: ECGConditionModel,
    norm: Optional[ConceptNormalizer],
    class_names: List[str],
    val_thresholds: np.ndarray,
    y_true: np.ndarray,
    t_mask: np.ndarray,
    c_gt_raw: Optional[np.ndarray],
    c_gt_mask: Optional[np.ndarray],
    c_gt_norm: Optional[np.ndarray],
    mc_out: Dict[str, torch.Tensor],
    det_out: Dict[str, torch.Tensor],
    override_c_act: Optional[np.ndarray] = None,
    override_c_raw: Optional[np.ndarray] = None,
    override_c_std: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    det_logits = det_out["task_logits"][0].detach().float().cpu().numpy()
    det_probs = torch.sigmoid(det_out["task_logits"][0].detach().float()).cpu().numpy()
    epi_std = mc_out["task_epistemic_std"][0].detach().float().cpu().numpy()
    ale_std = np.sqrt(np.clip(det_probs * (1.0 - det_probs), 0.0, None))
    tot_std = np.sqrt(np.square(epi_std) + np.square(ale_std))

    conditions_list: List[Dict[str, Any]] = []
    for c_idx, cname in enumerate(class_names):
        p = _safe_float(det_probs[c_idx])
        thr = _safe_float(val_thresholds[c_idx], 0.5)
        conditions_list.append(
            {
                "name": cname,
                "prob": round(p, 5),
                "logit": round(_safe_float(det_logits[c_idx]), 5),
                "epistemic_std": round(_safe_float(epi_std[c_idx]), 5),
                "aleatoric_std": round(_safe_float(ale_std[c_idx]), 5),
                "total_std": round(_safe_float(tot_std[c_idx]), 5),
                "threshold": round(thr, 4),
                "pred_positive": bool(p >= thr),
                "true_label": int(y_true[c_idx]),
                "target_mask": int(t_mask[c_idx]),
            }
        )

    schema = model.schema
    concepts_list: List[Dict[str, Any]] = []
    if schema is not None and norm is not None:
        if override_c_act is not None:
            c_act_np = override_c_act
        elif "concept_act" in det_out:
            c_act_np = det_out["concept_act"][0].detach().float().cpu().numpy()
        else:
            c_act_np = None

        if override_c_raw is not None:
            c_pred_raw_np = override_c_raw
        elif c_act_np is not None:
            c_pred_raw_np = norm.inverse_transform(c_act_np)
        else:
            c_pred_raw_np = None

        if override_c_std is not None:
            c_std_np = override_c_std
        elif "concept_total_std" in mc_out:
            c_std_np = mc_out["concept_total_std"][0].detach().float().cpu().numpy()
        else:
            c_std_np = None

        weights_mat = _extract_concept_weights(model, det_out, c_act_np)

        assert c_gt_raw is not None and c_gt_mask is not None and c_gt_norm is not None
        for k, spec in enumerate(schema.specs):
            w_row = (
                [round(_safe_float(weights_mat[k, c]), 5) for c in range(len(class_names))]
                if weights_mat is not None
                else None
            )
            concepts_list.append(
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "group": spec.group,
                    "unit": spec.unit,
                    "clamp_lo": float(spec.clamp_lo),
                    "clamp_hi": float(spec.clamp_hi),
                    "pred_raw": _safe_float(c_pred_raw_np[k]) if c_pred_raw_np is not None else None,
                    "pred_norm": _safe_float(c_act_np[k]) if c_act_np is not None else None,
                    "gt_raw": _safe_float(c_gt_raw[k]),
                    "gt_norm": _safe_float(c_gt_norm[k]),
                    "mask": _safe_float(c_gt_mask[k]),
                    "std_norm": _safe_float(c_std_np[k]) if c_std_np is not None else None,
                    "weights": w_row,
                }
            )

    return {
        "run_name": run_name,
        "model_type": model.model_type,
        "concept_set": schema.name if schema is not None else "none",
        "task": model.task,
        "input_sr": int(getattr(model, "input_sr", 100)),
        "num_classes": len(class_names),
        "class_names": class_names,
        "conditions": conditions_list,
        "summary_metrics": {
            "mean_epistemic_std": round(float(np.mean(epi_std)), 5),
            "mean_aleatoric_std": round(float(np.mean(ale_std)), 5),
            "mean_total_std": round(float(np.mean(tot_std)), 5),
            "n_true_positive": int(np.sum((y_true > 0) & (t_mask > 0))),
            "n_pred_positive": int(sum(1 for c in conditions_list if c["pred_positive"])),
        },
        "concepts": concepts_list,
    }


def _record_matches_condition(ds: _DatasetHandle, idx: int, cond: str, task: str) -> bool:
    c_clean = cond.strip()
    if not c_clean:
        return True
    c_upper = c_clean.upper()
    t = task.strip().lower()
    if t == "superdiagnostic" and c_upper in SUPERCLASS_NAMES:
        return c_upper in ds.super_labels[idx]
    if t == "subdiagnostic" and c_upper in SUBCLASS_NAMES:
        return c_upper in ds.sub_labels[idx]
    if t == "rhythm" and c_upper in RHYTHM_NAMES:
        return c_upper in ds.rhythm_labels[idx]

    all_lbls = ds.super_labels[idx] + ds.sub_labels[idx] + ds.rhythm_labels[idx]
    return any(lbl.upper() == c_upper for lbl in all_lbls)


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI App & Routes
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="ECG Conditions CBM Explorer", version="0.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


class InferRequest(BaseModel):
    dataset: str = "ptbxl_test"
    idx: int = 0
    run_name: Optional[str] = None
    task: Optional[str] = None
    concept_set: Optional[str] = None
    model_type: Optional[str] = None
    n_mc: int = 10


class InterveneRequest(BaseModel):
    dataset: str = "ptbxl_test"
    idx: int = 0
    run_name: Optional[str] = None
    task: Optional[str] = None
    concept_set: Optional[str] = None
    model_type: Optional[str] = None
    overrides_raw: Dict[str, Optional[float]] = Field(default_factory=dict)
    preserve_coupling: bool = True
    use_gt_all: bool = False


class CounterfactualRequest(BaseModel):
    dataset: str = "ptbxl_test"
    idx: int = 0
    run_name: Optional[str] = None
    task: Optional[str] = None
    concept_set: Optional[str] = None
    model_type: Optional[str] = None
    preset_id: Optional[str] = None
    target_condition: Optional[str] = None
    direction: str = "flip"
    max_concepts: int = 8
    minset_only: bool = False
    preserve_coupling: bool = True
    auto_refine: bool = True


@app.get("/")
def serve_index():
    if INDEX_PATH.exists():
        return FileResponse(INDEX_PATH)
    return HTMLResponse("<h1>ECG Conditions CBM Explorer</h1><p>index.html not found.</p>")


@app.get("/health")
def health():
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.health()
    datasets = _available_dataset_ids()
    models = _discover_models()
    return {
        "status": "ok",
        "mode": "live",
        "cache_dir": str(CACHE_DIR),
        "runs_dir": str(RUNS_DIR),
        "available_datasets": datasets,
        "available_models": [m["run_name"] for m in models],
    }


@app.get("/datasets")
def get_datasets():
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.get_datasets()
    ds_entries = []
    for ds_id in _available_dataset_ids():
        ds = _get_dataset(ds_id)
        ds_entries.append(
            {
                "id": ds.dataset_id,
                "short_id": ds.short_id,
                "label": ds.label,
                "n_records": ds.n_records,
                "n_clean": ds.n_clean,
                "is_ood": ds.is_ood,
            }
        )
    models = _discover_models()
    summary, _ = _load_summary_with_source()
    return {
        "datasets": ds_entries,
        "tasks": list(TASK_NAMES),
        "concept_sets": list(CONCEPT_SET_NAMES),
        "task_classes": {k: list(v) for k, v in TASK_CLASS_NAMES.items()},
        "models": models,
        "best_models": compute_best_models(models, summary),
        "counterfactual_presets": COUNTERFACTUAL_PRESETS,
    }


@app.get("/records")
def list_records(
    dataset: str = "ptbxl_test",
    task: str = "superdiagnostic",
    condition: str = "",
    superclass: str = "",
    clean_only: bool = False,
    q: str = "",
    limit: int = Query(50, ge=0, le=500),
    offset: int = Query(0, ge=0),
):
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.list_records(
            dataset=dataset,
            task=task,
            condition=condition.strip() or superclass.strip(),
            clean_only=clean_only,
            q=q,
            limit=limit,
            offset=offset,
        )
    ds = _get_dataset(dataset)
    cond_filter = condition.strip() or superclass.strip()
    q_clean = q.strip().lower()

    matched: List[int] = []
    for i in range(ds.n_records):
        if clean_only and int(ds.is_clean[i]) != 1:
            continue
        if cond_filter and not _record_matches_condition(ds, i, cond_filter, task):
            continue
        if q_clean:
            all_lbls = ds.super_labels[i] + ds.sub_labels[i] + ds.rhythm_labels[i]
            hit = (
                q_clean in ds.record_id[i].lower()
                or q_clean in ds.patient_id[i].lower()
                or q_clean == str(i)
                or any(q_clean in lbl.lower() for lbl in all_lbls)
            )
            if not hit:
                continue
        matched.append(i)

    total = len(matched)
    page = matched[offset : offset + limit] if limit > 0 else matched[offset:]
    records = [
        {
            "idx": int(i),
            "record_id": ds.record_id[i],
            "patient_id": ds.patient_id[i],
            "source_dataset": ds.source_dataset[i],
            "is_clean": int(ds.is_clean[i]),
            "severity": int(ds.severity[i]),
            "superclasses": ds.super_labels[i],
            "subclasses": ds.sub_labels[i],
            "rhythms": ds.rhythm_labels[i],
        }
        for i in page
    ]
    return {"total": total, "records": records}


@app.get("/records/{dataset}/{idx}")
def get_record(dataset: str, idx: int):
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.get_record(dataset, idx)
    ds, sig, c_raw_91, c_mask_91 = _load_record_arrays(dataset, idx)
    return {
        "dataset": ds.dataset_id,
        "short_id": ds.short_id,
        "idx": int(idx),
        "record_id": ds.record_id[idx],
        "patient_id": ds.patient_id[idx],
        "source_dataset": ds.source_dataset[idx],
        "fs": 100,
        "leads": list(CANONICAL_LEADS),
        "signal": np.round(sig.astype(np.float64), 5).tolist(),
        "is_clean": int(ds.is_clean[idx]),
        "severity": int(ds.severity[idx]),
        "superclasses": ds.super_labels[idx],
        "subclasses": ds.sub_labels[idx],
        "rhythms": ds.rhythm_labels[idx],
        "labels": {
            "superdiagnostic": ds.super_labels[idx],
            "subdiagnostic": ds.sub_labels[idx],
            "rhythm": ds.rhythm_labels[idx],
        },
        "target_masks": {
            "superdiagnostic": ds.mask_super[idx].astype(int).tolist(),
            "subdiagnostic": ds.mask_sub[idx].astype(int).tolist(),
            "rhythm": ds.mask_rhythm[idx].astype(int).tolist(),
        },
        "concepts_raw": {name: _safe_float(c_raw_91[k]) for k, name in enumerate(CANONICAL_NAMES)},
        "concept_mask": {name: _safe_float(c_mask_91[k]) for k, name in enumerate(CANONICAL_NAMES)},
    }


@app.get("/records/{idx}")
def get_record_default(idx: int):
    return get_record("ptbxl_test", idx)


@app.post("/infer")
@_torch_no_grad()
def infer(req: InferRequest):
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.infer(
            dataset=req.dataset,
            idx=req.idx,
            run_name=req.run_name,
            task=req.task,
            concept_set=req.concept_set,
            model_type=req.model_type,
        )
    rname, model, _cfg, norm, class_names, val_thresholds = _get_loaded_model(
        req.run_name, req.task, req.concept_set, req.model_type
    )
    ds, sig, c_raw_91, c_mask_91 = _load_record_arrays(req.dataset, req.idx)
    y_true, t_mask = _dataset_task_targets(ds, model.task, req.idx)
    schema = model.schema

    c_gt_raw = c_gt_mask = c_gt_norm = None
    if schema is not None and norm is not None:
        c_gt_raw = np.nan_to_num(schema.slice_canonical(c_raw_91), nan=0.0)
        c_gt_mask = schema.slice_canonical(c_mask_91)
        c_gt_norm = norm.transform(c_gt_raw, c_gt_mask)

    sig_in = _load_signal_for_model(ds.dataset_id, req.idx, sig, getattr(model, "input_sr", 100))
    x = torch.from_numpy(sig_in).unsqueeze(0).to(DEVICE)
    model.eval()
    det_out = model(x, mc_dropout=False)
    mc_out = model.predict_with_mc_uncertainty(x, n_mc=max(1, int(req.n_mc)))

    return _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        class_names=class_names,
        val_thresholds=val_thresholds,
        y_true=y_true,
        t_mask=t_mask,
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=mc_out,
        det_out=det_out,
    )


def _compute_forward_intervention_mask(
    schema: ConceptSchema,
    base_raw: np.ndarray,
    base_mask: np.ndarray,
    applied_raw: np.ndarray,
    applied_mask: np.ndarray,
    clean_overrides: Dict[str, float],
    preserve_coupling: bool,
    use_gt_all: bool,
) -> np.ndarray:
    K = schema.num_concepts
    coupled_ablated = np.zeros(K, dtype=bool)
    if preserve_coupling:
        for pres_name, deps in _WAVE_DEPENDENTS.items():
            if pres_name in clean_overrides and pres_name in schema.names:
                p_idx = schema.index(pres_name)
                if applied_raw[p_idx] < 0.5:
                    for dep in deps:
                        if dep in schema.names and dep not in clean_overrides:
                            coupled_ablated[schema.index(dep)] = True

    if use_gt_all:
        return np.where((applied_mask > 0.5) | coupled_ablated, 1.0, 0.0).astype(np.float32)

    overridden = np.array([name in clean_overrides for name in schema.names], dtype=bool)
    changed_val = np.abs(applied_raw - base_raw) > 1e-6
    changed_msk = np.abs(applied_mask - base_mask) > 0.5
    return np.where(overridden | coupled_ablated | changed_val | changed_msk, 1.0, 0.0).astype(np.float32)


@app.post("/intervene")
@_torch_no_grad()
def intervene(req: InterveneRequest):
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.intervene(
            dataset=req.dataset,
            idx=req.idx,
            overrides_raw=req.overrides_raw,
            run_name=req.run_name,
            task=req.task,
            concept_set=req.concept_set,
            model_type=req.model_type,
            preserve_coupling=req.preserve_coupling,
            use_gt_all=req.use_gt_all,
        )
    for k in req.overrides_raw:
        if k not in CANONICAL_NAME_SET:
            raise HTTPException(status_code=400, detail=f"Unknown concept name '{k}'")

    rname, model, _cfg, norm, class_names, val_thresholds = _get_loaded_model(
        req.run_name, req.task, req.concept_set, req.model_type
    )
    ds, sig, c_raw_91, c_mask_91 = _load_record_arrays(req.dataset, req.idx)
    y_true, t_mask = _dataset_task_targets(ds, model.task, req.idx)
    schema = model.schema

    c_gt_raw = c_gt_mask = c_gt_norm = None
    if schema is not None and norm is not None:
        c_gt_raw = np.nan_to_num(schema.slice_canonical(c_raw_91), nan=0.0)
        c_gt_mask = schema.slice_canonical(c_mask_91)
        c_gt_norm = norm.transform(c_gt_raw, c_gt_mask)

    sig_in = _load_signal_for_model(ds.dataset_id, req.idx, sig, getattr(model, "input_sr", 100))
    x = torch.from_numpy(sig_in).unsqueeze(0).to(DEVICE)
    model.eval()
    base_det = model(x, mc_dropout=False)
    base_mc = model.predict_with_mc_uncertainty(x, n_mc=1)
    baseline = _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        class_names=class_names,
        val_thresholds=val_thresholds,
        y_true=y_true,
        t_mask=t_mask,
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=base_mc,
        det_out=base_det,
    )

    # Non-bottleneck models (blackbox, multitask) do not accept concept interventions
    if schema is None or norm is None or model.model_type in {"blackbox", "multitask"}:
        zero_delta = {cname: 0.0 for cname in class_names}
        return {
            "baseline": baseline,
            "intervened": baseline,
            "delta": {
                "probs": zero_delta,
                "max_abs_delta": 0.0,
            },
            "applied_raw": (
                {s.name: _safe_float(c_gt_raw[k]) for k, s in enumerate(schema.specs)}
                if (model.model_type == "multitask" and schema is not None and c_gt_raw is not None)
                else {}
            ),
            "applied_mask": (
                {s.name: _safe_float(c_gt_mask[k]) for k, s in enumerate(schema.specs)}
                if (model.model_type == "multitask" and schema is not None and c_gt_mask is not None)
                else {}
            ),
        }

    assert c_gt_raw is not None and c_gt_mask is not None
    clean_overrides = {
        k: float(v)
        for k, v in req.overrides_raw.items()
        if v is not None and k in schema.names
    }

    c_act_base = base_det["concept_act"][0].detach().float().cpu().numpy()
    if req.use_gt_all:
        base_raw = c_gt_raw.copy()
        base_mask = c_gt_mask.copy()
    else:
        base_raw = norm.inverse_transform(c_act_base)
        base_mask = np.ones(schema.num_concepts, dtype=np.float32)

    applied_raw, applied_mask = apply_intervention(
        base_raw,
        base_mask,
        clean_overrides,
        schema,
        preserve_coupling=req.preserve_coupling,
    )
    int_norm = norm.transform(applied_raw, applied_mask)
    fwd_mask = _compute_forward_intervention_mask(
        schema=schema,
        base_raw=base_raw,
        base_mask=base_mask,
        applied_raw=applied_raw,
        applied_mask=applied_mask,
        clean_overrides=clean_overrides,
        preserve_coupling=req.preserve_coupling,
        use_gt_all=req.use_gt_all,
    )

    int_t = torch.from_numpy(int_norm).unsqueeze(0).to(DEVICE)
    msk_t = torch.from_numpy(fwd_mask).unsqueeze(0).to(DEVICE)
    int_det = model(x, concept_override=int_t, concept_override_mask=msk_t, mc_dropout=False)
    int_mc = model.predict_with_mc_uncertainty(
        x,
        n_mc=1,
        concept_override=int_t,
        concept_override_mask=msk_t,
    )

    c_used_np = int_det["concept_used"][0].detach().float().cpu().numpy()
    base_std_np = base_mc["concept_total_std"][0].detach().float().cpu().numpy()
    int_std_np = np.where(fwd_mask > 0.5, 0.0, base_std_np).astype(np.float32)
    int_raw_display = np.where(fwd_mask > 0.5, applied_raw, norm.inverse_transform(c_used_np)).astype(np.float32)

    intervened = _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        class_names=class_names,
        val_thresholds=val_thresholds,
        y_true=y_true,
        t_mask=t_mask,
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=int_mc,
        det_out=int_det,
        override_c_act=c_used_np,
        override_c_raw=int_raw_display,
        override_c_std=int_std_np,
    )

    prob_deltas = {
        cname: round(
            float(intervened["conditions"][c_idx]["prob"] - baseline["conditions"][c_idx]["prob"]),
            5,
        )
        for c_idx, cname in enumerate(class_names)
    }
    max_abs = max((abs(v) for v in prob_deltas.values()), default=0.0)

    return {
        "baseline": baseline,
        "intervened": intervened,
        "delta": {
            "probs": prob_deltas,
            "max_abs_delta": round(float(max_abs), 5),
        },
        "applied_raw": {spec.name: _safe_float(applied_raw[k]) for k, spec in enumerate(schema.specs)},
        "applied_mask": {spec.name: _safe_float(applied_mask[k]) for k, spec in enumerate(schema.specs)},
    }


@app.get("/counterfactuals")
def list_counterfactuals():
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.list_counterfactuals()
    return {"presets": COUNTERFACTUAL_PRESETS}


def _cem_embedding_k(
    c_pos_k: np.ndarray,
    c_neg_k: np.ndarray,
    w_cont_k: np.ndarray,
    kind: str,
    val_norm: float,
) -> np.ndarray:
    if kind in {"presence", "binary"}:
        return val_norm * c_pos_k + (1.0 - val_norm) * c_neg_k
    if kind == "angle_deg":
        theta = float(val_norm)
        g = 0.5 * (1.0 + math.cos(theta))
        return g * c_pos_k + (1.0 - g) * c_neg_k + math.sin(theta) * w_cont_k
    g = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(val_norm)))))
    return g * c_pos_k + (1.0 - g) * c_neg_k + float(val_norm) * w_cont_k


@app.post("/counterfactual")
@_torch_no_grad()
def run_counterfactual(req: CounterfactualRequest):
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.run_counterfactual(
            dataset=req.dataset,
            idx=req.idx,
            run_name=req.run_name,
            task=req.task,
            concept_set=req.concept_set,
            model_type=req.model_type,
            preset_id=req.preset_id,
            target_condition=req.target_condition,
            direction=req.direction,
            max_concepts=req.max_concepts,
            minset_only=req.minset_only,
            preserve_coupling=req.preserve_coupling,
            auto_refine=req.auto_refine,
        )
    direction_in = req.direction.strip().lower()
    if direction_in not in {"flip", "increase", "decrease"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported direction '{req.direction}'. Expected 'flip', 'increase', or 'decrease'.",
        )

    rname, model, _cfg, norm, class_names, val_thresholds = _get_loaded_model(
        req.run_name, req.task, req.concept_set, req.model_type
    )
    ds, sig, c_raw_91, c_mask_91 = _load_record_arrays(req.dataset, req.idx)
    y_true, t_mask = _dataset_task_targets(ds, model.task, req.idx)
    schema = model.schema

    c_gt_raw = c_gt_mask = c_gt_norm = None
    if schema is not None and norm is not None:
        c_gt_raw = np.nan_to_num(schema.slice_canonical(c_raw_91), nan=0.0)
        c_gt_mask = schema.slice_canonical(c_mask_91)
        c_gt_norm = norm.transform(c_gt_raw, c_gt_mask)

    sig_in = _load_signal_for_model(ds.dataset_id, req.idx, sig, getattr(model, "input_sr", 100))
    x = torch.from_numpy(sig_in).unsqueeze(0).to(DEVICE)
    model.eval()
    base_det = model(x, mc_dropout=False)
    base_mc = model.predict_with_mc_uncertainty(x, n_mc=1)
    baseline = _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        class_names=class_names,
        val_thresholds=val_thresholds,
        y_true=y_true,
        t_mask=t_mask,
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=base_mc,
        det_out=base_det,
    )

    if schema is None or norm is None or model.model_type in {"blackbox", "multitask"}:
        zero_delta = {cname: 0.0 for cname in class_names}
        return {
            "supported": False,
            "reason": f"Model type '{model.model_type}' has no intervenable concept bottleneck.",
            "preset_id": req.preset_id,
            "preset_label": None,
            "target_condition": req.target_condition or class_names[0],
            "direction": direction_in,
            "threshold": 0.5,
            "prob_before": baseline["conditions"][0]["prob"],
            "prob_after": baseline["conditions"][0]["prob"],
            "flipped": False,
            "reached_goal": False,
            "minset_only": bool(req.minset_only),
            "overrides_raw": {},
            "steered_concepts": [],
            "baseline": baseline,
            "intervened": baseline,
            "delta": {"probs": zero_delta, "max_abs_delta": 0.0},
            "applied_raw": {},
            "applied_mask": {},
        }

    presets_for_task = COUNTERFACTUAL_PRESETS.get(model.task, [])
    preset: Optional[Dict[str, Any]] = None
    if req.preset_id:
        preset = next((p for p in presets_for_task if p["id"] == req.preset_id), None)
        if preset is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown preset_id '{req.preset_id}' for task '{model.task}'.",
            )

    target_cond = (
        preset["target_condition"]
        if preset is not None
        else req.target_condition
    )
    if not target_cond or target_cond not in class_names:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid target_condition '{target_cond}' for task '{model.task}'. Available: {class_names}",
        )

    ci = class_names.index(target_cond)
    thr = float(val_thresholds[ci])
    prob_before = float(baseline["conditions"][ci]["prob"])
    if direction_in == "flip" and preset is None:
        eff_dir = "decrease" if prob_before >= thr else "increase"
    elif direction_in == "flip" and req.preset_id:
        eff_dir = str(preset.get("direction", "increase"))
    else:
        eff_dir = direction_in
    sign = 1.0 if eff_dir == "increase" else -1.0
    goal = max(thr + 0.14, 0.70) if sign > 0 else min(thr - 0.14, 0.20)

    allowed_names: Optional[set[str]] = (
        _get_minset_names_for_run(model.task, schema.name) if req.minset_only else None
    )

    assert c_gt_raw is not None and c_gt_mask is not None
    c_act_base = base_det["concept_act"][0].detach().float().cpu().numpy()
    base_raw = norm.inverse_transform(c_act_base)
    base_mask = np.ones(schema.num_concepts, dtype=np.float32)

    overrides: Dict[str, float] = {}
    source_map: Dict[str, str] = {}

    if preset is not None:
        for cname, raw_val in preset.get("clinical_overrides", {}).items():
            if cname in schema.names and (allowed_names is None or cname in allowed_names):
                idx_c = schema.index(cname)
                spec = schema.specs[idx_c]
                val = (
                    ((float(raw_val) + 180.0) % 360.0) - 180.0
                    if spec.kind == "angle_deg"
                    else float(np.clip(raw_val, spec.clamp_lo, spec.clamp_hi))
                )
                overrides[cname] = val
                source_map[cname] = "clinical_seed"

    def _eval_overrides(ov_dict: Dict[str, float]) -> Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        app_raw, app_mask = apply_intervention(
            base_raw, base_mask, ov_dict, schema, preserve_coupling=req.preserve_coupling
        )
        int_norm = norm.transform(app_raw, app_mask)
        fwd_mask = _compute_forward_intervention_mask(
            schema=schema,
            base_raw=base_raw,
            base_mask=base_mask,
            applied_raw=app_raw,
            applied_mask=app_mask,
            clean_overrides=ov_dict,
            preserve_coupling=req.preserve_coupling,
            use_gt_all=False,
        )
        int_t = torch.from_numpy(int_norm).unsqueeze(0).to(DEVICE)
        msk_t = torch.from_numpy(fwd_mask).unsqueeze(0).to(DEVICE)
        det_out = model(x, concept_override=int_t, concept_override_mask=msk_t, mc_dropout=False)
        return det_out, app_raw, app_mask, fwd_mask, int_norm

    if overrides:
        cur_det, cur_app_raw, cur_app_mask, cur_fwd_mask, _ = _eval_overrides(overrides)
        cur_c = cur_det["concept_used"][0].detach().float().cpu().numpy()
        cur_p = float(torch.sigmoid(cur_det["task_logits"][0, ci].float()).item())
    else:
        cur_det = base_det
        cur_app_raw = base_raw.copy()
        cur_app_mask = base_mask.copy()
        cur_fwd_mask = np.zeros(schema.num_concepts, dtype=np.float32)
        cur_c = c_act_base.copy()
        cur_p = prob_before

    if req.auto_refine and not ((sign > 0 and cur_p >= goal) or (sign < 0 and cur_p <= goal)):
        W_np = model.task_head.classifier.weight.detach().float().cpu().numpy()
        is_cem = model.model_type == "cem" and "cem_c_pos" in base_det and "cem_c_neg" in base_det
        if is_cem:
            assert model.cem_layer is not None
            E = model.emb_size
            c_pos = base_det["cem_c_pos"][0].detach().float().cpu().numpy()
            c_neg = base_det["cem_c_neg"][0].detach().float().cpu().numpy()
            w_cont = model.cem_layer.w_cont.detach().float().cpu().numpy()
            z_mag = 3.2
        else:
            E = 1
            c_pos = c_neg = w_cont = None
            z_mag = 3.0

        max_steps = max(1, min(24, int(req.max_concepts)))
        probe_mask = np.ones(schema.num_concepts, dtype=np.float32)
        n_angles = len(schema.angle_indices)
        has_lin_angles = (not is_cem) and n_angles > 0 and W_np.shape[1] == (schema.num_concepts + n_angles)
        lin_col_of_k: List[int] = []
        col_cursor = 0
        for s in schema.specs:
            lin_col_of_k.append(col_cursor)
            col_cursor += 2 if (has_lin_angles and s.kind == "angle_deg") else 1

        for _step in range(max_steps):
            if (sign > 0 and cur_p >= goal) or (sign < 0 and cur_p <= goal):
                break
            best_gain = 1e-4
            best_name: Optional[str] = None
            best_raw: Optional[float] = None

            for k, spec in enumerate(schema.specs):
                if spec.name in overrides:
                    continue
                if allowed_names is not None and spec.name not in allowed_names:
                    continue

                if spec.kind in {"presence", "binary"}:
                    cands = [(0.0, 0.0), (1.0, 1.0)]
                elif spec.kind == "angle_deg":
                    cands = [(-135.0, -135.0 * math.pi / 180.0), (0.0, 0.0), (135.0, 135.0 * math.pi / 180.0)]
                else:
                    mu_k = float(norm.mean_[k])
                    sd_k = max(float(norm.std_[k]), 1e-6)
                    lo_r = float(np.clip(mu_k - z_mag * sd_k, spec.clamp_lo, spec.clamp_hi))
                    hi_r = float(np.clip(mu_k + z_mag * sd_k, spec.clamp_lo, spec.clamp_hi))
                    probe_vals = np.zeros(schema.num_concepts, dtype=np.float32)
                    probe_vals[k] = lo_r
                    lo_n = float(norm.transform(probe_vals, probe_mask)[k])
                    probe_vals[k] = hi_r
                    hi_n = float(norm.transform(probe_vals, probe_mask)[k])
                    cands = [(lo_r, lo_n), (hi_r, hi_n)]

                cur_ck = float(cur_c[k])
                if is_cem and c_pos is not None and c_neg is not None and w_cont is not None:
                    w_slice = W_np[ci, k * E : (k + 1) * E]
                    e_cur = _cem_embedding_k(c_pos[k], c_neg[k], w_cont[k], spec.kind, cur_ck)
                    for cand_r, cand_n in cands:
                        e_cand = _cem_embedding_k(c_pos[k], c_neg[k], w_cont[k], spec.kind, cand_n)
                        gain = sign * float(w_slice @ (e_cand - e_cur))
                        if gain > best_gain:
                            best_gain = gain
                            best_name = spec.name
                            best_raw = cand_r
                elif has_lin_angles and spec.kind == "angle_deg":
                    col_k = lin_col_of_k[k]
                    w_sin = float(W_np[ci, col_k])
                    w_cos = float(W_np[ci, col_k + 1])
                    cur_s, cur_co = math.sin(cur_ck), math.cos(cur_ck)
                    for cand_r, cand_n in cands:
                        gain = sign * (w_sin * (math.sin(cand_n) - cur_s) + w_cos * (math.cos(cand_n) - cur_co))
                        if gain > best_gain:
                            best_gain = gain
                            best_name = spec.name
                            best_raw = cand_r
                else:
                    col_k = lin_col_of_k[k]
                    w_k = float(W_np[ci, col_k]) if col_k < W_np.shape[1] else 0.0
                    for cand_r, cand_n in cands:
                        gain = sign * w_k * (cand_n - cur_ck)
                        if gain > best_gain:
                            best_gain = gain
                            best_name = spec.name
                            best_raw = cand_r

            if best_name is None or best_raw is None:
                break
            overrides[best_name] = float(best_raw)
            source_map[best_name] = "auto_steer"
            cur_det, cur_app_raw, cur_app_mask, cur_fwd_mask, _ = _eval_overrides(overrides)
            cur_c = cur_det["concept_used"][0].detach().float().cpu().numpy()
            cur_p = float(torch.sigmoid(cur_det["task_logits"][0, ci].float()).item())

    if overrides:
        int_norm_final = norm.transform(cur_app_raw, cur_app_mask)
        int_t_final = torch.from_numpy(int_norm_final).unsqueeze(0).to(DEVICE)
        msk_t_final = torch.from_numpy(cur_fwd_mask).unsqueeze(0).to(DEVICE)
        int_mc = model.predict_with_mc_uncertainty(
            x, n_mc=1, concept_override=int_t_final, concept_override_mask=msk_t_final
        )
        base_std_np = base_mc["concept_total_std"][0].detach().float().cpu().numpy()
        int_std_np = np.where(cur_fwd_mask > 0.5, 0.0, base_std_np).astype(np.float32)
        int_raw_display = np.where(cur_fwd_mask > 0.5, cur_app_raw, norm.inverse_transform(cur_c)).astype(np.float32)
        intervened = _build_infer_payload(
            run_name=rname,
            model=model,
            norm=norm,
            class_names=class_names,
            val_thresholds=val_thresholds,
            y_true=y_true,
            t_mask=t_mask,
            c_gt_raw=c_gt_raw,
            c_gt_mask=c_gt_mask,
            c_gt_norm=c_gt_norm,
            mc_out=int_mc,
            det_out=cur_det,
            override_c_act=cur_c,
            override_c_raw=int_raw_display,
            override_c_std=int_std_np,
        )
    else:
        intervened = baseline

    prob_after = float(intervened["conditions"][ci]["prob"])
    prob_deltas = {
        cname: round(
            float(intervened["conditions"][c_idx]["prob"] - baseline["conditions"][c_idx]["prob"]),
            5,
        )
        for c_idx, cname in enumerate(class_names)
    }
    max_abs = max((abs(v) for v in prob_deltas.values()), default=0.0)
    flipped = (prob_before >= thr) != (prob_after >= thr)
    reached_goal = (sign > 0 and prob_after >= goal) or (sign < 0 and prob_after <= goal)

    steered_concepts: List[Dict[str, Any]] = []
    rounded_overrides: Dict[str, float] = {}
    for cname, to_val in overrides.items():
        idx_c = schema.index(cname)
        spec = schema.specs[idx_c]
        r_val = round(float(to_val), 4)
        rounded_overrides[cname] = r_val
        from_val = float(base_raw[idx_c])
        steered_concepts.append(
            {
                "name": cname,
                "unit": spec.unit,
                "group": spec.group,
                "from_raw": round(from_val, 4),
                "to_raw": r_val,
                "delta_raw": round(r_val - from_val, 4),
                "source": source_map.get(cname, "auto_steer"),
            }
        )

    return {
        "supported": True,
        "preset_id": preset["id"] if preset is not None else None,
        "preset_label": preset["label"] if preset is not None else None,
        "target_condition": target_cond,
        "direction": eff_dir,
        "threshold": round(thr, 4),
        "prob_before": round(prob_before, 5),
        "prob_after": round(prob_after, 5),
        "flipped": bool(flipped),
        "reached_goal": bool(reached_goal),
        "minset_only": bool(req.minset_only),
        "overrides_raw": rounded_overrides,
        "steered_concepts": steered_concepts,
        "baseline": baseline,
        "intervened": intervened,
        "delta": {
            "probs": prob_deltas,
            "max_abs_delta": round(float(max_abs), 5),
        },
        "applied_raw": {spec.name: _safe_float(cur_app_raw[k]) for k, spec in enumerate(schema.specs)},
        "applied_mask": {spec.name: _safe_float(cur_app_mask[k]) for k, spec in enumerate(schema.specs)},
    }


@app.get("/pruning")
def pruning():
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.get_pruning()
    concept_pruning, pruning_source = _load_pruning_with_source()
    return {
        "concept_pruning": concept_pruning,
        "source": pruning_source,
    }


@app.get("/benchmarks")
def benchmarks():
    if _PRECALC_BACKEND is not None:
        return _PRECALC_BACKEND.get_benchmarks()
    summary, summary_source = _load_summary_with_source()
    concept_pruning, pruning_source = _load_pruning_with_source()
    concept_task_relationships, relationships_source = _load_relationships_with_source()
    zenodo_audit = _read_json_if_exists(
        REPO_ROOT / "runs" / "validation" / "zenodo_extractor_audit" / "summary.json"
    )
    return {
        "summary": summary,
        "summary_source": summary_source,
        "zenodo_audit": zenodo_audit,
        "concept_pruning": concept_pruning,
        "pruning_source": pruning_source,
        "sota_baselines": SOTA_BASELINES,
        "concept_relations": extract_concept_relations(RUNS_DIR),
        "concept_task_relationships": concept_task_relationships,
        "relationships_source": relationships_source,
        "figures": _list_available_figures(ASSETS_DIR),
    }
