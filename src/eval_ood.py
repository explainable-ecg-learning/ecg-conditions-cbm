"""Zero-shot OOD external evaluation across Georgia, Chapman-Shaoxing, and CODE-15%.

Evaluates mapped condition performance using per-cohort ``target_mask``, 500 Hz signal-concept
fidelity (``r``, MAE, F1), and ground-truth signal-concept interventions.

Usage:
    .venv/bin/python -m src.eval_ood --run-dir runs/dev/superdiagnostic_clinical_12lead_cbm_sequential --cache-dir data/cache/dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml

from src.concepts.schema import ConceptNormalizer
from src.data.datasets import ECGConditionDataset, create_dataloader
from src.evaluate import (
    _collect_predictions,
    _load_canonical_normalizer,
    _point_multilabel_metrics,
    _predict_probs_from_concepts_batched,
    compute_concept_metrics,
    compute_multilabel_metrics,
    load_checkpoint_model,
)


def evaluate_ood_cohort_arrays(
    model_type: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_mask: np.ndarray,
    class_names: Sequence[str],
    thresholds: np.ndarray,
    n_boot: int = 100,
) -> Dict[str, object]:
    """Compute masked zero-shot condition metrics for one OOD cohort."""
    return compute_multilabel_metrics(
        y_true=y_true,
        y_prob=y_prob,
        class_names=class_names,
        thresholds=thresholds,
        target_mask=target_mask,
        n_boot=n_boot,
    )


@torch.no_grad()
def evaluate_ood(
    run_dir: Path,
    cache_dir: Path,
    cohorts: Sequence[str] = ("georgia_ecg", "chapman_shaoxing", "code15"),
    batch_size: int = 256,
    n_boot: int = 100,
    device: Optional[torch.device] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run zero-shot OOD evaluation across external cohorts using ``target_mask``."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, norm, class_names, val_thresholds = load_checkpoint_model(run_dir, dev)
    norm_canon = _load_canonical_normalizer(cache_dir)
    cset_name = model.schema.name if model.schema is not None else str(cfg["concepts"]["concept_set"])

    cohort_results: Dict[str, Dict[str, object]] = {}
    macro_aurocs, macro_auprcs, macro_f1s, c_rs = [], [], [], []
    total_n = 0

    for cohort in cohorts:
        h5_path = cache_dir / f"ood_{cohort}.h5"
        if not h5_path.exists():
            continue

        ds = ECGConditionDataset(
            h5_path,
            task=model.task,
            concept_set=cset_name,
            normalizer=norm_canon,
            augment=False,
        )
        loader = create_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        preds = _collect_predictions(model, loader, dev, n_mc=1)

        n_rec = int(len(ds))
        total_n += n_rec
        t_mask = preds["target_mask"]
        mapped_classes = [
            cname for c_idx, cname in enumerate(class_names) if int((t_mask[:, c_idx] > 0.5).sum()) > 0
        ]

        entry: Dict[str, object] = {
            "n_records": n_rec,
            "mapped_classes": mapped_classes,
            "n_mapped_classes": len(mapped_classes),
        }

        if mapped_classes:
            cond_metrics = evaluate_ood_cohort_arrays(
                model_type=model.model_type,
                y_true=preds["y_true"],
                y_prob=preds["task_probs"],
                target_mask=t_mask,
                class_names=class_names,
                thresholds=val_thresholds,
                n_boot=n_boot,
            )
            entry["conditions"] = cond_metrics
            if cond_metrics.get("macro_auroc") is not None:
                macro_aurocs.append(float(cond_metrics["macro_auroc"]))  # type: ignore[arg-type]
            if cond_metrics.get("macro_auprc") is not None:
                macro_auprcs.append(float(cond_metrics["macro_auprc"]))  # type: ignore[arg-type]
            if cond_metrics.get("macro_f1") is not None:
                macro_f1s.append(float(cond_metrics["macro_f1"]))        # type: ignore[arg-type]

        if "c_act" in preds and model.schema is not None:
            eval_norm = norm if norm is not None else norm_canon.slice_to_schema(model.schema)
            c_res = compute_concept_metrics(
                model.schema, eval_norm, preds["c_act"], preds["c_gt_norm"], preds["c_gt_raw"], preds["c_mask"]
            )
            entry["concepts"] = {k: v for k, v in c_res.items() if k != "per_concept"}
            if c_res.get("continuous_r") is not None:
                c_rs.append(float(c_res["continuous_r"]))  # type: ignore[arg-type]

        # GT 500 Hz signal-concept intervention for bottleneck models (respecting concept_mask)
        if model.model_type in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"} and "c_act" in preds and mapped_classes:
            c_used_gt = np.where(preds["c_mask"] > 0.5, preds["c_gt_norm"], preds["c_act"])
            probs_gt = _predict_probs_from_concepts_batched(
                model,
                c_used_gt,
                preds.get("cem_c_pos"),
                preds.get("cem_c_neg"),
                dev,
                batch_size=batch_size,
            )
            pt_gt = _point_multilabel_metrics(preds["y_true"], probs_gt, val_thresholds, t_mask)
            base_auc = entry.get("conditions", {}).get("macro_auroc")  # type: ignore[union-attr]
            gt_auc = pt_gt.get("macro_auroc")
            entry["gt_signal_concept_intervention"] = {
                "macro_auroc_gt_concepts": round(float(gt_auc), 4) if gt_auc is not None else None,
                "macro_auroc_delta": (
                    round(float(gt_auc) - float(base_auc), 4)
                    if (gt_auc is not None and base_auc is not None)
                    else None
                ),
                "micro_auroc_gt_concepts": (
                    round(float(pt_gt["micro_auroc"]), 4) if pt_gt.get("micro_auroc") is not None else None  # type: ignore[arg-type]
                ),
                "macro_f1_gt_concepts": (
                    round(float(pt_gt["macro_f1"]), 4) if pt_gt.get("macro_f1") is not None else None        # type: ignore[arg-type]
                ),
                "observed_concept_fraction": round(float(np.mean(preds["c_mask"] > 0.5)), 4),
            }

        cohort_results[cohort] = entry

    summary: Dict[str, object] = {
        "run_dir": str(run_dir),
        "model_type": model.model_type,
        "concept_set": cset_name,
        "task": model.task,
        "input_sr": int(model.input_sr),
        "num_classes": len(class_names),
        "class_names": class_names,
        "total_ood_records": total_n,
        "cohorts": cohort_results,
        "macro_avg": {
            "macro_auroc": round(float(np.mean(macro_aurocs)), 4) if macro_aurocs else None,
            "macro_auprc": round(float(np.mean(macro_auprcs)), 4) if macro_auprcs else None,
            "macro_f1": round(float(np.mean(macro_f1s)), 4) if macro_f1s else None,
            "concept_continuous_r": round(float(np.mean(c_rs)), 4) if c_rs else None,
        },
    }

    target_out = out_path or (run_dir / "eval_ood.json")
    target_out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot OOD evaluation on Georgia, Chapman-Shaoxing, and CODE-15%.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--cohorts", nargs="+", default=["georgia_ecg", "chapman_shaoxing", "code15"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    cache_dir = args.cache_dir or Path(cfg["data"]["cache_dir"])
    res = evaluate_ood(
        run_dir=args.run_dir,
        cache_dir=cache_dir,
        cohorts=args.cohorts,
        batch_size=args.batch_size,
        n_boot=args.n_boot,
        out_path=args.out,
    )
    print(f"OOD evaluated {res['total_ood_records']} records -> macro_avg={res['macro_avg']}")


if __name__ == "__main__":
    main()
