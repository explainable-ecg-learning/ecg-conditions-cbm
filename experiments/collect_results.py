"""Aggregate PTB-XL Fold-10 and Zero-Shot OOD evaluation JSONs into summary.{json,md}.

Usage:
    .venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def _fmt_metric(val: object, digits: int = 4) -> str:
    if isinstance(val, (int, float)):
        return f"{float(val):.{digits}f}"
    return "—"


def collect_results(runs_dir: Path, out_dir: Path) -> Dict[str, object]:
    """Collect ``eval_ptbxl_test.json`` and ``eval_ood.json`` across runs into summary.{json,md}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []

    if runs_dir.exists():
        for rdir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            ptb_path = rdir / "eval_ptbxl_test.json"
            if not ptb_path.exists():
                continue
            ptb = json.loads(ptb_path.read_text())
            ood_path = rdir / "eval_ood.json"
            ood = json.loads(ood_path.read_text()) if ood_path.exists() else None
            records.append(
                {
                    "run_name": rdir.name,
                    "task": ptb.get("task"),
                    "concept_set": ptb.get("concept_set"),
                    "model_type": ptb.get("model_type"),
                    "input_sr": int(ptb.get("input_sr") or (500 if rdir.name.endswith("_500hz") else 100)),
                    "num_classes": ptb.get("num_classes"),
                    "class_names": ptb.get("class_names"),
                    "ptbxl_test": ptb,
                    "ood": ood,
                }
            )

    summary = {"runs_dir": str(runs_dir), "n_runs": len(records), "runs": records}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"# ECG-Conditions-CBM Benchmark Summary (`n = {len(records)}` runs from `{runs_dir}`)",
        "",
        "## 1. PTB-XL Fold 10 (`test`, `sev <= 2` and `0_clean`)",
        "",
        "| Run | Task | Concept Set | Model | Macro AUROC ↑ | Micro AUROC ↑ | Macro AUPRC ↑ | Macro F1 ↑ | ECE ↓ | Brier ↓ | 0_clean Macro AUROC ↑ | Concept r ↑ | Excess Δ AUROC | OIS Excess ↓ |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for rec in records:
        p = rec["ptbxl_test"]
        ov = p.get("overall", {})
        cl = p.get("clean_0", {})
        con = p.get("concepts", {})
        exc = p.get("excess_leakage", {})
        ois = p.get("concept_ois", {})
        lines.append(
            f"| `{rec['run_name']}` | `{rec['task']}` | `{rec['concept_set']}` | `{rec['model_type']}` | "
            f"{_fmt_metric(ov.get('macro_auroc'))} | {_fmt_metric(ov.get('micro_auroc'))} | "
            f"{_fmt_metric(ov.get('macro_auprc'))} | {_fmt_metric(ov.get('macro_f1'))} | "
            f"{_fmt_metric(ov.get('mean_ece'))} | {_fmt_metric(ov.get('mean_brier'))} | "
            f"{_fmt_metric(cl.get('macro_auroc'))} | {_fmt_metric(con.get('continuous_r'))} | "
            f"{_fmt_metric(exc.get('excess_macro_auroc_delta'))} | {_fmt_metric(ois.get('ois_excess'))} |"
        )

    lines.extend([
        "",
        "## 2. Zero-Shot OOD Generalization (Georgia · Chapman-Shaoxing · CODE-15%)",
        "",
        "| Run | Task | Georgia AUROC / F1 | Chapman AUROC / F1 | CODE-15% AUROC / F1 | Macro Avg AUROC / Concept r |",
        "|---|---|---|---|---|---|",
    ])

    for rec in records:
        ood = rec.get("ood") or {}
        cohorts = ood.get("cohorts", {})
        macro = ood.get("macro_avg", {})

        def _fmt_cohort(c_key: str) -> str:
            c = cohorts.get(c_key, {}).get("conditions", {})
            return f"{_fmt_metric(c.get('macro_auroc'))} / {_fmt_metric(c.get('macro_f1'))}"

        lines.append(
            f"| `{rec['run_name']}` | `{rec['task']}` | "
            f"{_fmt_cohort('georgia_ecg')} | {_fmt_cohort('chapman_shaoxing')} | {_fmt_cohort('code15')} | "
            f"{_fmt_metric(macro.get('macro_auroc'))} / {_fmt_metric(macro.get('concept_continuous_r'))} |"
        )

    lines.extend([
        "",
        "## 3. CEM Embedding Residual Probe (Controlled for Ground-Truth Concepts)",
        "",
        "| Run | Task | Concept Set | Linear AUROC (c_gt → +emb) | Linear Gain | MLP AUROC (c_gt → +emb) | MLP Gain |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for rec in records:
        rp = rec["ptbxl_test"].get("embedding_residual_probe")
        if not rp:
            continue
        lin_pair = f"{_fmt_metric(rp.get('linear_macro_auroc_c_gt'))} → {_fmt_metric(rp.get('linear_macro_auroc_with_emb'))}"
        mlp_pair = f"{_fmt_metric(rp.get('mlp_macro_auroc_c_gt'))} → {_fmt_metric(rp.get('mlp_macro_auroc_with_emb'))}"
        lines.append(
            f"| `{rec['run_name']}` | `{rec['task']}` | `{rec['concept_set']}` | "
            f"{lin_pair} | {_fmt_metric(rp.get('linear_residual_gain'))} | "
            f"{mlp_pair} | {_fmt_metric(rp.get('mlp_residual_gain'))} |"
        )

    runs_500 = [r for r in records if int(r.get("input_sr", 100)) == 500]
    if runs_500:
        by_100 = {
            (r["task"], r["concept_set"], r["model_type"]): r
            for r in records
            if int(r.get("input_sr", 100)) == 100
        }
        lines.extend([
            "",
            "## 4. Paired 100 Hz vs. Native 500 Hz Comparison (`clinical_12lead`)",
            "",
            "| Model | Task | 100 Hz Fold-10 AUROC / r_c | 500 Hz Fold-10 AUROC / r_c | 100 Hz OOD AUROC / r_c | 500 Hz OOD AUROC / r_c | Δ Fold-10 AUROC |",
            "|---|---|---|---|---|---|---:|",
        ])
        for r5 in runs_500:
            key = (r5["task"], r5["concept_set"], r5["model_type"])
            r1 = by_100.get(key)
            p5 = r5["ptbxl_test"]
            o5 = (r5.get("ood") or {}).get("macro_avg", {})
            auc5 = p5.get("overall", {}).get("macro_auroc")
            r5_c = p5.get("concepts", {}).get("continuous_r")
            if r1 is not None:
                p1 = r1["ptbxl_test"]
                o1 = (r1.get("ood") or {}).get("macro_avg", {})
                auc1 = p1.get("overall", {}).get("macro_auroc")
                r1_c = p1.get("concepts", {}).get("continuous_r")
                delta = (float(auc5) - float(auc1)) if (auc5 is not None and auc1 is not None) else None
                col_100 = f"{_fmt_metric(auc1)} / {_fmt_metric(r1_c)}"
                col_ood_100 = f"{_fmt_metric(o1.get('macro_auroc'))} / {_fmt_metric(o1.get('concept_continuous_r'))}"
            else:
                delta = None
                col_100 = "— / —"
                col_ood_100 = "— / —"
            col_500 = f"{_fmt_metric(auc5)} / {_fmt_metric(r5_c)}"
            col_ood_500 = f"{_fmt_metric(o5.get('macro_auroc'))} / {_fmt_metric(o5.get('concept_continuous_r'))}"
            delta_str = f"{delta:+.4f}" if delta is not None else "—"
            lines.append(
                f"| `{r5['model_type']}` | `{r5['task']}` | {col_100} | {col_500} | "
                f"{col_ood_100} | {col_ood_500} | {delta_str} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect evaluation JSONs into summary.{json,md}.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/full"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()
    summary = collect_results(args.runs_dir, args.out_dir)
    print(f"Collected {summary['n_runs']} runs -> {args.out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
