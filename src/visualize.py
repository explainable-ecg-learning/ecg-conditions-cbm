"""Publication-grade 300 DPI visualization generator for ECG-Conditions-CBM.

Generates 9 figures in ``assets/``:
1. ``benchmark_ptbxl.png``
2. ``ood_generalization.png``
3. ``intervention_curves.png``
4. ``condition_concept_attributions.png``
5. ``subdiagnostic_rhythm_breakdown.png``
6. ``sota_comparison.png``
7. ``leakage_and_probes.png``
8. ``all_tasks_overview.png``
9. ``concept_class_relations.png``
10. ``concept_pruning.png``

Usage:
    .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import matplotlib.patches as mpatches
import numpy as np

from src.concepts.schema import collapse_linear_weights_to_concepts, get_concept_schema

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

MODEL_COLORS: Dict[str, str] = {
    "cbm_independent": "#008080",
    "cbm_sequential": "#1f77b4",
    "cbm_joint": "#2ca02c",
    "cem": "#d62728",
    "multitask": "#9467bd",
    "blackbox": "#4d4d4d",
}

MODEL_LABELS: Dict[str, str] = {
    "cbm_independent": "CBM (Independent)",
    "cbm_sequential": "CBM (Sequential)",
    "cbm_joint": "CBM (Joint)",
    "cem": "CEM (Continuous)",
    "multitask": "Multi-Task",
    "blackbox": "Black-Box",
}

CONCEPT_SET_LABELS: Dict[str, str] = {
    "minimal": "Minimal (12)",
    "rich": "Rich (38)",
    "clinical_12lead": "Clinical 12-Lead (60)",
    "hybrid": "Hybrid (87/75)",
}

CONCEPT_SET_MARKERS: Dict[str, str] = {
    "minimal": "o",
    "rich": "s",
    "clinical_12lead": "D",
    "hybrid": "^",
}

TIER_COLORS: Dict[str, str] = {
    "ours_cbm_ind": "#008080",
    "ours_cbm": "#1f77b4",
    "ours_cem": "#d62728",
    "ours_multi": "#9467bd",
    "ours_bb": "#333333",
    "sibling_cbm": "#8c564b",
    "ssl_foundation": "#ff7f0e",
    "lit_blackbox": "#7f7f7f",
}

TIER_LABELS: Dict[str, str] = {
    "ours_cbm_ind": "Ours: CBM (Independent)",
    "ours_cbm": "Ours: Strict CBM (Sequential)",
    "ours_cem": "Ours: Continuous CEM",
    "ours_multi": "Ours: Multi-Task",
    "ours_bb": "Ours: Black-Box (SEResNet1D)",
    "sibling_cbm": "Sibling CBM / CEM (ecg-heartbeat-cbm)",
    "ssl_foundation": "SSL Foundation (Pretrained ECGs)",
    "lit_blackbox": "Published Supervised CNN / Ensemble",
}

# Published PTB-XL Fold-10 Macro-AUROC baselines (evaluated on standard PTB-XL splits):
# - Strodthoff et al., IEEE JBHI 2021 (ecg_ptbxl_benchmarking)
# - Weimann & Conrad, arXiv:2410.13867 (ECG-JEPA)
# - Na et al., ICLR 2024 (ST-MEM)
# - Coppola et al., 2024 (HuBERT-ECG BASE)
# - Sibling repo ../ecg-heartbeat-cbm README benchmarks
SOTA_BASELINES: List[dict] = [
    {"label": "Strodthoff Ensemble (7)", "tier": "lit_blackbox", "superdiagnostic": 0.934, "subdiagnostic": 0.935, "rhythm": 0.966},
    {"label": "xresnet1d101 (Strodthoff)", "tier": "lit_blackbox", "superdiagnostic": 0.929, "subdiagnostic": 0.926, "rhythm": 0.959},
    {"label": "inception1d (Strodthoff)", "tier": "lit_blackbox", "superdiagnostic": 0.918, "subdiagnostic": 0.930, "rhythm": 0.953},
    {"label": "resnet1d_wang (Strodthoff)", "tier": "lit_blackbox", "superdiagnostic": 0.929, "subdiagnostic": 0.932, "rhythm": 0.943},
    {"label": "ECG-JEPA (SSL ViT)", "tier": "ssl_foundation", "superdiagnostic": 0.935},
    {"label": "ST-MEM (SSL)", "tier": "ssl_foundation", "superdiagnostic": 0.933},
    {"label": "HuBERT-ECG BASE (9.1M)", "tier": "ssl_foundation", "superdiagnostic": 0.911, "subdiagnostic": 0.917, "rhythm": 0.953},
    {"label": "Heartbeat-CEM (20c)", "tier": "sibling_cbm", "superdiagnostic": 0.9171},
    {"label": "DenseSeg-CBM (fid24 Det.)", "tier": "sibling_cbm", "superdiagnostic": 0.8883},
    {"label": "Heartbeat-CBM (20c Det.)", "tier": "sibling_cbm", "superdiagnostic": 0.8062},
]


def _run_input_sr(r: dict) -> int:
    sr = r.get("input_sr") or r.get("ptbxl_test", {}).get("input_sr")
    if sr is not None:
        return int(sr)
    return 500 if str(r.get("run_name", "")).endswith("_500hz") else 100


def _find_blackbox(lookup: Dict[tuple, dict], csets: List[str]) -> Optional[dict]:
    for cset in csets:
        if (cset, "blackbox") in lookup:
            return lookup[(cset, "blackbox")]
    for (_, mtype), val in lookup.items():
        if mtype == "blackbox":
            return val
    return None


def plot_ptbxl_benchmark(runs: List[dict], out_dir: Path) -> None:
    """Plot Superdiagnostic Fold-10 Macro AUROC & Macro F1 across concept ladder and models."""
    super_runs = [r for r in runs if r.get("task") == "superdiagnostic" and _run_input_sr(r) == 100]
    if not super_runs:
        return

    csets = ["minimal", "rich", "clinical_12lead", "hybrid"]
    models = ["cbm_independent", "cbm_sequential", "cbm_joint", "cem", "multitask", "blackbox"]
    lookup = {(r.get("concept_set"), r.get("model_type")): r["ptbxl_test"] for r in super_runs}
    shared_bb = _find_blackbox(lookup, csets)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    x = np.arange(len(csets))
    w = 0.13

    for mi, mtype in enumerate(models):
        aurocs, f1s = [], []
        for cset in csets:
            p = lookup.get((cset, mtype)) or (shared_bb if mtype == "blackbox" else None)
            ov = (p or {}).get("overall", {})
            aurocs.append(ov.get("macro_auroc", np.nan) if ov.get("macro_auroc") is not None else np.nan)
            f1s.append(ov.get("macro_f1", np.nan) if ov.get("macro_f1") is not None else np.nan)
        offs = (mi - (len(models) - 1) / 2.0) * w
        axes[0].bar(x + offs, aurocs, width=w, label=MODEL_LABELS[mtype], color=MODEL_COLORS[mtype], alpha=0.9)
        axes[1].bar(x + offs, f1s, width=w, label=MODEL_LABELS[mtype], color=MODEL_COLORS[mtype], alpha=0.9)

    xlabels = [CONCEPT_SET_LABELS[c] for c in csets]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels, fontsize=9)
    axes[0].set_ylabel("Macro AUROC ↑")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("PTB-XL Fold 10: Superdiagnostic Macro AUROC")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabels, fontsize=9)
    axes[1].set_ylabel("Macro F1 ↑")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("PTB-XL Fold 10: Superdiagnostic Macro F1")
    axes[1].grid(axis="y", alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.8, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.05))

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "benchmark_ptbxl.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_ood_generalization(runs: List[dict], out_dir: Path) -> None:
    """Plot zero-shot OOD Macro AUROC & signal-concept fidelity across Georgia, Chapman, CODE-15%."""
    target_cset = "clinical_12lead"
    super_ood = [
        r for r in runs
        if r.get("task") == "superdiagnostic"
        and _run_input_sr(r) == 100
        and r.get("concept_set") == target_cset
        and r.get("ood")
    ]
    if not super_ood:
        super_ood = [r for r in runs if r.get("task") == "superdiagnostic" and _run_input_sr(r) == 100 and r.get("ood")]
    if not super_ood:
        return

    cohorts = [
        ("ptbxl_test", "PTB-XL\n(Fold 10)"),
        ("georgia_ecg", "Georgia\n(8.8k OOD)"),
        ("chapman_shaoxing", "Chapman\n(29.3k OOD)"),
        ("code15", "CODE-15%\n(79.8k OOD)"),
    ]
    m_order = {"cbm_independent": 0, "cbm_sequential": 1, "cbm_joint": 2, "cem": 3, "multitask": 4, "blackbox": 5}
    super_ood.sort(key=lambda r: m_order.get(r.get("model_type", ""), 99))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    x = np.arange(len(cohorts))
    w = 0.13

    for mi, r in enumerate(super_ood):
        mtype = r.get("model_type", "unknown")
        aurocs, c_rs = [], []
        for ckey, _ in cohorts:
            if ckey == "ptbxl_test":
                src = r["ptbxl_test"]
                auroc = src.get("overall", {}).get("macro_auroc")
                cr = src.get("concepts", {}).get("continuous_r")
            else:
                src = r["ood"].get("cohorts", {}).get(ckey, {})
                auroc = src.get("conditions", {}).get("macro_auroc")
                cr = src.get("concepts", {}).get("continuous_r")
            aurocs.append(auroc if auroc is not None else np.nan)
            c_rs.append(cr if cr is not None else np.nan)
        offs = (mi - (len(super_ood) - 1) / 2.0) * w
        col = MODEL_COLORS.get(mtype, "#555555")
        lbl = MODEL_LABELS.get(mtype, mtype)
        axes[0].bar(x + offs, aurocs, width=w, color=col, label=lbl, alpha=0.9)
        axes[1].bar(x + offs, c_rs, width=w, color=col, label=lbl, alpha=0.9)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c[1] for c in cohorts])
    axes[0].set_ylabel("Mapped Macro AUROC ↑")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("Zero-Shot OOD Condition Generalization")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c[1] for c in cohorts])
    axes[1].set_ylabel("500 Hz Signal Concept Pearson r ↑")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Zero-Shot 500 Hz Signal-Concept Fidelity")
    axes[1].grid(axis="y", alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.8, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.05))

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "ood_generalization.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_intervention_curves(runs: List[dict], out_dir: Path) -> None:
    """Plot test-time concept intervention curves (uncertainty vs random vs clinical group)."""
    cands = [
        r for r in runs
        if r.get("task") == "superdiagnostic"
        and _run_input_sr(r) == 100
        and r.get("concept_set") == "clinical_12lead"
        and r.get("model_type") in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}
        and "interventions" in r.get("ptbxl_test", {})
    ]
    if not cands:
        cands = [
            r for r in runs
            if _run_input_sr(r) == 100
            and r.get("model_type") in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}
            and "interventions" in r.get("ptbxl_test", {})
        ][:4]
    if not cands:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    for r in cands:
        mtype = r["model_type"]
        col = MODEL_COLORS.get(mtype, "#333333")
        lbl = MODEL_LABELS.get(mtype, mtype)
        interv = r["ptbxl_test"]["interventions"]

        for strat, ls, alpha, suffix in (
            ("uncertainty", "-o", 1.0, "Unc"),
            ("random", "--s", 0.45, "Rand"),
            ("clinical_group", ":^", 0.75, "Group"),
        ):
            pts = interv.get(strat, [])
            if not pts:
                continue
            xs = [pt["fraction"] * 100.0 for pt in pts]
            axes[0].plot(
                xs, [pt.get("macro_auroc", np.nan) for pt in pts],
                ls, color=col, alpha=alpha, label=f"{lbl} ({suffix})",
            )
            axes[1].plot(
                xs, [pt.get("macro_f1", np.nan) for pt in pts],
                ls, color=col, alpha=alpha, label=f"{lbl} ({suffix})",
            )

    axes[0].set_xlabel("Concepts Intervened (%)")
    axes[0].set_ylabel("Macro AUROC ↑")
    axes[0].set_title("Test-Time Concept Interventions: Macro AUROC")
    axes[0].grid(alpha=0.25)

    axes[1].set_xlabel("Concepts Intervened (%)")
    axes[1].set_ylabel("Macro F1 ↑")
    axes[1].set_title("Test-Time Concept Interventions: Macro F1")
    axes[1].grid(alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.10))

    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out_dir / "intervention_curves.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_condition_concept_attributions(runs: List[dict], out_dir: Path) -> None:
    """Plot heatmap of counterfactual condition x top-concepts attribution matrix."""
    target = next(
        (
            r for r in runs
            if r.get("task") == "superdiagnostic"
            and r.get("concept_set") in {"clinical_12lead", "hybrid", "rich"}
            and r.get("model_type") == "cbm_sequential"
            and "counterfactual_attributions" in r.get("ptbxl_test", {})
        ),
        None,
    )
    if target is None:
        target = next(
            (r for r in runs if "counterfactual_attributions" in r.get("ptbxl_test", {})),
            None,
        )
    if target is None:
        return

    cf = target["ptbxl_test"]["counterfactual_attributions"]
    class_names = cf.get("class_names", [])
    concept_names = cf.get("concept_names", [])
    signed_mat = np.asarray(cf.get("signed_matrix", []), dtype=np.float64)
    abs_mat = np.asarray(cf.get("abs_matrix", []), dtype=np.float64)
    if signed_mat.size == 0 or not class_names or not concept_names:
        return

    # Select top concepts across conditions by max |ΔP|
    max_imp = abs_mat.max(axis=0)
    top_k = min(20, len(concept_names))
    top_idx = np.argsort(-max_imp)[:top_k]
    sub_mat = signed_mat[:, top_idx]
    top_names = [concept_names[i] for i in top_idx]

    vmax = max(float(np.max(np.abs(sub_mat))), 1e-3)
    fig, ax = plt.subplots(figsize=(max(9.0, 0.52 * top_k), max(3.6, 0.55 * len(class_names) + 1.5)))
    im = ax.imshow(sub_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(top_k))
    ax.set_xticklabels(top_names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels(class_names, fontsize=9.5)
    ax.set_title(
        f"Counterfactual Condition × Concept Attributions ({target.get('task')} · {target.get('concept_set')})"
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Mean ΔP(Condition) per +1σ / 0→1")

    fig.tight_layout()
    fig.savefig(out_dir / "condition_concept_attributions.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_subdiagnostic_rhythm_breakdown(runs: List[dict], out_dir: Path) -> None:
    """Plot subdiagnostic (23) and rhythm (12) per-class & macro AUROC comparisons."""
    sub_runs = [r for r in runs if r.get("task") == "subdiagnostic" and _run_input_sr(r) == 100]
    rhy_runs = [r for r in runs if r.get("task") == "rhythm" and _run_input_sr(r) == 100]
    if not sub_runs and not rhy_runs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    panels = [
        (axes[0], sub_runs, "Subdiagnostic (23 Classes)"),
        (axes[1], rhy_runs, "Rhythm (12 Classes)"),
    ]

    for ax, task_runs, title in panels:
        if not task_runs:
            ax.set_visible(False)
            continue
        # Order runs consistently
        task_runs_sorted = sorted(
            task_runs,
            key=lambda r: (
                0 if r.get("concept_set") == "clinical_12lead" else 1,
                ["cbm_independent", "cbm_sequential", "cem", "blackbox"].index(r.get("model_type"))
                if r.get("model_type") in {"cbm_independent", "cbm_sequential", "cem", "blackbox"}
                else 99,
            ),
        )
        # Pick representative run for class names
        rep = task_runs_sorted[0]["ptbxl_test"]
        per_class = rep.get("overall", {}).get("per_class", {})
        cnames = list(per_class.keys())
        if not cnames:
            continue

        # Sort classes by best AUROC across runs for visual clarity
        y = np.arange(len(cnames))
        for ri, r in enumerate(task_runs_sorted):
            pc = r["ptbxl_test"].get("overall", {}).get("per_class", {})
            vals = [pc.get(c, {}).get("auroc", np.nan) for c in cnames]
            mtype = r.get("model_type", "")
            cset = r.get("concept_set", "")
            lbl = f"{MODEL_LABELS.get(mtype, mtype)} [{cset}]"
            marker = "o" if cset == "clinical_12lead" else "^"
            ax.scatter(
                vals, y + (ri - (len(task_runs_sorted) - 1) / 2.0) * 0.08,
                color=MODEL_COLORS.get(mtype, "#444"),
                marker=marker, s=26, alpha=0.85, label=lbl,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(cnames, fontsize=7.5)
        ax.set_xlabel("Per-Class AUROC ↑")
        ax.set_xlim(0.45, 1.02)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.legend(frameon=False, fontsize=7.2, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "subdiagnostic_rhythm_breakdown.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_sota_comparison(runs: List[dict], out_dir: Path) -> None:
    """Plot 3-panel comparison of our models vs. published PTB-XL SOTA and sibling CBMs."""
    tasks = [
        ("superdiagnostic", "Superdiagnostic (5 Classes)"),
        ("subdiagnostic", "Subdiagnostic (23 Classes)"),
        ("rhythm", "Rhythm (12 Classes)"),
    ]
    by_task: Dict[str, Dict[tuple, float]] = {t: {} for t, _ in tasks}
    for r in runs:
        t = r.get("task")
        if t not in by_task or _run_input_sr(r) != 100:
            continue
        auroc = r.get("ptbxl_test", {}).get("overall", {}).get("macro_auroc")
        if auroc is not None:
            by_task[t][(r.get("concept_set"), r.get("model_type"))] = float(auroc)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))
    seen_tiers: Dict[str, str] = {}

    for ax, (task_key, title) in zip(axes, tasks):
        entries: List[tuple] = []
        for base in SOTA_BASELINES:
            if task_key in base:
                entries.append((base["label"], float(base[task_key]), base["tier"], False))

        tmap = by_task[task_key]
        ours_specs = [
            (("clinical_12lead", "cbm_independent"), "Ours: CBM Independent (60c)", "ours_cbm_ind"),
            (("clinical_12lead", "cbm_sequential"), "Ours: CBM Sequential (60c)", "ours_cbm"),
            (("hybrid", "cbm_sequential"), "Ours: CBM Sequential (Hybrid)", "ours_cbm"),
            (("clinical_12lead", "cem"), "Ours: CEM (60c)", "ours_cem"),
            (("clinical_12lead", "multitask"), "Ours: Multi-Task (60c)", "ours_multi"),
            (("clinical_12lead", "blackbox"), "Ours: Black-Box (SEResNet1D)", "ours_bb"),
        ]
        for key, lbl, tier in ours_specs:
            val = tmap.get(key)
            if val is None and key[1] == "blackbox":
                val = next((v for (_, mt), v in tmap.items() if mt == "blackbox"), None)
            if val is not None:
                entries.append((lbl, val, tier, True))

        if not entries:
            ax.set_visible(False)
            continue

        # Sort ascending so highest AUROC sits at the top
        entries.sort(key=lambda item: (item[1], 1 if item[3] else 0))
        y = np.arange(len(entries))
        vals = [e[1] for e in entries]
        cols = [TIER_COLORS[e[2]] for e in entries]
        for e in entries:
            seen_tiers[e[2]] = TIER_LABELS[e[2]]

        bars = ax.barh(y, vals, height=0.68, color=cols, alpha=0.92)
        for bar, (_, val, _, is_ours) in zip(bars, entries):
            if is_ours:
                bar.set_edgecolor("#111111")
                bar.set_linewidth(0.8)
            ax.text(
                val + 0.0025,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=7.8,
                fontweight="bold" if is_ours else "normal",
                color="#111111",
            )

        ax.set_yticks(y)
        ax.set_yticklabels([e[0] for e in entries], fontsize=8.3)
        for tick, (_, _, _, is_ours) in zip(ax.get_yticklabels(), entries):
            if is_ours:
                tick.set_fontweight("bold")

        min_val = min(vals)
        x_lo = 0.78 if task_key == "superdiagnostic" else 0.88
        if min_val < x_lo + 0.02:
            x_lo = max(0.0, np.floor((min_val - 0.03) * 20.0) / 20.0)
        ax.set_xlim(x_lo, 1.005)
        ax.set_xlabel("PTB-XL Fold-10 Macro AUROC ↑", fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)

    tier_order = ["ours_cbm_ind", "ours_cbm", "ours_cem", "ours_multi", "ours_bb", "sibling_cbm", "ssl_foundation", "lit_blackbox"]
    handles = [
        matplotlib.patches.Patch(facecolor=TIER_COLORS[t], edgecolor="#111111" if t.startswith("ours_") else "none", label=seen_tiers[t])
        for t in tier_order
        if t in seen_tiers
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.025))
    fig.text(
        0.5,
        -0.015,
        "Note: Published PTB-XL baselines evaluate unfiltered Fold 10 (~2,158–2,198 records); Ours train from scratch (100 Hz) on max_error_severity ≤ 2 (N = 2,103).",
        ha="center",
        fontsize=8.0,
        color="#555555",
        style="italic",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out_dir / "sota_comparison.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_leakage_and_probes(runs: List[dict], out_dir: Path) -> None:
    """Plot superdiagnostic accuracy vs. Excess Leakage Delta and CEM Embedding Residual Probes."""
    super_runs = [
        r for r in runs
        if r.get("task") == "superdiagnostic"
        and _run_input_sr(r) == 100
        and r.get("model_type") in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}
        and "excess_leakage" in r.get("ptbxl_test", {})
    ]
    probe_runs = [
        r for r in runs
        if _run_input_sr(r) == 100
        and r.get("model_type") == "cem"
        and "embedding_residual_probe" in r.get("ptbxl_test", {})
    ]
    if not super_runs and not probe_runs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))

    # Left: Superdiagnostic Macro AUROC vs Excess Leakage Delta
    ax0 = axes[0]
    if super_runs:
        ax0.axvspan(-0.03, 0.05, color="#2ca02c", alpha=0.07, label="Low-leakage zone ([-0.03, 0.05])")
        ax0.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)

        bb = next(
            (r for r in runs if r.get("task") == "superdiagnostic" and r.get("model_type") == "blackbox"),
            None,
        )
        if bb is not None:
            bb_auc = bb.get("ptbxl_test", {}).get("overall", {}).get("macro_auroc")
            if bb_auc is not None:
                ax0.axhline(bb_auc, color="#4d4d4d", linestyle=":", linewidth=1.2, label=f"Black-Box ({bb_auc:.3f})")

        # Staggered label offsets keyed by (model_type, concept_set) to avoid text collisions
        offsets = {
            ("cbm_independent", "minimal"): (-16, 12, "right"),
            ("cbm_independent", "rich"): (-16, -14, "right"),
            ("cbm_independent", "clinical_12lead"): (-22, -2, "right"),
            ("cbm_independent", "hybrid"): (-18, 4, "right"),
            ("cbm_sequential", "minimal"): (14, 10, "left"),
            ("cbm_sequential", "rich"): (14, -14, "left"),
            ("cbm_sequential", "clinical_12lead"): (14, -4, "left"),
            ("cbm_sequential", "hybrid"): (12, 8, "left"),
            ("cbm_joint", "minimal"): (-7, -12, "right"),
            ("cbm_joint", "rich"): (10, -14, "left"),
            ("cbm_joint", "clinical_12lead"): (16, -16, "left"),
            ("cbm_joint", "hybrid"): (22, 14, "left"),
            ("cem", "minimal"): (4, 22, "center"),
            ("cem", "rich"): (18, 4, "left"),
            ("cem", "clinical_12lead"): (-24, 14, "right"),
            ("cem", "hybrid"): (-14, -8, "right"),
        }
        short_cset = {"minimal": "12c", "rich": "38c", "clinical_12lead": "60c", "hybrid": "Hybrid"}
        short_model = {"cbm_independent": "Ind", "cbm_sequential": "Seq", "cbm_joint": "Joint", "cem": "CEM"}

        xs_all, ys_all = [], []
        for r in super_runs:
            mtype = r.get("model_type")
            cset = r.get("concept_set", "clinical_12lead")
            ptb = r["ptbxl_test"]
            dx = ptb["excess_leakage"].get("excess_macro_auroc_delta")
            dy = ptb.get("overall", {}).get("macro_auroc")
            if dx is None or dy is None:
                continue
            xs_all.append(dx)
            ys_all.append(dy)
            ax0.scatter(
                dx,
                dy,
                color=MODEL_COLORS.get(mtype, "#333333"),
                marker=CONCEPT_SET_MARKERS.get(cset, "o"),
                s=68,
                edgecolor="#111111",
                linewidth=0.6,
                zorder=4,
            )
            ox, oy, ha = offsets.get((mtype, cset), (5, 4, "left"))
            ax0.annotate(
                f"{short_model.get(mtype, mtype)}·{short_cset.get(cset, cset)}",
                (dx, dy),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.6,
                ha=ha,
                color="#222222",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "shrinkA": 0, "shrinkB": 3} if abs(ox) > 10 or abs(oy) > 10 else None,
            )

        model_handles = [
            matplotlib.lines.Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS[m], markeredgecolor="#111", markersize=7.5, label=MODEL_LABELS[m])
            for m in ("cbm_independent", "cbm_sequential", "cbm_joint", "cem")
        ]
        cset_handles = [
            matplotlib.lines.Line2D([0], [0], marker=CONCEPT_SET_MARKERS[c], color="w", markerfacecolor="#888888", markeredgecolor="#111", markersize=7, label=CONCEPT_SET_LABELS[c])
            for c in ("minimal", "rich", "clinical_12lead", "hybrid")
        ]
        ex_handles, ex_labels = ax0.get_legend_handles_labels()
        ax0.legend(
            handles=model_handles + cset_handles + ex_handles,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            fontsize=7.3,
            ncol=2,
            loc="lower right",
        )
        if xs_all:
            x_min = min(min(xs_all) - 0.055, -0.065)
            x_max = max(max(xs_all) + 0.03, 0.12)
            ax0.set_xlim(x_min, x_max)
        if ys_all:
            ax0.set_ylim(min(min(ys_all) - 0.025, 0.68), max(max(ys_all) + 0.028, 0.962))
        ax0.set_xlabel("Excess Leakage Δ AUROC (ĉ vs c_gt, ↓ cleaner)", fontsize=9.2)
        ax0.set_ylabel("PTB-XL Fold-10 Macro AUROC ↑", fontsize=9.2)
        ax0.set_title("Superdiagnostic Accuracy vs. Concept Leakage", fontsize=10.5, fontweight="bold")
        ax0.grid(alpha=0.25)
    else:
        ax0.set_visible(False)

    # Right: CEM Embedding Residual Probe
    ax1 = axes[1]
    if probe_runs:
        task_order = {"superdiagnostic": 0, "subdiagnostic": 1, "rhythm": 2}
        cset_order = {"minimal": 0, "rich": 1, "clinical_12lead": 2, "hybrid": 3}
        probe_runs_sorted = sorted(
            probe_runs,
            key=lambda r: (task_order.get(r.get("task"), 9), cset_order.get(r.get("concept_set"), 9)),
        )
        short_task = {"superdiagnostic": "Super", "subdiagnostic": "Sub", "rhythm": "Rhythm"}
        short_cset = {"minimal": "Min (12)", "rich": "Rich (38)", "clinical_12lead": "Clin (60)", "hybrid": "Hyb"}

        xlabels = [f"{short_task.get(r['task'], r['task'])}\n{short_cset.get(r['concept_set'], r['concept_set'])}" for r in probe_runs_sorted]
        c_gt_vals = [r["ptbxl_test"]["embedding_residual_probe"]["linear_macro_auroc_c_gt"] for r in probe_runs_sorted]
        emb_vals = [r["ptbxl_test"]["embedding_residual_probe"]["linear_macro_auroc_with_emb"] for r in probe_runs_sorted]
        gains = [r["ptbxl_test"]["embedding_residual_probe"]["linear_residual_gain"] for r in probe_runs_sorted]
        mlp_vals = [r["ptbxl_test"]["embedding_residual_probe"]["mlp_macro_auroc_with_emb"] for r in probe_runs_sorted]

        x = np.arange(len(probe_runs_sorted))
        w = 0.34
        ax1.bar(x - w / 2.0, c_gt_vals, width=w, color="#6baed6", label="Linear Probe: c_gt only", alpha=0.92)
        bars_emb = ax1.bar(x + w / 2.0, emb_vals, width=w, color="#d62728", label="Linear Probe: c_gt + CEM emb", alpha=0.92)
        ax1.scatter(x + w / 2.0, mlp_vals, marker="D", s=24, color="#111111", zorder=5, label="MLP Probe: c_gt + CEM emb")

        for bar, val, gain, mval in zip(bars_emb, emb_vals, gains, mlp_vals):
            top_y = max(val, mval)
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                top_y + 0.008,
                f"+{gain:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#99000d",
            )

        ax1.set_xticks(x)
        ax1.set_xticklabels(xlabels, fontsize=8.2)
        min_p = min(min(c_gt_vals), min(emb_vals))
        ax1.set_ylim(max(0.45, np.floor((min_p - 0.05) * 20.0) / 20.0), 1.00)
        ax1.set_ylabel("Probe Macro AUROC ↑", fontsize=9.2)
        ax1.set_title("CEM Embedding Residual Probe (Non-Concept Residual Gain +Δ)", fontsize=10.5, fontweight="bold")
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(frameon=False, fontsize=8.0, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    else:
        ax1.set_visible(False)

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "leakage_and_probes.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_all_tasks_overview(runs: List[dict], out_dir: Path) -> None:
    """Plot 3-task overview across PTB-XL Fold 10 (All sev<=2), Fold 10 (0_clean), and Zero-Shot OOD."""
    tasks = [
        ("superdiagnostic", "Superdiagnostic (5 Classes)"),
        ("subdiagnostic", "Subdiagnostic (23 Classes)"),
        ("rhythm", "Rhythm (12 Classes)"),
    ]
    arch_specs = [
        (("clinical_12lead", "cbm_independent"), "CBM Independent (60c)", "#008080"),
        (("clinical_12lead", "cbm_sequential"), "CBM Sequential (60c)", "#1f77b4"),
        (("hybrid", "cbm_sequential"), "CBM Sequential (Hybrid)", "#17becf"),
        (("clinical_12lead", "cem"), "CEM (60c)", "#d62728"),
        (("clinical_12lead", "blackbox"), "Black-Box (SEResNet1D)", "#4d4d4d"),
    ]
    regimes = [
        ("overall", "Fold 10\n(sev ≤ 2)"),
        ("clean_0", "Fold 10\n(0_clean)"),
        ("ood", "Zero-Shot OOD\n(117.9k)"),
    ]

    by_task: Dict[str, Dict[tuple, dict]] = {t: {} for t, _ in tasks}
    for r in runs:
        t = r.get("task")
        if t in by_task and _run_input_sr(r) == 100:
            by_task[t][(r.get("concept_set"), r.get("model_type"))] = r

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))
    x = np.arange(len(regimes))
    w = 0.16

    all_vals: List[float] = []
    for t_key, _ in tasks:
        for r in by_task[t_key].values():
            for reg_key, _ in regimes:
                if reg_key == "ood":
                    v = (r.get("ood") or {}).get("macro_avg", {}).get("macro_auroc")
                else:
                    v = r.get("ptbxl_test", {}).get(reg_key, {}).get("macro_auroc")
                if v is not None:
                    all_vals.append(float(v))
    y_lo = 0.78 if (not all_vals or min(all_vals) >= 0.80) else max(0.0, np.floor((min(all_vals) - 0.05) * 20.0) / 20.0)

    for ax, (task_key, title) in zip(axes, tasks):
        tmap = by_task[task_key]
        if not tmap:
            ax.set_visible(False)
            continue

        for ai, (key, lbl, col) in enumerate(arch_specs):
            run_obj = tmap.get(key)
            if run_obj is None and key[1] == "blackbox":
                run_obj = next((rv for (_, mt), rv in tmap.items() if mt == "blackbox"), None)
            vals = []
            for reg_key, _ in regimes:
                if run_obj is None:
                    vals.append(np.nan)
                elif reg_key == "ood":
                    v = (run_obj.get("ood") or {}).get("macro_avg", {}).get("macro_auroc")
                    vals.append(float(v) if v is not None else np.nan)
                else:
                    v = run_obj.get("ptbxl_test", {}).get(reg_key, {}).get("macro_auroc")
                    vals.append(float(v) if v is not None else np.nan)

            offs = (ai - (len(arch_specs) - 1) / 2.0) * w
            bars = ax.bar(x + offs, vals, width=w, color=col, label=lbl, alpha=0.92)
            for bar, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 0.004,
                        f"{v:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        rotation=90,
                        color="#222222",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([r[1] for r in regimes], fontsize=9.0)
        ax.set_ylim(y_lo, 1.015)
        ax.set_ylabel("Macro AUROC ↑", fontsize=9.2)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = next((ax.get_legend_handles_labels() for ax in axes if ax.get_visible()), ([], []))
    if handles:
        fig.legend(handles, labels, frameon=False, fontsize=8.8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_dir / "all_tasks_overview.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


_GROUP_DISPLAY_NAMES: Dict[str, str] = {
    "1_wave_presence": "1. Wave Presence",
    "2_wave_durations": "2. Wave Durations",
    "3_intervals": "3. Intervals",
    "4_lead2_u_amps": "4. Lead-II & U Amps",
    "5_precordial_voltages": "5. Precordial Voltages",
    "6_axes_repol": "6. Axes & Repolarization",
    "7_rhythm_hrv": "7. Rhythm & HRV",
    "8_territorial_st_t": "8. Territorial ST & T",
    "9_q_waves": "9. Territorial Q-Waves",
    "10_conduction_hypertrophy": "10. Conduction & Hyp.",
    "11_rhythm_voltage": "11. Rhythm & Voltage",
    "12_scp_form": "12. SCP Form (De-leaked)",
    "13_scp_rhythm": "13. SCP Rhythm",
}

_GROUP_COLORS: Dict[str, str] = {
    "1_wave_presence": "#4e79a7",
    "2_wave_durations": "#59a14f",
    "3_intervals": "#9c755f",
    "4_lead2_u_amps": "#f28e2b",
    "5_precordial_voltages": "#e15759",
    "6_axes_repol": "#b07aa1",
    "7_rhythm_hrv": "#76b7b2",
    "8_territorial_st_t": "#d62728",
    "9_q_waves": "#8c564b",
    "10_conduction_hypertrophy": "#1f77b4",
    "11_rhythm_voltage": "#17becf",
    "12_scp_form": "#7f7f7f",
    "13_scp_rhythm": "#bcbd22",
}


def plot_concept_class_relations(
    runs: List[dict],
    out_dir: Path,
    runs_dir: Optional[Path] = None,
) -> None:
    """Plot bipartite Concept->Class linear predictor weights and physiological group contribution matrix."""
    target = next(
        (
            r for r in runs
            if r.get("task") == "superdiagnostic"
            and r.get("concept_set") == "clinical_12lead"
            and r.get("model_type") == "cbm_sequential"
        ),
        None,
    )
    if target is None:
        target = next(
            (r for r in runs if r.get("task") == "superdiagnostic" and r.get("model_type") == "cbm_sequential"),
            None,
        )
    if target is None:
        target = next(
            (r for r in runs if "counterfactual_attributions" in r.get("ptbxl_test", {})),
            None,
        )
    if target is None:
        return

    run_name = str(target.get("run_name", ""))
    task = str(target.get("task", "superdiagnostic"))
    cset = str(target.get("concept_set", "clinical_12lead"))
    ptb = target.get("ptbxl_test", {})

    w_mat: Optional[np.ndarray] = None
    class_names: List[str] = list(ptb.get("class_names", []))
    concept_names: List[str] = []
    concept_groups: List[str] = []
    weight_unit = "Linear Predictor Weight W"

    ckpt_path = (runs_dir / run_name / "best_model.pt") if runs_dir is not None and run_name else None
    if ckpt_path is not None and ckpt_path.exists():
        try:
            import torch

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ckpt.get("model_state_dict") or ckpt.get("model_state") or {}
            w_tensor = sd.get("task_head.classifier.weight")
            if w_tensor is not None:
                schema = get_concept_schema(str(ckpt.get("concept_set", cset)), task=str(ckpt.get("task", task)))
                w_cand = w_tensor.detach().float().cpu().numpy()
                exp_w = schema.num_concepts + len(schema.angle_indices)
                if w_cand.ndim == 2 and w_cand.shape[1] in {schema.num_concepts, exp_w}:
                    w_mat = collapse_linear_weights_to_concepts(w_cand, schema.specs, signed=True)
                    class_names = list(ckpt.get("class_names") or class_names)
                    concept_names = [s.name for s in schema.specs]
                    concept_groups = [s.group for s in schema.specs]
        except Exception:
            w_mat = None

    if w_mat is None:
        cf = ptb.get("counterfactual_attributions", {})
        signed = np.asarray(cf.get("signed_matrix", []), dtype=np.float64)
        if signed.size == 0:
            return
        w_mat = signed
        class_names = list(cf.get("class_names") or class_names)
        concept_names = list(cf.get("concept_names") or [f"C{i}" for i in range(w_mat.shape[1])])
        try:
            schema = get_concept_schema(cset, task=task)
            name_to_grp = {s.name: s.group for s in schema.specs}
            concept_groups = [name_to_grp.get(n, "1_wave_presence") for n in concept_names]
        except Exception:
            concept_groups = ["1_wave_presence" for _ in concept_names]
        weight_unit = "Mean ΔP(Condition) per +1σ / 0→1"

    C_cls, K = w_mat.shape
    if C_cls == 0 or K == 0:
        return

    # ── Panel A: Top-18 Concepts -> Classes Bipartite Graph ─────────────────
    max_abs_per_c = np.max(np.abs(w_mat), axis=0)
    top_n = min(18, K)
    top_idx = np.argsort(-max_abs_per_c)[:top_n]

    # Order selected concepts cleanly by physiological group order, then by importance within group
    group_order = list(_GROUP_DISPLAY_NAMES.keys())
    def _group_rank(g: str) -> int:
        return group_order.index(g) if g in group_order else 999

    top_idx_sorted = sorted(top_idx, key=lambda idx: (_group_rank(concept_groups[idx]), -max_abs_per_c[idx]))

    fig, (ax_graph, ax_grp) = plt.subplots(
        1,
        2,
        figsize=(16.0, 7.2),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    y_concepts = np.linspace(0.95, 0.05, top_n)
    y_classes = np.linspace(0.84, 0.16, C_cls) if C_cls > 1 else np.array([0.5])

    vmax = max(float(np.max(np.abs(w_mat[:, top_idx_sorted]))), 1e-6)
    edge_thresh = 0.40 * vmax
    edges: List[Tuple[int, int, float]] = []
    for row_i, k_idx in enumerate(top_idx_sorted):
        col_w = w_mat[:, k_idx]
        best_c = int(np.argmax(np.abs(col_w)))
        for c_idx in range(C_cls):
            val = float(col_w[c_idx])
            if c_idx == best_c or abs(val) >= edge_thresh:
                edges.append((row_i, c_idx, val))
    # Sort edges ascending by |val| so strongest connections draw on top
    edges.sort(key=lambda e: abs(e[2]))

    x_dot = 0.03
    x_cls = 0.90
    for row_i, c_idx, val in edges:
        y0 = float(y_concepts[row_i])
        y1 = float(y_classes[c_idx])
        strength = min(abs(val) / vmax, 1.0)
        col = "#c62828" if val >= 0 else "#1565c0"
        lw = 0.9 + 3.1 * strength
        alpha = 0.34 + 0.56 * strength
        ctrl_dx = 0.38 * (x_cls - x_dot)
        path = MplPath(
            [(x_dot + 0.015, y0), (x_dot + ctrl_dx, y0), (x_cls - ctrl_dx, y1), (x_cls - 0.045, y1)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
        )
        ax_graph.add_patch(
            mpatches.PathPatch(path, facecolor="none", edgecolor=col, lw=lw, alpha=alpha, zorder=2)
        )

    # Concept nodes & labels
    for row_i, k_idx in enumerate(top_idx_sorted):
        y0 = float(y_concepts[row_i])
        grp = concept_groups[k_idx]
        gcol = _GROUP_COLORS.get(grp, "#555555")
        ax_graph.scatter([x_dot], [y0], s=48, color=gcol, edgecolor="#111111", linewidth=0.6, zorder=4)
        ax_graph.text(
            x_dot - 0.025,
            y0,
            concept_names[k_idx],
            ha="right",
            va="center",
            fontsize=8.6,
            color="#111111",
            fontweight="normal",
        )

    # Class boxes
    for c_idx, cname in enumerate(class_names):
        y1 = float(y_classes[c_idx])
        box = mpatches.FancyBboxPatch(
            (x_cls - 0.04, y1 - 0.042),
            0.15,
            0.084,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor="#f5f5f5",
            edgecolor="#222222",
            linewidth=1.2,
            zorder=5,
        )
        ax_graph.add_patch(box)
        ax_graph.text(
            x_cls + 0.035,
            y1,
            cname,
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color="#111111",
            zorder=6,
        )

    ax_graph.set_xlim(-0.46, 1.07)
    ax_graph.set_ylim(-0.02, 1.03)
    ax_graph.axis("off")
    ax_graph.set_title(
        f"Learned Concept → Condition Relations ({task} · {cset}, top {top_n}/{K})",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )

    graph_handles = [
        matplotlib.lines.Line2D([0], [0], color="#c62828", lw=2.8, label="+W (Promotes Condition)"),
        matplotlib.lines.Line2D([0], [0], color="#1565c0", lw=2.8, label="−W (Suppresses Condition)"),
        matplotlib.lines.Line2D([0], [0], color="#666666", lw=1.2, alpha=0.7, label=f"Width ∝ |W| (max {vmax:.2f})"),
    ]
    ax_graph.legend(
        handles=graph_handles,
        frameon=False,
        fontsize=8.4,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.01),
    )

    # ── Panel B: Physiological Group x Class Mean |Weight| Matrix ───────────
    present_groups = sorted(
        set(concept_groups),
        key=lambda g: (_group_rank(g), g),
    )
    grp_mat = np.zeros((len(present_groups), C_cls), dtype=np.float64)
    grp_labels: List[str] = []
    for gi, grp in enumerate(present_groups):
        idxs = [k for k, g in enumerate(concept_groups) if g == grp]
        grp_mat[gi, :] = np.mean(np.abs(w_mat[:, idxs]), axis=1)
        base_lbl = _GROUP_DISPLAY_NAMES.get(grp, grp)
        grp_labels.append(f"{base_lbl} ({len(idxs)})")

    im = ax_grp.imshow(grp_mat, cmap="OrRd", aspect="auto", vmin=0.0, vmax=max(float(grp_mat.max()), 1e-4))
    ax_grp.set_xticks(np.arange(C_cls))
    ax_grp.set_xticklabels(class_names, fontsize=9.5, fontweight="bold")
    ax_grp.set_yticks(np.arange(len(present_groups)))
    ax_grp.set_yticklabels(grp_labels, fontsize=8.6)
    ax_grp.spines["top"].set_visible(True)
    ax_grp.spines["right"].set_visible(True)

    col_max = np.argmax(grp_mat, axis=0)
    thresh_dark = 0.58 * float(grp_mat.max())
    for gi in range(len(present_groups)):
        for ci in range(C_cls):
            val = grp_mat[gi, ci]
            is_best = (col_max[ci] == gi)
            ax_grp.text(
                ci,
                gi,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold" if is_best else "normal",
                color="white" if val >= thresh_dark else "#1a1a1a",
            )

    ax_grp.set_title(
        f"Physiological Group Importance Across All {K} Concepts",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax_grp, fraction=0.042, pad=0.03)
    cbar.set_label(f"Mean |{weight_unit}| per Group", fontsize=8.8)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "concept_class_relations.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_concept_pruning(pruning_path: Path, out_dir: Path) -> None:
    """Plot pruning curves, minimum concept set compression, and general Fold-10 / OOD performance."""
    if not pruning_path.exists():
        return
    payload = json.loads(pruning_path.read_text())
    pruns = payload.get("runs", [])
    if not pruns:
        return

    primary = next(
        (r for r in pruns if r.get("task") == "superdiagnostic" and r.get("concept_set") == "clinical_12lead"),
        pruns[0],
    )
    curves = primary.get("curves", {})
    full_k = int(primary["num_concepts_full"])
    full_auc = float(primary["full_refit"]["test_macro_auroc"])
    m1 = primary["minimum_sets"]["delta_0_010"]["best"]

    fig, ((ax00, ax01), (ax10, ax11)) = plt.subplots(
        2,
        2,
        figsize=(15.8, 10.2),
        gridspec_kw={"width_ratios": [1.12, 1.0], "height_ratios": [1.0, 1.0]},
    )

    # ── Panel A (Top-Left): Concept Pruning Curves ────────────────────────────
    method_styles = [
        ("greedy_forward", "Greedy Forward (Refit)", "#d62728", "-o", 1.0, 2.0),
        ("group_lasso", "Group-Lasso (Refit)", "#2ca02c", "-s", 0.9, 1.7),
        ("weight_refit", "Weight-Norm (Refit)", "#1f77b4", "--^", 0.85, 1.6),
        ("no_refit_weight", "Zero-Mask (No Refit)", "#7f7f7f", ":x", 0.8, 1.4),
    ]
    all_y: List[float] = [full_auc]
    for mkey, lbl, col, fmt, alpha, lw in method_styles:
        pts = sorted(curves.get(mkey, []), key=lambda p: int(p["k"]))
        if not pts:
            continue
        xs = [int(p["k"]) for p in pts]
        ys = [float(p["test_macro_auroc"]) for p in pts]
        all_y.extend(ys)
        ax00.plot(xs, ys, fmt, color=col, alpha=alpha, lw=lw, markersize=4.5, label=lbl)

    ax00.axhline(full_auc, color="#333333", linestyle="--", lw=1.1, label=f"Full {full_k}c ({full_auc:.3f})")
    ax00.axhline(full_auc - 0.01, color="#999999", linestyle=":", lw=1.0, label="Full − 0.01 AUROC")
    k_star = int(m1["k"])
    auc_star = float(m1["test_macro_auroc"])
    ax00.axvline(k_star, color="#d62728", linestyle=":", lw=1.2, alpha=0.8)
    ax00.scatter([k_star], [auc_star], s=110, facecolor="none", edgecolor="#111111", linewidth=1.8, zorder=6)

    top4 = ", ".join(m1["concepts"][:4])
    next4 = ", ".join(m1["concepts"][4:8])
    rem = len(m1["concepts"]) - 8
    top_lines = f"Top: {top4}"
    if next4:
        top_lines += f"\n     {next4}" + (f", +{rem} more" if rem > 0 else "")
    ood_m1 = m1.get("ood")
    if isinstance(ood_m1, dict) and "macro_avg_auroc" in ood_m1:
        perf_line = f"Fold-10 AUROC = {auc_star:.4f} | OOD = {float(ood_m1['macro_avg_auroc']):.4f}"
    else:
        perf_line = f"Fold-10 AUROC = {auc_star:.4f}"

    ax00.annotate(
        f"Min Set (Δ ≤ 0.01): k* = {k_star}/{full_k} ({100.0 * (1.0 - k_star / full_k):.0f}% fewer)\n"
        f"{perf_line}\n{top_lines}",
        xy=(k_star, auc_star),
        xytext=(min(k_star + max(4, full_k // 8), int(0.38 * full_k)), max(min(all_y) + 0.05, auc_star - 0.16)),
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff9f9", "edgecolor": "#d62728", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.0},
    )

    ax00.set_xlim(0, full_k + 2)
    y_lo = max(0.45, np.floor((min(all_y) - 0.03) * 20.0) / 20.0)
    ax00.set_ylim(y_lo, min(1.00, max(all_y) + 0.025))
    ax00.set_xlabel("Number of Retained Concepts (k)", fontsize=9.5)
    ax00.set_ylabel("PTB-XL Fold-10 Macro AUROC ↑", fontsize=9.5)
    ax00.set_title(
        f"Concept Pruning Curves ({primary.get('task')} · {primary.get('concept_set')})",
        fontsize=10.8,
        fontweight="bold",
    )
    ax00.grid(alpha=0.25)
    ax00.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8, loc="lower right")

    # Shared per-run labels & values for Panels B, C, D
    short_task = {"superdiagnostic": "Super", "subdiagnostic": "Sub", "rhythm": "Rhythm"}
    short_cset = {"clinical_12lead": "60c", "hybrid": "Hyb"}
    labels = [
        f"{short_task.get(r.get('task', ''), r.get('task', ''))}\n{short_cset.get(r.get('concept_set', ''), r.get('concept_set', ''))}"
        for r in pruns
    ]
    n_runs = len(pruns)
    include_mean = n_runs > 1
    if include_mean:
        labels.append(f"Mean\n(All {n_runs})")

    # ── Panel B (Top-Right): Minimum Concept Set Size Across Tasks ────────────
    full_ks = [float(r["num_concepts_full"]) for r in pruns]
    k1_vals = [float(r["minimum_sets"]["delta_0_010"]["best"]["k"]) for r in pruns]
    k2_vals = [float(r["minimum_sets"]["delta_0_020"]["best"]["k"]) for r in pruns]
    red1_pcts = [100.0 * (1.0 - k / fk) for k, fk in zip(k1_vals, full_ks)]
    red2_pcts = [100.0 * (1.0 - k / fk) for k, fk in zip(k2_vals, full_ks)]
    if include_mean:
        full_ks.append(float(np.mean(full_ks)))
        k1_vals.append(float(np.mean(k1_vals)))
        k2_vals.append(float(np.mean(k2_vals)))
        red1_pcts.append(float(np.mean(red1_pcts)))
        red2_pcts.append(float(np.mean(red2_pcts)))

    x = np.arange(len(labels))
    w = 0.26
    b_full = ax01.bar(x - w, full_ks, width=w, color="#4d4d4d", alpha=0.9, label="Full Concept Set (K)")
    b_k1 = ax01.bar(x, k1_vals, width=w, color="#d62728", alpha=0.9, label="Min Set (Δ ≤ 0.01 val AUROC)")
    b_k2 = ax01.bar(x + w, k2_vals, width=w, color="#1f77b4", alpha=0.9, label="Min Set (Δ ≤ 0.02 val AUROC)")

    for i, bar in enumerate(b_full):
        h = bar.get_height()
        is_mean = include_mean and i == len(labels) - 1
        ax01.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{h:.1f}" if is_mean else f"{int(round(h))}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if is_mean else "normal",
            rotation=90,
            color="#222222",
        )
    for bars, reds in ((b_k1, red1_pcts), (b_k2, red2_pcts)):
        for i, (bar, red_pct) in enumerate(zip(bars, reds)):
            h = bar.get_height()
            is_mean = include_mean and i == len(labels) - 1
            k_txt = f"{h:.1f}" if is_mean else f"{int(round(h))}"
            ax01.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.5,
                f"{k_txt} (−{red_pct:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if is_mean else "normal",
                rotation=90,
                color="#222222",
            )

    if include_mean:
        ax01.axvline(n_runs - 0.5, color="#888888", linestyle="--", lw=1.0, alpha=0.7)
    ax01.set_xticks(x)
    ax01.set_xticklabels(labels, fontsize=8.6)
    ax01.set_ylim(0, max(full_ks) * 1.48)
    ax01.set_ylabel("Concepts Required (k*)", fontsize=9.5)
    ax01.set_title("Minimum Concept Set Size Across Tasks", fontsize=10.8, fontweight="bold")
    ax01.grid(axis="y", alpha=0.25)
    ax01.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8, loc="upper right")

    def _plot_perf_bars(
        ax: plt.Axes,
        v_full: List[float],
        v_k1: List[float],
        v_k2: List[float],
        title: str,
        ylabel: str,
        summary_prefix: str,
    ) -> None:
        vf = list(v_full)
        v1 = list(v_k1)
        v2 = list(v_k2)
        if include_mean:
            vf.append(float(np.mean(vf)))
            v1.append(float(np.mean(v1)))
            v2.append(float(np.mean(v2)))

        bf = ax.bar(x - w, vf, width=w, color="#4d4d4d", alpha=0.9, label="Full Concept Set (K)")
        b1 = ax.bar(x, v1, width=w, color="#d62728", alpha=0.9, label="Min Set (Δ ≤ 0.01 val AUROC)")
        b2 = ax.bar(x + w, v2, width=w, color="#1f77b4", alpha=0.9, label="Min Set (Δ ≤ 0.02 val AUROC)")

        all_vals = vf + v1 + v2
        p_lo = max(0.0, np.floor((min(all_vals) - 0.025) * 20.0) / 20.0)
        p_hi = min(1.02, max(all_vals) + 0.085)
        offset = max(0.002, (p_hi - p_lo) * 0.012)

        for bars in (bf, b1, b2):
            for i, bar in enumerate(bars):
                h = bar.get_height()
                is_mean = include_mean and i == len(labels) - 1
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + offset,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if is_mean else "normal",
                    rotation=90,
                    color="#222222",
                )

        if include_mean:
            ax.axvline(n_runs - 0.5, color="#888888", linestyle="--", lw=1.0, alpha=0.7)
            mf, m1_v, m2_v = vf[-1], v1[-1], v2[-1]
            ax.text(
                0.02,
                0.96,
                f"{summary_prefix}: Full {mf:.4f} → Min(0.01) {m1_v:.4f} (Δ {m1_v - mf:+.4f}) | Min(0.02) {m2_v:.4f} (Δ {m2_v - mf:+.4f})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.6,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8f9fa", "edgecolor": "#bbbbbb", "alpha": 0.94},
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.6)
        ax.set_ylim(p_lo, p_hi)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    # ── Panel C (Bottom-Left): In-Distribution Fold-10 Macro AUROC ────────────
    auc_fulls = [float(r["full_refit"]["test_macro_auroc"]) for r in pruns]
    auc_k1s = [float(r["minimum_sets"]["delta_0_010"]["best"]["test_macro_auroc"]) for r in pruns]
    auc_k2s = [float(r["minimum_sets"]["delta_0_020"]["best"]["test_macro_auroc"]) for r in pruns]
    _plot_perf_bars(
        ax10,
        auc_fulls,
        auc_k1s,
        auc_k2s,
        title="Min-Set Performance: PTB-XL Fold-10 Macro AUROC",
        ylabel="PTB-XL Fold-10 Macro AUROC ↑",
        summary_prefix="Mean Fold-10",
    )

    # ── Panel D (Bottom-Right): Zero-Shot OOD Macro AUROC (or F1 fallback) ────
    has_ood = all(
        isinstance(r.get("full_refit", {}).get("ood"), dict)
        and "macro_avg_auroc" in r["full_refit"]["ood"]
        and isinstance(r["minimum_sets"]["delta_0_010"]["best"].get("ood"), dict)
        and "macro_avg_auroc" in r["minimum_sets"]["delta_0_010"]["best"]["ood"]
        and isinstance(r["minimum_sets"]["delta_0_020"]["best"].get("ood"), dict)
        and "macro_avg_auroc" in r["minimum_sets"]["delta_0_020"]["best"]["ood"]
        for r in pruns
    )
    if has_ood:
        d_full = [float(r["full_refit"]["ood"]["macro_avg_auroc"]) for r in pruns]
        d_k1 = [float(r["minimum_sets"]["delta_0_010"]["best"]["ood"]["macro_avg_auroc"]) for r in pruns]
        d_k2 = [float(r["minimum_sets"]["delta_0_020"]["best"]["ood"]["macro_avg_auroc"]) for r in pruns]
        d_title = "Min-Set Generalization: Zero-Shot OOD Macro AUROC (117.9k ECGs)"
        d_ylabel = "Mean Zero-Shot OOD Macro AUROC ↑"
        d_prefix = "Mean OOD"
    else:
        d_full = [float(r["full_refit"]["test_macro_f1"]) for r in pruns]
        d_k1 = [float(r["minimum_sets"]["delta_0_010"]["best"]["test_macro_f1"]) for r in pruns]
        d_k2 = [float(r["minimum_sets"]["delta_0_020"]["best"]["test_macro_f1"]) for r in pruns]
        d_title = "Min-Set Performance: PTB-XL Fold-10 Macro F1"
        d_ylabel = "PTB-XL Fold-10 Macro F1 ↑"
        d_prefix = "Mean F1"

    _plot_perf_bars(
        ax11,
        d_full,
        d_k1,
        d_k2,
        title=d_title,
        ylabel=d_ylabel,
        summary_prefix=d_prefix,
    )

    fig.tight_layout()
    fig.savefig(out_dir / "concept_pruning.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_100hz_vs_500hz(runs: List[dict], out_dir: Path) -> None:
    """Plot paired 100 Hz vs. native 500 Hz Fold-10 Macro AUROC, Concept r, and OOD Macro AUROC."""
    runs_500 = [r for r in runs if _run_input_sr(r) == 500]
    if not runs_500:
        return
    by_100 = {
        (r.get("task"), r.get("concept_set"), r.get("model_type")): r
        for r in runs
        if _run_input_sr(r) == 100
    }
    pairs: List[Tuple[str, dict, dict]] = []
    short_task = {"superdiagnostic": "Super", "subdiagnostic": "Sub", "rhythm": "Rhy"}
    short_mod = {
        "cbm_independent": "Ind",
        "cbm_sequential": "Seq",
        "cbm_joint": "Joint",
        "cem": "CEM",
        "multitask": "MT",
        "blackbox": "BB",
    }
    for r5 in runs_500:
        key = (r5.get("task"), r5.get("concept_set"), r5.get("model_type"))
        r1 = by_100.get(key)
        if r1 is None:
            continue
        lbl = f"{short_task.get(str(r5.get('task')), r5.get('task'))}·{short_mod.get(str(r5.get('model_type')), r5.get('model_type'))}"
        pairs.append((lbl, r1, r5))

    if not pairs:
        return

    labels = [p[0] for p in pairs]
    auc_100 = [p[1]["ptbxl_test"].get("overall", {}).get("macro_auroc", np.nan) for p in pairs]
    auc_500 = [p[2]["ptbxl_test"].get("overall", {}).get("macro_auroc", np.nan) for p in pairs]
    rc_100 = [p[1]["ptbxl_test"].get("concepts", {}).get("continuous_r", np.nan) for p in pairs]
    rc_500 = [p[2]["ptbxl_test"].get("concepts", {}).get("continuous_r", np.nan) for p in pairs]
    ood_100 = [(p[1].get("ood") or {}).get("macro_avg", {}).get("macro_auroc", np.nan) for p in pairs]
    ood_500 = [(p[2].get("ood") or {}).get("macro_avg", {}).get("macro_auroc", np.nan) for p in pairs]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))
    x = np.arange(len(labels))
    w = 0.36

    specs = [
        (axes[0], auc_100, auc_500, "PTB-XL Fold-10 Macro AUROC ↑", "Macro AUROC ↑", 0.80, 1.00),
        (axes[1], rc_100, rc_500, "Signal Concept Fidelity (Pearson r) ↑", "Concept r ↑", 0.55, 0.96),
        (axes[2], ood_100, ood_500, "Zero-Shot OOD Macro AUROC (117.9k) ↑", "OOD Macro AUROC ↑", 0.78, 0.98),
    ]
    for ax, v1, v5, title, ylab, ylo, yhi in specs:
        ax.bar(x - w / 2, v1, width=w, color="#4e79a7", label="100 Hz (12×1000)", alpha=0.92)
        ax.bar(x + w / 2, v5, width=w, color="#e15759", label="500 Hz (12×5000)", alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.3)
        ax.set_ylabel(ylab, fontsize=9.0)
        ax.set_ylim(ylo, yhi)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, frameon=False, fontsize=9.2, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_dir / "comparison_100hz_vs_500hz.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_concept_task_relationships(rel_path: Path, out_dir: Path) -> None:
    """Plot 11-Group Standalone AUROC & LOGO Importance Drops across clinical_12lead."""
    data = json.loads(rel_path.read_text())
    groups = list((data.get("predictive_power") or {}).get("groups", {}).values())
    if not groups:
        return

    groups_sorted = sorted(groups, key=lambda g: float(g["standalone"].get("ptbxl_test_macro_auroc") or 0.0))
    labels = [f"{g['label']} ({g['n_concepts']})" for g in groups_sorted]
    st_ptb = [float(g["standalone"].get("ptbxl_test_macro_auroc") or 0.0) for g in groups_sorted]
    st_ood = [float(g["standalone"].get("ood_macro_avg_auroc") or 0.0) for g in groups_sorted]
    lo_drop = [float(g.get("logo_macro_auroc_drop") or 0.0) for g in groups_sorted]
    cnames = list(data.get("class_names") or ["NORM", "MI", "STTC", "CD", "HYP"])
    drop_mat = np.array(
        [[float((g.get("logo_per_class_drop") or {}).get(cn) or 0.0) for cn in cnames] for g in reversed(groups_sorted)],
        dtype=np.float64,
    )
    labels_rev = list(reversed(labels))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.15, 0.95, 1.0]})
    y = np.arange(len(labels))
    h = 0.36

    axes[0].barh(y - h / 2, st_ptb, height=h, color="#1f77b4", label="PTB-XL Fold 10", alpha=0.92)
    axes[0].barh(y + h / 2, st_ood, height=h, color="#2ca02c", label="OOD Avg (117.9k)", alpha=0.88)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.4)
    axes[0].set_xlim(0.48, 0.92)
    axes[0].set_xlabel("Standalone Macro AUROC ↑", fontsize=9.0)
    axes[0].set_title("Standalone 11-Group Predictive Power", fontsize=10.2, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.0, loc="lower right")
    axes[0].grid(axis="x", alpha=0.25)

    cols = ["#d62728" if v >= 0 else "#4e79a7" for v in lo_drop]
    axes[1].barh(y, lo_drop, height=0.58, color=cols, alpha=0.90)
    axes[1].axvline(0.0, color="#333333", lw=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("LOGO Macro AUROC Drop (+Δ = Unique Info)", fontsize=9.0)
    axes[1].set_title("Leave-One-Group-Out Importance", fontsize=10.2, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25)

    vmax = max(float(np.max(np.abs(drop_mat))), 1e-3)
    im = axes[2].imshow(drop_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[2].set_xticks(np.arange(len(cnames)))
    axes[2].set_xticklabels(cnames, fontsize=9.0, fontweight="bold")
    axes[2].set_yticks(np.arange(len(labels_rev)))
    axes[2].set_yticklabels(labels_rev, fontsize=8.0)
    axes[2].set_title("Per-Class LOGO AUROC Drop", fontsize=10.2, fontweight="bold")
    for gi in range(len(labels_rev)):
        for ci in range(len(cnames)):
            val = drop_mat[gi, ci]
            axes[2].text(
                ci, gi, f"{val:+.3f}", ha="center", va="center", fontsize=7.4,
                color="#ffffff" if abs(val) > 0.6 * vmax else "#1a1a1a",
            )
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.045, pad=0.03)
    cbar.set_label("AUROC Drop", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "concept_task_relationships.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def render_all_plots(
    summary_path: Path,
    out_dir: Path,
    runs_dir: Optional[Path] = None,
    relationships_path: Optional[Path] = None,
) -> List[Path]:
    """Render all publication figures from ``summary.json`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(summary_path.read_text())
    runs = summary.get("runs", [])
    eff_runs_dir = runs_dir
    if eff_runs_dir is None and summary.get("runs_dir"):
        eff_runs_dir = Path(summary["runs_dir"])

    plot_ptbxl_benchmark(runs, out_dir)
    plot_ood_generalization(runs, out_dir)
    plot_intervention_curves(runs, out_dir)
    plot_condition_concept_attributions(runs, out_dir)
    plot_subdiagnostic_rhythm_breakdown(runs, out_dir)
    plot_sota_comparison(runs, out_dir)
    plot_leakage_and_probes(runs, out_dir)
    plot_all_tasks_overview(runs, out_dir)
    plot_concept_class_relations(runs, out_dir, runs_dir=eff_runs_dir)
    plot_100hz_vs_500hz(runs, out_dir)

    pruning_path = summary_path.parent / "concept_pruning.json"
    if pruning_path.exists():
        plot_concept_pruning(pruning_path, out_dir)

    eff_rel = relationships_path or (summary_path.parent / "concept_task_relationships.json")
    if eff_rel.exists():
        plot_concept_task_relationships(eff_rel, out_dir)

    expected = [
        "benchmark_ptbxl.png",
        "ood_generalization.png",
        "intervention_curves.png",
        "condition_concept_attributions.png",
        "subdiagnostic_rhythm_breakdown.png",
        "sota_comparison.png",
        "leakage_and_probes.png",
        "all_tasks_overview.png",
        "concept_class_relations.png",
        "concept_pruning.png",
        "comparison_100hz_vs_500hz.png",
        "concept_task_relationships.png",
    ]
    return [out_dir / name for name in expected if (out_dir / name).exists()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render publication-grade benchmark figures.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/full"))
    parser.add_argument("--summary", type=Path, default=Path("experiments/results/summary.json"))
    parser.add_argument("--relationships", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()
    created = render_all_plots(
        args.summary,
        args.out_dir,
        runs_dir=args.runs_dir,
        relationships_path=args.relationships,
    )
    print(f"Rendered {len(created)} plots into {args.out_dir}: {[p.name for p in created]}")


if __name__ == "__main__":
    main()
