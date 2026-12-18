"""Unit and integration tests for T7-T8: evaluation, OOD masked eval, interventions, probes, and visualization."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.collect_results import collect_results
from src.concepts.schema import ConceptNormalizer, get_concept_schema
from src.eval_ood import evaluate_ood, evaluate_ood_cohort_arrays
from src.evaluate import (
    compute_concept_metrics,
    compute_leakage_probes,
    compute_multilabel_metrics,
    evaluate_run,
    run_interventions_and_counterfactuals,
)
from src.models.cbm import ECGConditionModel
from src.visualize import render_all_plots

DEV_CACHE = Path("data/cache/dev")


def _first_existing(*candidates: Path) -> Path:
    for p in candidates:
        if (p / "best_model.pt").exists():
            return p
    return candidates[0]


DEV_RUN_SEQUENTIAL = _first_existing(
    Path("runs/smoke_cbm_sequential"),
    Path("runs/dev/superdiagnostic_clinical_12lead_cbm_sequential"),
)
DEV_RUN_CEM = _first_existing(
    Path("runs/smoke_cem"),
    Path("runs/dev/superdiagnostic_clinical_12lead_cem"),
)


class TestEvalMetricsAndProbes(unittest.TestCase):
    def test_multilabel_metrics_and_bootstrap_ci(self) -> None:
        rng = np.random.default_rng(123)
        N, C = 120, 5
        class_names = ["NORM", "MI", "STTC", "CD", "HYP"]
        y_true = (rng.random((N, C)) > 0.7).astype(np.float32)
        y_prob = np.clip(0.15 + 0.7 * y_true + rng.normal(0.0, 0.15, size=(N, C)), 0.01, 0.99).astype(np.float32)
        ep_std = np.abs(rng.normal(0.05, 0.02, size=(N, C))).astype(np.float32)
        al_std = np.sqrt(y_prob * (1.0 - y_prob)).astype(np.float32)
        ent = -(y_prob * np.log(y_prob) + (1.0 - y_prob) * np.log(1.0 - y_prob)).astype(np.float32)

        res = compute_multilabel_metrics(
            y_true,
            y_prob,
            class_names=class_names,
            thresholds=np.full(C, 0.5, dtype=np.float32),
            epistemic_std=ep_std,
            aleatoric_std=al_std,
            predictive_entropy=ent,
            n_boot=25,
        )
        self.assertGreater(res["macro_auroc"], 0.85)
        self.assertGreater(res["micro_auroc"], 0.85)
        self.assertGreater(res["macro_auprc"], 0.70)
        self.assertGreater(res["macro_f1"], 0.65)
        self.assertIn("macro_auroc_ci95", res)
        self.assertEqual(len(res["macro_auroc_ci95"]), 2)
        self.assertLessEqual(res["macro_auroc_ci95"][0], res["macro_auroc"])
        self.assertLessEqual(res["macro_auroc"], res["macro_auroc_ci95"][1])
        self.assertIn("uncertainty", res)
        self.assertIn("predictive_err_det_auroc_micro", res["uncertainty"])
        self.assertEqual(set(res["per_class"].keys()), set(class_names))

    def test_ood_masked_eval_excludes_unmapped_classes(self) -> None:
        rng = np.random.default_rng(7)
        N, C = 80, 5
        class_names = ["NORM", "MI", "STTC", "CD", "HYP"]
        y_true = (rng.random((N, C)) > 0.6).astype(np.float32)
        y_prob = np.clip(0.2 + 0.65 * y_true + rng.normal(0.0, 0.12, size=(N, C)), 0.01, 0.99).astype(np.float32)
        # Only NORM and CD mapped in this synthetic cohort; MI/STTC/HYP unmapped (mask=0)
        t_mask = np.zeros((N, C), dtype=np.float32)
        t_mask[:, 0] = 1.0
        t_mask[:, 3] = 1.0
        # Corrupt unmapped targets to verify they are ignored completely
        y_true[:, 1] = 1.0
        y_prob[:, 1] = 0.0

        res = evaluate_ood_cohort_arrays(
            model_type="cbm_sequential",
            y_true=y_true,
            y_prob=y_prob,
            target_mask=t_mask,
            class_names=class_names,
            thresholds=np.full(C, 0.5, dtype=np.float32),
            n_boot=15,
        )
        self.assertFalse(res["per_class"]["MI"]["mapped"])
        self.assertFalse(res["per_class"]["STTC"]["mapped"])
        self.assertFalse(res["per_class"]["HYP"]["mapped"])
        self.assertTrue(res["per_class"]["NORM"]["mapped"])
        self.assertTrue(res["per_class"]["CD"]["mapped"])
        self.assertGreater(res["macro_auroc"], 0.85)

    def test_concept_metrics_all_kinds(self) -> None:
        schema = get_concept_schema("hybrid", task="superdiagnostic")
        rng = np.random.default_rng(11)
        N, K = 60, schema.num_concepts
        c_gt_raw = np.zeros((N, K), dtype=np.float32)
        c_mask = np.ones((N, K), dtype=np.float32)
        for k, spec in enumerate(schema.specs):
            if spec.kind in {"presence", "binary"}:
                c_gt_raw[:, k] = (rng.random(N) > 0.5).astype(np.float32)
            elif spec.kind == "angle_deg":
                c_gt_raw[:, k] = rng.uniform(-90.0, 90.0, size=N).astype(np.float32)
            else:
                c_gt_raw[:, k] = rng.uniform(spec.clamp_lo, spec.clamp_hi, size=N).astype(np.float32)
        norm = ConceptNormalizer(schema).fit(c_gt_raw, c_mask)
        c_gt_norm = norm.transform(c_gt_raw, c_mask)
        c_act = c_gt_norm.copy()
        for k, spec in enumerate(schema.specs):
            if spec.kind in {"presence", "binary"}:
                c_act[:, k] = np.where(c_gt_norm[:, k] > 0.5, 0.9, 0.1)
            else:
                c_act[:, k] = c_gt_norm[:, k] + rng.normal(0.0, 0.05, size=N).astype(np.float32)

        cm = compute_concept_metrics(schema, norm, c_act, c_gt_norm, c_gt_raw, c_mask)
        self.assertGreater(cm["continuous_r"], 0.95)
        self.assertGreater(cm["presence_f1"], 0.99)
        self.assertGreater(cm["binary_f1"], 0.99)
        self.assertLess(cm["angle_mae_deg"], 10.0)

    def test_interventions_excess_leakage_counterfactuals_and_probes(self) -> None:
        rng = np.random.default_rng(99)
        torch.manual_seed(99)
        schema = get_concept_schema("minimal", task="superdiagnostic")
        class_names = ["NORM", "MI", "STTC", "CD", "HYP"]
        N, K, C = 80, schema.num_concepts, len(class_names)

        # Build synthetic CEM model (small base_channels for fast CPU test)
        model = ECGConditionModel(
            model_type="cem",
            schema=schema,
            task="superdiagnostic",
            num_classes=C,
            base_channels=16,
            emb_size=8,
        )
        model.eval()

        c_gt = rng.normal(0.0, 1.0, size=(N, K)).astype(np.float32)
        for k, s in enumerate(schema.specs):
            if s.kind == "presence":
                c_gt[:, k] = (rng.random(N) > 0.5).astype(np.float32)
        c_hat = c_gt + rng.normal(0.0, 0.3, size=(N, K)).astype(np.float32)
        for k, s in enumerate(schema.specs):
            if s.kind == "presence":
                c_hat[:, k] = np.clip(c_hat[:, k], 0.05, 0.95)

        c_mask = np.ones((N, K), dtype=np.float32)
        c_std = np.abs(rng.normal(0.3, 0.1, size=(N, K))).astype(np.float32)
        c_pos = rng.normal(0.0, 1.0, size=(N, K, 8)).astype(np.float32)
        c_neg = rng.normal(0.0, 1.0, size=(N, K, 8)).astype(np.float32)

        with torch.no_grad():
            cem_mixed = model.cem_layer.mix(
                torch.from_numpy(c_pos),
                torch.from_numpy(c_neg),
                torch.from_numpy(c_hat),
            ).numpy()

        # Construct y_true correlated with c_gt[:, 0] and cem_mixed[:, 0]
        signal_score = 1.5 * c_gt[:, 0] + 0.5 * cem_mixed[:, 0]
        y_true = np.stack(
            [(signal_score + rng.normal(0.0, 0.5, size=N) > 0.0).astype(np.float32) for _ in range(C)],
            axis=1,
        )

        preds = {
            "y_true": y_true,
            "target_mask": np.ones((N, C), dtype=np.float32),
            "c_act": c_hat,
            "c_gt_norm": c_gt,
            "c_mask": c_mask,
            "c_total_std": c_std,
            "cem_c_pos": c_pos,
            "cem_c_neg": c_neg,
            "cem_mixed": cem_mixed,
        }

        curves, excess, cf = run_interventions_and_counterfactuals(
            model, preds, class_names, np.full(C, 0.5, dtype=np.float32), torch.device("cpu"), batch_size=32
        )
        self.assertEqual(len(curves["uncertainty"]), 6)
        self.assertEqual(len(curves["random"]), 6)
        self.assertEqual(len(curves["clinical_group"]), 6)
        self.assertGreater(len(curves["per_group"]), 0)
        self.assertIn("excess_macro_auroc_delta", excess)
        self.assertEqual(np.asarray(cf["signed_matrix"]).shape, (C, K))
        self.assertEqual(np.asarray(cf["abs_matrix"]).shape, (C, K))
        self.assertEqual(set(cf["top_drivers_per_condition"].keys()), set(class_names))

        probes = compute_leakage_probes("cem", preds)
        self.assertIn("concept_ois", probes)
        self.assertIn("ois_excess", probes["concept_ois"])
        self.assertIn("embedding_residual_probe", probes)
        rp = probes["embedding_residual_probe"]
        self.assertIn("linear_residual_gain", rp)
        self.assertIn("mlp_residual_gain", rp)

    def test_collect_results_and_visualize_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            out_dir = root / "results"
            assets_dir = root / "assets"

            # Populate minimal synthetic run folders covering superdiagnostic, subdiagnostic, rhythm
            specs = [
                ("superdiagnostic_minimal_cbm_sequential", "superdiagnostic", "minimal", "cbm_sequential", ["NORM", "MI", "STTC", "CD", "HYP"]),
                ("superdiagnostic_clinical_12lead_cbm_sequential", "superdiagnostic", "clinical_12lead", "cbm_sequential", ["NORM", "MI", "STTC", "CD", "HYP"]),
                ("superdiagnostic_clinical_12lead_cem", "superdiagnostic", "clinical_12lead", "cem", ["NORM", "MI", "STTC", "CD", "HYP"]),
                ("superdiagnostic_blackbox", "superdiagnostic", "clinical_12lead", "blackbox", ["NORM", "MI", "STTC", "CD", "HYP"]),
                ("subdiagnostic_clinical_12lead_cbm_sequential", "subdiagnostic", "clinical_12lead", "cbm_sequential", ["AMI", "IMI", "LVH"]),
                ("rhythm_clinical_12lead_cem", "rhythm", "clinical_12lead", "cem", ["AFIB", "SR", "STACH"]),
            ]
            for rname, task, cset, mtype, cnames in specs:
                rdir = runs_dir / rname
                rdir.mkdir(parents=True)
                pc = {c: {"mapped": True, "auroc": 0.88, "f1": 0.72} for c in cnames}
                ptb_payload = {
                    "task": task,
                    "concept_set": cset,
                    "model_type": mtype,
                    "num_classes": len(cnames),
                    "class_names": cnames,
                    "overall": {
                        "macro_auroc": 0.89,
                        "micro_auroc": 0.91,
                        "macro_auprc": 0.76,
                        "macro_f1": 0.71,
                        "mean_ece": 0.03,
                        "mean_brier": 0.09,
                        "per_class": pc,
                    },
                    "clean_0": {"macro_auroc": 0.90},
                    "concepts": {"continuous_r": 0.82} if mtype != "blackbox" else {},
                }
                if mtype in {"cbm_sequential", "cem"} and task == "superdiagnostic":
                    ptb_payload["interventions"] = {
                        "uncertainty": [{"fraction": f, "macro_auroc": 0.88 + 0.04 * f, "macro_f1": 0.70 + 0.05 * f} for f in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]],
                        "random": [{"fraction": f, "macro_auroc": 0.88 + 0.02 * f, "macro_f1": 0.70 + 0.02 * f} for f in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]],
                        "clinical_group": [{"fraction": f, "macro_auroc": 0.88 + 0.03 * f, "macro_f1": 0.70 + 0.04 * f} for f in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]],
                    }
                    ptb_payload["excess_leakage"] = {"excess_macro_auroc_delta": 0.01}
                    ptb_payload["concept_ois"] = {"ois_excess": 0.02}
                    ptb_payload["counterfactual_attributions"] = {
                        "class_names": cnames,
                        "concept_names": [f"C{i}" for i in range(8)],
                        "signed_matrix": np.random.default_rng(0).normal(0, 0.1, (len(cnames), 8)).tolist(),
                        "abs_matrix": np.abs(np.random.default_rng(0).normal(0, 0.1, (len(cnames), 8))).tolist(),
                    }
                if mtype == "cem":
                    ptb_payload["embedding_residual_probe"] = {
                        "linear_macro_auroc_c_gt": 0.81,
                        "linear_macro_auroc_with_emb": 0.86,
                        "linear_residual_gain": 0.05,
                        "mlp_macro_auroc_c_gt": 0.82,
                        "mlp_macro_auroc_with_emb": 0.88,
                        "mlp_residual_gain": 0.06,
                    }
                (rdir / "eval_ptbxl_test.json").write_text(json.dumps(ptb_payload))

                ood_payload = {
                    "cohorts": {
                        "georgia_ecg": {"conditions": {"macro_auroc": 0.85, "macro_f1": 0.67}, "concepts": {"continuous_r": 0.79}},
                        "chapman_shaoxing": {"conditions": {"macro_auroc": 0.86, "macro_f1": 0.68}, "concepts": {"continuous_r": 0.80}},
                        "code15": {"conditions": {"macro_auroc": 0.84, "macro_f1": 0.66}, "concepts": {"continuous_r": 0.77}},
                    },
                    "macro_avg": {"macro_auroc": 0.85, "concept_continuous_r": 0.79},
                }
                (rdir / "eval_ood.json").write_text(json.dumps(ood_payload))

            summary = collect_results(runs_dir, out_dir)
            self.assertEqual(summary["n_runs"], len(specs))
            self.assertTrue((out_dir / "summary.json").exists())
            self.assertTrue((out_dir / "summary.md").exists())

            created = render_all_plots(out_dir / "summary.json", assets_dir)
            self.assertEqual(
                {p.name for p in created},
                {
                    "benchmark_ptbxl.png",
                    "ood_generalization.png",
                    "intervention_curves.png",
                    "condition_concept_attributions.png",
                    "subdiagnostic_rhythm_breakdown.png",
                    "sota_comparison.png",
                    "leakage_and_probes.png",
                    "all_tasks_overview.png",
                    "concept_class_relations.png",
                },
            )


class TestDevCheckpointIntegration(unittest.TestCase):
    @unittest.skipUnless((DEV_RUN_SEQUENTIAL / "best_model.pt").exists(), "Dev cbm_sequential checkpoint not built yet.")
    def test_dev_sequential_eval_and_ood(self) -> None:
        res = evaluate_run(DEV_RUN_SEQUENTIAL, DEV_CACHE, split="test", n_mc=3, n_boot=20, batch_size=64)
        self.assertIn("overall", res)
        self.assertIn("clean_0", res)
        self.assertIn("interventions", res)
        self.assertIn("excess_leakage", res)
        self.assertIn("concept_ois", res)
        self.assertIn("counterfactual_attributions", res)

        ood = evaluate_ood(DEV_RUN_SEQUENTIAL, DEV_CACHE, batch_size=64, n_boot=20)
        self.assertEqual(set(ood["cohorts"].keys()), {"georgia_ecg", "chapman_shaoxing", "code15"})

    @unittest.skipUnless((DEV_RUN_CEM / "best_model.pt").exists(), "Dev cem checkpoint not built yet.")
    def test_dev_cem_residual_probe(self) -> None:
        res = evaluate_run(DEV_RUN_CEM, DEV_CACHE, split="test", n_mc=3, n_boot=20, batch_size=64)
        self.assertIn("embedding_residual_probe", res)
        rp = res["embedding_residual_probe"]
        self.assertIn("linear_residual_gain", rp)
        self.assertIn("mlp_residual_gain", rp)


if __name__ == "__main__":
    unittest.main()
