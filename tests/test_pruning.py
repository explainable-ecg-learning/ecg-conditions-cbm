"""Unit tests for T16: zero-leakage concept pruning, minimum-set discovery, and visualization."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.prune_concepts import prune_concept_arrays, write_pruning_summary
from src.visualize import plot_concept_pruning


def _make_synthetic_concept_problem(
    seed: int = 123,
    n_train: int = 240,
    n_val: int = 120,
    n_test: int = 120,
    K: int = 12,
):
    rng = np.random.default_rng(seed)
    c_tr = rng.normal(0.0, 1.0, size=(n_train, K)).astype(np.float32)
    c_va = rng.normal(0.0, 1.0, size=(n_val, K)).astype(np.float32)
    c_te = rng.normal(0.0, 1.0, size=(n_test, K)).astype(np.float32)

    # Only concepts {1, 4, 9} drive the 3 multi-label conditions; remaining 9 are pure noise.
    def _labels(c: np.ndarray) -> np.ndarray:
        y0 = (2.2 * c[:, 1] - 1.4 * c[:, 4] + rng.normal(0, 0.25, len(c))) > 0.0
        y1 = (2.5 * c[:, 4] + 1.5 * c[:, 9] + rng.normal(0, 0.25, len(c))) > 0.0
        y2 = (-2.3 * c[:, 9] + 1.2 * c[:, 1] + rng.normal(0, 0.25, len(c))) > 0.0
        return np.stack([y0, y1, y2], axis=1).astype(np.float32)

    return c_tr, _labels(c_tr), c_va, _labels(c_va), c_te, _labels(c_te)


class TestConceptPruning(unittest.TestCase):
    def test_recovers_true_minimal_concept_set(self) -> None:
        c_tr, y_tr, c_va, y_va, c_te, y_te = _make_synthetic_concept_problem()
        K = c_tr.shape[1]
        cnames = [f"C{i}" for i in range(K)]
        cgroups = ["1_wave_presence" if i < 6 else "8_territorial_st_t" for i in range(K)]
        cls_names = ["COND_A", "COND_B", "COND_C"]

        res = prune_concept_arrays(
            c_train_np=c_tr,
            y_train_np=y_tr,
            c_val_np=c_va,
            y_val_np=y_va,
            c_test_np=c_te,
            y_test_np=y_te,
            is_clean_test=np.ones(len(c_te), dtype=np.int64),
            concept_names=cnames,
            concept_groups=cgroups,
            class_names=cls_names,
            device=torch.device("cpu"),
            greedy_k_max=8,
            seed=42,
        )
        m1 = res["minimum_sets"]["delta_0_010"]["best"]
        self.assertLessEqual(int(m1["k"]), 4)
        self.assertTrue({1, 4, 9}.issubset(set(m1["indices"])))
        self.assertGreater(float(m1["test_macro_auroc"]), 0.90)

        # Verify serialization & pruning figure rendering (single-run no-OOD fallback & multi-run w/ OOD)
        res["run_name"] = "superdiagnostic_clinical_12lead_cbm_sequential"
        res["task"] = "superdiagnostic"
        res["concept_set"] = "clinical_12lead"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jp, mp = write_pruning_summary([res], tmp_dir)
            self.assertTrue(jp.exists())
            self.assertTrue(mp.exists())
            plot_concept_pruning(jp, tmp_dir)
            self.assertTrue((tmp_dir / "concept_pruning.png").exists())

            # Also cover multi-run + OOD 2x2 rendering path
            res_ood = json.loads(json.dumps(res))
            res_ood["full_refit"]["ood"] = {"macro_avg_auroc": 0.90, "macro_avg_f1": 0.72}
            res_ood["minimum_sets"]["delta_0_010"]["best"]["ood"] = {"macro_avg_auroc": 0.89, "macro_avg_f1": 0.70}
            res_ood["minimum_sets"]["delta_0_020"]["best"]["ood"] = {"macro_avg_auroc": 0.88, "macro_avg_f1": 0.69}
            res_ood2 = json.loads(json.dumps(res_ood))
            res_ood2["run_name"] = "rhythm_hybrid_cbm_sequential"
            res_ood2["task"] = "rhythm"
            res_ood2["concept_set"] = "hybrid"
            multi_jp = tmp_dir / "concept_pruning_multi.json"
            multi_jp.write_text(json.dumps({"n_runs": 2, "runs": [res_ood, res_ood2]}))
            ood_out = tmp_dir / "ood_plot"
            ood_out.mkdir()
            plot_concept_pruning(multi_jp, ood_out)
            self.assertTrue((ood_out / "concept_pruning.png").exists())

    def test_zero_test_leakage_in_selection(self) -> None:
        c_tr, y_tr, c_va, y_va, c_te, y_te = _make_synthetic_concept_problem(seed=99)
        K = c_tr.shape[1]
        cnames = [f"C{i}" for i in range(K)]
        cgroups = ["1_wave_presence"] * K
        cls_names = ["A", "B", "C"]

        res_clean = prune_concept_arrays(
            c_tr, y_tr, c_va, y_va, c_te, y_te, np.ones(len(c_te), dtype=np.int64),
            cnames, cgroups, cls_names, device=torch.device("cpu"), greedy_k_max=6, seed=7,
        )
        # Completely invert held-out test labels: selected indices and k* MUST remain identical.
        res_corrupt = prune_concept_arrays(
            c_tr, y_tr, c_va, y_va, c_te, 1.0 - y_te, np.ones(len(c_te), dtype=np.int64),
            cnames, cgroups, cls_names, device=torch.device("cpu"), greedy_k_max=6, seed=7,
        )
        self.assertEqual(res_clean["greedy_ordered_concepts"], res_corrupt["greedy_ordered_concepts"])
        self.assertEqual(res_clean["weight_ordered_concepts"], res_corrupt["weight_ordered_concepts"])
        self.assertEqual(
            res_clean["minimum_sets"]["delta_0_010"]["best"]["indices"],
            res_corrupt["minimum_sets"]["delta_0_010"]["best"]["indices"],
        )


if __name__ == "__main__":
    unittest.main()
