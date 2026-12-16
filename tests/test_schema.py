"""Unit tests for T2: concept schemas, normalizer, interventions, extractor, and multi-label metrics."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.concepts.extractor import extract_concepts_500hz
from src.concepts.interventions import apply_intervention
from src.concepts.schema import (
    CANONICAL_ALL_CONCEPTS,
    CANONICAL_SIGNAL_CONCEPTS,
    DELEAKED_FORM_CODES,
    EXCLUDED_LEAKAGE_FORM_CODES,
    RHYTHM_CONCEPT_CODES,
    ConceptNormalizer,
    get_concept_schema,
)
from src.utils import (
    RHYTHM_NAMES,
    SUBCLASS_NAMES,
    SUPERCLASS_NAMES,
    TASK_NAMES,
    compute_brier,
    compute_ece,
    compute_multilabel_metrics,
    tune_multilabel_thresholds,
)


class TestSchemasAndMetrics(unittest.TestCase):
    def test_canonical_and_tiered_schemas(self) -> None:
        self.assertEqual(len(CANONICAL_SIGNAL_CONCEPTS), 64)
        self.assertEqual(len(DELEAKED_FORM_CODES), 15)
        self.assertEqual(len(RHYTHM_CONCEPT_CODES), 12)
        self.assertEqual(len(CANONICAL_ALL_CONCEPTS), 91)

        minimal = get_concept_schema("minimal", "superdiagnostic")
        rich = get_concept_schema("rich", "superdiagnostic")
        c12 = get_concept_schema("clinical_12lead", "superdiagnostic")
        hyb_super = get_concept_schema("hybrid", "superdiagnostic")
        hyb_sub = get_concept_schema("hybrid", "subdiagnostic")
        hyb_rhy = get_concept_schema("hybrid", "rhythm")

        self.assertEqual(minimal.num_concepts, 12)
        self.assertEqual(rich.num_concepts, 38)
        self.assertEqual(c12.num_concepts, 60)
        self.assertEqual(hyb_super.num_concepts, 87)
        self.assertEqual(hyb_sub.num_concepts, 87)
        self.assertEqual(hyb_rhy.num_concepts, 75)

        # De-leakage invariants
        for ex_code in EXCLUDED_LEAKAGE_FORM_CODES:
            self.assertNotIn(f"SCP_{ex_code}", hyb_super.names)
            self.assertNotIn(f"SCP_{ex_code}", hyb_rhy.names)
        for r_code in RHYTHM_CONCEPT_CODES:
            self.assertIn(f"SCP_{r_code}", hyb_super.names)
            self.assertNotIn(f"SCP_{r_code}", hyb_rhy.names)

        # Slicing from (N, 91)
        arr = np.arange(91, dtype=np.float32)[None, :]
        self.assertEqual(minimal.slice_canonical(arr).shape, (1, 12))
        self.assertEqual(rich.slice_canonical(arr).shape, (1, 38))
        self.assertEqual(c12.slice_canonical(arr).shape, (1, 60))
        self.assertEqual(hyb_super.slice_canonical(arr).shape, (1, 87))
        self.assertEqual(hyb_rhy.slice_canonical(arr).shape, (1, 75))

    def test_normalizer_mask_roundtrip_and_slicing(self) -> None:
        canon = get_concept_schema("canonical")
        rng = np.random.default_rng(7)
        vals = np.zeros((100, 91), dtype=np.float32)
        mask = np.ones((100, 91), dtype=np.float32)

        for k, spec in enumerate(canon.specs):
            if spec.kind == "presence":
                vals[:, k] = rng.uniform(0.0, 1.0, size=100)
            elif spec.kind == "binary":
                vals[:, k] = rng.integers(0, 2, size=100).astype(np.float32)
            elif spec.kind == "angle_deg":
                vals[:, k] = rng.uniform(-180.0, 180.0, size=100)
            else:
                mid = 0.5 * (spec.clamp_lo + spec.clamp_hi)
                span = 0.15 * (spec.clamp_hi - spec.clamp_lo)
                vals[:, k] = rng.normal(mid, span, size=100)

        # Corrupt masked-out entries with huge outliers; normalizer must ignore them!
        mask[:20, canon.index("HR_bpm")] = 0.0
        vals[:20, canon.index("HR_bpm")] = 9999.0

        norm91 = ConceptNormalizer(canon).fit(vals, mask)
        z = norm91.transform(vals, mask)
        self.assertTrue(np.allclose(z[:20, canon.index("HR_bpm")], 0.0))

        qrs_ang_idx = canon.index("QRS_axis_deg")
        self.assertTrue(np.all(np.abs(z[:, qrs_ang_idx]) <= math.pi + 1e-5))
        rec = norm91.inverse_transform(z)
        ang_diff = np.abs(((rec[20:, qrs_ang_idx] - vals[20:, qrs_ang_idx] + 180.0) % 360.0) - 180.0)
        self.assertLess(float(ang_diff.max()), 1e-3)

        hyb_rhy = get_concept_schema("hybrid", "rhythm")
        norm_hr = norm91.slice_to_schema(hyb_rhy)
        self.assertEqual(norm_hr.mean_.shape, (75,))
        self.assertAlmostEqual(
            float(norm_hr.mean_[hyb_rhy.index("HR_bpm")]),
            float(norm91.mean_[canon.index("HR_bpm")]),
            places=5,
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "norm.json"
            norm_hr.save(p)
            loaded = ConceptNormalizer.load(p)
            self.assertEqual(loaded.schema.name, "hybrid")
            self.assertEqual(loaded.schema.task, "rhythm")
            self.assertTrue(np.allclose(loaded.mean_, norm_hr.mean_))

    def test_interventions_and_coupling(self) -> None:
        c12 = get_concept_schema("clinical_12lead")
        vals = np.zeros(60, dtype=np.float32)
        mask = np.ones(60, dtype=np.float32)
        vals[c12.index("P_present")] = 1.0
        vals[c12.index("P_dur")] = 100.0
        vals[c12.index("P_amp_II")] = 0.15
        vals[c12.index("P_term_V1")] = -0.05
        vals[c12.index("PR_dur")] = 160.0
        vals[c12.index("HR_bpm")] = 60.0
        vals[c12.index("QT_dur")] = 400.0
        vals[c12.index("ST_dev_ant")] = 0.05
        vals[c12.index("ST_dev_inf")] = 0.02
        vals[c12.index("ST_dev_lat")] = 0.01
        vals[c12.index("R_amp_V1")] = 0.2
        vals[c12.index("S_amp_V1")] = -1.0
        vals[c12.index("R_amp_V5")] = 1.5

        # 1. Ablating P_present cascades
        v2, m2 = apply_intervention(vals, mask, {"P_present": 0.0}, c12, preserve_coupling=True)
        self.assertEqual(m2[c12.index("P_dur")], 0.0)
        self.assertEqual(m2[c12.index("P_term_V1")], 0.0)
        self.assertEqual(m2[c12.index("PR_dur")], 0.0)

        # 2. HR_bpm -> QTc_Fridericia
        v3, m3 = apply_intervention(vals, mask, {"HR_bpm": 120.0}, c12, preserve_coupling=True)
        self.assertAlmostEqual(float(v3[c12.index("QTc_Fridericia")]), 400.0 / (0.5 ** (1.0 / 3.0)), places=1)
        self.assertEqual(m3[c12.index("QTc_Fridericia")], 1.0)

        # 3. Territorial ST -> ST_dev_max_abs
        v4, _ = apply_intervention(vals, mask, {"ST_dev_inf": 0.45}, c12, preserve_coupling=True)
        self.assertAlmostEqual(float(v4[c12.index("ST_dev_max_abs")]), 0.45, places=4)

        # 4. R_amp_V1 / S_amp_V1 -> R_S_ratio_V1 & QRS_net_V1 & Sokolow_Lyon
        v5, _ = apply_intervention(vals, mask, {"R_amp_V1": 1.2, "S_amp_V1": -0.4}, c12, preserve_coupling=True)
        self.assertAlmostEqual(float(v5[c12.index("R_S_ratio_V1")]), 1.2 / 0.4, places=4)
        self.assertAlmostEqual(float(v5[c12.index("QRS_net_V1")]), 0.8, places=4)
        self.assertAlmostEqual(float(v5[c12.index("Sokolow_Lyon")]), 0.4 + 1.5, places=4)

        # 5. preserve_coupling=False does NOT cascade
        v6, _ = apply_intervention(vals, mask, {"ST_dev_inf": 0.45}, c12, preserve_coupling=False)
        self.assertAlmostEqual(float(v6[c12.index("ST_dev_max_abs")]), 0.0, places=4)

    def test_task_vocabularies_and_multilabel_metrics(self) -> None:
        self.assertEqual(TASK_NAMES, ("superdiagnostic", "subdiagnostic", "rhythm"))
        self.assertEqual(SUPERCLASS_NAMES, ["NORM", "MI", "STTC", "CD", "HYP"])
        self.assertEqual(len(SUBCLASS_NAMES), 23)
        self.assertEqual(SUBCLASS_NAMES, sorted(SUBCLASS_NAMES))
        self.assertEqual(len(RHYTHM_NAMES), 12)
        self.assertEqual(RHYTHM_NAMES, sorted(RHYTHM_NAMES))

        rng = np.random.default_rng(11)
        y_true = (rng.uniform(size=(60, 5)) > 0.7).astype(np.float32)
        y_prob = np.clip(0.65 * y_true + 0.35 * rng.uniform(size=(60, 5)), 0.01, 0.99)
        t_mask = np.ones((60, 5), dtype=np.float32)
        t_mask[:, 4] = 0.0  # mask out HYP completely

        thrs = tune_multilabel_thresholds(y_true, y_prob, target_mask=t_mask)
        self.assertEqual(thrs.shape, (5,))
        self.assertAlmostEqual(float(thrs[4]), 0.5, places=5)

        m = compute_multilabel_metrics(
            y_true, y_prob, SUPERCLASS_NAMES, thresholds=thrs, target_mask=t_mask,
            compute_ci=True, n_boot=30, seed=42,
        )
        self.assertGreater(m["macro_auroc"], 0.75)
        self.assertIsNone(m["per_class"]["HYP"]["auroc"])
        self.assertIn("ci_95", m)
        self.assertAlmostEqual(compute_ece(np.array([0.1, 0.9]), np.array([0, 1])), 0.1, places=5)
        self.assertAlmostEqual(compute_brier(np.array([0.0, 1.0]), np.array([0.0, 1.0])), 0.0, places=5)

    def test_extractor_synthetic_500hz(self) -> None:
        fs = 500
        t = np.linspace(0.0, 10.0, 5000, endpoint=False)
        # Synthetic 60 bpm beat train (1 Hz Gaussian QRS + T waves)
        beat = np.zeros_like(t)
        for center in np.arange(0.5, 9.6, 1.0):
            beat += 1.2 * np.exp(-0.5 * ((t - center) / 0.012) ** 2)
            beat += 0.3 * np.exp(-0.5 * ((t - (center + 0.25)) / 0.04) ** 2)
            beat += 0.12 * np.exp(-0.5 * ((t - (center - 0.16)) / 0.02) ** 2)
        sig = np.tile(beat[None, :], (12, 1)).astype(np.float32)
        vals, msk = extract_concepts_500hz(sig, fs=fs)
        self.assertEqual(vals.shape, (64,))
        self.assertEqual(msk.shape, (64,))
        self.assertTrue(np.isfinite(vals).all())
        self.assertGreater(msk.sum(), 20.0)


if __name__ == "__main__":
    unittest.main()
