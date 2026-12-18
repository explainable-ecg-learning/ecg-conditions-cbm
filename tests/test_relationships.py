"""Unit and dev-cache integration tests for Concept-Task Relationship & LOGO analysis."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.concept_relationships import (
    mardia_circular_linear_r,
    run_relationship_analysis,
)

DEV_CACHE = Path("data/cache/dev")
DEV_RUNS = Path("runs/dev")


class TestConceptRelationships(unittest.TestCase):
    def test_mardia_circular_linear_r_periodic(self) -> None:
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, size=200).astype(np.float64)
        # +175 deg for y=1, 0 deg for y=0 -> strong circular association
        theta = np.where(y > 0.5, math.radians(175.0), 0.0) + rng.normal(0.0, 0.05, size=200)
        r = mardia_circular_linear_r(theta, y)
        self.assertIsNotNone(r)
        self.assertGreater(float(r), 0.90)

    @unittest.skipUnless((DEV_CACHE / "ptbxl_train.h5").exists(), "Run build_cache --preset dev first.")
    def test_run_relationship_analysis_on_dev_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rel_out"
            res = run_relationship_analysis(DEV_CACHE, runs_dir=DEV_RUNS, out_dir=out_dir)
            self.assertTrue((out_dir / "concept_task_relationships.json").is_file())
            self.assertTrue((out_dir / "concept_task_relationships.md").is_file())
            self.assertEqual(res["num_concepts"], 60)
            self.assertEqual(len(res["univariate_ptbxl_test"]), 60)
            self.assertEqual(len(res["predictive_power"]["groups"]), 11)
            self.assertIn("clinical_12lead", res["predictive_power"]["schemas"])
            self.assertGreater(len(res["collinearity"]["top_pairs"]), 10)
            self.assertGreaterEqual(len(res["model_alignment"]["runs"]), 1)


if __name__ == "__main__":
    unittest.main()
