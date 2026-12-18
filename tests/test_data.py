"""Unit tests for T4: SCP likelihood>=0 parsing, cohort OOD mappings, and dev cache integrity."""
from __future__ import annotations

import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.concepts.schema import ConceptNormalizer
from src.data.datasets import ECGConditionDataset
from src.data.repo_bridge import _compute_ptbxl_label_matrices, map_ood_labels
from src.utils import RHYTHM_NAMES, SUBCLASS_NAMES, SUPERCLASS_NAMES

DEV_CACHE = Path("data/cache/dev")
DEV_CACHE_500 = Path("data/cache/dev_500hz")


class TestLabelMappings(unittest.TestCase):
    def test_ptbxl_zero_likelihood_preserved(self) -> None:
        scp_df = pd.DataFrame(
            {
                "diagnostic": [1.0, 1.0, np.nan, np.nan],
                "form": [np.nan, np.nan, 1.0, np.nan],
                "rhythm": [np.nan, np.nan, np.nan, 1.0],
                "diagnostic_class": ["NORM", "MI", np.nan, np.nan],
                "diagnostic_subclass": ["NORM", "IMI", np.nan, np.nan],
            },
            index=["NORM", "IMI", "ABQRS", "SR"],
        )
        # Confirmed 'SR': 0.0 and 'NORM': 0.0 must be parsed as positive!
        series = pd.Series(["{'NORM': 0.0, 'SR': 0.0, 'ABQRS': 0.0}"])
        y_sup, y_sub, y_rhy, scp_form, scp_rhy = _compute_ptbxl_label_matrices(series, scp_df)
        self.assertEqual(int(y_sup[0, SUPERCLASS_NAMES.index("NORM")]), 1)
        self.assertEqual(int(y_sub[0, SUBCLASS_NAMES.index("NORM")]), 1)
        self.assertEqual(int(y_rhy[0, RHYTHM_NAMES.index("SR")]), 1)
        self.assertEqual(int(scp_form[0, 0]), 1)  # ABQRS is index 0
        self.assertEqual(int(scp_rhy[0, RHYTHM_NAMES.index("SR")]), 1)

    def test_chapman_vs_georgia_code15_af_disambiguation(self) -> None:
        # Chapman-Shaoxing: AF == AFLT, AFIB == AFIB
        chap = map_ood_labels("chapman_shaoxing", pd.Series(["AF", "AFIB"]))
        y_rhy_c, m_rhy_c = chap["rhythm"]
        self.assertEqual(int(y_rhy_c[0, RHYTHM_NAMES.index("AFLT")]), 1)
        self.assertEqual(int(y_rhy_c[0, RHYTHM_NAMES.index("AFIB")]), 0)
        self.assertEqual(int(y_rhy_c[1, RHYTHM_NAMES.index("AFIB")]), 1)
        self.assertEqual(int(y_rhy_c[1, RHYTHM_NAMES.index("AFLT")]), 0)
        # Chapman does NOT evaluate NORM superclass
        self.assertEqual(int(chap["superdiagnostic"][1][0, SUPERCLASS_NAMES.index("NORM")]), 0)

        # Georgia: AF == AFIB, AFL == AFLT, AFAFL == both
        geo = map_ood_labels("georgia_ecg", pd.Series(["AF", "AFL", "AFAFL"]))
        y_rhy_g, _ = geo["rhythm"]
        self.assertEqual(int(y_rhy_g[0, RHYTHM_NAMES.index("AFIB")]), 1)
        self.assertEqual(int(y_rhy_g[0, RHYTHM_NAMES.index("AFLT")]), 0)
        self.assertEqual(int(y_rhy_g[1, RHYTHM_NAMES.index("AFLT")]), 1)
        self.assertEqual(int(y_rhy_g[2, RHYTHM_NAMES.index("AFIB")]), 1)
        self.assertEqual(int(y_rhy_g[2, RHYTHM_NAMES.index("AFLT")]), 1)

        # CODE-15%: AF == AFIB, only NORM & CD masked in superdiagnostic
        c15 = map_ood_labels("code15", pd.Series(["AF", "NORMAL"]))
        self.assertEqual(int(c15["rhythm"][0][0, RHYTHM_NAMES.index("AFIB")]), 1)
        self.assertEqual(int(c15["superdiagnostic"][1][0, SUPERCLASS_NAMES.index("NORM")]), 1)
        self.assertEqual(int(c15["superdiagnostic"][1][0, SUPERCLASS_NAMES.index("MI")]), 0)


@unittest.skipUnless((DEV_CACHE / "ptbxl_train.h5").exists(), "Run build_cache --preset dev first.")
class TestDataCache(unittest.TestCase):
    def test_zero_patient_leakage_and_calibrated_mv(self) -> None:
        splits = {}
        for s in ("train", "val", "test"):
            with h5py.File(DEV_CACHE / f"ptbxl_{s}.h5", "r") as f:
                pids = {x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["patient_id"][:]}
                sigs = f["signals"][:]
                splits[s] = pids
                self.assertEqual(sigs.shape[1:], (12, 1000))
                self.assertTrue(np.isfinite(sigs).all())
                self.assertEqual(f["concepts_raw"].shape[1], 91)
                self.assertEqual(f["concept_mask"].shape[1], 91)
                rec_stds = sigs.astype(np.float32).std(axis=(1, 2))
                self.assertFalse(np.allclose(rec_stds, 1.0, atol=1e-2))
                self.assertLess(float(np.mean(rec_stds)), 0.7)

        self.assertTrue(splits["train"].isdisjoint(splits["val"]))
        self.assertTrue(splits["train"].isdisjoint(splits["test"]))
        self.assertTrue(splits["val"].isdisjoint(splits["test"]))

    def test_dataset_slicing_and_ood_caches(self) -> None:
        norm91 = ConceptNormalizer.load(DEV_CACHE / "normalizer_91.json")

        for task, exp_c in (("superdiagnostic", 5), ("subdiagnostic", 23), ("rhythm", 12)):
            for cset, exp_k in (
                ("minimal", 12),
                ("rich", 38),
                ("clinical_12lead", 60),
                ("hybrid", 75 if task == "rhythm" else 87),
            ):
                ds = ECGConditionDataset(DEV_CACHE / "ptbxl_train.h5", task=task, concept_set=cset, normalizer=norm91)
                item = ds[0]
                self.assertEqual(
                    set(item.keys()),
                    {"signal", "concepts_norm", "concepts_raw", "concept_mask", "targets", "target_mask", "meta"},
                )
                self.assertEqual(tuple(item["signal"].shape), (12, 1000))
                self.assertEqual(tuple(item["concepts_norm"].shape), (exp_k,))
                self.assertEqual(tuple(item["concepts_raw"].shape), (exp_k,))
                self.assertEqual(tuple(item["concept_mask"].shape), (exp_k,))
                self.assertEqual(tuple(item["targets"].shape), (exp_c,))
                self.assertEqual(tuple(item["target_mask"].shape), (exp_c,))

        for cohort in ("georgia_ecg", "chapman_shaoxing", "code15"):
            p = DEV_CACHE / f"ood_{cohort}.h5"
            self.assertTrue(p.exists(), f"Missing {p}")
            ds_ood = ECGConditionDataset(p, task="rhythm", concept_set="clinical_12lead", normalizer=norm91)
            self.assertGreater(len(ds_ood), 0)
            item = ds_ood[0]
            self.assertTrue(np.isfinite(item["signal"].numpy()).all())
            self.assertEqual(int(item["meta"]["is_clean"]), 1)

    @unittest.skipUnless((DEV_CACHE_500 / "ptbxl_train.h5").exists(), "Run build_cache --preset dev --sampling-rate 500 first.")
    def test_500hz_cache_reused_concept_parity(self) -> None:
        norm_500 = ConceptNormalizer.load(DEV_CACHE_500 / "normalizer_91.json")
        ds500 = ECGConditionDataset(
            DEV_CACHE_500 / "ptbxl_test.h5", task="superdiagnostic", concept_set="clinical_12lead", normalizer=norm_500
        )
        self.assertEqual(ds500.sampling_rate, 500)
        self.assertEqual(ds500.shift_max, 125)
        item = ds500[0]
        self.assertEqual(tuple(item["signal"].shape), (12, 5000))

        with h5py.File(DEV_CACHE / "ptbxl_test.h5", "r") as f100, h5py.File(DEV_CACHE_500 / "ptbxl_test.h5", "r") as f500:
            self.assertEqual(list(f100["record_id"][:]), list(f500["record_id"][:]))
            self.assertTrue(np.allclose(f100["concepts_raw"][:], f500["concepts_raw"][:]))
            self.assertTrue(np.allclose(f100["concept_mask"][:], f500["concept_mask"][:]))


if __name__ == "__main__":
    unittest.main()
