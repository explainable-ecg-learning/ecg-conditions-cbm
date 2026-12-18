"""Unit and integration tests for T10–T11: FastAPI Explorer backend & static Vercel exporter."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException
from fastapi.testclient import TestClient

# Pin dev cache and dev runs before importing explorer.app so tests remain deterministic
# even when full caches/runs are present or being built concurrently.
os.environ["CACHE_DIR"] = "data/cache/dev"
os.environ["RUNS_DIR"] = "runs/dev"

from explorer import app as explorer_app_mod  # noqa: E402
from explorer.build_vercel import build_vercel_bundle  # noqa: E402
from explorer.build_vercel_from_precalc import build_from_precalc, pack_precalc_gz  # noqa: E402
from explorer.precalc_backend import PrecalcBackend  # noqa: E402
from src.concepts.schema import CANONICAL_ALL_CONCEPTS  # noqa: E402

DEV_CACHE = Path("data/cache/dev")
DEV_CBM = Path("runs/dev/superdiagnostic_clinical_12lead_cbm_sequential")
DEV_CEM = Path("runs/dev/superdiagnostic_clinical_12lead_cem")


@unittest.skipUnless(
    (DEV_CACHE / "ptbxl_test.h5").exists() and (DEV_CBM / "best_model.pt").exists(),
    "Run T4 dev cache and T6 dev smoke runs first.",
)
class TestExplorerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(explorer_app_mod.app)

    def test_root_static_and_health(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        html = r_root.text
        for token in (
            "tab-btn-overview",
            "tab-overview",
            "best-models-drawer",
            "record-browser-drawer",
            "toggle-all-groups-btn",
            "input-sr-pill",
            "relationships-analysis-section",
            "benchmarks-500hz-section",
            "tab-btn-architecture",
            "tab-architecture",
            "active-arch-banner",
            "arch-card-cbm_independent",
            "arch-card-cbm_sequential",
            "arch-card-cem",
            "arch-training-section",
            "cbm-training-procedures",
            "Independent CBM",
            "Sequential CBM",
            "Joint CBM",
            'data-try-family="cbm_independent"',
            'data-arch-family="cbm_independent"',
            'data-try-family="multitask"',
            "train-card-independent",
            "train-card-sequential",
            "ConceptEmbeddingLayer.mix()",
            "2-Stage Sequential",
            "RandInt",
        ):
            self.assertIn(token, html)

        for asset in ("/static/styles.css", "/static/main.js", "/static/d3.v7.min.js", "/assets/concept_pruning.png"):
            r_static = self.client.get(asset)
            self.assertEqual(r_static.status_code, 200)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        data = r_health.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("cache_dir", data)
        self.assertIn("runs_dir", data)
        self.assertIn("ptbxl_test", data["available_datasets"])
        self.assertIn("superdiagnostic_clinical_12lead_cbm_sequential", data["available_models"])

    def test_datasets_and_models(self) -> None:
        r = self.client.get("/datasets")
        self.assertEqual(r.status_code, 200)
        payload = r.json()

        ds_ids = {d["id"]: d for d in payload["datasets"]}
        self.assertIn("ptbxl_test", ds_ids)
        self.assertFalse(ds_ids["ptbxl_test"]["is_ood"])
        self.assertEqual(ds_ids["ptbxl_test"]["n_records"], 150)
        for ood_id in ("ood_georgia_ecg", "ood_chapman_shaoxing", "ood_code15"):
            self.assertIn(ood_id, ds_ids)
            self.assertTrue(ds_ids[ood_id]["is_ood"])
            self.assertEqual(ds_ids[ood_id]["n_records"], 120)

        self.assertEqual(payload["tasks"], ["superdiagnostic", "subdiagnostic", "rhythm"])
        self.assertEqual(payload["concept_sets"], ["minimal", "rich", "clinical_12lead", "hybrid"])

        models = {m["run_name"]: m for m in payload["models"]}
        self.assertIn("superdiagnostic_clinical_12lead_cbm_sequential", models)
        m_cbm = models["superdiagnostic_clinical_12lead_cbm_sequential"]
        self.assertEqual(m_cbm["model_type"], "cbm_sequential")
        self.assertEqual(m_cbm["concept_set"], "clinical_12lead")
        self.assertEqual(m_cbm["task"], "superdiagnostic")
        self.assertEqual(m_cbm["num_classes"], 5)

        self.assertIn("best_models", payload)
        self.assertGreater(len(payload["best_models"]), 0)
        for bm in payload["best_models"]:
            self.assertIn(bm["run_name"], models)
            self.assertIn(bm["task_group"], ("superdiagnostic", "subdiagnostic", "rhythm"))
        self.assertIn("counterfactual_presets", payload)
        for tname in ("superdiagnostic", "subdiagnostic", "rhythm"):
            self.assertGreater(len(payload["counterfactual_presets"][tname]), 0)

    def test_records_listing_filters_and_detail(self) -> None:
        r_all = self.client.get("/records", params={"dataset": "ptbxl_test", "limit": 20, "offset": 0})
        self.assertEqual(r_all.status_code, 200)
        d_all = r_all.json()
        self.assertEqual(d_all["total"], 150)
        self.assertEqual(len(d_all["records"]), 20)
        first = d_all["records"][0]
        for key in ("idx", "record_id", "is_clean", "severity", "superclasses", "subclasses", "rhythms"):
            self.assertIn(key, first)

        r_clean = self.client.get("/records", params={"dataset": "ptbxl_test", "clean_only": True})
        self.assertEqual(r_clean.status_code, 200)
        self.assertEqual(r_clean.json()["total"], 97)
        for rec in r_clean.json()["records"]:
            self.assertEqual(rec["is_clean"], 1)

        r_mi = self.client.get("/records", params={"dataset": "ptbxl_test", "condition": "MI"})
        self.assertEqual(r_mi.status_code, 200)
        self.assertGreater(r_mi.json()["total"], 0)
        for rec in r_mi.json()["records"]:
            self.assertIn("MI", rec["superclasses"])

        r_det = self.client.get("/records/ptbxl_test/0")
        self.assertEqual(r_det.status_code, 200)
        det = r_det.json()
        self.assertEqual(det["dataset"], "ptbxl_test")
        self.assertEqual(det["idx"], 0)
        self.assertEqual(det["fs"], 100)
        self.assertEqual(len(det["leads"]), 12)
        self.assertEqual(len(det["signal"]), 12)
        self.assertEqual(len(det["signal"][0]), 1000)
        self.assertEqual(len(det["concepts_raw"]), len(CANONICAL_ALL_CONCEPTS))
        self.assertEqual(len(det["concept_mask"]), len(CANONICAL_ALL_CONCEPTS))

        r_alias = self.client.get("/records/0")
        self.assertEqual(r_alias.status_code, 200)
        self.assertEqual(r_alias.json()["record_id"], det["record_id"])

        # Both canonical and short OOD cohort names work
        r_ood = self.client.get("/records/georgia_ecg/0")
        self.assertEqual(r_ood.status_code, 200)
        self.assertEqual(r_ood.json()["dataset"], "ood_georgia_ecg")

        r_q = self.client.get("/records", params={"dataset": "ptbxl_test", "q": det["record_id"]})
        self.assertEqual(r_q.status_code, 200)
        self.assertTrue(any(r["record_id"] == det["record_id"] for r in r_q.json()["records"]))

        self.assertEqual(self.client.get("/records/ptbxl_test/99999").status_code, 404)
        self.assertEqual(self.client.get("/records/nonexistent_ds/0").status_code, 404)

    def test_dataset_path_traversal_rejected(self) -> None:
        for bad_ds in ("../ptbxl_test", "../../etc/passwd", "../dev/ptbxl_test"):
            r_list = self.client.get("/records", params={"dataset": bad_ds})
            self.assertEqual(r_list.status_code, 404)
            r_inf = self.client.post("/infer", json={"dataset": bad_ds, "idx": 0})
            self.assertEqual(r_inf.status_code, 404)

    def test_infer_and_intervene_cbm_and_cem(self) -> None:
        # 1. Inference with cbm_sequential
        r_inf = self.client.post(
            "/infer",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "n_mc": 5,
            },
        )
        self.assertEqual(r_inf.status_code, 200)
        inf = r_inf.json()
        self.assertEqual(inf["model_type"], "cbm_sequential")
        self.assertEqual(inf["concept_set"], "clinical_12lead")
        self.assertEqual(inf["task"], "superdiagnostic")
        self.assertEqual(len(inf["conditions"]), 5)
        self.assertEqual(len(inf["concepts"]), 60)
        self.assertIsNotNone(inf["concepts"][0]["weights"])
        self.assertEqual(len(inf["concepts"][0]["weights"]), 5)
        for cond in inf["conditions"]:
            self.assertGreaterEqual(cond["prob"], 0.0)
            self.assertLessEqual(cond["prob"], 1.0)
            self.assertIn("total_std", cond)

        # 2. Resolution by (task, concept_set, model_type) on OOD cohort (plus legacy cbm_detached alias)
        r_res = self.client.post(
            "/infer",
            json={
                "dataset": "ood_chapman_shaoxing",
                "idx": 0,
                "task": "superdiagnostic",
                "concept_set": "clinical_12lead",
                "model_type": "cbm_sequential",
                "n_mc": 3,
            },
        )
        self.assertEqual(r_res.status_code, 200)
        self.assertEqual(r_res.json()["run_name"], "superdiagnostic_clinical_12lead_cbm_sequential")

        r_alias = self.client.post(
            "/infer",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "task": "superdiagnostic",
                "concept_set": "clinical_12lead",
                "model_type": "cbm_detached",
                "n_mc": 1,
            },
        )
        self.assertEqual(r_alias.status_code, 200)
        self.assertEqual(r_alias.json()["model_type"], "cbm_sequential")

        # 3. Intervention on cbm_sequential with preserve_coupling=True
        r_int_cpl = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "overrides_raw": {
                    "P_present": 0.0,
                    "ST_dev_ant": 0.6,
                    "HR_bpm": 140.0,
                    "QT_dur": 500.0,
                    "R_amp_V1": 1.8,
                    "S_amp_V1": -2.5,
                    "R_amp_V5": 3.2,
                },
                "preserve_coupling": True,
                "use_gt_all": False,
            },
        )
        self.assertEqual(r_int_cpl.status_code, 200)
        int_cpl = r_int_cpl.json()
        self.assertEqual(int_cpl["applied_mask"]["P_dur"], 0.0)
        self.assertEqual(int_cpl["applied_raw"]["P_dur"], 0.0)
        self.assertEqual(int_cpl["applied_mask"]["P_term_V1"], 0.0)
        self.assertGreaterEqual(int_cpl["applied_raw"]["ST_dev_max_abs"], 0.6)
        self.assertAlmostEqual(int_cpl["applied_raw"]["QRS_net_V1"], -0.7, places=3)
        self.assertAlmostEqual(int_cpl["applied_raw"]["Sokolow_Lyon"], 5.7, places=3)
        self.assertGreater(int_cpl["delta"]["max_abs_delta"], 0.0)

        # 4. preserve_coupling=False leaves dependent concepts untouched
        r_int_nocpl = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "overrides_raw": {"P_present": 0.0},
                "preserve_coupling": False,
                "use_gt_all": False,
            },
        )
        self.assertEqual(r_int_nocpl.status_code, 200)
        self.assertEqual(r_int_nocpl.json()["applied_mask"]["P_dur"], 1.0)

        # 5. Intervention on CEM (including circular angle_deg axis)
        if (DEV_CEM / "best_model.pt").exists():
            r_int_cem = self.client.post(
                "/intervene",
                json={
                    "dataset": "ptbxl_test",
                    "idx": 0,
                    "run_name": "superdiagnostic_clinical_12lead_cem",
                    "overrides_raw": {"ST_dev_ant": 0.8, "QRS_dur": 175.0, "Sokolow_Lyon": 5.5, "QRS_axis_deg": -120.0},
                    "preserve_coupling": True,
                    "use_gt_all": False,
                },
            )
            self.assertEqual(r_int_cem.status_code, 200)
            int_cem = r_int_cem.json()
            self.assertEqual(int_cem["baseline"]["model_type"], "cem")
            self.assertGreater(int_cem["delta"]["max_abs_delta"], 0.0)

        # 6. use_gt_all=True path
        r_gt = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "overrides_raw": {"HR_bpm": 110.0},
                "preserve_coupling": True,
                "use_gt_all": True,
            },
        )
        self.assertEqual(r_gt.status_code, 200)
        self.assertEqual(r_gt.json()["applied_raw"]["HR_bpm"], 110.0)

        # 7. Unknown concept rejected with 400
        r_bad = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "overrides_raw": {"NOT_A_CONCEPT": 1.0},
            },
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_benchmarks_and_pruning(self) -> None:
        r = self.client.get("/benchmarks")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("summary", data)
        self.assertIn("summary_source", data)
        self.assertIn("zenodo_audit", data)
        self.assertIsNotNone(data["summary"])
        self.assertIsNotNone(data["zenodo_audit"])
        self.assertIn("n_records", data["zenodo_audit"])
        self.assertIsNotNone(data["concept_pruning"])
        self.assertEqual(data["concept_pruning"]["n_runs"], 6)
        self.assertGreaterEqual(len(data["sota_baselines"]), 10)
        self.assertGreaterEqual(len(data["concept_relations"]), 1)
        rel0 = data["concept_relations"][0]
        self.assertEqual(len(rel0["weights"]), len(rel0["class_names"]))
        self.assertEqual(len(rel0["weights"][0]), len(rel0["concept_names"]))
        self.assertIn("concept_task_relationships", data)
        self.assertIsNotNone(data["concept_task_relationships"])
        self.assertEqual(len(data["figures"]), 12)

        r_pr = self.client.get("/pruning")
        self.assertEqual(r_pr.status_code, 200)
        pr_data = r_pr.json()
        self.assertIsNotNone(pr_data["concept_pruning"])
        self.assertEqual(pr_data["concept_pruning"]["n_runs"], 6)

    def test_predefined_and_auto_steered_counterfactuals(self) -> None:
        r_list = self.client.get("/counterfactuals")
        self.assertEqual(r_list.status_code, 200)
        presets = r_list.json()["presets"]
        self.assertIn("superdiagnostic", presets)
        self.assertIn("subdiagnostic", presets)
        self.assertIn("rhythm", presets)

        # 1. Predefined MI preset on cbm_sequential
        r_mi = self.client.post(
            "/counterfactual",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "preset_id": "mi",
                "direction": "flip",
                "preserve_coupling": True,
            },
        )
        self.assertEqual(r_mi.status_code, 200)
        cf_mi = r_mi.json()
        self.assertTrue(cf_mi["supported"])
        self.assertEqual(cf_mi["preset_id"], "mi")
        self.assertEqual(cf_mi["target_condition"], "MI")
        self.assertGreater(len(cf_mi["overrides_raw"]), 0)
        self.assertGreater(len(cf_mi["steered_concepts"]), 0)
        self.assertGreaterEqual(cf_mi["prob_after"], cf_mi["prob_before"])

        # 1b. Regression test: stale target_condition (e.g. "NORM" from focused first sample)
        # MUST NOT override a preset's own target_condition ("MI").
        r_mi_stale = self.client.post(
            "/counterfactual",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "preset_id": "mi",
                "target_condition": "NORM",
                "direction": "flip",
                "preserve_coupling": True,
            },
        )
        self.assertEqual(r_mi_stale.status_code, 200)
        cf_mi_stale = r_mi_stale.json()
        self.assertEqual(cf_mi_stale["target_condition"], "MI")
        self.assertEqual(cf_mi_stale["preset_id"], "mi")
        self.assertEqual(cf_mi_stale["direction"], "increase")
        self.assertGreaterEqual(cf_mi_stale["prob_after"], cf_mi_stale["prob_before"])

        # Frontend JS contract: runCounterfactual must not pass state.focusCondition when presetId is set
        main_js = Path("explorer/static/main.js").read_text(encoding="utf-8")
        self.assertIn("target_condition: presetId ? null : (targetCondition || state.focusCondition || null)", main_js)

        # 2. Min-Set-only auto-steering strictly restricts overrides to discovered Min-Set
        minset_allowed = set(
            self.client.get("/pruning").json()["concept_pruning"]["runs"][0]["minimum_sets"]["delta_0_010"]["best"]["concepts"]
        )
        r_min = self.client.post(
            "/counterfactual",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "superdiagnostic_clinical_12lead_cbm_sequential",
                "target_condition": "NORM",
                "direction": "flip",
                "max_concepts": 6,
                "minset_only": True,
                "preserve_coupling": True,
            },
        )
        self.assertEqual(r_min.status_code, 200)
        cf_min = r_min.json()
        self.assertTrue(cf_min["supported"])
        self.assertTrue(cf_min["minset_only"])
        self.assertTrue(set(cf_min["overrides_raw"].keys()).issubset(minset_allowed))

        # 3. CEM auto-steering
        if (DEV_CEM / "best_model.pt").exists():
            r_cem = self.client.post(
                "/counterfactual",
                json={
                    "dataset": "ptbxl_test",
                    "idx": 0,
                    "run_name": "superdiagnostic_clinical_12lead_cem",
                    "target_condition": "STTC",
                    "direction": "increase",
                    "max_concepts": 8,
                },
            )
            self.assertEqual(r_cem.status_code, 200)
            cf_cem = r_cem.json()
            self.assertTrue(cf_cem["supported"])
            self.assertGreaterEqual(cf_cem["prob_after"], cf_cem["prob_before"])

        # 4. Invalid preset / target condition / direction return 400
        self.assertEqual(
            self.client.post(
                "/counterfactual",
                json={"dataset": "ptbxl_test", "idx": 0, "run_name": "superdiagnostic_clinical_12lead_cbm_sequential", "preset_id": "bad_preset"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/counterfactual",
                json={"dataset": "ptbxl_test", "idx": 0, "run_name": "superdiagnostic_clinical_12lead_cbm_sequential", "target_condition": "BAD_CLS"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/counterfactual",
                json={"dataset": "ptbxl_test", "idx": 0, "run_name": "superdiagnostic_clinical_12lead_cbm_sequential", "direction": "sideways"},
            ).status_code,
            400,
        )

    def test_build_vercel_bundle_and_precalc_backend_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "vercel"
            build_vercel_bundle(
                cache_dir=DEV_CACHE,
                runs_dir=Path("runs/dev"),
                out_dir=out_dir,
                n_ptbxl=24,
                n_ood=8,
            )
            self.assertTrue((out_dir / "index.html").exists())
            self.assertTrue((out_dir / "vercel.json").exists())
            self.assertTrue((out_dir / "static" / "d3.v7.min.js").exists())
            self.assertTrue((out_dir / "static" / "styles.css").exists())
            self.assertTrue((out_dir / "static" / "main.js").exists())
            self.assertTrue((out_dir / "assets" / "concept_pruning.png").exists())

            precalc_dir = out_dir / "static" / "precalc"
            manifest_path = precalc_dir / "manifest.json"
            bmk_path = precalc_dir / "benchmarks.json"
            self.assertTrue(manifest_path.exists())
            self.assertTrue(bmk_path.exists())

            html = (out_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("window.ECG_STATIC_MODE = true", html)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], "precalc_v1")
            self.assertEqual(len(manifest["records_index"]), 48)
            self.assertEqual(len(manifest["datasets"]), 4)
            self.assertGreaterEqual(len(manifest["models"]), 2)
            self.assertGreater(len(manifest["best_models"]), 0)
            self.assertIn("superdiagnostic", manifest["counterfactual_presets"])

            bmk = json.loads(bmk_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(bmk["concept_pruning"]["n_runs"], 6)
            self.assertGreaterEqual(len(bmk["sota_baselines"]), 10)
            self.assertGreaterEqual(len(bmk["concept_relations"]), 1)
            self.assertGreaterEqual(len(bmk["figures"]), 10)

            for m in manifest["models"]:
                self.assertTrue((precalc_dir / "models" / f"{m['run_name']}.json").exists())

            first_rec_meta = manifest["records_index"][0]
            first_rec_path = precalc_dir / "records" / f"{first_rec_meta['dataset']}__{first_rec_meta['idx']}.json"
            self.assertTrue(first_rec_path.exists())
            first_rec = json.loads(first_rec_path.read_text(encoding="utf-8"))
            self.assertGreater(len(first_rec["precalc_counterfactuals"]), 0)

            # Reuse-precalc refresh keeps chunks intact and finishes cleanly
            build_vercel_bundle(out_dir=out_dir, reuse_precalc=True)
            self.assertTrue(manifest_path.exists())

            total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
            self.assertLess(total_bytes / (1024.0 * 1024.0), 50.0)

            # Zero-PyTorch PrecalcBackend parity checks against live FastAPI
            pb = PrecalcBackend(precalc_dir)
            self.assertEqual(pb.health()["mode"], "precalc")
            self.assertEqual(len(pb.get_datasets()["models"]), len(manifest["models"]))
            self.assertGreater(pb.list_records(dataset="ptbxl_test")["total"], 0)
            rec_detail = pb.get_record("ptbxl_test", first_rec_meta["idx"])
            self.assertEqual(len(rec_detail["signal"]), 12)
            self.assertEqual(len(pb.get_benchmarks()["figures"]), len(bmk["figures"]))
            self.assertGreaterEqual(pb.get_pruning()["concept_pruning"]["n_runs"], 6)

            with self.assertRaises(HTTPException) as ctx404:
                pb.get_record("../ptbxl_test", 0)
            self.assertEqual(ctx404.exception.status_code, 404)
            with self.assertRaises(HTTPException) as ctx400:
                pb.intervene("ptbxl_test", first_rec_meta["idx"], {"BAD_CONCEPT": 1.0})
            self.assertEqual(ctx400.exception.status_code, 400)

            for rname in (
                "superdiagnostic_clinical_12lead_cbm_sequential",
                "superdiagnostic_clinical_12lead_cem",
                "superdiagnostic_clinical_12lead_cbm_sequential_500hz",
            ):
                if not any(m["run_name"] == rname for m in manifest["models"]):
                    continue
                live_inf = self.client.post(
                    "/infer", json={"dataset": "ptbxl_test", "idx": first_rec_meta["idx"], "run_name": rname, "n_mc": 1}
                ).json()
                pre_inf = pb.infer("ptbxl_test", first_rec_meta["idx"], run_name=rname)
                for lc, pc in zip(live_inf["conditions"], pre_inf["conditions"]):
                    self.assertLess(abs(lc["prob"] - pc["prob"]), 1e-3)

                ov = {"HR_bpm": 125.0, "ST_dev_ant": 0.6, "QRS_axis_deg": -120.0, "T_axis_deg": 140.0}
                live_int = self.client.post(
                    "/intervene",
                    json={"dataset": "ptbxl_test", "idx": first_rec_meta["idx"], "run_name": rname, "overrides_raw": ov, "preserve_coupling": True},
                ).json()
                pre_int = pb.intervene(
                    "ptbxl_test", first_rec_meta["idx"], overrides_raw=ov, run_name=rname, preserve_coupling=True
                )
                for lc, pc in zip(live_int["intervened"]["conditions"], pre_int["intervened"]["conditions"]):
                    self.assertLess(abs(lc["prob"] - pc["prob"]), 1e-3)

            cf_res = pb.run_counterfactual(
                "ptbxl_test",
                first_rec_meta["idx"],
                run_name="superdiagnostic_clinical_12lead_cbm_sequential",
                preset_id="mi",
                direction="flip",
            )
            self.assertTrue(cf_res["supported"])
            self.assertGreater(len(cf_res["overrides_raw"]), 0)

            # PrecalcBackend regression check: stale target_condition="NORM" must not override preset "mi"
            cf_stale_pb = pb.run_counterfactual(
                "ptbxl_test",
                first_rec_meta["idx"],
                run_name="superdiagnostic_clinical_12lead_cbm_sequential",
                preset_id="mi",
                target_condition="NORM",
                direction="flip",
            )
            self.assertEqual(cf_stale_pb["target_condition"], "MI")
            self.assertEqual(cf_stale_pb["direction"], "increase")
            self.assertGreaterEqual(cf_stale_pb["prob_after"], cf_stale_pb["prob_before"])

            # Zero-dependency *.json.gz pack -> unpack roundtrip + PrecalcBackend direct .json.gz serving
            gz_dir = Path(tmpdir) / "precalc_gz"
            unpacked_out = Path(tmpdir) / "vercel_unpacked"
            pack_precalc_gz(precalc_dir, gz_dir)
            self.assertTrue((gz_dir / "manifest.json.gz").is_file())
            self.assertTrue((gz_dir / "benchmarks.json.gz").is_file())

            pb_gz = PrecalcBackend(gz_dir)
            self.assertEqual(pb_gz.health()["mode"], "precalc")
            self.assertEqual(len(pb_gz.get_datasets()["models"]), len(manifest["models"]))
            self.assertEqual(
                pb_gz.infer("ptbxl_test", first_rec_meta["idx"], run_name="superdiagnostic_clinical_12lead_cbm_sequential")["conditions"][0]["prob"],
                pb.infer("ptbxl_test", first_rec_meta["idx"], run_name="superdiagnostic_clinical_12lead_cbm_sequential")["conditions"][0]["prob"],
            )
            self.assertEqual(
                pb_gz.infer("ptbxl_test", first_rec_meta["idx"], run_name="superdiagnostic_clinical_12lead_cbm_detached")["model_type"],
                "cbm_sequential",
            )
            self.assertGreater(
                len(pb_gz.run_counterfactual("ptbxl_test", first_rec_meta["idx"], run_name="superdiagnostic_clinical_12lead_cbm_sequential", preset_id="mi", direction="flip")["overrides_raw"]),
                0,
            )
            with self.assertRaises(HTTPException) as ctx_gz_404:
                pb_gz.get_record("../ptbxl_test", 0)
            self.assertEqual(ctx_gz_404.exception.status_code, 404)

            build_from_precalc(precalc_dir=gz_dir, out_dir=unpacked_out)
            self.assertTrue((unpacked_out / "index.html").is_file())
            html_unpacked = (unpacked_out / "index.html").read_text(encoding="utf-8")
            self.assertIn("window.ECG_STATIC_MODE = true", html_unpacked)
            self.assertIn("tab-btn-overview", html_unpacked)
            self.assertIn("tab-overview", html_unpacked)
            self.assertIn("best-models-drawer", html_unpacked)
            self.assertIn("record-browser-drawer", html_unpacked)
            self.assertIn("tab-architecture", html_unpacked)
            self.assertIn("arch-card-cbm_independent", html_unpacked)
            self.assertIn("arch-card-cbm_sequential", html_unpacked)
            self.assertIn("arch-card-cem", html_unpacked)
            self.assertIn("arch-training-section", html_unpacked)
            self.assertIn("cbm-training-procedures", html_unpacked)
            self.assertIn("Independent CBM", html_unpacked)
            self.assertIn('data-try-family="cbm_independent"', html_unpacked)
            self.assertIn('data-arch-family="cbm_independent"', html_unpacked)
            self.assertIn("train-card-independent", html_unpacked)
            self.assertIn('data-try-family="multitask"', html_unpacked)
            self.assertIn("ConceptEmbeddingLayer.mix()", html_unpacked)
            self.assertTrue((unpacked_out / "static" / "precalc" / "manifest.json").is_file())
            self.assertTrue((unpacked_out / "static" / "precalc" / "benchmarks.json").is_file())
            self.assertTrue((unpacked_out / "assets" / "concept_pruning.png").is_file())
            unpacked_mb = sum(p.stat().st_size for p in unpacked_out.rglob("*") if p.is_file()) / (1024.0 * 1024.0)
            self.assertLess(unpacked_mb, 50.0)

    def test_vercel_configs_present_and_valid(self) -> None:
        exp_cfg_path = Path("explorer/vercel.json")
        self.assertFalse(Path("vercel.json").exists(), "Repo root vercel.json should not exist when explorer is Vercel root")
        self.assertTrue(exp_cfg_path.is_file(), "explorer/vercel.json missing")

        exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
        self.assertIsNone(exp_cfg.get("framework"))
        self.assertEqual(exp_cfg.get("installCommand"), "true")
        self.assertIn("build_vercel_from_precalc.py", exp_cfg.get("buildCommand", ""))
        self.assertEqual(exp_cfg.get("outputDirectory"), "vercel")

        run_sh = Path("explorer/run.sh").read_text(encoding="utf-8")
        self.assertIn("--precalc", run_sh)
        self.assertIn("EXPLORER_MODE", run_sh)

        # Verify shared ECG_* / EXPLORER_MODE env-var aliases & live override
        old_env = {k: os.environ.get(k) for k in ("EXPLORER_MODE", "ECG_EXPLORER_MODE", "PRECALC_DIR", "EXPLORER_PRECALC_DIR", "ECG_PRECALC_DIR")}
        try:
            for k in old_env:
                os.environ.pop(k, None)
            os.environ["ECG_EXPLORER_MODE"] = "live"
            self.assertIsNone(explorer_app_mod._detect_precalc_dir())
            os.environ["ECG_EXPLORER_MODE"] = "precalc"
            os.environ["ECG_PRECALC_DIR"] = "explorer/precalc"
            detected = explorer_app_mod._detect_precalc_dir()
            self.assertEqual(detected, (explorer_app_mod.REPO_ROOT / "explorer" / "precalc"))
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
