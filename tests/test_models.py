"""Unit tests for T5: SEResNet1D, all 5 model families, 4 concept sets, 3 tasks, losses, and MC uncertainty."""
from __future__ import annotations

import math
import unittest

import torch

from src.concepts.schema import get_concept_schema
from src.models.cbm import MODEL_TYPES, ECGConditionModel
from src.models.encoder import SEResNet1D
from src.models.losses import ConditionCBMLoss, compute_pos_weight
from src.utils import get_task_class_names


class TestModelsAndLosses(unittest.TestCase):
    def test_seresnet1d_shapes_and_bn_safe_mc_dropout(self) -> None:
        enc = SEResNet1D(in_channels=12, base_channels=64, dropout=0.2, mc_dropout_rate=0.2)
        x = torch.randn(3, 12, 1000)
        enc.eval()
        z1 = enc(x, mc_dropout=False)
        z2 = enc(x, mc_dropout=False)
        self.assertEqual(tuple(z1.shape), (3, 512))
        self.assertTrue(torch.allclose(z1, z2))

        z_mc1 = enc(x, mc_dropout=True)
        z_mc2 = enc(x, mc_dropout=True)
        self.assertFalse(enc.training)
        self.assertGreater(float(torch.abs(z_mc1 - z_mc2).max().item()), 1e-4)

    def test_all_model_families_concept_sets_and_tasks(self) -> None:
        x = torch.randn(4, 12, 1000)
        for task in ("superdiagnostic", "subdiagnostic", "rhythm"):
            num_classes = len(get_task_class_names(task))
            targets = torch.randint(0, 2, (4, num_classes)).float()
            t_mask = torch.ones(4, num_classes)
            for cset in ("minimal", "rich", "clinical_12lead", "hybrid"):
                schema = get_concept_schema(cset, task=task)
                K = schema.num_concepts
                c_gt = torch.randn(4, K)
                c_msk = torch.ones(4, K)
                for model_type in MODEL_TYPES:
                    model = ECGConditionModel(
                        model_type=model_type,
                        schema=None if model_type == "blackbox" else schema,
                        task=task,
                        num_classes=num_classes,
                        base_channels=16,
                    )
                    out = model(x, rand_int_prob=0.25, gt_concepts=c_gt, gt_mask=c_msk)
                    self.assertEqual(tuple(out["z"].shape), (4, 128))
                    self.assertEqual(tuple(out["task_logits"].shape), (4, num_classes))

                    loss_fn = ConditionCBMLoss(
                        schema=None if model_type == "blackbox" else schema,
                        pos_weight=torch.ones(num_classes) * 2.0,
                    )
                    loss, parts = loss_fn(
                        out,
                        targets=targets,
                        concepts_norm=c_gt,
                        concept_mask=c_msk,
                        target_mask=t_mask,
                    )
                    self.assertTrue(torch.isfinite(loss).item())
                    self.assertIn("task_loss", parts)
                    if model_type != "blackbox":
                        self.assertIn("concept_loss", parts)
                    if model_type == "cem":
                        self.assertIn("cem_c_pos", out)
                        self.assertIn("cem_c_neg", out)
                        self.assertIn("cem_mixed", out)

    def test_cbm_detached_stops_task_gradients(self) -> None:
        schema = get_concept_schema("clinical_12lead", task="superdiagnostic")
        model = ECGConditionModel("cbm_detached", schema, task="superdiagnostic", num_classes=5, base_channels=16)
        x = torch.randn(4, 12, 1000)
        out = model(x)
        loss = out["task_logits"].sum()
        loss.backward()
        self.assertIsNotNone(model.task_head.classifier.weight.grad)
        for p in model.encoder.parameters():
            self.assertTrue(p.grad is None or torch.all(p.grad == 0))
        assert model.concept_head is not None
        for p in model.concept_head.parameters():
            self.assertTrue(p.grad is None or torch.all(p.grad == 0))

    def test_hybrid_binary_loss_periodic_angle_and_pos_weight_cap(self) -> None:
        schema = get_concept_schema("hybrid", task="superdiagnostic")
        loss_fn = ConditionCBMLoss(schema)
        ang_idx = schema.index("QRS_axis_deg")

        c_raw = torch.zeros(1, schema.num_concepts)
        c_act = torch.zeros(1, schema.num_concepts)
        c_lv = torch.zeros(1, schema.num_concepts)
        c_gt = torch.zeros(1, schema.num_concepts)
        c_msk = torch.zeros(1, schema.num_concepts)
        c_msk[0, ang_idx] = 1.0

        # +179 deg vs -179 deg (2 deg apart across +-180 wrap)
        c_act[0, ang_idx] = math.radians(179.0)
        c_gt[0, ang_idx] = math.radians(-179.0)
        ang_loss = loss_fn.compute_concept_loss(c_raw, c_act, c_lv, c_gt, c_msk)
        self.assertLess(float(ang_loss.item()), 0.01)

        # Verify binary SCP concept flags activate via sigmoid in ConceptHead
        model = ECGConditionModel("cbm_joint", schema, task="superdiagnostic", num_classes=5, base_channels=16)
        out = model(torch.randn(2, 12, 1000))
        bin_idx = [i for i, k in enumerate(schema.kinds) if k == "binary"]
        self.assertGreater(len(bin_idx), 0)
        bin_vals = out["concept_act"][:, bin_idx]
        self.assertTrue(torch.all((bin_vals > 0.0) & (bin_vals < 1.0)).item())

        # Capped pos_weight in [1.0, 10.0]
        imbalanced = torch.zeros(100, 3)
        imbalanced[0, 0] = 1.0  # ratio 99 -> capped at 10.0
        imbalanced[:60, 1] = 1.0  # ratio 40/60 -> floored at 1.0
        imbalanced[:20, 2] = 1.0  # ratio 80/20 = 4.0
        pw = compute_pos_weight(imbalanced, min_weight=1.0, max_weight=10.0)
        self.assertAlmostEqual(float(pw[0].item()), 10.0, places=4)
        self.assertAlmostEqual(float(pw[1].item()), 1.0, places=4)
        self.assertAlmostEqual(float(pw[2].item()), 4.0, places=4)

    def test_cem_interventions_predict_from_concepts_and_mc_uncertainty(self) -> None:
        schema = get_concept_schema("clinical_12lead", task="superdiagnostic")
        cem = ECGConditionModel("cem", schema, task="superdiagnostic", num_classes=5, base_channels=16)
        cem.eval()
        x = torch.randn(2, 12, 1000)
        hr_idx = schema.index("HR_bpm")
        int_a = torch.zeros(2, schema.num_concepts)
        int_b = torch.zeros(2, schema.num_concepts)
        int_m = torch.zeros(2, schema.num_concepts)
        int_m[:, hr_idx] = 1.0
        int_a[:, hr_idx] = -3.5
        int_b[:, hr_idx] = 3.5

        out_a = cem(x, concept_override=int_a, concept_override_mask=int_m)
        out_b = cem(x, concept_override=int_b, concept_override_mask=int_m)
        self.assertGreater(
            float(torch.abs(out_a["task_logits"] - out_b["task_logits"]).max().detach().item()),
            1e-4,
        )

        # predict_from_concepts matches full forward when using exact same concept_used and pair embeddings
        logits_direct = cem.predict_from_concepts(
            out_a["concept_used"], c_pos=out_a["cem_c_pos"], c_neg=out_a["cem_c_neg"]
        )
        self.assertTrue(torch.allclose(logits_direct, out_a["task_logits"], atol=1e-5))

        # RandInt during training uses gt_concepts when rand_int_prob=1.0
        cem.train()
        gt = torch.full((2, schema.num_concepts), 0.75)
        gt_m = torch.ones(2, schema.num_concepts)
        out_ri = cem(x, rand_int_prob=1.0, gt_concepts=gt, gt_mask=gt_m)
        self.assertTrue(torch.allclose(out_ri["concept_used"], gt))

        # BatchNorm-safe MC uncertainty keeps BN in eval while producing epistemic std
        cem.eval()
        mc = cem.predict_with_mc_uncertainty(x, n_mc=4)
        self.assertFalse(cem.training)
        self.assertEqual(tuple(mc["task_probs"].shape), (2, 5))
        self.assertGreater(float(mc["task_epistemic_std"].max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
