"""Five ECG Condition model families: cbm_detached, cbm_joint, cem, multitask, blackbox."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.concepts.schema import ConceptSchema
from src.models.encoder import SEResNet1D

MODEL_TYPES: Tuple[str, ...] = ("cbm_detached", "cbm_joint", "cem", "multitask", "blackbox")


class ConceptHead(nn.Module):
    """Heteroscedastic concept prediction head `(raw, act, logvar)` aligned with `ConceptSchema`.

    Activations:
    - `presence` / `binary` -> `sigmoid` in [0, 1]
    - `angle_deg` -> `pi * tanh` in (-pi, pi)
    - `continuous` -> linear
    """

    def __init__(self, latent_dim: int, schema: ConceptSchema) -> None:
        super().__init__()
        self.schema = schema
        num_concepts = schema.num_concepts
        hdim = max(latent_dim // 2, 128)
        self.proj = nn.Sequential(
            nn.Linear(latent_dim, hdim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hdim, num_concepts)
        self.logvar_head = nn.Linear(hdim, num_concepts)

        self.register_buffer(
            "is_prob",
            torch.tensor([s.kind in ("presence", "binary") for s in schema.specs], dtype=torch.bool),
        )
        self.register_buffer(
            "is_angle",
            torch.tensor([s.kind == "angle_deg" for s in schema.specs], dtype=torch.bool),
        )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.proj(z)
        raw = self.mu_head(h)
        logvar = torch.clamp(self.logvar_head(h), min=-6.0, max=4.0)

        act = raw.clone()
        if self.is_prob.any():
            act[:, self.is_prob] = torch.sigmoid(raw[:, self.is_prob])
        if self.is_angle.any():
            act[:, self.is_angle] = math.pi * torch.tanh(raw[:, self.is_angle])
        return raw, act, logvar


class ConceptEmbeddingLayer(nn.Module):
    """Non-saturating Concept Embedding Layer for presence/binary and continuous/angular concepts.

    - `presence` / `binary`: `p_k * c_k^+ + (1 - p_k) * c_k^-`
    - `continuous` / `angle_deg`: `g_k * c_k^+ + (1 - g_k) * c_k^- + z_k * w_k`, where `g_k = sigmoid(z_k)`
    """

    def __init__(self, latent_dim: int, schema: ConceptSchema, emb_size: int = 16) -> None:
        super().__init__()
        self.schema = schema
        self.K = schema.num_concepts
        self.emb_size = int(emb_size)

        hidden = max(latent_dim // 2, self.K * self.emb_size)
        self.emb_net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * self.K * self.emb_size),
        )
        # Learnable linear residual weights so extreme continuous z values never saturate.
        self.w_cont = nn.Parameter(torch.randn(self.K, self.emb_size) * 0.05)

        self.register_buffer(
            "is_prob",
            torch.tensor([s.kind in ("presence", "binary") for s in schema.specs], dtype=torch.bool),
        )

    def get_pair_embeddings(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        raw = self.emb_net(z).view(B, self.K, 2, self.emb_size)
        return raw[:, :, 0, :], raw[:, :, 1, :]

    def mix(
        self,
        c_pos: torch.Tensor,
        c_neg: torch.Tensor,
        c_act: torch.Tensor,
    ) -> torch.Tensor:
        """Mix concept polarity embeddings `(B, K, E)` using activated concepts `(B, K)`."""
        prob_mask = self.is_prob.unsqueeze(0)  # (1, K)
        gate = torch.where(prob_mask, c_act, torch.sigmoid(c_act)).unsqueeze(-1)
        mixed = gate * c_pos + (1.0 - gate) * c_neg

        if (~self.is_prob).any():
            cont_scale = torch.where(prob_mask, torch.zeros_like(c_act), c_act).unsqueeze(-1)
            mixed = mixed + cont_scale * self.w_cont.unsqueeze(0)

        return mixed.reshape(c_act.shape[0], self.K * self.emb_size)


class TaskHead(nn.Module):
    """Multi-label condition classification head (linear when `hidden_dim == 0`, MLP otherwise)."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden_dim: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)

        if self.hidden_dim > 0:
            self.trunk: nn.Module = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            feat_dim = self.hidden_dim
        else:
            self.trunk = nn.Identity()
            feat_dim = self.in_dim

        self.classifier = nn.Linear(feat_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.trunk(x))


class ECGConditionModel(nn.Module):
    """Unified wrapper for all 5 multi-label ECG condition model families."""

    def __init__(
        self,
        model_type: str,
        schema: Optional[ConceptSchema],
        task: str,
        num_classes: int,
        base_channels: int = 64,
        emb_size: int = 16,
        dropout: float = 0.2,
        mc_dropout_rate: float = 0.1,
        task_hidden_dim: int = 0,
        in_channels: int = 12,
    ) -> None:
        super().__init__()
        if model_type not in MODEL_TYPES:
            raise ValueError(f"Unknown model_type '{model_type}', expected one of {MODEL_TYPES}")
        if model_type != "blackbox" and schema is None:
            raise ValueError(f"model_type '{model_type}' requires a ConceptSchema")

        self.model_type = model_type
        self.schema = schema
        self.task = str(task)
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)
        self.emb_size = int(emb_size)
        self.task_hidden_dim = int(task_hidden_dim)

        self.encoder = SEResNet1D(
            in_channels=in_channels,
            base_channels=base_channels,
            dropout=dropout,
            mc_dropout_rate=mc_dropout_rate,
        )
        latent_dim = self.encoder.latent_dim

        self.concept_head: Optional[ConceptHead] = (
            None if model_type == "blackbox" else ConceptHead(latent_dim, schema)  # type: ignore[arg-type]
        )
        self.cem_layer: Optional[ConceptEmbeddingLayer] = (
            ConceptEmbeddingLayer(latent_dim, schema, emb_size=emb_size)  # type: ignore[arg-type]
            if model_type == "cem"
            else None
        )

        if model_type in {"cbm_detached", "cbm_joint"}:
            assert schema is not None
            self.task_head = TaskHead(
                in_dim=schema.num_concepts,
                num_classes=self.num_classes,
                hidden_dim=self.task_hidden_dim,
                dropout=dropout,
            )
        elif model_type == "cem":
            assert schema is not None
            self.task_head = TaskHead(
                in_dim=schema.num_concepts * self.emb_size,
                num_classes=self.num_classes,
                hidden_dim=self.task_hidden_dim,
                dropout=dropout,
            )
        else:  # multitask | blackbox
            effective_hidden = self.task_hidden_dim if self.task_hidden_dim > 0 else 128
            self.task_head = TaskHead(
                in_dim=latent_dim,
                num_classes=self.num_classes,
                hidden_dim=effective_hidden,
                dropout=dropout,
            )

    def forward(
        self,
        x: torch.Tensor,
        concept_override: Optional[torch.Tensor] = None,
        concept_override_mask: Optional[torch.Tensor] = None,
        rand_int_prob: float = 0.0,
        gt_concepts: Optional[torch.Tensor] = None,
        gt_mask: Optional[torch.Tensor] = None,
        mc_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        z = self.encoder(x, mc_dropout=mc_dropout)
        out: Dict[str, torch.Tensor] = {"z": z}

        if self.model_type == "blackbox":
            out["task_logits"] = self.task_head(z)
            return out

        assert self.concept_head is not None
        concept_raw, concept_act, concept_logvar = self.concept_head(z)
        out["concept_raw"] = concept_raw
        out["concept_act"] = concept_act
        out["concept_logvar"] = concept_logvar

        if self.model_type == "multitask":
            out["task_logits"] = self.task_head(z)
            return out

        c_used = concept_act
        if self.model_type == "cbm_detached":
            c_used = c_used.detach()

        if concept_override is not None:
            override_cast = concept_override.to(dtype=c_used.dtype, device=c_used.device)
            if concept_override_mask is not None:
                mask_b = concept_override_mask.to(device=c_used.device) > 0.5
                c_used = torch.where(mask_b, override_cast, c_used)
            else:
                c_used = override_cast
        elif (
            self.training
            and self.model_type in {"cbm_joint", "cem"}
            and rand_int_prob > 0.0
            and gt_concepts is not None
        ):
            gt_cast = gt_concepts.to(dtype=c_used.dtype, device=c_used.device)
            rand_m = torch.rand_like(c_used, dtype=torch.float32) < float(rand_int_prob)
            if gt_mask is not None:
                rand_m = rand_m & (gt_mask.to(device=c_used.device) > 0.5)
            c_used = torch.where(rand_m, gt_cast, c_used)

        out["concept_used"] = c_used

        if self.model_type == "cem":
            assert self.cem_layer is not None
            c_pos, c_neg = self.cem_layer.get_pair_embeddings(z)
            cem_mixed = self.cem_layer.mix(c_pos, c_neg, c_used)
            out["cem_c_pos"] = c_pos
            out["cem_c_neg"] = c_neg
            out["cem_mixed"] = cem_mixed
            out["task_logits"] = self.task_head(cem_mixed)
        else:
            out["task_logits"] = self.task_head(c_used)

        return out

    def predict_from_concepts(
        self,
        c_act: torch.Tensor,
        c_pos: Optional[torch.Tensor] = None,
        c_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute task logits directly from an intervened or ground-truth concept tensor."""
        if self.model_type in {"cbm_detached", "cbm_joint"}:
            return self.task_head(c_act)
        if self.model_type == "cem":
            assert self.cem_layer is not None
            if c_pos is None or c_neg is None:
                raise ValueError("predict_from_concepts for 'cem' requires c_pos and c_neg")
            cem_mixed = self.cem_layer.mix(c_pos, c_neg, c_act)
            return self.task_head(cem_mixed)
        raise ValueError(
            f"predict_from_concepts is only supported for bottleneck models, got '{self.model_type}'"
        )

    @torch.no_grad()
    def predict_with_mc_uncertainty(
        self,
        x: torch.Tensor,
        n_mc: int = 10,
        concept_override: Optional[torch.Tensor] = None,
        concept_override_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run BatchNorm-safe MC-Dropout passes to decompose aleatoric & epistemic uncertainty."""
        was_training = self.training
        self.eval()

        logits_list = []
        probs_list = []
        c_acts = []
        c_vars = []

        passes = max(1, int(n_mc))
        for _ in range(passes):
            out = self.forward(
                x,
                concept_override=concept_override,
                concept_override_mask=concept_override_mask,
                mc_dropout=(passes > 1),
            )
            logits = out["task_logits"].float()
            logits_list.append(logits)
            probs_list.append(torch.sigmoid(logits))
            if "concept_act" in out:
                c_acts.append(out["concept_act"].float())
                c_vars.append(torch.exp(out["concept_logvar"].float()))

        if was_training:
            self.train()

        probs_stk = torch.stack(probs_list, dim=0)  # (M, B, C)
        logits_stk = torch.stack(logits_list, dim=0)
        p_mean = probs_stk.mean(dim=0)
        p_clip = torch.clamp(p_mean, 1e-6, 1.0 - 1e-6)
        pred_entropy = -(p_clip * torch.log(p_clip) + (1.0 - p_clip) * torch.log(1.0 - p_clip))

        ps_clip = torch.clamp(probs_stk, 1e-6, 1.0 - 1e-6)
        expected_entropy = -(ps_clip * torch.log(ps_clip) + (1.0 - ps_clip) * torch.log(1.0 - ps_clip)).mean(dim=0)

        res: Dict[str, torch.Tensor] = {
            "task_logits": logits_stk.mean(dim=0),
            "task_probs": p_mean,
            "task_epistemic_std": probs_stk.std(dim=0, unbiased=False),
            "task_aleatoric_std": torch.sqrt(torch.clamp(p_mean * (1.0 - p_mean), min=0.0)),
            "task_predictive_entropy": pred_entropy,
            "task_mutual_information": torch.clamp(pred_entropy - expected_entropy, min=0.0),
        }

        if c_acts:
            ca_stk = torch.stack(c_acts, dim=0)
            cv_stk = torch.stack(c_vars, dim=0)
            res["concept_act"] = ca_stk.mean(dim=0)
            res["concept_epistemic_std"] = ca_stk.std(dim=0, unbiased=False)
            res["concept_aleatoric_std"] = torch.sqrt(cv_stk.mean(dim=0))
            res["concept_total_std"] = torch.sqrt(cv_stk.mean(dim=0) + ca_stk.var(dim=0, unbiased=False))

        return res


def build_model(cfg: dict, schema: Optional[ConceptSchema], num_classes: int) -> ECGConditionModel:
    """Instantiate `ECGConditionModel` from parsed YAML config dict."""
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("training", {})
    return ECGConditionModel(
        model_type=str(mcfg.get("type", "cbm_detached")),
        schema=schema,
        task=str(tcfg.get("task", "superdiagnostic")),
        num_classes=int(num_classes),
        base_channels=int(mcfg.get("base_channels", 64)),
        emb_size=int(mcfg.get("emb_size", 16)),
        dropout=float(mcfg.get("dropout", 0.2)),
        mc_dropout_rate=float(mcfg.get("mc_dropout_rate", 0.1)),
        task_hidden_dim=int(mcfg.get("task_hidden_dim", 0)),
        in_channels=int(mcfg.get("in_channels", 12)),
    )
