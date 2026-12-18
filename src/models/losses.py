"""Masked multi-type concept losses and multi-label condition classification losses."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.concepts.schema import ConceptSchema


def compute_pos_weight(
    targets: np.ndarray | torch.Tensor,
    target_mask: Optional[np.ndarray | torch.Tensor] = None,
    min_weight: float = 1.0,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """Compute per-class BCE `pos_weight = neg / max(pos, 1)` clamped to `[min_weight, max_weight]`."""
    y = torch.as_tensor(targets, dtype=torch.float32)
    if target_mask is not None:
        m = torch.as_tensor(target_mask, dtype=torch.float32)
        if m.ndim == 1:
            m = m.unsqueeze(-1).expand_as(y)
        valid = m > 0.5
    else:
        valid = torch.ones_like(y, dtype=torch.bool)

    pos = ((y > 0.5) & valid).sum(dim=0).float()
    neg = ((y <= 0.5) & valid).sum(dim=0).float()
    pw = neg / torch.clamp(pos, min=1.0)
    return torch.clamp(pw, min=float(min_weight), max=float(max_weight))


class ConditionCBMLoss(nn.Module):
    """Combined typed concept loss + multi-label condition BCEWithLogitsLoss.

    Concept loss components:
    - `presence`: soft BCE with logits against continuous fractions in [0, 1]
    - `binary`: binary BCE with logits against 0/1 SCP flags
    - `continuous`: masked heteroscedastic Gaussian NLL + Huber loss
    - `angle_deg`: masked heteroscedastic periodic angular loss `1 - cos(theta_hat - theta)`
    """

    def __init__(
        self,
        schema: Optional[ConceptSchema] = None,
        pos_weight: Optional[torch.Tensor] = None,
        var_reg_weight: float = 1e-3,
        huber_beta: float = 0.5,
        pos_weight_min: float = 1.0,
        pos_weight_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.schema = schema
        self.var_reg_weight = float(var_reg_weight)
        self.huber_beta = float(huber_beta)
        self.pos_weight_min = float(pos_weight_min)
        self.pos_weight_max = float(pos_weight_max)

        if pos_weight is not None:
            pw = torch.clamp(
                torch.as_tensor(pos_weight, dtype=torch.float32),
                min=self.pos_weight_min,
                max=self.pos_weight_max,
            )
            self.register_buffer("pos_weight", pw)
        else:
            self.register_buffer("pos_weight", None)

        if schema is not None:
            self.register_buffer(
                "is_presence",
                torch.tensor([s.kind == "presence" for s in schema.specs], dtype=torch.bool),
            )
            self.register_buffer(
                "is_binary",
                torch.tensor([s.kind == "binary" for s in schema.specs], dtype=torch.bool),
            )
            self.register_buffer(
                "is_continuous",
                torch.tensor([s.kind == "continuous" for s in schema.specs], dtype=torch.bool),
            )
            self.register_buffer(
                "is_angle",
                torch.tensor([s.kind == "angle_deg" for s in schema.specs], dtype=torch.bool),
            )
        else:
            empty = torch.zeros(0, dtype=torch.bool)
            self.register_buffer("is_presence", empty)
            self.register_buffer("is_binary", empty)
            self.register_buffer("is_continuous", empty)
            self.register_buffer("is_angle", empty)

    def compute_concept_loss(
        self,
        concept_raw: torch.Tensor,
        concept_act: torch.Tensor,
        concept_logvar: torch.Tensor,
        targets_norm: torch.Tensor,
        concept_mask: torch.Tensor,
        angle_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute masked typed concept loss across presence, binary, continuous, and angular concepts."""
        if self.schema is None:
            raise ValueError("compute_concept_loss requires a ConceptSchema")

        c_raw = concept_raw.float()
        c_act = concept_act.float()
        c_lv = concept_logvar.float()
        tgt = targets_norm.float()
        msk = concept_mask.float()
        losses = torch.zeros_like(c_raw, dtype=torch.float32)

        if self.is_presence.any():
            p = self.is_presence
            losses[:, p] = F.binary_cross_entropy_with_logits(
                c_raw[:, p],
                torch.clamp(tgt[:, p], 0.0, 1.0),
                reduction="none",
            )

        if self.is_binary.any():
            b = self.is_binary
            losses[:, b] = F.binary_cross_entropy_with_logits(
                c_raw[:, b],
                torch.clamp(tgt[:, b], 0.0, 1.0),
                reduction="none",
            )

        if self.is_continuous.any():
            c = self.is_continuous
            lv = c_lv[:, c]
            diff = c_act[:, c] - tgt[:, c]
            nll = 0.5 * (torch.exp(-lv) * (diff ** 2) + lv) + self.var_reg_weight * (lv ** 2)
            huber = F.smooth_l1_loss(c_act[:, c], tgt[:, c], beta=self.huber_beta, reduction="none")
            losses[:, c] = 0.5 * nll + 0.5 * huber

        if self.is_angle.any():
            a = self.is_angle
            lv = c_lv[:, a]
            ang_err = 1.0 - torch.cos(c_act[:, a] - tgt[:, a])
            losses[:, a] = torch.exp(-lv) * ang_err + 0.5 * lv + self.var_reg_weight * (lv ** 2)

        masked = losses * msk
        denom = torch.clamp(msk.sum(), min=1.0)
        total = masked.sum() / denom

        # Mild neutral prior on unobserved continuous slots so missingness does not drift unboundedly
        if self.is_continuous.any():
            c = self.is_continuous
            unobs = 1.0 - msk[:, c]
            if float(unobs.sum().item()) > 0.5:
                prior_pen = 0.05 * ((c_act[:, c] ** 2) * unobs).sum() / torch.clamp(unobs.sum(), min=1.0)
                total = total + prior_pen

        # Keep unconstrained (sin, cos) angle vectors near the unit circle for numerical stability
        if angle_vec is not None and self.is_angle.any():
            norm_sq = (angle_vec.float() ** 2).sum(dim=-1)
            unit_reg = 1e-3 * ((norm_sq - 1.0) ** 2).mean()
            total = total + unit_reg

        return total

    def compute_task_loss(
        self,
        task_logits: torch.Tensor,
        targets: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute multi-label BCEWithLogitsLoss with optional capped `pos_weight` and `target_mask`."""
        logits = task_logits.float()
        y = targets.float()
        if self.pos_weight is not None:
            pw = self.pos_weight.to(device=logits.device, dtype=torch.float32)
            loss_mat = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw, reduction="none")
        else:
            loss_mat = F.binary_cross_entropy_with_logits(logits, y, reduction="none")

        if target_mask is not None:
            tm = target_mask.float().to(device=logits.device)
            if tm.ndim == 1:
                tm = tm.unsqueeze(-1).expand_as(loss_mat)
            return (loss_mat * tm).sum() / torch.clamp(tm.sum(), min=1.0)
        return loss_mat.mean()

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        concepts_norm: Optional[torch.Tensor] = None,
        concept_mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        lambda_concept: float = 1.0,
        w_task: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute weighted `w_task * task_loss + lambda_concept * concept_loss` and log parts."""
        total = torch.zeros((), device=out["task_logits"].device, dtype=torch.float32)
        parts: Dict[str, float] = {}

        if w_task > 0.0:
            t_loss = self.compute_task_loss(out["task_logits"], targets, target_mask=target_mask)
            total = total + float(w_task) * t_loss
            parts["task_loss"] = float(t_loss.detach().item())

        if (
            lambda_concept > 0.0
            and self.schema is not None
            and "concept_raw" in out
            and concepts_norm is not None
            and concept_mask is not None
        ):
            c_loss = self.compute_concept_loss(
                out["concept_raw"],
                out["concept_act"],
                out["concept_logvar"],
                concepts_norm,
                concept_mask,
                angle_vec=out.get("angle_vec"),
            )
            total = total + float(lambda_concept) * c_loss
            parts["concept_loss"] = float(c_loss.detach().item())

        parts["total_loss"] = float(total.detach().item())
        return total, parts
