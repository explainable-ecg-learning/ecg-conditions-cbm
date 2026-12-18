"""Training CLI for ECG Condition CBMs, CEMs, Multi-Task, and Black-Box baselines.

Supports `--task superdiagnostic|subdiagnostic|rhythm`,
`--concept-set minimal|rich|clinical_12lead|hybrid`,
2-stage independent (`cbm_independent`) & sequential (`cbm_sequential`) training, RandInt, BF16/TF32, cosine LR,
early stopping, and val-tuned per-class F1 thresholds.

Usage:
    .venv/bin/python -m src.train --config configs/dev.yaml --task superdiagnostic \
        --concept-set clinical_12lead --model-type cbm_sequential --run-dir runs/dev_cbm_sequential
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.concepts.schema import ConceptNormalizer, ConceptSchema, get_concept_schema
from src.data.datasets import ECGConditionDataset, create_dataloader
from src.models.cbm import (
    MODEL_TYPE_ALIASES,
    MODEL_TYPES,
    ECGConditionModel,
    build_model,
    normalize_model_type,
)
from src.models.losses import ConditionCBMLoss, compute_pos_weight
from src.utils import (
    TASK_NAMES,
    compute_multilabel_metrics,
    get_task_class_names,
    set_seed,
    tune_multilabel_thresholds,
)


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _extract_train_targets_and_mask(
    dataset: ECGConditionDataset,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if hasattr(dataset, "targets"):
        targets = np.asarray(dataset.targets, dtype=np.float32)
        tmask = (
            np.asarray(dataset.target_mask, dtype=np.float32)
            if hasattr(dataset, "target_mask")
            else None
        )
        return targets, tmask

    ys, ms = [], []
    for i in range(len(dataset)):
        item = dataset[i]
        ys.append(item["targets"].numpy())
        ms.append(item["target_mask"].numpy())
    return np.stack(ys, axis=0), np.stack(ms, axis=0)


@torch.no_grad()
def _evaluate_split(
    model: ECGConditionModel,
    loader,
    loss_fn: ConditionCBMLoss,
    class_names: Sequence[str],
    device: torch.device,
    use_amp: bool,
) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    t_losses: List[float] = []
    c_losses: List[float] = []
    probs_all, targets_all, tmasks_all = [], [], []

    for raw_batch in loader:
        b = _move_batch(raw_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(b["signal"])
            t_loss = loss_fn.compute_task_loss(
                out["task_logits"], b["targets"], target_mask=b["target_mask"]
            )
            if model.model_type != "blackbox" and "concept_raw" in out:
                c_loss = loss_fn.compute_concept_loss(
                    out["concept_raw"],
                    out["concept_act"],
                    out["concept_logvar"],
                    b["concepts_norm"],
                    b["concept_mask"],
                    angle_vec=out.get("angle_vec"),
                )
                c_losses.append(float(c_loss.item()))

        t_losses.append(float(t_loss.item()))
        probs_all.append(torch.sigmoid(out["task_logits"].float()).cpu().numpy())
        targets_all.append(b["targets"].float().cpu().numpy())
        tmasks_all.append(b["target_mask"].float().cpu().numpy())

    y_prob = np.concatenate(probs_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    y_mask = np.concatenate(tmasks_all, axis=0)

    val_thresholds = np.asarray(
        tune_multilabel_thresholds(y_true, y_prob, target_mask=y_mask),
        dtype=np.float32,
    )
    ml_metrics = compute_multilabel_metrics(
        y_true,
        y_prob,
        class_names=list(class_names),
        thresholds=val_thresholds,
        target_mask=y_mask,
        compute_ci=False,
    )

    metrics: Dict[str, float] = {
        "val_task_loss": float(np.mean(t_losses)) if t_losses else 0.0,
        "val_concept_loss": float(np.mean(c_losses)) if c_losses else 0.0,
        "val_macro_auroc": float(ml_metrics.get("macro_auroc", 0.0)),
        "val_micro_auroc": float(ml_metrics.get("micro_auroc", 0.0)),
        "val_macro_auprc": float(ml_metrics.get("macro_auprc", 0.0)),
        "val_macro_f1": float(ml_metrics.get("macro_f1", 0.0)),
        "val_micro_f1": float(ml_metrics.get("micro_f1", 0.0)),
    }
    return metrics, val_thresholds


@torch.no_grad()
def _evaluate_gt_concepts_split(
    model: ECGConditionModel,
    loader,
    loss_fn: ConditionCBMLoss,
    class_names: Sequence[str],
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    """Evaluate TaskHead directly on ground-truth normalized concepts `c_gt_norm` (for `cbm_independent`)."""
    model.eval()
    t_losses: List[float] = []
    probs_all, targets_all, tmasks_all = [], [], []
    for raw_batch in loader:
        b = _move_batch(raw_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model.task_head(model.expand_concepts_for_linear(b["concepts_norm"]))
            t_loss = loss_fn.compute_task_loss(
                logits, b["targets"], target_mask=b["target_mask"]
            )
        t_losses.append(float(t_loss.item()))
        probs_all.append(torch.sigmoid(logits.float()).cpu().numpy())
        targets_all.append(b["targets"].float().cpu().numpy())
        tmasks_all.append(b["target_mask"].float().cpu().numpy())

    y_prob = np.concatenate(probs_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    y_mask = np.concatenate(tmasks_all, axis=0)
    thr = np.asarray(
        tune_multilabel_thresholds(y_true, y_prob, target_mask=y_mask),
        dtype=np.float32,
    )
    ml = compute_multilabel_metrics(
        y_true,
        y_prob,
        class_names=list(class_names),
        thresholds=thr,
        target_mask=y_mask,
        compute_ci=False,
    )
    return {
        "val_gt_task_loss": float(np.mean(t_losses)) if t_losses else 0.0,
        "val_gt_macro_auroc": float(ml.get("macro_auroc", 0.0)),
    }


def _save_checkpoint(
    path: Path,
    model: ECGConditionModel,
    cfg: dict,
    task: str,
    concept_set: str,
    class_names: Sequence[str],
    normalizer: Optional[ConceptNormalizer],
    val_thresholds: np.ndarray,
    best_val_metric: float,
    epoch: int,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "model_type": model.model_type,
            "task": task,
            "concept_set": concept_set,
            "input_sr": int(model.input_sr),
            "class_names": list(class_names),
            "normalizer_state": normalizer.to_dict() if normalizer is not None else None,
            "val_thresholds": [float(x) for x in np.asarray(val_thresholds).ravel()],
            "best_val_metric": float(best_val_metric),
            "epoch": int(epoch),
        },
        path,
    )


def _load_stage1_weights_into_model(
    model: ECGConditionModel,
    init_path: Path,
    expected_concept_set: str,
    expected_sr: int,
    device: torch.device,
) -> Path:
    ckpt_file = init_path / "best_model.pt" if init_path.is_dir() else init_path
    if not ckpt_file.exists():
        raise FileNotFoundError(f"--init-stage1-from checkpoint not found: {ckpt_file}")
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    src_cset = str(ckpt.get("concept_set") or ckpt.get("config", {}).get("concepts", {}).get("concept_set", ""))
    src_sr = int(ckpt.get("input_sr") or ckpt.get("config", {}).get("data", {}).get("sampling_rate", 100))
    if src_cset and src_cset != expected_concept_set:
        raise ValueError(
            f"--init-stage1-from concept_set mismatch: checkpoint has '{src_cset}', expected '{expected_concept_set}'"
        )
    if src_sr != expected_sr:
        raise ValueError(
            f"--init-stage1-from input_sr mismatch: checkpoint has {src_sr} Hz, expected {expected_sr} Hz"
        )
    sd = ckpt.get("model_state_dict") or ckpt.get("model_state") or {}
    s1_sd = {k: v for k, v in sd.items() if k.startswith("encoder.") or k.startswith("concept_head.")}
    if not s1_sd:
        raise ValueError(f"No encoder/concept_head weights found in {ckpt_file}")
    missing, unexpected = model.load_state_dict(s1_sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith("task_head.") and not k.startswith("cem_layer.")]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Stage-1 weight load mismatch from {ckpt_file}: missing={bad_missing}, unexpected={unexpected}"
        )
    return ckpt_file


def train_from_config(
    cfg: dict,
    run_dir: Path,
    device: torch.device,
    init_stage1_from: Optional[Path] = None,
) -> Dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    ccfg = cfg["concepts"]
    dcfg = cfg["data"]

    set_seed(int(tcfg.get("seed", 42)))

    cache_dir = Path(dcfg["cache_dir"])
    concept_set = str(ccfg["concept_set"])
    model_type = normalize_model_type(str(mcfg["type"]))
    mcfg["type"] = model_type
    task = str(tcfg["task"])
    input_sr = int(dcfg.get("sampling_rate", 100))
    class_names = list(get_task_class_names(task))
    num_classes = len(class_names)

    norm_91 = ConceptNormalizer.load(cache_dir / "normalizer_91.json")
    schema: Optional[ConceptSchema] = get_concept_schema(concept_set, task=task)
    assert schema is not None
    norm_sliced = norm_91.slice_to_schema(schema)
    norm_sliced.save(run_dir / "normalizer.json")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    train_ds = ECGConditionDataset(
        cache_dir / "ptbxl_train.h5",
        task=task,
        concept_set=concept_set,
        normalizer=norm_91,
        augment=True,
    )
    val_ds = ECGConditionDataset(
        cache_dir / "ptbxl_val.h5",
        task=task,
        concept_set=concept_set,
        normalizer=norm_91,
        augment=False,
    )

    bs = int(tcfg.get("batch_size", 128))
    nw = int(tcfg.get("num_workers", 4))
    train_loader = create_dataloader(train_ds, batch_size=bs, shuffle=True, num_workers=nw)
    val_loader = create_dataloader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    model = build_model(
        cfg,
        schema=None if model_type == "blackbox" else schema,
        num_classes=num_classes,
        input_sr=input_sr,
    ).to(device)
    use_amp = (device.type == "cuda") and bool(tcfg.get("bf16", True))

    tr_targets, tr_tmask = _extract_train_targets_and_mask(train_ds)
    pos_weight_max = float(tcfg.get("pos_weight_max", 10.0))
    pos_weight = compute_pos_weight(
        tr_targets,
        target_mask=tr_tmask,
        min_weight=1.0,
        max_weight=pos_weight_max,
    )
    var_reg = float(tcfg.get("var_reg_weight", 1e-3))
    loss_fn = ConditionCBMLoss(
        schema=None if model_type == "blackbox" else schema,
        pos_weight=pos_weight,
        var_reg_weight=var_reg,
        pos_weight_min=1.0,
        pos_weight_max=pos_weight_max,
    ).to(device)

    history: List[Dict[str, float]] = []
    ckpt_path = run_dir / "best_model.pt"
    t0 = time.time()
    best_metrics: Dict[str, float] = {}
    best_auroc = -float("inf")
    rand_int_prob = float(mcfg.get("rand_int_prob", 0.25))

    if model_type in {"cbm_sequential", "cbm_independent"}:
        s1_epochs = int(tcfg.get("stage1_epochs", 35))
        s2_epochs = int(tcfg.get("stage2_epochs", 25))
        patience = int(tcfg.get("early_stopping_patience", 10))

        assert model.concept_head is not None
        if init_stage1_from is not None:
            resolved_s1 = _load_stage1_weights_into_model(
                model, init_stage1_from, expected_concept_set=concept_set, expected_sr=input_sr, device=device
            )
            s1_vm, _ = _evaluate_split(model, val_loader, loss_fn, class_names, device, use_amp)
            s1_vm["stage"] = 1
            s1_vm["epoch"] = 0
            s1_vm["reused_stage1_from"] = str(resolved_s1)
            history.append(s1_vm)
            print(
                f"[S1 REUSED] loaded frozen encoder+concept_head from {resolved_s1} "
                f"(val_c={s1_vm['val_concept_loss']:.4f})"
            )
        else:
            s1_params = list(model.encoder.parameters()) + list(model.concept_head.parameters())
            opt1 = torch.optim.AdamW(
                s1_params,
                lr=float(tcfg.get("lr", 1e-3)),
                weight_decay=float(tcfg.get("weight_decay", 1e-4)),
            )
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt1, T_max=max(s1_epochs, 1), eta_min=1e-5
            )

            best_c_loss = float("inf")
            best_s1_state = copy.deepcopy(model.state_dict())
            wait = 0

            for ep in range(1, s1_epochs + 1):
                model.train()
                tr_c = []
                for raw_batch in train_loader:
                    b = _move_batch(raw_batch, device)
                    opt1.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = model(b["signal"])
                        loss = loss_fn.compute_concept_loss(
                            out["concept_raw"],
                            out["concept_act"],
                            out["concept_logvar"],
                            b["concepts_norm"],
                            b["concept_mask"],
                            angle_vec=out.get("angle_vec"),
                        )
                    loss.backward()
                    nn.utils.clip_grad_norm_(s1_params, 2.0)
                    opt1.step()
                    tr_c.append(float(loss.item()))
                sched1.step()

                vm, _ = _evaluate_split(model, val_loader, loss_fn, class_names, device, use_amp)
                vm["stage"] = 1
                vm["epoch"] = ep
                vm["train_concept_loss"] = float(np.mean(tr_c)) if tr_c else 0.0
                history.append(vm)
                print(
                    f"[S1 {ep:02d}/{s1_epochs}] tr_c={vm['train_concept_loss']:.4f} "
                    f"val_c={vm['val_concept_loss']:.4f}"
                )
                if vm["val_concept_loss"] < best_c_loss - 1e-5:
                    best_c_loss = vm["val_concept_loss"]
                    best_s1_state = copy.deepcopy(model.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print(f"[S1] Early stopping at epoch {ep}")
                        break

            model.load_state_dict(best_s1_state)

        # Stage 2: Freeze encoder & concept head.
        # - cbm_sequential (Sequential): trains task_head on predicted ĉ.detach()
        # - cbm_independent (Independent): trains task_head on ground-truth c_gt_norm
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.concept_head.parameters():
            p.requires_grad = False

        s2_params = list(model.task_head.parameters())
        opt2 = torch.optim.AdamW(
            s2_params,
            lr=float(tcfg.get("stage2_lr", 3e-3)),
            weight_decay=float(tcfg.get("weight_decay", 1e-4)),
        )
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=max(s2_epochs, 1), eta_min=1e-5
        )
        wait = 0

        for ep in range(1, s2_epochs + 1):
            model.eval()
            model.task_head.train()
            tr_t = []
            for raw_batch in train_loader:
                b = _move_batch(raw_batch, device)
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    if model_type == "cbm_independent":
                        logits = model.task_head(model.expand_concepts_for_linear(b["concepts_norm"]))
                    else:
                        out = model(b["signal"])
                        logits = out["task_logits"]
                    loss = loss_fn.compute_task_loss(
                        logits, b["targets"], target_mask=b["target_mask"]
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(s2_params, 2.0)
                opt2.step()
                tr_t.append(float(loss.item()))
            sched2.step()

            vm, val_thr = _evaluate_split(model, val_loader, loss_fn, class_names, device, use_amp)
            if model_type == "cbm_independent":
                gt_vm = _evaluate_gt_concepts_split(model, val_loader, loss_fn, class_names, device, use_amp)
                vm.update(gt_vm)
                score = float(gt_vm["val_gt_macro_auroc"])
                extra_log = f" gt_auroc={gt_vm['val_gt_macro_auroc']:.4f}"
            else:
                score = float(vm["val_macro_auroc"])
                extra_log = ""
            vm["stage"] = 2
            vm["epoch"] = ep
            vm["train_task_loss"] = float(np.mean(tr_t)) if tr_t else 0.0
            history.append(vm)
            print(
                f"[S2 {ep:02d}/{s2_epochs}] tr_t={vm['train_task_loss']:.4f} "
                f"val_t={vm['val_task_loss']:.4f} auroc={vm['val_macro_auroc']:.4f} "
                f"f1={vm['val_macro_f1']:.4f}{extra_log}"
            )
            improved = (np.isfinite(score) and score > best_auroc + 1e-5) or (not ckpt_path.exists())
            if improved:
                if np.isfinite(score):
                    best_auroc = score
                best_metrics = vm
                _save_checkpoint(
                    ckpt_path,
                    model,
                    cfg,
                    task=task,
                    concept_set=concept_set,
                    class_names=class_names,
                    normalizer=norm_sliced,
                    val_thresholds=val_thr,
                    best_val_metric=best_auroc,
                    epoch=ep,
                )
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"[S2] Early stopping at epoch {ep}")
                    break

    else:
        epochs = int(tcfg.get("epochs", 50))
        patience = int(tcfg.get("early_stopping_patience", 10))
        lam_start = float(tcfg.get("lambda_concept_start", 1.0))
        lam_end = float(tcfg.get("lambda_concept_end", 0.5))

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(tcfg.get("lr", 1e-3)),
            weight_decay=float(tcfg.get("weight_decay", 1e-4)),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(epochs, 1), eta_min=1e-5
        )
        wait = 0

        for ep in range(1, epochs + 1):
            frac = (ep - 1) / max(epochs - 1, 1)
            lam_c = lam_end + 0.5 * (lam_start - lam_end) * (1.0 + np.cos(np.pi * frac))

            model.train()
            tr_t, tr_c = [], []
            for raw_batch in train_loader:
                b = _move_batch(raw_batch, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(
                        b["signal"],
                        rand_int_prob=rand_int_prob,
                        gt_concepts=b["concepts_norm"],
                        gt_mask=b["concept_mask"],
                    )
                    loss, parts = loss_fn(
                        out,
                        targets=b["targets"],
                        concepts_norm=b["concepts_norm"],
                        concept_mask=b["concept_mask"],
                        target_mask=b["target_mask"],
                        lambda_concept=float(lam_c),
                        w_task=1.0,
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                if "task_loss" in parts:
                    tr_t.append(parts["task_loss"])
                if "concept_loss" in parts:
                    tr_c.append(parts["concept_loss"])
            sched.step()

            vm, val_thr = _evaluate_split(model, val_loader, loss_fn, class_names, device, use_amp)
            vm["epoch"] = ep
            vm["lambda_concept"] = float(lam_c)
            vm["train_task_loss"] = float(np.mean(tr_t)) if tr_t else 0.0
            vm["train_concept_loss"] = float(np.mean(tr_c)) if tr_c else 0.0
            history.append(vm)
            print(
                f"[{model_type} {ep:02d}/{epochs}] val_t={vm['val_task_loss']:.4f} "
                f"val_c={vm['val_concept_loss']:.4f} auroc={vm['val_macro_auroc']:.4f} "
                f"f1={vm['val_macro_f1']:.4f}"
            )
            score = vm["val_macro_auroc"]
            improved = (np.isfinite(score) and score > best_auroc + 1e-5) or (not ckpt_path.exists())
            if improved:
                if np.isfinite(score):
                    best_auroc = score
                best_metrics = vm
                _save_checkpoint(
                    ckpt_path,
                    model,
                    cfg,
                    task=task,
                    concept_set=concept_set,
                    class_names=class_names,
                    normalizer=None if model_type == "blackbox" else norm_sliced,
                    val_thresholds=val_thr,
                    best_val_metric=best_auroc,
                    epoch=ep,
                )
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"[{model_type}] Early stopping at epoch {ep}")
                    break

    elapsed = time.time() - t0
    summary = {
        "run_dir": str(run_dir),
        "model_type": model_type,
        "concept_set": concept_set,
        "task": task,
        "input_sr": input_sr,
        "init_stage1_from": str(init_stage1_from) if init_stage1_from is not None else None,
        "class_names": class_names,
        "elapsed_s": round(elapsed, 2),
        "best_val": best_metrics,
        "history": history,
    }
    (run_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECG Condition CBM/CEM/BlackBox models.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", choices=TASK_NAMES, default=None)
    parser.add_argument(
        "--concept-set",
        choices=("minimal", "rich", "clinical_12lead", "hybrid"),
        default=None,
    )
    model_type_choices = tuple(MODEL_TYPES) + tuple(sorted(MODEL_TYPE_ALIASES.keys()))
    parser.add_argument("--model-type", choices=model_type_choices, default=None)
    parser.add_argument("--input-sr", type=int, choices=(100, 500), default=None)
    parser.add_argument("--init-stage1-from", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--stage2-lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.task is not None:
        cfg["training"]["task"] = args.task
    if args.concept_set is not None:
        cfg["concepts"]["concept_set"] = args.concept_set
    if args.model_type is not None:
        cfg["model"]["type"] = args.model_type
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.stage1_epochs is not None:
        cfg["training"]["stage1_epochs"] = args.stage1_epochs
    if args.stage2_epochs is not None:
        cfg["training"]["stage2_epochs"] = args.stage2_epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.stage2_lr is not None:
        cfg["training"]["stage2_lr"] = args.stage2_lr
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.cache_dir is not None:
        cfg["data"]["cache_dir"] = str(args.cache_dir)
    if args.input_sr is not None:
        cfg["data"]["sampling_rate"] = int(args.input_sr)

    dev_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_str)
    summary = train_from_config(cfg, args.run_dir, device, init_stage1_from=args.init_stage1_from)
    print("Finished training:", json.dumps(summary["best_val"], indent=2))


if __name__ == "__main__":
    main()
