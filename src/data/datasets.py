"""PyTorch Dataset and DataLoader factory for cached 100 Hz ECGs and sliced clinical concept bottlenecks."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.concepts.schema import ConceptNormalizer, ConceptSchema, get_concept_schema
from src.utils import TASK_NAMES

_TASK_TO_H5_KEYS = {
    "superdiagnostic": ("y_super", "mask_super"),
    "subdiagnostic": ("y_sub", "mask_sub"),
    "rhythm": ("y_rhythm", "mask_rhythm"),
}


class ECGConditionDataset(Dataset):
    """Loads calibrated physical-mV ``(12, 1000|5000)`` ECGs, concept vectors, and multi-label targets."""

    def __init__(
        self,
        h5_path: str | Path,
        task: str = "superdiagnostic",
        concept_set: str = "clinical_12lead",
        normalizer: Optional[ConceptNormalizer] = None,
        augment: bool = False,
        shift_max: Optional[int] = None,
        noise_std: float = 0.005,
        clean_only: bool = False,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.task = task.strip().lower()
        if self.task not in TASK_NAMES:
            raise ValueError(f"Unknown task '{task}'. Expected one of {TASK_NAMES}")

        self.schema: ConceptSchema = get_concept_schema(concept_set, task=self.task)
        if normalizer is None:
            cand = self.h5_path.parent / "normalizer_91.json"
            if not cand.exists():
                raise ValueError(f"normalizer is required when {cand} is absent")
            normalizer = ConceptNormalizer.load(cand)

        if normalizer.schema.names != self.schema.names:
            self.normalizer = normalizer.slice_to_schema(self.schema)
        else:
            self.normalizer = normalizer

        self.augment = augment
        self.noise_std = float(noise_std)

        y_key, m_key = _TASK_TO_H5_KEYS[self.task]
        with h5py.File(self.h5_path, "r") as f:
            is_clean = f["is_clean"][:].astype(np.uint8)
            sel = (is_clean == 1) if clean_only else np.ones(len(is_clean), dtype=bool)

            self.signals = f["signals"][:][sel]  # (N, 12, 1000|5000) float16, calibrated mV
            sig_len = int(self.signals.shape[-1]) if self.signals.ndim == 3 else 1000
            self.sampling_rate = int(f.attrs.get("sampling_rate", 500 if sig_len >= 4000 else 100))
            raw91 = f["concepts_raw"][:][sel].astype(np.float32)
            msk91 = f["concept_mask"][:][sel].astype(np.float32)
            self.targets = f[y_key][:][sel].astype(np.float32)
            self.target_mask = f[m_key][:][sel].astype(np.float32)
            self.is_clean = is_clean[sel]
            self.severity = f["severity"][:][sel].astype(np.uint8)
            self.source_dataset = [
                (x.decode("utf-8") if isinstance(x, bytes) else str(x))
                for x, keep in zip(f["source_dataset"][:], sel) if keep
            ]
            self.patient_id = [
                (x.decode("utf-8") if isinstance(x, bytes) else str(x))
                for x, keep in zip(f["patient_id"][:], sel) if keep
            ]
            self.record_id = [
                (x.decode("utf-8") if isinstance(x, bytes) else str(x))
                for x, keep in zip(f["record_id"][:], sel) if keep
            ]

        self.shift_max = (
            max(1, int(round(0.025 * self.signals.shape[-1])))
            if shift_max is None
            else int(shift_max)
        )

        self.concepts_raw = self.schema.slice_canonical(raw91)
        self.concept_mask = self.schema.slice_canonical(msk91)
        self.concepts_norm = self.normalizer.transform(self.concepts_raw, self.concept_mask)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sig = self.signals[idx].astype(np.float32)  # calibrated physical mV (NO per-record z-norm!)
        if self.augment:
            if self.shift_max > 0:
                shift = int(np.random.randint(-self.shift_max, self.shift_max + 1))
                if shift > 0:
                    sig = np.concatenate([np.zeros((12, shift), dtype=np.float32), sig[:, :-shift]], axis=1)
                elif shift < 0:
                    sig = np.concatenate([sig[:, -shift:], np.zeros((12, -shift), dtype=np.float32)], axis=1)
            if self.noise_std > 0:
                sig = sig + np.random.normal(0.0, self.noise_std, size=sig.shape).astype(np.float32)

        return {
            "signal": torch.from_numpy(sig),
            "concepts_norm": torch.from_numpy(self.concepts_norm[idx]),
            "concepts_raw": torch.from_numpy(self.concepts_raw[idx]),
            "concept_mask": torch.from_numpy(self.concept_mask[idx]),
            "targets": torch.from_numpy(self.targets[idx]),
            "target_mask": torch.from_numpy(self.target_mask[idx]),
            "meta": {
                "record_id": self.record_id[idx],
                "patient_id": self.patient_id[idx],
                "is_clean": int(self.is_clean[idx]),
                "severity": int(self.severity[idx]),
                "source_dataset": self.source_dataset[idx],
            },
        }


def create_dataloader(
    dataset: ECGConditionDataset,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 4,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
