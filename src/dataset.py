"""PyTorch Dataset for spatio-temporal flood extent patch sequences."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Literal, Optional, Tuple
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset


def _open_npz_mmap(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract .npy arrays from an .npz archive to temp SSD once and memory-map them."""
    cache_dir = Path(tempfile.gettempdir()) / f"tonlesap_mmap_{npz_path.stem}"
    x_file, y_file, p_file = cache_dir / "X.npy", cache_dir / "y.npy", cache_dir / "prev_mask.npy"
    if not (x_file.exists() and y_file.exists() and p_file.exists()):
        cache_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(npz_path, "r") as zf:
            for member in ("X.npy", "y.npy", "prev_mask.npy"):
                zf.extract(member, path=cache_dir)
    return (
        np.load(x_file, mmap_mode="r"),
        np.load(y_file, mmap_mode="r"),
        np.load(p_file, mmap_mode="r"),
    )


class FloodSequenceDataset(Dataset):
    """Dataset serving (X, y, prev_mask) tensors from preprocessed .npz files or arrays.

    Modes:
        - "sequence": X has shape (T, C, H, W) for ConvLSTM / Spatio-Temporal U-Net.
        - "last_frame": X has shape (C, H, W) using only frame t for Static U-Net baseline.
    """

    def __init__(
        self,
        npz_path: Optional[str | Path] = None,
        x_array: Optional[np.ndarray] = None,
        y_array: Optional[np.ndarray] = None,
        prev_mask_array: Optional[np.ndarray] = None,
        mode: Literal["sequence", "last_frame"] = "sequence",
        augment: bool = False,
    ) -> None:
        if npz_path is not None:
            self.x, self.y, self.prev_mask = _open_npz_mmap(Path(npz_path))
        elif x_array is not None and y_array is not None:
            self.x = x_array
            self.y = y_array.astype(np.float32)
            self.prev_mask = (
                prev_mask_array.astype(np.uint8)
                if prev_mask_array is not None
                else np.zeros_like(y_array, dtype=np.uint8)
            )
        else:
            raise ValueError("Provide either npz_path or (x_array, y_array).")

        if mode not in ("sequence", "last_frame"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.augment = augment

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_sample = np.array(self.x[idx], dtype=np.float32, copy=True)       # (T, C, H, W)
        y_sample = np.array(self.y[idx], dtype=np.float32, copy=True)       # (1, H, W)
        prev_sample = np.array(self.prev_mask[idx], dtype=np.uint8, copy=True)  # (1, H, W)

        if self.augment:
            k_rot = int(np.random.randint(0, 4))
            if k_rot:
                x_sample = np.rot90(x_sample, k=k_rot, axes=(-2, -1)).copy()
                y_sample = np.rot90(y_sample, k=k_rot, axes=(-2, -1)).copy()
                prev_sample = np.rot90(prev_sample, k=k_rot, axes=(-2, -1)).copy()
            if np.random.rand() < 0.5:
                x_sample = np.flip(x_sample, axis=-1).copy()
                y_sample = np.flip(y_sample, axis=-1).copy()
                prev_sample = np.flip(prev_sample, axis=-1).copy()

        if self.mode == "last_frame":
            x_tensor = torch.from_numpy(x_sample[-1])
        else:
            x_tensor = torch.from_numpy(x_sample)

        return (
            x_tensor,
            torch.from_numpy(y_sample),
            torch.from_numpy(prev_sample),
        )
