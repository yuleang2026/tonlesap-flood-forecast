"""Minimal runnable self-check for preprocessing, metrics, notebooks, and model shapes."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import (
    compute_changed_pixel_metrics,
    compute_segmentation_metrics,
    evaluate_predictions,
    paired_bootstrap_ci,
)
from src.preprocessing import (
    build_chronological_sequences,
    compute_otsu_water_mask,
    speckle_filter_median,
)


def check_preprocessing() -> None:
    rng = np.random.default_rng(0)
    # Bimodal SAR VH array: low backscatter water (-22 dB) vs land (-11 dB)
    vh = np.where(np.arange(64 * 64).reshape(64, 64) < 2048, -22.0, -11.0)
    vh = vh + rng.normal(0.0, 0.5, size=vh.shape)
    vh_filtered = speckle_filter_median(vh, size=3)
    assert vh_filtered.shape == (64, 64)

    mask = compute_otsu_water_mask(vh_filtered)
    assert mask.dtype == np.uint8
    assert 0.4 < mask.mean() < 0.6, f"Unexpected Otsu water fraction: {mask.mean()}"

    # Chronological splitting across years 2022 (train), 2023 (val), 2024 (test)
    # 5 cycles per year -> with seq_len=3, each year yields 2 sequences * 1 patch = 2 samples
    n_cycles = 15
    frames = rng.normal(size=(n_cycles, 6, 128, 128)).astype(np.float32)
    masks = (rng.random((n_cycles, 128, 128)) > 0.7).astype(np.uint8)
    years = [2022] * 5 + [2023] * 5 + [2024] * 5

    splits = build_chronological_sequences(
        frames=frames,
        masks=masks,
        years=years,
        seq_len=3,
        patch_size=128,
        stride=128,
    )
    assert splits["train"]["X"].shape == (2, 3, 6, 128, 128)
    assert splits["val"]["X"].shape == (2, 3, 6, 128, 128)
    assert splits["test"]["X"].shape == (2, 3, 6, 128, 128)
    assert set(splits["train"]["years"].tolist()) == {2022}
    assert set(splits["val"]["years"].tolist()) == {2023}
    assert set(splits["test"]["years"].tolist()) == {2024}


def check_metrics() -> None:
    prev = np.array([[[0, 0], [1, 1]]], dtype=np.uint8)
    true = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)  # 2 changed pixels: (0,1) and (1,1)
    pred = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)

    seg = compute_segmentation_metrics(pred, true)
    assert seg["iou"] == 1.0 and seg["dice"] == 1.0

    chg = compute_changed_pixel_metrics(pred, true, prev)
    assert chg["changed_acc"] == 1.0
    assert chg["changed_fraction"] == 0.5

    summary, per_iou = evaluate_predictions(pred.astype(np.float32), true, prev)
    assert summary["iou"] == 1.0 and per_iou.shape == (1,)

    ci = paired_bootstrap_ci(np.array([0.8, 0.85, 0.9]), np.array([0.7, 0.75, 0.8]), n_boot=200)
    assert ci["ci_low"] > 0.0 and abs(ci["mean_diff"] - 0.1) < 1e-6


def check_syntax_and_notebooks() -> None:
    for py_file in [
        ROOT / "src" / "dataset.py",
        ROOT / "src" / "models.py",
        ROOT / "app" / "app.py",
    ]:
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    for nb_file in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(nb_file, as_version=4)
        nbformat.validate(nb)


def check_torch_optional() -> None:
    try:
        import torch
        from src.dataset import FloodSequenceDataset
        from src.models import SpatioTemporalUNet, StaticUNet
    except ImportError:
        print("[SKIP] torch not installed locally; skipped PyTorch forward-pass check.")
        return

    x = np.zeros((2, 3, 6, 64, 64), dtype=np.float32)
    y = np.zeros((2, 1, 64, 64), dtype=np.float32)
    ds_seq = FloodSequenceDataset(x_array=x, y_array=y, mode="sequence")
    ds_last = FloodSequenceDataset(x_array=x, y_array=y, mode="last_frame")
    xb_seq, yb, _ = ds_seq[0]
    xb_last, _, _ = ds_last[0]
    assert xb_seq.shape == (3, 6, 64, 64)
    assert xb_last.shape == (6, 64, 64)

    static_out = StaticUNet(in_channels=6, base_channels=16)(xb_last.unsqueeze(0))
    st_out = SpatioTemporalUNet(in_channels=6, base_channels=16)(xb_seq.unsqueeze(0))
    assert static_out.shape == (1, 1, 64, 64)
    assert st_out.shape == (1, 1, 64, 64)
    print("[PASS] PyTorch Dataset & Model forward passes verified.")


if __name__ == "__main__":
    check_preprocessing()
    check_metrics()
    check_syntax_and_notebooks()
    check_torch_optional()
    print("[PASS] All smoke checks passed.")
