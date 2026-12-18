"""Preprocessing utilities: speckle filtering, Otsu water masking, normalization, and patch tiling."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import median_filter
from skimage.filters import threshold_otsu


def speckle_filter_median(band: np.ndarray, size: int = 3, nodata: float = -9999.0) -> np.ndarray:
    """Apply focal median filter while preserving nodata/NaN regions."""
    valid = np.isfinite(band) & (band != nodata)
    if not np.any(valid):
        return band.astype(np.float32)

    fill_val = float(np.median(band[valid]))
    cleaned = np.where(valid, band, fill_val).astype(np.float32)
    filtered = median_filter(cleaned, size=size).astype(np.float32)
    return np.where(valid, filtered, np.nan).astype(np.float32)


def compute_otsu_water_mask(
    vh: np.ndarray,
    perm_water: Optional[np.ndarray] = None,
    slope: Optional[np.ndarray] = None,
    max_slope_deg: float = 5.0,
    nodata: float = -9999.0,
) -> np.ndarray:
    """Compute binary flood water mask from Sentinel-1 VH backscatter via Otsu thresholding."""
    valid = np.isfinite(vh) & (vh != nodata)
    if int(np.sum(valid)) < 16:
        return np.zeros(vh.shape, dtype=np.uint8)

    valid_vals = vh[valid]
    if float(np.nanmax(valid_vals) - np.nanmin(valid_vals)) < 1e-6:
        return np.zeros(vh.shape, dtype=np.uint8)

    thresh = float(threshold_otsu(valid_vals))
    mask = valid & (vh < thresh)

    if slope is not None:
        mask &= np.isfinite(slope) & (slope <= max_slope_deg)
    if perm_water is not None:
        mask |= np.isfinite(perm_water) & (perm_water > 0.5)

    return mask.astype(np.uint8)


def fit_channel_stats(x_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std from training tensor shaped (N, T, C, H, W)."""
    if x_train.ndim != 5:
        raise ValueError(f"Expected 5D tensor (N, T, C, H, W), got shape {x_train.shape}")
    mean = np.nanmean(x_train, axis=(0, 1, 3, 4), keepdims=True).astype(np.float32)
    std = np.nanstd(x_train, axis=(0, 1, 3, 4), keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def apply_channel_stats(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize (N, T, C, H, W) tensor and replace remaining NaNs with 0."""
    normed = (x.astype(np.float32) - mean) / std
    return np.nan_to_num(normed, nan=0.0).astype(np.float32)


def build_chronological_sequences(
    frames: np.ndarray,
    masks: np.ndarray,
    years: Sequence[int],
    seq_len: int = 3,
    patch_size: int = 128,
    stride: int = 128,
    min_valid_fraction: float = 0.85,
    train_years: Tuple[int, int] = (2018, 2022),
    val_years: Tuple[int, int] = (2023, 2023),
    test_years: Tuple[int, int] = (2024, 2025),
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build leakage-free sequence patches grouped within each monsoon year.

    Args:
        frames: Array of shape (N_cycles, C, H, W) ordered chronologically.
        masks: Binary water masks of shape (N_cycles, H, W).
        years: Year integer for each cycle (length N_cycles).
        seq_len: Number of historical cycles k used to predict cycle t+1.
        patch_size: Spatial tile height/width.
        stride: Tiling stride.
        min_valid_fraction: Minimum fraction of finite input pixels to keep a patch.

    Returns:
        Dict with keys 'train', 'val', 'test', each mapping to {'X', 'y', 'prev_mask', 'years'}.
    """
    if len(frames) != len(masks) or len(frames) != len(years):
        raise ValueError("frames, masks, and years must have matching first dimension")

    _, _, height, width = frames.shape
    buckets: Dict[str, Dict[str, List[np.ndarray]]] = {
        split: {"X": [], "y": [], "prev_mask": [], "years": []}
        for split in ("train", "val", "test")
    }

    # Group indices by year so sequences never bridge the 6-month dry season gap
    unique_years = sorted(set(int(y) for y in years))
    years_arr = np.asarray(years, dtype=int)

    for yr in unique_years:
        if train_years[0] <= yr <= train_years[1]:
            split = "train"
        elif val_years[0] <= yr <= val_years[1]:
            split = "val"
        elif test_years[0] <= yr <= test_years[1]:
            split = "test"
        else:
            continue

        idx = np.where(years_arr == yr)[0]
        if len(idx) <= seq_len:
            continue

        for pos in range(seq_len, len(idx)):
            hist_idx = idx[pos - seq_len : pos]
            target_idx = idx[pos]

            x_seq = frames[hist_idx]                  # (T, C, H, W)
            y_next = masks[target_idx]                # (H, W)
            prev_m = masks[hist_idx[-1]]              # (H, W)

            for r in range(0, height - patch_size + 1, stride):
                for c in range(0, width - patch_size + 1, stride):
                    x_patch = x_seq[:, :, r : r + patch_size, c : c + patch_size]
                    if float(np.mean(np.isfinite(x_patch))) < min_valid_fraction:
                        continue
                    buckets[split]["X"].append(x_patch.astype(np.float32))
                    buckets[split]["y"].append(y_next[r : r + patch_size, c : c + patch_size][None, ...].astype(np.float32))
                    buckets[split]["prev_mask"].append(prev_m[r : r + patch_size, c : c + patch_size][None, ...].astype(np.uint8))
                    buckets[split]["years"].append(np.int32(yr))

    result: Dict[str, Dict[str, np.ndarray]] = {}
    for split, data in buckets.items():
        if data["X"]:
            result[split] = {
                "X": np.stack(data["X"], axis=0),
                "y": np.stack(data["y"], axis=0),
                "prev_mask": np.stack(data["prev_mask"], axis=0),
                "years": np.asarray(data["years"], dtype=np.int32),
            }
        else:
            c_dim = frames.shape[1]
            result[split] = {
                "X": np.empty((0, seq_len, c_dim, patch_size, patch_size), dtype=np.float32),
                "y": np.empty((0, 1, patch_size, patch_size), dtype=np.float32),
                "prev_mask": np.empty((0, 1, patch_size, patch_size), dtype=np.uint8),
                "years": np.empty((0,), dtype=np.int32),
            }

    if len(result["train"]["X"]) > 0:
        mean, std = fit_channel_stats(result["train"]["X"])
        for split in ("train", "val", "test"):
            if len(result[split]["X"]) > 0:
                result[split]["X"] = apply_channel_stats(result[split]["X"], mean, std)

    return result


def process_geotiff_directory(
    raw_dir: str | Path,
    out_dir: str | Path,
    seq_len: int = 3,
    patch_size: int = 128,
    stride: int = 128,
) -> Dict[str, Path]:
    """Read GEE-exported GeoTIFFs from raw_dir and save train/val/test .npz splits to out_dir."""
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("rasterio is required to read GeoTIFF files. Install via requirements.txt.") from exc

    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    static_file = raw_path / "static_dem_jrc.tif"
    if not static_file.exists():
        raise FileNotFoundError(f"Expected static GeoTIFF at {static_file}")

    with rasterio.open(static_file) as src:
        static_arr = src.read().astype(np.float32)  # (3, H, W): elevation, slope, perm_water
    elevation, slope, perm_water = static_arr[0], static_arr[1], static_arr[2]

    cycle_files = sorted(raw_path.glob("cycle_*.tif"))
    if not cycle_files:
        raise FileNotFoundError(f"No cycle_*.tif files found in {raw_path}")

    frames: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    years: List[int] = []

    date_pattern = re.compile(r"cycle_(\d{4})-\d{2}-\d{2}\.tif$")
    for tif_path in cycle_files:
        match = date_pattern.search(tif_path.name)
        if not match:
            continue
        yr = int(match.group(1))
        with rasterio.open(tif_path) as src:
            dyn = src.read().astype(np.float32)  # (3, H, W): VV, VH, rain_sum

        vv = speckle_filter_median(dyn[0])
        vh = speckle_filter_median(dyn[1])
        rain = np.where(np.isfinite(dyn[2]), dyn[2], 0.0).astype(np.float32)
        water_mask = compute_otsu_water_mask(vh, perm_water=perm_water, slope=slope)

        # Channels: [VV, VH, water_mask, rain_sum, elevation, perm_water]
        frame = np.stack(
            [vv, vh, water_mask.astype(np.float32), rain, elevation, perm_water],
            axis=0,
        )
        frames.append(frame)
        masks.append(water_mask)
        years.append(yr)

    splits = build_chronological_sequences(
        frames=np.stack(frames, axis=0),
        masks=np.stack(masks, axis=0),
        years=years,
        seq_len=seq_len,
        patch_size=patch_size,
        stride=stride,
    )

    saved_paths: Dict[str, Path] = {}
    for split_name, payload in splits.items():
        target_file = out_path / f"{split_name}.npz"
        np.savez_compressed(target_file, **payload)
        saved_paths[split_name] = target_file
    return saved_paths
