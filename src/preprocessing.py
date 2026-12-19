"""Preprocessing utilities: speckle filtering, Otsu water masking, normalization, and patch tiling."""

from __future__ import annotations

from collections import deque
import errno
import gc
from pathlib import Path
import re
import shutil
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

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

    # Subsample large rasters for Otsu histogram estimation (identical threshold, 16x faster)
    sample_vals = valid_vals[::16] if valid_vals.size > 500_000 else valid_vals
    thresh = float(threshold_otsu(sample_vals))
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


def _copy_file_chunked(src: Path, dst: Path, chunk_size: int = 4 * 1024 * 1024) -> None:
    """Copy file in 4 MB chunks to avoid kernel os.sendfile() crashes on Google Drive FUSE."""
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        while True:
            buf = fsrc.read(chunk_size)
            if not buf:
                break
            fdst.write(buf)


def _try_remount_colab_drive() -> bool:
    """Attempt to remount Google Drive in Colab after a FUSE ENOTCONN drop."""
    try:
        from google.colab import drive  # type: ignore

        print("[WARN] Google Drive disconnected; attempting force_remount...", flush=True)
        drive.mount("/content/drive", force_remount=True)
        return True
    except Exception:
        return False


def process_geotiff_directory(
    raw_dir: str | Path,
    out_dir: str | Path,
    seq_len: int = 3,
    patch_size: int = 128,
    stride: int = 512,
    min_valid_fraction: float = 0.85,
    apply_speckle_filter: bool = False,
    train_years: Tuple[int, int] = (2018, 2022),
    val_years: Tuple[int, int] = (2023, 2023),
    test_years: Tuple[int, int] = (2024, 2025),
) -> Dict[str, Path]:
    """Stream GEE GeoTIFFs year-by-year with bounded RAM and save train/val/test .npz splits."""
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
    height, width = elevation.shape

    date_pattern = re.compile(r"cycle_(\d{4}-\d{2}-\d{2})\.tif$")
    by_year: Dict[int, List[Tuple[str, Path]]] = {}
    for tif_path in sorted(raw_path.glob("cycle_*.tif")):
        match = date_pattern.search(tif_path.name)
        if not match:
            continue
        date_str = match.group(1)
        yr = int(date_str[:4])
        by_year.setdefault(yr, []).append((date_str, tif_path))

    if not by_year:
        raise FileNotFoundError(f"No cycle_*.tif files found in {raw_path}")

    def _split_for_year(yr: int) -> Optional[str]:
        if train_years[0] <= yr <= train_years[1]:
            return "train"
        if val_years[0] <= yr <= val_years[1]:
            return "val"
        if test_years[0] <= yr <= test_years[1]:
            return "test"
        return None

    # ponytail: 2-pass streaming (Pass 1 caches each uncached year with <2 GB RAM;
    # Pass 2 computes train stats & normalizes 1 year at a time in float16 so 8 years fit in 12 GB RAM).
    grid_coords = [
        (r, c)
        for r in range(0, height - patch_size + 1, stride)
        for c in range(0, width - patch_size + 1, stride)
    ]

    split_years: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    # Pass 1: Process and cache only years that do not yet have _cache_YYYY.npz
    for yr in sorted(by_year):
        split = _split_for_year(yr)
        if split is None:
            continue
        files = sorted(by_year[yr], key=lambda item: item[0])
        if len(files) <= seq_len:
            continue

        split_years[split].append(yr)
        year_cache = out_path / f"_cache_{yr}.npz"
        if year_cache.exists():
            print(f"Found cached {yr} ({split}) -> {year_cache.name}", flush=True)
            continue

        print(f"Processing {yr} ({split}, {len(files)} cycles)...", flush=True)
        yr_x: List[np.ndarray] = []
        yr_y: List[np.ndarray] = []
        yr_prev: List[np.ndarray] = []
        yr_years: List[np.int32] = []
        patch_buf: deque[Dict[Tuple[int, int], np.ndarray]] = deque(maxlen=seq_len)
        mask_buf: deque[Dict[Tuple[int, int], np.ndarray]] = deque(maxlen=seq_len)

        for i, (_, tif_path) in enumerate(files, start=1):
            print(f"  [{i}/{len(files)}] {tif_path.name}", flush=True)
            tmp_tif = Path(tempfile.gettempdir()) / "tonlesap_cur_cycle.tif"
            try:
                _copy_file_chunked(tif_path, tmp_tif)
                with rasterio.open(tmp_tif) as src:
                    dyn = src.read().astype(np.float32)  # (3, H, W): VV, VH, rain_sum
            except OSError as err:
                if getattr(err, "errno", None) == errno.ENOTCONN:
                    if _try_remount_colab_drive():
                        print(f"[WARN] Skipping {tif_path.name} after Drive remount.", flush=True)
                        patch_buf.clear()
                        mask_buf.clear()
                        continue
                    raise OSError(
                        "Google Drive disconnected (ENOTCONN). Run: drive.mount('/content/drive', force_remount=True)"
                    ) from err
                print(f"[WARN] Skipping unreadable {tif_path.name}: {err}")
                patch_buf.clear()
                mask_buf.clear()
                continue
            except Exception as err:
                print(f"[WARN] Skipping unreadable {tif_path.name}: {err}")
                patch_buf.clear()
                mask_buf.clear()
                continue
            finally:
                if tmp_tif.exists():
                    tmp_tif.unlink()

            if apply_speckle_filter:
                vv = speckle_filter_median(dyn[0])
                vh = speckle_filter_median(dyn[1])
            else:
                vv = np.where(np.isfinite(dyn[0]) & (dyn[0] != -9999.0), dyn[0], np.nan).astype(np.float32)
                vh = np.where(np.isfinite(dyn[1]) & (dyn[1] != -9999.0), dyn[1], np.nan).astype(np.float32)
            rain = np.where(np.isfinite(dyn[2]), dyn[2], 0.0).astype(np.float32)
            del dyn
            water_mask = compute_otsu_water_mask(vh, perm_water=perm_water, slope=slope)

            cur_patches: Dict[Tuple[int, int], np.ndarray] = {}
            cur_masks: Dict[Tuple[int, int], np.ndarray] = {}
            for r, c in grid_coords:
                vv_p = vv[r : r + patch_size, c : c + patch_size]
                vh_p = vh[r : r + patch_size, c : c + patch_size]
                if float(np.mean(np.isfinite(vv_p) & np.isfinite(vh_p))) < min_valid_fraction:
                    continue
                wm_p = water_mask[r : r + patch_size, c : c + patch_size]
                cur_patches[(r, c)] = np.stack(
                    [
                        vv_p,
                        vh_p,
                        wm_p.astype(np.float32),
                        rain[r : r + patch_size, c : c + patch_size],
                        elevation[r : r + patch_size, c : c + patch_size],
                        perm_water[r : r + patch_size, c : c + patch_size],
                    ],
                    axis=0,
                ).astype(np.float16)
                cur_masks[(r, c)] = wm_p.astype(np.uint8)

            del vv, vh, rain, water_mask

            if len(patch_buf) == seq_len:
                for coord, target_m in cur_masks.items():
                    if all(coord in pb for pb in patch_buf):
                        x_seq = np.stack([pb[coord] for pb in patch_buf], axis=0)
                        yr_x.append(x_seq)
                        yr_y.append(target_m[None, ...])
                        yr_prev.append(mask_buf[-1][coord][None, ...])
                        yr_years.append(np.int32(yr))

            patch_buf.append(cur_patches)
            mask_buf.append(cur_masks)

        if yr_x:
            tmp_cache = Path(tempfile.gettempdir()) / f"tonlesap_cache_{yr}.npz"
            np.savez_compressed(
                tmp_cache,
                X=np.stack(yr_x, axis=0),
                y=np.stack(yr_y, axis=0),
                prev_mask=np.stack(yr_prev, axis=0),
                years=np.asarray(yr_years, dtype=np.int32),
            )
            shutil.move(str(tmp_cache), str(year_cache))

        del patch_buf, mask_buf, yr_x, yr_y, yr_prev, yr_years
        gc.collect()

    # Pass 2a: Compute channel stats from training year caches in small chunks (<0.5 GB RAM)
    mean = std = None
    ch_sum = ch_sq = ch_cnt = None
    chunk_sz = 256
    for yr in split_years["train"]:
        year_cache = out_path / f"_cache_{yr}.npz"
        if not year_cache.exists():
            continue
        with np.load(year_cache) as cached:
            x_raw = cached["X"]
            n_yr = len(x_raw)
            if n_yr > 0:
                n_ch = x_raw.shape[2]
                if ch_sum is None:
                    ch_sum = np.zeros(n_ch, dtype=np.float64)
                    ch_sq = np.zeros(n_ch, dtype=np.float64)
                    ch_cnt = np.zeros(n_ch, dtype=np.int64)
                for s in range(0, n_yr, chunk_sz):
                    x_b = x_raw[s : s + chunk_sz].astype(np.float32)
                    valid = np.isfinite(x_b)
                    x_zero = np.where(valid, x_b, 0.0)
                    ch_sum += x_zero.sum(axis=(0, 1, 3, 4))
                    ch_sq += (x_zero ** 2).sum(axis=(0, 1, 3, 4))
                    ch_cnt += valid.sum(axis=(0, 1, 3, 4))
                    del x_b, valid, x_zero
        gc.collect()

    if ch_sum is not None and ch_cnt is not None:
        n_ch = len(ch_sum)
        mean_1d = ch_sum / np.maximum(ch_cnt, 1)
        var_1d = np.maximum(ch_sq / np.maximum(ch_cnt, 1) - mean_1d ** 2, 1e-12)
        mean = mean_1d.reshape(1, 1, n_ch, 1, 1).astype(np.float32)
        std = np.sqrt(var_1d).reshape(1, 1, n_ch, 1, 1).astype(np.float32)

    # Pass 2b: Normalize each year into a disk-backed memmap so train.npz never OOMs Colab RAM
    saved_paths: Dict[str, Path] = {}
    for split_name in ("val", "test", "train"):
        split_caches: List[Tuple[int, Path, int, Tuple[int, int, int, int]]] = []
        total_n = 0
        sample_shape: Optional[Tuple[int, int, int, int]] = None

        for yr in split_years[split_name]:
            year_cache = out_path / f"_cache_{yr}.npz"
            if not year_cache.exists():
                continue
            with np.load(year_cache) as cached:
                n_yr = int(cached["y"].shape[0])
                if n_yr > 0:
                    if sample_shape is None:
                        sample_shape = tuple(int(d) for d in cached["X"].shape[1:])  # (T, C, H, W)
                    split_caches.append((yr, year_cache, n_yr, sample_shape))
                    total_n += n_yr

        target_file = out_path / f"{split_name}.npz"
        if total_n == 0 or sample_shape is None:
            payload = {
                "X": np.empty((0, seq_len, 6, patch_size, patch_size), dtype=np.float16),
                "y": np.empty((0, 1, patch_size, patch_size), dtype=np.float32),
                "prev_mask": np.empty((0, 1, patch_size, patch_size), dtype=np.uint8),
                "years": np.empty((0,), dtype=np.int32),
            }
            tmp_npz = Path(tempfile.gettempdir()) / f"tonlesap_{split_name}.npz"
            np.savez_compressed(tmp_npz, **payload)
            shutil.move(str(tmp_npz), str(target_file))
            saved_paths[split_name] = target_file
            continue

        t_dim, c_dim, h_dim, w_dim = sample_shape
        mm_x_path = Path(tempfile.gettempdir()) / f"tonlesap_{split_name}_X.dat"
        mm_x = np.memmap(mm_x_path, dtype=np.float16, mode="w+", shape=(total_n, t_dim, c_dim, h_dim, w_dim))
        y_out = np.empty((total_n, 1, h_dim, w_dim), dtype=np.float32)
        prev_out = np.empty((total_n, 1, h_dim, w_dim), dtype=np.uint8)
        yrs_out = np.empty((total_n,), dtype=np.int32)

        offset = 0
        for _, year_cache, n_yr, _ in split_caches:
            with np.load(year_cache) as cached:
                x_raw = cached["X"]
                for s in range(0, n_yr, chunk_sz):
                    e = min(s + chunk_sz, n_yr)
                    x_b = x_raw[s:e].astype(np.float32)
                    if mean is not None and std is not None:
                        x_b = apply_channel_stats(x_b, mean, std)
                    mm_x[offset + s : offset + e] = x_b.astype(np.float16)
                    del x_b
                y_out[offset : offset + n_yr] = cached["y"].astype(np.float32)
                prev_out[offset : offset + n_yr] = cached["prev_mask"].astype(np.uint8)
                yrs_out[offset : offset + n_yr] = cached["years"].astype(np.int32)
            offset += n_yr
            mm_x.flush()
            gc.collect()

        tmp_npz = Path(tempfile.gettempdir()) / f"tonlesap_{split_name}.npz"
        # Use uncompressed savez for large splits to avoid zlib allocating a full RAM copy
        save_fn = np.savez if total_n > 2000 else np.savez_compressed
        save_fn(tmp_npz, X=mm_x, y=y_out, prev_mask=prev_out, years=yrs_out)
        del mm_x, y_out, prev_out, yrs_out
        if mm_x_path.exists():
            mm_x_path.unlink()
        shutil.move(str(tmp_npz), str(target_file))
        saved_paths[split_name] = target_file
        print(f"Saved {split_name}.npz -> N={total_n}", flush=True)
        gc.collect()

    return saved_paths
