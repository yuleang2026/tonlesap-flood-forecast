"""Generate a small synthetic flood dataset in data/processed/ for immediate local testing."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import build_chronological_sequences, compute_otsu_water_mask


def main() -> None:
    rng = np.random.default_rng(42)
    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
    elevation = (dist * 0.4).astype(np.float32)
    perm_water = (dist < 18.0).astype(np.float32)

    frames, masks, years = [], [], []
    # Simulate 6 monsoon cycles per year across train (2022), val (2023), test (2024)
    for yr in (2022, 2023, 2024):
        for cyc in range(6):
            radius = 22.0 + 5.0 * np.sin(cyc * 0.7)
            rain = np.full((h, w), 35.0 + 15.0 * np.cos(cyc), dtype=np.float32)
            water_true = dist < radius
            vh = np.where(water_true, -22.5, -11.5) + rng.normal(0.0, 0.8, size=(h, w))
            vv = np.where(water_true, -16.5, -7.5) + rng.normal(0.0, 0.8, size=(h, w))
            mask = compute_otsu_water_mask(vh.astype(np.float32), perm_water=perm_water)

            frame = np.stack(
                [vv.astype(np.float32), vh.astype(np.float32), mask.astype(np.float32), rain, elevation, perm_water],
                axis=0,
            )
            frames.append(frame)
            masks.append(mask)
            years.append(yr)

    splits = build_chronological_sequences(
        frames=np.stack(frames, axis=0),
        masks=np.stack(masks, axis=0),
        years=years,
        seq_len=3,
        patch_size=128,
        stride=128,
    )
    for split, payload in splits.items():
        np.savez_compressed(out_dir / f"{split}.npz", **payload)
        print(f"Saved {split}.npz -> X: {payload['X'].shape}, y: {payload['y'].shape}")


if __name__ == "__main__":
    main()
