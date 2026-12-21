"""Lightweight Streamlit viewer for next-cycle flood forecast vs. observed water masks."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import compute_changed_pixel_metrics, compute_segmentation_metrics


st.set_page_config(page_title="Tonle Sap Flood Forecast Viewer", layout="wide")
st.title("Tonle Sap & Lower Mekong — Next-Cycle Flood Forecast Viewer")

pred_path = ROOT / "data" / "processed" / "test_predictions.npz"
if not pred_path.exists():
    pred_path = next(
        (
            Path(f"{d}:/My Drive/tonlesap_flood_processed/test_predictions.npz")
            for d in "DEFGHIJKLMNOPQRSTUVWXYZ"
            if Path(f"{d}:/My Drive/tonlesap_flood_processed/test_predictions.npz").exists()
        ),
        pred_path,
    )
if not pred_path.exists():
    st.info(
        "No predictions found at `data/processed/test_predictions.npz` yet. "
        "Run notebooks `01_preprocessing.ipynb` through `04_eval_and_maps.ipynb` first."
    )
    st.stop()

data = np.load(pred_path)
y_true = data["y_true"]
prev_mask = data["prev_mask"]
st_probs = data["st_probs"]

n_samples = len(y_true)
idx = st.sidebar.slider("Test Patch Index", 0, n_samples - 1, 0)
thresh = st.sidebar.slider("Probability Threshold", 0.1, 0.9, 0.5, 0.05)

pred_bin = (st_probs[idx, 0] >= thresh).astype(np.uint8)
true_bin = (y_true[idx, 0] >= 0.5).astype(np.uint8)
prev_bin = (prev_mask[idx, 0] >= 0.5).astype(np.uint8)

seg = compute_segmentation_metrics(pred_bin, true_bin)
chg = compute_changed_pixel_metrics(pred_bin, true_bin, prev_bin)

c1, c2, c3, c4 = st.columns(4)
c1.metric("IoU", f"{seg['iou']:.3f}")
c2.metric("Dice / F1", f"{seg['dice']:.3f}")
c3.metric("Changed-Pixel Acc", f"{chg['changed_acc']:.3f}")
c4.metric("Changed Fraction", f"{chg['changed_fraction']:.3f}")

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(prev_bin, cmap="Blues", vmin=0, vmax=1)
axes[0].set_title("Observed Water (t)")
axes[1].imshow(true_bin, cmap="Blues", vmin=0, vmax=1)
axes[1].set_title("Ground Truth (t+1)")
axes[2].imshow(pred_bin, cmap="Blues", vmin=0, vmax=1)
axes[2].set_title("Forecast (t+1)")
axes[3].imshow(pred_bin.astype(float) - true_bin.astype(float), cmap="coolwarm", vmin=-1, vmax=1)
axes[3].set_title("Error (Red=FP, Blue=FN)")
for ax in axes:
    ax.axis("off")
st.pyplot(fig)
