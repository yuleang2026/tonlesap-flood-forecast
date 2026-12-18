"""Evaluation metrics: IoU, Dice/F1, Precision, Recall, Changed-Pixel Accuracy, and Bootstrap CIs."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_segmentation_metrics(y_pred_bin: np.ndarray, y_true_bin: np.ndarray) -> Dict[str, float]:
    """Compute binary flood-class IoU, Dice/F1, Precision, and Recall."""
    pred = y_pred_bin.astype(bool)
    true = y_true_bin.astype(bool)

    tp = float(np.sum(pred & true))
    fp = float(np.sum(pred & ~true))
    fn = float(np.sum(~pred & true))

    iou = _safe_div(tp, tp + fp + fn)
    dice = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


def compute_changed_pixel_metrics(
    y_pred_bin: np.ndarray,
    y_true_bin: np.ndarray,
    prev_mask_bin: np.ndarray,
) -> Dict[str, float]:
    """Evaluate accuracy and F1 specifically on pixels that changed between t and t+1."""
    pred = y_pred_bin.astype(bool)
    true = y_true_bin.astype(bool)
    prev = prev_mask_bin.astype(bool)

    changed = true != prev
    n_changed = int(np.sum(changed))
    changed_fraction = float(n_changed / changed.size) if changed.size > 0 else 0.0

    if n_changed == 0:
        return {
            "changed_acc": 1.0,
            "changed_f1": 1.0,
            "changed_fraction": 0.0,
        }

    pred_c = pred[changed]
    true_c = true[changed]
    changed_acc = float(np.mean(pred_c == true_c))

    # F1 on predicting newly flooded pixels (true == 1 inside changed set)
    tp = float(np.sum(pred_c & true_c))
    fp = float(np.sum(pred_c & ~true_c))
    fn = float(np.sum(~pred_c & true_c))
    changed_f1 = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)

    return {
        "changed_acc": changed_acc,
        "changed_f1": changed_f1,
        "changed_fraction": changed_fraction,
    }


def paired_bootstrap_ci(
    scores_model: np.ndarray,
    scores_baseline: np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for mean difference (model - baseline) across patches/scenes."""
    a = np.asarray(scores_model, dtype=np.float64)
    b = np.asarray(scores_baseline, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("scores_model and scores_baseline must be 1D arrays of equal length.")

    diffs = a - b
    n = len(diffs)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = np.mean(diffs[idx])

    alpha = (1.0 - ci) / 2.0
    ci_low, ci_high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    p_value = float(np.mean(boot_means <= 0.0))

    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }


def evaluate_predictions(
    preds_prob: np.ndarray,
    targets: np.ndarray,
    prev_masks: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Aggregate dataset-level metrics and return per-sample IoU scores for bootstrap tests."""
    preds_bin = (preds_prob >= threshold).astype(np.uint8)
    targets_bin = (targets >= 0.5).astype(np.uint8)
    prev_bin = (prev_masks >= 0.5).astype(np.uint8)

    summary = compute_segmentation_metrics(preds_bin, targets_bin)
    summary.update(compute_changed_pixel_metrics(preds_bin, targets_bin, prev_bin))

    per_sample_iou = np.array(
        [compute_segmentation_metrics(preds_bin[i], targets_bin[i])["iou"] for i in range(len(preds_bin))],
        dtype=np.float64,
    )
    return summary, per_sample_iou
