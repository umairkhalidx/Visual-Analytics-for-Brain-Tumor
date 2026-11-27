"""Quantitative segmentation evaluation metrics (Dice, IoU, HD95, Area/Volume)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def compute_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Compute Dice (%) and IoU (%) between two boolean masks."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    p_sum = int(np.sum(p))
    g_sum = int(np.sum(g))
    if p_sum == 0 and g_sum == 0:
        return 100.0, 100.0
    if p_sum == 0 or g_sum == 0:
        return 0.0, 0.0

    inter = int(np.sum(p & g))
    dice = (2.0 * inter) / (p_sum + g_sum) * 100.0
    union = int(np.sum(p | g))
    iou = (inter / union) * 100.0 if union > 0 else 0.0
    return round(dice, 2), round(iou, 2)


def compute_hd95_2d(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, float] = (1.0, 1.0)) -> float | None:
    """Compute 95th-percentile Hausdorff Distance (mm) on 2D masks."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    if not np.any(p) or not np.any(g):
        return None

    p_edge = p ^ binary_erosion(p)
    g_edge = g ^ binary_erosion(g)
    if not np.any(p_edge):
        p_edge = p
    if not np.any(g_edge):
        g_edge = g

    dt_g = distance_transform_edt(~g_edge, sampling=spacing)
    dt_p = distance_transform_edt(~p_edge, sampling=spacing)

    d_pg = dt_g[p_edge]
    d_gp = dt_p[g_edge]
    all_d = np.concatenate([d_pg, d_gp])
    return round(float(np.percentile(all_d, 95.0)), 2)


def evaluate_slice_metrics(
    baseline_mask: np.ndarray,
    refined_mask: np.ndarray,
    gt_mask: np.ndarray | None,
    spacing_2d: tuple[float, float] = (1.0, 1.0),
) -> dict:
    """Compute baseline vs. VA-refined area, delta voxels, and (if GT exists) Dice/IoU/HD95."""
    px_area_mm2 = float(spacing_2d[0] * spacing_2d[1])
    base_px = int(np.sum(baseline_mask))
    ref_px = int(np.sum(refined_mask))
    added_px = int(np.sum(refined_mask & ~baseline_mask))
    removed_px = int(np.sum(~refined_mask & baseline_mask))

    result: dict = {
        "baseline_voxels": base_px,
        "refined_voxels": ref_px,
        "baseline_area_cm2": round(base_px * px_area_mm2 / 100.0, 2),
        "refined_area_cm2": round(ref_px * px_area_mm2 / 100.0, 2),
        "added_voxels": added_px,
        "removed_voxels": removed_px,
        "has_gt": gt_mask is not None,
    }

    if gt_mask is not None:
        base_dice, base_iou = compute_dice_iou(baseline_mask, gt_mask)
        ref_dice, ref_iou = compute_dice_iou(refined_mask, gt_mask)
        base_hd95 = compute_hd95_2d(baseline_mask, gt_mask, spacing=spacing_2d)
        ref_hd95 = compute_hd95_2d(refined_mask, gt_mask, spacing=spacing_2d)

        result["baseline_metrics"] = {
            "dice": base_dice,
            "iou": base_iou,
            "hd95": base_hd95,
        }
        result["refined_metrics"] = {
            "dice": ref_dice,
            "iou": ref_iou,
            "hd95": ref_hd95,
        }
        result["dice_delta"] = round(ref_dice - base_dice, 2)

    return result
