"""SiNG (Signed Normalized Geodesic) uncertainty & human-in-the-loop refinement."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from skimage.feature import canny
from skimage.graph import MCP_Geometric


def _compute_image_gradient(image_2d: np.ndarray) -> np.ndarray:
    """Compute normalized L1 image gradient magnitude in [0, 1] for a 2D MRI slice."""
    img = image_2d.astype(np.float32)
    if img.max() > img.min():
        img = (img - img.min()) / (img.max() - img.min())
    gy, gx = np.gradient(img)
    grad = np.abs(gx) + np.abs(gy)
    p99 = float(np.percentile(grad, 99.0)) if grad.size else 1.0
    if p99 > 1e-6:
        grad = np.clip(grad / p99, 0.0, 1.0)
    return grad


def compute_sing_map_2d(
    mask_2d: np.ndarray,
    mri_2d: np.ndarray,
    lam: float = 0.5,
    delta: float = 0.5,
) -> np.ndarray:
    """
    Compute the 2D Signed Normalized Geodesic (SiNG) map S in [-1, 1].

    Follows Section 2.2 of Dang et al. (SiNGR):
      - Extract boundary R_B via Canny / morphological edge on mask M.
      - Compute spatial-only geodesic G^0 to define boundary band B with radius beta.
      - Compute gradient-weighted geodesic G^lambda using MCP_Geometric.
      - Sign by FG (+1) / BG (-1) and normalize to [-1, 1] with margin delta.
    """
    mask = mask_2d.astype(bool)
    if not np.any(mask):
        return np.full(mask.shape, -1.0, dtype=np.float32)

    edges = canny(mask.astype(np.float32), sigma=1.0)
    if not np.any(edges):
        edges = mask ^ binary_erosion(mask)
    if not np.any(edges):
        edges = binary_dilation(mask) ^ mask

    boundary_coords = np.argwhere(edges)
    if boundary_coords.size == 0:
        return np.where(mask, 1.0, -1.0).astype(np.float32)

    # Spatial-only geodesic (lambda = 0) to determine beta = max_{i in FG} G^0_i.
    mcp_spatial = MCP_Geometric(np.ones(mask.shape, dtype=np.float32), fully_connected=True)
    g0, _ = mcp_spatial.find_costs(starts=boundary_coords)
    fg_g0 = g0[mask]
    beta = float(fg_g0.max()) if fg_g0.size else 10.0
    beta = max(beta, 3.0)
    band_B = g0 <= beta

    # Gradient-weighted geodesic G^lambda (Eq. 2).
    grad = _compute_image_gradient(mri_2d)
    cost = (1.0 - lam) + lam * (1.0 + 4.0 * grad)
    mcp_geo = MCP_Geometric(cost.astype(np.float32), fully_connected=True)
    g_lam, _ = mcp_geo.find_costs(starts=boundary_coords)

    band_vals = g_lam[band_B]
    tau = float(band_vals.max()) if band_vals.size else 1.0
    tau = max(tau, 1e-6)

    signs = np.where(mask, 1.0, -1.0).astype(np.float32)
    sing = np.full(mask.shape, -1.0, dtype=np.float32)
    sing[band_B] = (1.0 / tau) * (1.0 - delta) * signs[band_B] * g_lam[band_B] + delta * signs[band_B]
    return np.clip(sing, -1.0, 1.0)


def compute_uncertainty_2d(prob_2d: np.ndarray, sing_2d: np.ndarray) -> np.ndarray:
    """
    Combine binary probability entropy and SiNG boundary proximity into uncertainty in [0, 1].
    """
    p = np.clip(prob_2d.astype(np.float32), 1e-5, 1.0 - 1e-5)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))  # [0, 1]
    boundary_prox = np.clip(1.0 - np.abs(sing_2d), 0.0, 1.0)
    uncertainty = 0.65 * entropy + 0.35 * boundary_prox * (p > 0.05)
    return np.clip(uncertainty, 0.0, 1.0)


def compute_slice_uncertainty_profile(
    prob_3d: np.ndarray,
    plane: str = "axial",
) -> list[dict[str, float]]:
    """
    Compute per-slice uncertainty and predicted tumor area across all slices in a plane.
    Used by the coordinated Plotly Slice Uncertainty Profile chart.
    """
    p = np.clip(prob_3d.astype(np.float32), 1e-5, 1.0 - 1e-5)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    n_slices = prob_3d.shape[axis]

    profile: list[dict[str, float]] = []
    for idx in range(n_slices):
        if axis == 2:
            p_slc, e_slc = p[:, :, idx], entropy[:, :, idx]
        elif axis == 1:
            p_slc, e_slc = p[:, idx, :], entropy[:, idx, :]
        else:
            p_slc, e_slc = p[idx, :, :], entropy[idx, :, :]

        fg = p_slc >= 0.5
        unc_zone = (p_slc >= 0.15) & (p_slc <= 0.85)
        mean_unc = float(e_slc[unc_zone].mean()) if np.any(unc_zone) else 0.0
        ambiguous_px = int(np.sum(unc_zone))
        fg_px = int(np.sum(fg))

        profile.append(
            {
                "slice": idx,
                "mean_uncertainty": round(mean_unc, 4),
                "ambiguous_voxels": ambiguous_px,
                "tumor_voxels": fg_px,
            }
        )
    return profile


def refine_slice_with_geodesic(
    prob_2d: np.ndarray,
    mri_2d: np.ndarray,
    threshold: float = 0.5,
    lam: float = 0.5,
    delta: float = 0.5,
    fg_seeds: list[tuple[int, int]] | None = None,
    bg_seeds: list[tuple[int, int]] | None = None,
    seed_radius_influence: float = 18.0,
) -> dict[str, np.ndarray]:
    """
    Perform human-in-the-loop SiNG boundary refinement on a 2D slice.

    - Baseline mask: prob_2d >= 0.5
    - Steered mask: combines thresholded probability with gradient-weighted geodesic
      influence from expert FG (+1) and BG (-1) seeds.
    """
    baseline_mask = prob_2d >= 0.5
    grad = _compute_image_gradient(mri_2d)

    # Start from probability margin relative to user-steered threshold.
    # Positive = tumor, Negative = background.
    score = (prob_2d.astype(np.float32) - float(threshold)) * (1.0 + 0.35 * lam * (0.5 - grad))

    fg_list = [(int(y), int(x)) for (x, y) in (fg_seeds or []) if 0 <= y < prob_2d.shape[0] and 0 <= x < prob_2d.shape[1]]
    bg_list = [(int(y), int(x)) for (x, y) in (bg_seeds or []) if 0 <= y < prob_2d.shape[0] and 0 <= x < prob_2d.shape[1]]

    if fg_list or bg_list:
        cost = (1.0 - lam) + lam * (1.0 + 6.0 * grad)
        mcp = MCP_Geometric(cost.astype(np.float32), fully_connected=True)

        if fg_list:
            fg_dist, _ = mcp.find_costs(starts=fg_list)
            fg_pull = np.exp(-fg_dist / max(seed_radius_influence, 1.0))
            score = score + 0.65 * fg_pull

        if bg_list:
            bg_dist, _ = mcp.find_costs(starts=bg_list)
            bg_pull = np.exp(-bg_dist / max(seed_radius_influence, 1.0))
            score = score - 0.65 * bg_pull

    refined_mask = score >= 0.0
    sing_map = compute_sing_map_2d(refined_mask, mri_2d, lam=lam, delta=delta)
    uncertainty = compute_uncertainty_2d(prob_2d, sing_map)

    # Spatial delta: +1 = added by VA refinement, -1 = removed vs baseline
    delta_map = np.zeros(prob_2d.shape, dtype=np.int8)
    delta_map[refined_mask & ~baseline_mask] = 1
    delta_map[~refined_mask & baseline_mask] = -1

    # Outer boundary contour of refined mask
    boundary = refined_mask ^ binary_erosion(refined_mask)

    return {
        "baseline_mask": baseline_mask,
        "refined_mask": refined_mask,
        "sing_map": sing_map,
        "uncertainty": uncertainty,
        "delta_map": delta_map,
        "boundary": boundary,
        "grad": grad,
    }
