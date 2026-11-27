"""FastAPI server for the SiNGR-VA neuro-oncology Visual Analytics pipeline."""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from backend.atlas_mapper import (
    AtlasType,
    ensure_atlases_available,
    get_aligned_atlas_for_patient,
    summarize_atlas_overlap,
)
from backend.brainseg_inference import (
    MODEL_WEIGHTS_PATH,
    REGION_CHANNELS,
    get_gt_region_mask,
    run_brainseg_inference,
)
from backend.brats_loader import (
    MODALITIES,
    PlaneType,
    _extract_oriented_slice,
    get_patient_record,
    get_patient_slices,
    get_plane_bounds,
    list_patients,
    load_patient_volumes,
)
from backend.metrics import evaluate_slice_metrics
from backend.sing_geodesic import (
    compute_slice_uncertainty_profile,
    refine_slice_with_geodesic,
)

RegionType = Literal["wt", "tc", "et"]
ModalityType = Literal["flair", "t1ce", "t1", "t2"]

REGION_COLORS = {
    "wt": (6, 182, 212),    # Cyan
    "tc": (245, 158, 11),   # Amber
    "et": (235, 32, 32),    # Prominent Red
}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Verify dataset, model weights, and atlases on backend startup."""
    patients = list_patients()
    if not patients:
        print(
            "[Startup][WARNING] BraTS 2020 dataset not found in 'data/'. "
            "Download from https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation "
            "and place BraTS2020_TrainingData & BraTS2020_ValidationData inside data/."
        )
    else:
        print(f"[Startup] BraTS 2020 dataset ready ({len(patients)} subjects).")

    if not MODEL_WEIGHTS_PATH.is_file():
        print(
            f"[Startup][WARNING] BrainSegFounder weights missing at '{MODEL_WEIGHTS_PATH}'. "
            "Download 'model_weights_BRATS-finetune.pt' from "
            "https://huggingface.co/smilelab/BrainSegFounder/tree/main and place it in model/."
        )
    else:
        print(f"[Startup] Model weights ready ({MODEL_WEIGHTS_PATH.name}).")

    if ensure_atlases_available():
        print("[Startup] Harvard-Oxford atlases ready.")
    yield


app = FastAPI(
    title="SiNGR-VA API",
    description="Visual Analytics backend for BraTS2020 + BrainSegFounder + SiNGR",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RefineRequest(BaseModel):
    """Parameters and human-in-the-loop seeds for SiNG boundary refinement."""

    plane: PlaneType = "axial"
    index: int = Field(77, ge=0)
    region: RegionType = "wt"
    guide_modality: ModalityType = "flair"
    atlas_type: AtlasType = "all"
    threshold: float = Field(0.5, ge=0.05, le=0.95)
    lam: float = Field(0.5, ge=0.0, le=1.0)
    delta: float = Field(0.5, ge=0.0, le=0.95)
    fg_seeds: list[tuple[int, int]] = Field(default_factory=list)
    bg_seeds: list[tuple[int, int]] = Field(default_factory=list)


def _encode_rgba_png(rgba: np.ndarray) -> str:
    """Encode an (H, W, 4) uint8 RGBA array as a base64 PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", compress_level=1)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _encode_rgb_png(rgb: np.ndarray) -> str:
    """Encode an (H, W, 3) uint8 RGB array as a base64 PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", compress_level=1)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_mask_overlay(mask: np.ndarray, boundary: np.ndarray, color: tuple[int, int, int]) -> str:
    """Render semi-transparent tumor fill + crisp outer boundary contour."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    is_red = color[0] > 200 and color[1] < 60
    rgba[mask, 0] = color[0]
    rgba[mask, 1] = color[1]
    rgba[mask, 2] = color[2]
    rgba[mask, 3] = 115 if is_red else 75
    rgba[boundary, 0] = color[0]
    rgba[boundary, 1] = color[1]
    rgba[boundary, 2] = color[2]
    rgba[boundary, 3] = 255 if is_red else 240
    return _encode_rgba_png(rgba)


def _build_uncertainty_overlay(uncertainty: np.ndarray) -> str:
    """Render prominent SiNG boundary uncertainty heatmap (amber -> orange -> red)."""
    h, w = uncertainty.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    active = uncertainty > 0.15
    u = np.clip((uncertainty - 0.15) / 0.85, 0.0, 1.0)
    rgba[active, 0] = 245
    rgba[active, 1] = (180 * (1.0 - u[active])).astype(np.uint8)
    rgba[active, 2] = 15
    rgba[active, 3] = np.clip(225 * u[active] + 55, 0, 255).astype(np.uint8)
    return _encode_rgba_png(rgba)


def _build_delta_overlay(delta_map: np.ndarray) -> str:
    """Render spatial delta: +1 added (emerald), -1 removed (red)."""
    h, w = delta_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    added = delta_map == 1
    removed = delta_map == -1
    rgba[added] = [16, 185, 129, 210]
    rgba[removed] = [235, 32, 32, 225]
    return _encode_rgba_png(rgba)


def _build_gt_contour_overlay(gt_mask: np.ndarray | None) -> str | None:
    """Render ground truth boundary contour in bright gold if available."""
    if gt_mask is None or not np.any(gt_mask):
        return None
    from scipy.ndimage import binary_erosion

    edge = gt_mask ^ binary_erosion(gt_mask)
    h, w = gt_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[edge] = [250, 204, 21, 225]
    return _encode_rgba_png(rgba)


def _encode_atlas_id_map(atlas_2d: np.ndarray) -> str:
    """Encode integer atlas region IDs into an RGB PNG (id = R + 256 * G) for 60fps cursor lookup."""
    h, w = atlas_2d.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    ids = np.clip(atlas_2d, 0, 65535)
    rgb[:, :, 0] = (ids & 0xFF).astype(np.uint8)
    rgb[:, :, 1] = ((ids >> 8) & 0xFF).astype(np.uint8)
    return _encode_rgb_png(rgb)


def _build_brain_silhouette(mri_2d: np.ndarray, atlas_2d: np.ndarray) -> str:
    """Render a smooth anatomical brain cross-section with Harvard-Oxford region borders."""
    from scipy.ndimage import binary_erosion, gaussian_filter

    h, w = mri_2d.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    brain = (mri_2d > 0) | (atlas_2d > 0)
    if not np.any(brain):
        return _encode_rgba_png(rgba)

    # Smooth MRI tissue intensity into subtle slate-blue anatomical shading (gyri/sulci/ventricles)
    smooth_mri = gaussian_filter(mri_2d.astype(np.float32), sigma=0.9)
    norm = np.clip(smooth_mri / 255.0, 0.0, 1.0)
    rgba[brain, 0] = (18 + 52 * norm[brain]).astype(np.uint8)
    rgba[brain, 1] = (24 + 62 * norm[brain]).astype(np.uint8)
    rgba[brain, 2] = (36 + 78 * norm[brain]).astype(np.uint8)
    rgba[brain, 3] = 255

    outer_edge = brain ^ binary_erosion(brain)
    rgba[outer_edge] = [94, 110, 134, 255]

    reg_border = np.zeros((h, w), dtype=bool)
    reg_border[:-1, :] |= atlas_2d[:-1, :] != atlas_2d[1:, :]
    reg_border[:, :-1] |= atlas_2d[:, :-1] != atlas_2d[:, 1:]
    reg_border &= atlas_2d > 0
    rgba[reg_border] = [74, 90, 114, 185]
    return _encode_rgba_png(rgba)


def _sample_points_3d(mask: np.ndarray, max_points: int) -> np.ndarray:
    """Uniformly subsample 3D voxel coordinates from a boolean mask."""
    coords = np.argwhere(mask)
    if len(coords) <= max_points:
        return coords
    step = max(1, len(coords) // max_points)
    return coords[::step][:max_points]


def _extract_mesh_3d(mask: np.ndarray, step_size: int = 2, sigma: float = 1.0, downsample: int = 1) -> dict:
    """Extract a smoothed 3D triangulated surface mesh (vertices + faces) via marching cubes."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    vol = mask[::downsample, ::downsample, ::downsample].astype(np.float32) if downsample > 1 else mask.astype(np.float32)
    if not np.any(vol > 0):
        return {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}

    smoothed = gaussian_filter(vol, sigma=sigma)
    if smoothed.max() <= 0.45 or smoothed.min() >= 0.45:
        return {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}

    verts, faces, _, _ = marching_cubes(smoothed, level=0.45, step_size=step_size)
    verts = verts * float(downsample)
    return {
        "x": np.round(verts[:, 0], 1).tolist(),
        "y": np.round(verts[:, 1], 1).tolist(),
        "z": np.round(verts[:, 2], 1).tolist(),
        "i": faces[:, 0].astype(int).tolist(),
        "j": faces[:, 1].astype(int).tolist(),
        "k": faces[:, 2].astype(int).tolist(),
    }


def _build_glass_brain_3d(flair_3d: np.ndarray, probs_3d: np.ndarray) -> dict:
    """Extract 3D surface meshes for brain shell, nested tumor sub-regions (WT/TC/ET), and extent."""
    brain_mesh = _extract_mesh_3d(flair_3d > 0, step_size=2, sigma=1.2, downsample=2)
    wt_mesh = _extract_mesh_3d(probs_3d[REGION_CHANNELS["wt"]] >= 0.5, step_size=2, sigma=0.8, downsample=1)
    tc_mesh = _extract_mesh_3d(probs_3d[REGION_CHANNELS["tc"]] >= 0.5, step_size=2, sigma=0.7, downsample=1)
    et_mesh = _extract_mesh_3d(probs_3d[REGION_CHANNELS["et"]] >= 0.5, step_size=1, sigma=0.6, downsample=1)

    wt_mask = probs_3d[REGION_CHANNELS["wt"]] >= 0.5
    coords = np.argwhere(wt_mask)
    if len(coords) > 0:
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        extent_mm = [int(maxs[0] - mins[0] + 1), int(maxs[1] - mins[1] + 1), int(maxs[2] - mins[2] + 1)]
        centroid = [round(float(coords[:, 0].mean()), 1), round(float(coords[:, 1].mean()), 1), round(float(coords[:, 2].mean()), 1)]
    else:
        extent_mm = [0, 0, 0]
        centroid = None

    return {
        "shape": list(flair_3d.shape),
        "brain_mesh": brain_mesh,
        "wt_mesh": wt_mesh,
        "tc_mesh": tc_mesh,
        "et_mesh": et_mesh,
        "extent_mm": extent_mm,
        "centroid": centroid,
    }


def _build_atlas_overlay(atlas_2d: np.ndarray) -> str:
    """Render translucent color-coded Harvard-Oxford parcellation with crisp region borders."""
    h, w = atlas_2d.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    active = atlas_2d > 0
    if not np.any(active):
        return _encode_rgba_png(rgba)

    # Deterministic vivid clinical color per region ID
    ids = atlas_2d[active].astype(np.uint32)
    r = ((ids * 73 + 41) % 180 + 75).astype(np.uint8)
    g = ((ids * 151 + 83) % 180 + 75).astype(np.uint8)
    b = ((ids * 211 + 127) % 180 + 75).astype(np.uint8)
    rgba[active, 0] = r
    rgba[active, 1] = g
    rgba[active, 2] = b
    rgba[active, 3] = 105

    # Highlight crisp 1px boundaries between adjacent anatomical regions
    border = np.zeros((h, w), dtype=bool)
    border[:-1, :] |= atlas_2d[:-1, :] != atlas_2d[1:, :]
    border[:, :-1] |= atlas_2d[:, :-1] != atlas_2d[:, 1:]
    border &= active
    rgba[border, 3] = 225
    return _encode_rgba_png(rgba)


@app.get("/api/health")
def health_check() -> dict:
    """Return service health and dataset summary."""
    patients = list_patients()
    training_count = sum(1 for p in patients if p.split == "Training")
    validation_count = sum(1 for p in patients if p.split == "Validation")
    return {
        "status": "ok",
        "dataset": "BraTS2020",
        "patient_count": len(patients),
        "training_count": training_count,
        "validation_count": validation_count,
    }


@app.get("/api/patients")
def get_patients() -> list[dict]:
    """List all discovered BraTS2020 patients."""
    return [
        {
            "id": p.id,
            "split": p.split,
            "has_gt": p.has_gt,
        }
        for p in list_patients()
    ]


@app.get("/api/patients/{patient_id}/metadata")
def get_patient_metadata(patient_id: str) -> dict:
    """Return volume shape, voxel spacing, and default slice indices for a patient."""
    try:
        record = get_patient_record(patient_id)
        pv = load_patient_volumes(patient_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    bounds = get_plane_bounds(pv.shape)
    return {
        "patient_id": record.id,
        "split": record.split,
        "has_gt": record.has_gt,
        "shape": pv.shape,
        "spacing": pv.spacing,
        "modalities": list(MODALITIES),
        "bounds": bounds,
        "defaults": {
            "axial": bounds["axial"] // 2,
            "coronal": bounds["coronal"] // 2,
            "sagittal": bounds["sagittal"] // 2,
        },
    }


@app.get("/api/patients/{patient_id}/slice")
def get_slice(
    patient_id: str,
    plane: PlaneType = Query("axial"),
    index: int = Query(77, ge=0),
) -> dict:
    """Return 2D slices for all 4 MRI modalities at the requested plane and index."""
    try:
        return get_patient_slices(patient_id, plane, index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/patients/{patient_id}/atlas")
def get_atlas_slice(
    patient_id: str,
    plane: PlaneType = Query("axial"),
    index: int = Query(77, ge=0),
    atlas_type: AtlasType = Query("all"),
) -> dict:
    """Return Harvard-Oxford atlas overlay and ID lookup map for a single 2D slice."""
    try:
        pv = load_patient_volumes(patient_id)
        atlas_3d, atlas_labels = get_aligned_atlas_for_patient(patient_id, atlas_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    bounds = get_plane_bounds(pv.shape)
    idx = max(0, min(index, bounds[plane]))
    atlas_2d = _extract_oriented_slice(atlas_3d, plane, idx)

    return {
        "atlas": _build_atlas_overlay(atlas_2d),
        "atlas_id_map": _encode_atlas_id_map(atlas_2d),
        "atlas_labels": {str(k): v for k, v in atlas_labels.items()},
    }


@app.get("/api/patients/{patient_id}/region_mesh")
def get_region_mesh(
    patient_id: str,
    region_id: int = Query(..., ge=1),
    atlas_type: AtlasType = Query("all"),
) -> dict:
    """Extract a 3D surface mesh for a single Harvard-Oxford brain region."""
    try:
        atlas_3d, atlas_labels = get_aligned_atlas_for_patient(patient_id, atlas_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    mesh = _extract_mesh_3d(atlas_3d == region_id, step_size=2, sigma=0.8, downsample=1)
    return {
        "region_id": region_id,
        "region_name": atlas_labels.get(region_id, f"Region {region_id}"),
        "mesh": mesh,
    }


@app.get("/api/patients/{patient_id}/analyze")
def analyze_patient(
    patient_id: str,
    region: RegionType = Query("wt"),
    plane: PlaneType = Query("axial"),
    atlas_type: AtlasType = Query("all"),
) -> dict:
    """
    Run BrainSegFounder 3D inference + Harvard-Oxford alignment and return
    3D volume summary and per-slice uncertainty profile for coordinated VA charts.
    """
    try:
        pv = load_patient_volumes(patient_id)
        inf = run_brainseg_inference(patient_id)
        _, atlas_labels = get_aligned_atlas_for_patient(patient_id, atlas_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    probs = inf["probs"]
    voxel_vol_cm3 = float(np.prod(pv.spacing)) / 1000.0
    volume_cm3 = {
        reg: round(float(np.sum(probs[ch] >= 0.5)) * voxel_vol_cm3, 2)
        for reg, ch in REGION_CHANNELS.items()
    }

    reg_probs = probs[REGION_CHANNELS[region]]
    profile = compute_slice_uncertainty_profile(reg_probs, plane=plane)
    peak_unc_slice = max(profile, key=lambda r: (r["ambiguous_voxels"], r["mean_uncertainty"]))["slice"]
    glass_brain_3d = _build_glass_brain_3d(pv.volumes["flair"], probs)

    return {
        "patient_id": patient_id,
        "region": region,
        "plane": plane,
        "volume_cm3": volume_cm3,
        "peak_uncertainty_slice": peak_unc_slice,
        "slice_profile": profile,
        "glass_brain_3d": glass_brain_3d,
        "atlas_labels": {str(k): v for k, v in atlas_labels.items()},
    }


@app.post("/api/patients/{patient_id}/refine")
def refine_slice(patient_id: str, req: RefineRequest) -> dict:
    """
    Compute SiNG boundary uncertainty, human-in-the-loop geodesic refinement,
    Harvard-Oxford anatomical risk ranking, and baseline vs. refined evaluation metrics.
    """
    try:
        pv = load_patient_volumes(patient_id)
        inf = run_brainseg_inference(patient_id)
        atlas_3d, atlas_labels = get_aligned_atlas_for_patient(patient_id, req.atlas_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    bounds = get_plane_bounds(pv.shape)
    idx = max(0, min(req.index, bounds[req.plane]))

    prob_3d = inf["probs"][REGION_CHANNELS[req.region]]
    prob_2d = _extract_oriented_slice(prob_3d, req.plane, idx)
    mri_2d = _extract_oriented_slice(pv.volumes[req.guide_modality], req.plane, idx)
    atlas_2d = _extract_oriented_slice(atlas_3d, req.plane, idx)

    gt_2d = None
    if inf["gt"] is not None:
        gt_3d_reg = get_gt_region_mask(inf["gt"], req.region)
        gt_2d = _extract_oriented_slice(gt_3d_reg.astype(np.uint8), req.plane, idx).astype(bool)

    ref = refine_slice_with_geodesic(
        prob_2d=prob_2d,
        mri_2d=mri_2d,
        threshold=req.threshold,
        lam=req.lam,
        delta=req.delta,
        fg_seeds=req.fg_seeds,
        bg_seeds=req.bg_seeds,
    )

    # 2D pixel spacing for the selected plane
    sp = pv.spacing
    spacing_2d = {
        "axial": (sp[0], sp[1]),
        "coronal": (sp[0], sp[2]),
        "sagittal": (sp[1], sp[2]),
    }[req.plane]

    metrics = evaluate_slice_metrics(
        baseline_mask=ref["baseline_mask"],
        refined_mask=ref["refined_mask"],
        gt_mask=gt_2d,
        spacing_2d=spacing_2d,
    )

    atlas_risk = summarize_atlas_overlap(
        atlas_2d=atlas_2d,
        labels=atlas_labels,
        tumor_mask_2d=ref["refined_mask"],
        uncertainty_2d=ref["uncertainty"],
        top_k=15,
    )

    # Sample boundary-band voxels for the Plotly Boundary Evidence scatter plot.
    band = (prob_2d >= 0.08) & (prob_2d <= 0.96)
    coords = np.argwhere(band)
    if len(coords) > 400:
        step = max(1, len(coords) // 400)
        coords = coords[::step][:400]

    evidence_points = [
        {
            "prob": round(float(prob_2d[y, x]), 3),
            "grad": round(float(ref["grad"][y, x]), 3),
            "uncertainty": round(float(ref["uncertainty"][y, x]), 3),
            "sing": round(float(ref["sing_map"][y, x]), 3),
        }
        for y, x in coords
    ]

    return {
        "patient_id": patient_id,
        "plane": req.plane,
        "index": idx,
        "region": req.region,
        "overlays": {
            "brain_silhouette": _build_brain_silhouette(mri_2d, atlas_2d),
            "atlas": _build_atlas_overlay(atlas_2d),
            "mask": _build_mask_overlay(ref["refined_mask"], ref["boundary"], REGION_COLORS[req.region]),
            "uncertainty": _build_uncertainty_overlay(ref["uncertainty"]),
            "delta": _build_delta_overlay(ref["delta_map"]),
            "gt": _build_gt_contour_overlay(gt_2d),
            "atlas_id_map": _encode_atlas_id_map(atlas_2d),
        },
        "metrics": metrics,
        "atlas_risk": atlas_risk,
        "evidence_points": evidence_points,
    }
