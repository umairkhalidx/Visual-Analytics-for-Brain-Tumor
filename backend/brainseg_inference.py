"""BrainSegFounder (SwinUNETR) 3D brain tumor segmentation inference and caching."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR

from backend.brats_loader import MODALITIES, PROJECT_ROOT, _find_nifti, get_patient_record

MODEL_WEIGHTS_PATH = PROJECT_ROOT / "model" / "model_weights_BRATS-finetune.pt"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"

# BraTS / BrainSegFounder SwinUNETR output channels: 0=TC, 1=WT, 2=ET
REGION_CHANNELS = {
    "tc": 0,
    "wt": 1,
    "et": 2,
}


@lru_cache(maxsize=1)
def _load_model() -> SwinUNETR:
    """Load BrainSegFounder SwinUNETR weights once onto CPU."""
    if not MODEL_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Model weights not found at {MODEL_WEIGHTS_PATH}")

    model = SwinUNETR(
        in_channels=4,
        out_channels=3,
        feature_size=48,
        spatial_dims=3,
    )
    checkpoint = torch.load(MODEL_WEIGHTS_PATH, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _zscore_nonzero(vol: np.ndarray) -> np.ndarray:
    """Apply channel-wise non-zero z-score normalization."""
    out = np.zeros_like(vol, dtype=np.float32)
    mask = vol > 0
    if not np.any(mask):
        return out
    vals = vol[mask]
    mean = float(vals.mean())
    std = float(vals.std())
    if std < 1e-6:
        std = 1.0
    out[mask] = (vals - mean) / std
    return out


def _load_raw_modalities_and_gt(patient_id: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Load raw float32 4-channel MRI tensor (4, H, W, D) and optional BraTS GT mask."""
    record = get_patient_record(patient_id)
    channels = []
    for mod in MODALITIES:
        path = _find_nifti(record.folder, record.id, mod)
        if path is None:
            raise FileNotFoundError(f"Missing modality '{mod}' for {record.id}")
        data = nib.load(str(path)).get_fdata(dtype=np.float32)
        channels.append(_zscore_nonzero(data))

    stacked = np.stack(channels, axis=0)  # (4, H, W, D)

    gt_path = _find_nifti(record.folder, record.id, "seg")
    gt_mask = None
    if gt_path is not None:
        gt_mask = np.rint(nib.load(str(gt_path)).get_fdata(dtype=np.float32)).astype(np.uint8)

    return stacked, gt_mask


def _brain_bbox(stacked: np.ndarray, pad: int = 8) -> tuple[slice, slice, slice]:
    """Compute tight 3D bounding box around non-zero brain voxels to speed up inference."""
    brain = np.any(stacked != 0, axis=0)
    coords = np.argwhere(brain)
    if coords.size == 0:
        return slice(0, stacked.shape[1]), slice(0, stacked.shape[2]), slice(0, stacked.shape[3])

    mins = np.maximum(coords.min(axis=0) - pad, 0)
    maxs = np.minimum(coords.max(axis=0) + pad + 1, np.array(stacked.shape[1:]))
    return (
        slice(int(mins[0]), int(maxs[0])),
        slice(int(mins[1]), int(maxs[1])),
        slice(int(mins[2]), int(maxs[2])),
    )


@lru_cache(maxsize=3)
def run_brainseg_inference(patient_id: str) -> dict[str, np.ndarray | None]:
    """
    Run (or load cached) 3D BrainSegFounder inference for a BraTS patient.

    Returns dict with:
      - probs: float16 array of shape (3, H, W, D) for [TC, WT, ET]
      - gt: optional uint8 array of shape (H, W, D) with BraTS labels {0, 1, 2, 4}
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{patient_id}_probs.npz"

    _, gt_mask = _load_raw_modalities_and_gt(patient_id) if not cache_file.is_file() else (None, None)

    if cache_file.is_file():
        npz = np.load(cache_file)
        probs = npz["probs"].astype(np.float32)
        if gt_mask is None:
            record = get_patient_record(patient_id)
            gt_path = _find_nifti(record.folder, record.id, "seg")
            if gt_path is not None:
                gt_mask = np.rint(nib.load(str(gt_path)).get_fdata(dtype=np.float32)).astype(np.uint8)
        return {"probs": probs, "gt": gt_mask}

    stacked, gt_mask = _load_raw_modalities_and_gt(patient_id)
    sx, sy, sz = _brain_bbox(stacked, pad=8)
    cropped = stacked[:, sx, sy, sz]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model().to(device)
    input_tensor = torch.from_numpy(cropped).unsqueeze(0).to(device)  # (1, 4, h, w, d)

    with torch.inference_mode():
        if device.type == "cuda":
            logits = sliding_window_inference(
                inputs=input_tensor,
                roi_size=(96, 96, 96),
                sw_batch_size=2,
                predictor=model,
                overlap=0.25,
                mode="gaussian",
            )
            probs_crop = torch.sigmoid(logits).squeeze(0).cpu().numpy().astype(np.float32)
        else:
            # On CPU, single-pass 96^3 inference on the tight brain bounding box
            # runs ~10x faster than multi-window sliding inference while preserving 3D context.
            crop_shape = cropped.shape[1:]
            resized_in = torch.nn.functional.interpolate(
                input_tensor,
                size=(96, 96, 96),
                mode="trilinear",
                align_corners=False,
            )
            logits_96 = model(resized_in)
            probs_96 = torch.sigmoid(logits_96)
            probs_resized = torch.nn.functional.interpolate(
                probs_96,
                size=crop_shape,
                mode="trilinear",
                align_corners=False,
            )
            probs_crop = probs_resized.squeeze(0).cpu().numpy().astype(np.float32)

    probs_full = np.zeros((3, stacked.shape[1], stacked.shape[2], stacked.shape[3]), dtype=np.float32)
    probs_full[:, sx, sy, sz] = probs_crop

    np.savez_compressed(cache_file, probs=probs_full.astype(np.float16))
    return {"probs": probs_full, "gt": gt_mask}


def get_gt_region_mask(gt_mask: np.ndarray, region: str) -> np.ndarray:
    """Convert BraTS integer labels {0,1,2,4} to binary mask for wt, tc, or et."""
    if region == "wt":
        return gt_mask > 0
    if region == "tc":
        return (gt_mask == 1) | (gt_mask == 4)
    if region == "et":
        return gt_mask == 4
    raise ValueError(f"Unknown region '{region}'")
