"""BraTS 2020 dataset discovery, volume caching, and 2D slice rendering."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
from PIL import Image

PlaneType = Literal["axial", "coronal", "sagittal"]
MODALITIES = ("flair", "t1ce", "t1", "t2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

DATASET_DIRS = (
    ("Training", DATA_ROOT / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"),
    ("Validation", DATA_ROOT / "BraTS2020_ValidationData" / "MICCAI_BraTS2020_ValidationData"),
)


@dataclass(frozen=True)
class PatientRecord:
    """Metadata for a discovered BraTS 2020 subject."""

    id: str
    split: str
    folder: Path
    has_gt: bool


@dataclass
class PatientVolumes:
    """Cached normalized uint8 MRI volumes and spatial metadata for one patient."""

    record: PatientRecord
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    volumes: dict[str, np.ndarray]


def _find_nifti(folder: Path, patient_id: str, suffix: str) -> Path | None:
    """Return the NIfTI path (.nii or .nii.gz) for a patient modality or seg mask."""
    for ext in (".nii.gz", ".nii"):
        candidate = folder / f"{patient_id}_{suffix}{ext}"
        if candidate.is_file():
            return candidate
    return None


def list_patients() -> list[PatientRecord]:
    """Discover all BraTS 2020 Training and Validation subjects on disk."""
    patients: list[PatientRecord] = []
    for split_name, base_dir in DATASET_DIRS:
        if not base_dir.is_dir():
            continue
        for entry in sorted(base_dir.iterdir()):
            if not entry.is_dir():
                continue
            # Require at least FLAIR to consider it a valid subject folder.
            if _find_nifti(entry, entry.name, "flair") is None:
                continue
            has_gt = _find_nifti(entry, entry.name, "seg") is not None
            patients.append(
                PatientRecord(
                    id=entry.name,
                    split=split_name,
                    folder=entry,
                    has_gt=has_gt,
                )
            )
    return patients


def get_patient_record(patient_id: str) -> PatientRecord:
    """Look up a single patient record by ID or raise KeyError."""
    for record in list_patients():
        if record.id == patient_id:
            return record
    raise KeyError(f"Patient '{patient_id}' not found in BraTS2020 data directory.")


def _normalize_to_uint8(volume: np.ndarray) -> np.ndarray:
    """Normalize a 3D MRI volume to uint8 [0, 255] using robust brain-voxel percentiles."""
    out = np.zeros(volume.shape, dtype=np.uint8)
    nonzero_mask = volume > 0
    if not np.any(nonzero_mask):
        return out

    brain_vals = volume[nonzero_mask]
    lo = float(np.percentile(brain_vals, 0.5))
    hi = float(np.percentile(brain_vals, 99.5))
    if hi <= lo:
        hi = float(brain_vals.max())
        lo = float(brain_vals.min())
    if hi <= lo:
        return out

    clipped = np.clip((volume.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    clipped[~nonzero_mask] = 0.0
    return (clipped * 255.0).astype(np.uint8)


@lru_cache(maxsize=4)
def load_patient_volumes(patient_id: str) -> PatientVolumes:
    """Load and cache all four MRI modalities for a patient."""
    record = get_patient_record(patient_id)
    volumes: dict[str, np.ndarray] = {}
    shape: tuple[int, int, int] = (240, 240, 155)
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)

    for idx, mod in enumerate(MODALITIES):
        nii_path = _find_nifti(record.folder, record.id, mod)
        if nii_path is None:
            raise FileNotFoundError(f"Missing modality '{mod}' for {record.id}")
        img = nib.load(str(nii_path))
        data = img.get_fdata(dtype=np.float32)
        if idx == 0:
            shape = (int(data.shape[0]), int(data.shape[1]), int(data.shape[2]))
            zooms = img.header.get_zooms()[:3]
            spacing = tuple(round(float(z), 3) for z in zooms)
        volumes[mod] = _normalize_to_uint8(data)

    return PatientVolumes(
        record=record,
        shape=shape,
        spacing=spacing,
        volumes=volumes,
    )


def _extract_oriented_slice(volume: np.ndarray, plane: PlaneType, index: int) -> np.ndarray:
    """Extract a 2D slice oriented for radiological display (origin top-left)."""
    if plane == "axial":
        slc = volume[:, :, index]
        return np.rot90(slc, k=1)
    if plane == "coronal":
        slc = volume[:, index, :]
        return np.rot90(slc, k=1)
    # sagittal
    slc = volume[index, :, :]
    return np.rot90(slc, k=1)


def _encode_png_base64(slice_uint8: np.ndarray) -> str:
    """Encode a 2D uint8 array as a base64 PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(slice_uint8, mode="L").save(buf, format="PNG", compress_level=1)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def get_plane_bounds(shape: tuple[int, int, int]) -> dict[str, int]:
    """Return max valid slice index (inclusive) for each anatomical plane."""
    return {
        "axial": shape[2] - 1,
        "coronal": shape[1] - 1,
        "sagittal": shape[0] - 1,
    }


def get_patient_slices(patient_id: str, plane: PlaneType, index: int) -> dict:
    """Return base64 PNG slices for all 4 MRI modalities at (plane, index)."""
    pv = load_patient_volumes(patient_id)
    bounds = get_plane_bounds(pv.shape)
    max_index = bounds[plane]
    clamped_idx = max(0, min(index, max_index))

    slices_b64: dict[str, str] = {}
    stats: dict[str, dict[str, float]] = {}
    slice_h, slice_w = 0, 0

    for mod in MODALITIES:
        slc = _extract_oriented_slice(pv.volumes[mod], plane, clamped_idx)
        slice_h, slice_w = int(slc.shape[0]), int(slc.shape[1])
        slices_b64[mod] = _encode_png_base64(slc)
        nz = slc[slc > 0]
        stats[mod] = {
            "mean": round(float(nz.mean()), 1) if nz.size else 0.0,
            "max": int(slc.max()),
            "brain_pct": round(float(nz.size) / float(slc.size) * 100.0, 1),
        }

    return {
        "patient_id": pv.record.id,
        "split": pv.record.split,
        "has_gt": pv.record.has_gt,
        "plane": plane,
        "index": clamped_idx,
        "max_index": max_index,
        "width": slice_w,
        "height": slice_h,
        "spacing": pv.spacing,
        "slices": slices_b64,
        "stats": stats,
    }
