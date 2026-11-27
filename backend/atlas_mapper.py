"""Harvard-Oxford Cortical (Lateralized) & Subcortical atlas alignment and overlap."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
from nibabel.orientations import axcodes2ornt, ornt_transform
from scipy.ndimage import zoom

from backend.brats_loader import PROJECT_ROOT, _find_nifti, get_patient_record, load_patient_volumes

AtlasType = Literal["all", "cortical", "subcortical"]

ATLAS_ROOT = PROJECT_ROOT / "nilearn_data" / "fsl" / "data" / "atlases"
CORT_XML = ATLAS_ROOT / "HarvardOxford-Cortical-Lateralized.xml"
CORT_NII = ATLAS_ROOT / "HarvardOxford" / "HarvardOxford-cortl-maxprob-thr25-1mm.nii.gz"
SUB_XML = ATLAS_ROOT / "HarvardOxford-Subcortical.xml"
SUB_NII = ATLAS_ROOT / "HarvardOxford" / "HarvardOxford-sub-maxprob-thr25-1mm.nii.gz"

# Generic tissue classes in subcortical XML that we override with finer cortical labels when available.
GENERIC_SUBCORTICAL_IDS = {1, 2, 3, 12, 13, 14}  # Cerebral WM, Cerebral Cortex, Lateral Ventricle


def ensure_atlases_available() -> bool:
    """Verify Harvard-Oxford atlases exist locally; download via nilearn if missing."""
    required = (CORT_XML, CORT_NII, SUB_XML, SUB_NII)
    if all(p.is_file() for p in required):
        return True

    print("[Startup] Harvard-Oxford atlases missing. Downloading via nilearn into nilearn_data/...")
    try:
        from nilearn import datasets

        data_dir = str(PROJECT_ROOT / "nilearn_data")
        datasets.fetch_atlas_harvard_oxford("cortl-maxprob-thr25-1mm", data_dir=data_dir)
        datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=data_dir)
        return all(p.is_file() for p in required)
    except Exception as exc:
        print(f"[Startup][WARNING] Failed to download Harvard-Oxford atlases: {exc}")
        return False


def _parse_atlas_xml(xml_path: Path, index_offset: int = 0) -> dict[int, str]:
    """Parse FSL atlas XML into {label_id: region_name}."""
    labels: dict[int, str] = {}
    if not xml_path.is_file():
        return labels
    tree = ET.parse(xml_path)
    for elem in tree.findall(".//label"):
        idx = int(elem.attrib["index"]) + 1 + index_offset
        name = (elem.text or "").strip()
        if name:
            labels[idx] = name
    return labels


def _load_nii_in_target_ornt(nii_path: Path, target_axcodes: tuple[str, str, str]) -> np.ndarray:
    """Load a 3D label NIfTI and reorient it to match target_axcodes (e.g. BraTS LPS)."""
    img = nib.load(str(nii_path))
    src_ornt = nib.io_orientation(img.affine)
    dst_ornt = axcodes2ornt(target_axcodes)
    transform = ornt_transform(src_ornt, dst_ornt)
    data = np.rint(img.get_fdata(dtype=np.float32)).astype(np.int32)
    return nib.apply_orientation(data, transform)


@lru_cache(maxsize=3)
def _load_mni_atlas(
    atlas_type: AtlasType = "all",
    target_axcodes: tuple[str, str, str] = ("L", "P", "S"),
) -> tuple[np.ndarray, dict[int, str]]:
    """
    Load 1mm Harvard-Oxford atlas reoriented to target_axcodes ('cortical', 'subcortical', or 'all').
    Returns (label_volume, id_to_name).
    """
    if atlas_type == "cortical":
        cort_data = _load_nii_in_target_ornt(CORT_NII, target_axcodes)
        cort_labels = _parse_atlas_xml(CORT_XML, index_offset=0)
        return cort_data, cort_labels

    sub_offset = 1000
    sub_data = _load_nii_in_target_ornt(SUB_NII, target_axcodes)
    sub_labels = _parse_atlas_xml(SUB_XML, index_offset=sub_offset)

    if atlas_type == "subcortical":
        remapped = np.where(sub_data > 0, sub_data + sub_offset, 0).astype(np.int32)
        return remapped, sub_labels

    # Combined 'all': cortical lateralized + specific deep subcortical nuclei
    cort_data = _load_nii_in_target_ornt(CORT_NII, target_axcodes)
    cort_labels = _parse_atlas_xml(CORT_XML, index_offset=0)

    combined = cort_data.copy()
    for raw_id in sub_labels:
        orig_id = raw_id - sub_offset
        if orig_id in GENERIC_SUBCORTICAL_IDS:
            continue
        combined[sub_data == orig_id] = raw_id

    all_labels = {**cort_labels, **sub_labels}
    return combined, all_labels


def _bbox_of_nonzero(vol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_coords, max_coords_exclusive) of non-zero voxels."""
    coords = np.argwhere(vol > 0)
    if coords.size == 0:
        return np.zeros(3, dtype=int), np.array(vol.shape, dtype=int)
    return coords.min(axis=0), coords.max(axis=0) + 1


@lru_cache(maxsize=6)
def get_aligned_atlas_for_patient(
    patient_id: str,
    atlas_type: AtlasType = "all",
) -> tuple[np.ndarray, dict[int, str]]:
    """
    Align the MNI152 Harvard-Oxford atlas to the BraTS subject's brain bounding box
    using nearest-neighbor resampling to preserve discrete anatomical region IDs.
    """
    pv = load_patient_volumes(patient_id)
    record = get_patient_record(patient_id)
    flair_path = _find_nifti(record.folder, record.id, "flair")
    target_axcodes = nib.aff2axcodes(nib.load(str(flair_path)).affine) if flair_path else ("L", "P", "S")
    flair = pv.volumes["flair"]
    mni_atlas, labels = _load_mni_atlas(atlas_type, target_axcodes=target_axcodes)

    p_min, p_max = _bbox_of_nonzero(flair)
    a_min, a_max = _bbox_of_nonzero(mni_atlas)

    atlas_crop = mni_atlas[a_min[0] : a_max[0], a_min[1] : a_max[1], a_min[2] : a_max[2]]
    target_shape = p_max - p_min
    zoom_factors = target_shape.astype(np.float64) / np.array(atlas_crop.shape, dtype=np.float64)

    aligned_crop = zoom(atlas_crop, zoom=zoom_factors, order=0, mode="nearest")
    aligned_full = np.zeros(pv.shape, dtype=np.int32)
    aligned_full[p_min[0] : p_max[0], p_min[1] : p_max[1], p_min[2] : p_max[2]] = aligned_crop

    # Mask out non-brain background voxels
    aligned_full[flair == 0] = 0
    return aligned_full, labels


def summarize_atlas_overlap(
    atlas_2d: np.ndarray,
    labels: dict[int, str],
    tumor_mask_2d: np.ndarray,
    uncertainty_2d: np.ndarray,
    top_k: int = 8,
) -> list[dict]:
    """
    Rank anatomical brain regions overlapping the tumor and its uncertain boundary zone.
    """
    unc_mask = uncertainty_2d >= 0.25
    active = (tumor_mask_2d | unc_mask) & (atlas_2d > 0)
    if not np.any(active):
        return []

    region_ids = np.unique(atlas_2d[active])
    rows: list[dict] = []
    for rid in region_ids:
        rid_int = int(rid)
        if rid_int <= 0:
            continue
        reg_mask = atlas_2d == rid_int
        reg_total = int(np.sum(reg_mask))
        tumor_px = int(np.sum(reg_mask & tumor_mask_2d))
        unc_px = int(np.sum(reg_mask & unc_mask))
        mean_unc = float(uncertainty_2d[reg_mask & (tumor_mask_2d | unc_mask)].mean())
        rows.append(
            {
                "id": rid_int,
                "region": labels.get(rid_int, f"Region {rid_int}"),
                "tumor_voxels": tumor_px,
                "uncertain_voxels": unc_px,
                "region_pct": round(tumor_px / max(reg_total, 1) * 100.0, 1),
                "mean_uncertainty": round(mean_unc, 3),
            }
        )

    rows.sort(key=lambda r: (r["uncertain_voxels"], r["tumor_voxels"]), reverse=True)
    return rows[:top_k]
