"""Canonical RAS+ NIfTI loader and DentVoxel / ToothFairy BYOD label extraction."""

from __future__ import annotations

import json
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

# Default DentVoxel v2.0 38-structure schema (also auto-verified from dataset_DentVoxel.json when present)
DENTVOXEL_DEFAULT_MANDIBLE_ID = 2
DENTVOXEL_DEFAULT_LOWER_TOOTH_IDS = tuple(range(19, 35))  # FDI 31..48 (lower arch)
DENTVOXEL_DEFAULT_ALL_TOOTH_IDS = tuple(range(3, 35))
DENTVOXEL_DEFAULT_R_CANAL_ID = 35
DENTVOXEL_DEFAULT_L_CANAL_ID = 36


@dataclass(frozen=True)
class CanonicalVolume:
    """3D label volume in canonical RAS+ orientation returned as (Z/I->S, Y/P->A, X/L->R) with spacing_mm."""

    data_zyx: np.ndarray                  # (Z, Y, X) integer or float array
    spacing_zyx_mm: Tuple[float, float, float]  # (dz, dy, dx) in physical mm
    orig_axcodes: Tuple[str, str, str]


def load_nifti_ras_zyx(path: Path) -> CanonicalVolume:
    """Load a NIfTI file, canonicalize to RAS+, and return (Z, Y, X) array with physical spacing in mm."""
    import nibabel as nib

    img = nib.load(str(path))
    orig_axcodes = nib.aff2axcodes(img.affine)
    canon = nib.as_closest_canonical(img)
    arr_xyz = np.asanyarray(canon.dataobj)
    if arr_xyz.ndim == 4 and arr_xyz.shape[-1] == 1:
        arr_xyz = arr_xyz[..., 0]
    if arr_xyz.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume, got shape {arr_xyz.shape} in {path.name}")

    # nibabel canonical RAS+ is (X/L->R, Y/P->A, Z/I->S); transpose to (Z, Y, X)
    zooms_xyz = tuple(float(z) for z in canon.header.get_zooms()[:3])
    arr_zyx = np.transpose(arr_xyz, (2, 1, 0)).copy()
    spacing_zyx = (zooms_xyz[2], zooms_xyz[1], zooms_xyz[0])
    return CanonicalVolume(
        data_zyx=arr_zyx,
        spacing_zyx_mm=spacing_zyx,
        orig_axcodes=tuple(str(c) for c in orig_axcodes),
    )


def parse_dentvoxel_label_ids(dataset_json: Dict[str, object]) -> Dict[str, object]:
    """Extract mandible, lower-tooth, and bilateral mandibular canal IDs from dataset_DentVoxel.json."""
    labels_map = dataset_json.get("labels", {})
    if not isinstance(labels_map, dict):
        return {
            "mandible": DENTVOXEL_DEFAULT_MANDIBLE_ID,
            "r_canal": DENTVOXEL_DEFAULT_R_CANAL_ID,
            "l_canal": DENTVOXEL_DEFAULT_L_CANAL_ID,
            "lower_teeth": list(DENTVOXEL_DEFAULT_LOWER_TOOTH_IDS),
        }

    # Support either {"name": id} (nnU-Net v2) or {"id": "name"} (nnU-Net v1)
    name_to_id: Dict[str, int] = {}
    for k, v in labels_map.items():
        if isinstance(v, int):
            name_to_id[str(k).lower()] = int(v)
        elif isinstance(k, str) and k.isdigit() and isinstance(v, str):
            name_to_id[v.lower()] = int(k)

    mandible_id = DENTVOXEL_DEFAULT_MANDIBLE_ID
    r_canal_id = DENTVOXEL_DEFAULT_R_CANAL_ID
    l_canal_id = DENTVOXEL_DEFAULT_L_CANAL_ID
    lower_teeth: List[int] = []

    for name, lid in name_to_id.items():
        if "mandible" in name or name == "lower_jawbone":
            mandible_id = lid
        elif ("canal" in name or "iac" in name or "nerve" in name) and (
            name.startswith("r_") or "_r_" in name or "right" in name or name.startswith("r ")
        ):
            r_canal_id = lid
        elif ("canal" in name or "iac" in name or "nerve" in name) and (
            name.startswith("l_") or "_l_" in name or "left" in name or name.startswith("l ")
        ):
            l_canal_id = lid
        elif "tooth_" in name:
            # Lower arch FDI permanent teeth: 31-38, 41-48
            digits = "".join(ch for ch in name if ch.isdigit())
            if len(digits) == 2 and digits[0] in ("3", "4"):
                lower_teeth.append(lid)

    if not lower_teeth:
        lower_teeth = list(DENTVOXEL_DEFAULT_LOWER_TOOTH_IDS)

    return {
        "mandible": mandible_id,
        "r_canal": r_canal_id,
        "l_canal": l_canal_id,
        "lower_teeth": sorted(set(lower_teeth)),
    }


def extract_dentvoxel_structures(
    label_zyx: np.ndarray,
    label_ids: Optional[Dict[str, object]] = None,
) -> Dict[str, np.ndarray]:
    """Split a DentVoxel multi-label 3D mask into boolean masks for canals, mandible, and lower teeth."""
    ids = label_ids or {
        "mandible": DENTVOXEL_DEFAULT_MANDIBLE_ID,
        "r_canal": DENTVOXEL_DEFAULT_R_CANAL_ID,
        "l_canal": DENTVOXEL_DEFAULT_L_CANAL_ID,
        "lower_teeth": list(DENTVOXEL_DEFAULT_LOWER_TOOTH_IDS),
    }
    arr = np.asarray(label_zyx)
    return {
        "gt_right": arr == int(ids["r_canal"]),
        "gt_left": arr == int(ids["l_canal"]),
        "mandible": arr == int(ids["mandible"]),
        "lower_teeth": np.isin(arr, list(ids["lower_teeth"])),
    }


def _loads_relaxed_json(text: str) -> Dict[str, object]:
    """Parse JSON tolerating trailing commas (e.g. Figshare dataset_DentVoxel.json)."""
    cleaned = re.sub(r",(\s*[}\]])", r"\1", text)
    return json.loads(cleaned)


def scan_numeric_key(filename: str) -> str:
    """Extract canonical numeric scan key (e.g. 'img0001.nii.gz' and 'label0001.nii.gz' -> '0001')."""
    name = Path(filename).name
    stem = name[:-7] if name.lower().endswith(".nii.gz") else (name[:-4] if name.lower().endswith(".nii") else Path(name).stem)
    if stem.endswith("_0000"):
        stem = stem[:-5]
    m = re.search(r"(\d+)", stem)
    return m.group(1) if m else stem


def iter_dentvoxel_gt_labels(
    dentvoxel_path: Path,
    *,
    only_keys: Optional[Set[str]] = None,
    max_scans: Optional[int] = None,
) -> List[Tuple[str, CanonicalVolume, Dict[str, object]]]:
    """Load GT label volumes (canonical RAS+ ZYX) from a DentVoxel zip archive or extracted folder."""
    dentvoxel_path = Path(dentvoxel_path)
    results: List[Tuple[str, CanonicalVolume, Dict[str, object]]] = []

    def _is_label_member(path_str: str) -> bool:
        norm = "/" + path_str.replace("\\", "/").lower().lstrip("/")
        if "/__macosx/" in norm or Path(path_str).name.startswith("._"):
            return False
        if not (norm.endswith(".nii.gz") or norm.endswith(".nii")):
            return False
        return any(seg in norm for seg in ("/label/", "/labels/", "/labelstr/"))

    if dentvoxel_path.is_file() and dentvoxel_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(dentvoxel_path, "r") as zf:
            names = zf.namelist()
            label_ids = parse_dentvoxel_label_ids({})
            for n in names:
                if n.lower().endswith("dataset_dentvoxel.json") and "__macosx" not in n.lower():
                    label_ids = parse_dentvoxel_label_ids(_loads_relaxed_json(zf.read(n).decode("utf-8")))
                    break
            lbl_members = sorted(n for n in names if _is_label_member(n))
            if only_keys is not None:
                lbl_members = [n for n in lbl_members if scan_numeric_key(n) in only_keys]
            if max_scans is not None:
                lbl_members = lbl_members[: int(max_scans)]
            with tempfile.TemporaryDirectory() as tmpdir:
                for member in lbl_members:
                    fname = Path(member).name
                    stem = fname[:-7] if fname.lower().endswith(".nii.gz") else fname[:-4]
                    out_p = Path(tmpdir) / fname
                    out_p.write_bytes(zf.read(member))
                    vol = load_nifti_ras_zyx(out_p)
                    results.append((stem, vol, label_ids))
        return results

    # Extracted directory
    json_candidates = [p for p in dentvoxel_path.rglob("dataset_DentVoxel.json") if "__macosx" not in str(p).lower()]
    label_ids = (
        parse_dentvoxel_label_ids(_loads_relaxed_json(json_candidates[0].read_text(encoding="utf-8")))
        if json_candidates
        else parse_dentvoxel_label_ids({})
    )
    lbl_files = sorted(p for p in dentvoxel_path.rglob("*.nii*") if _is_label_member(str(p)))
    if only_keys is not None:
        lbl_files = [p for p in lbl_files if scan_numeric_key(p.name) in only_keys]
    if max_scans is not None:
        lbl_files = lbl_files[: int(max_scans)]
    for p in lbl_files:
        stem = p.name[:-7] if p.name.lower().endswith(".nii.gz") else p.name[:-4]
        results.append((stem, load_nifti_ras_zyx(p), label_ids))
    return results


def extract_pred_canal_mask(pred_zyx: np.ndarray, canal_labels: Iterable[int] = (5,)) -> np.ndarray:
    """Extract boolean predicted mandibular canal mask (default label 5 = DentalSegmentator v100)."""
    return np.isin(np.asarray(pred_zyx), [int(x) for x in canal_labels])
