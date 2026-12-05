"""ToothFairy2 / ToothFairy3 BYOD adapter (supports both .mha and .nii.gz, nnU-Net v1/v2 schemas)."""

from __future__ import annotations

import itertools
import json
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

from ian_safety.adapters.nifti import CanonicalVolume, _loads_relaxed_json, load_nifti_ras_zyx

_SUPPORTED_VOL_EXTS = (".nii.gz", ".nii", ".mha", ".mhd")


def _strip_volume_suffix(filename: str) -> str:
    name = Path(filename).name
    low = name.lower()
    for ext in _SUPPORTED_VOL_EXTS:
        if low.endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def toothfairy_case_key(filename: str) -> str:
    """Normalize a ToothFairy image/label filename into a collision-free case key.

    Examples:
        ToothFairy3F_001_0000.nii.gz -> ToothFairy3F_001
        ToothFairy3P_001.nii.gz      -> ToothFairy3P_001
        ToothFairy2F_012_0000.mha    -> ToothFairy2F_012
    """
    stem = _strip_volume_suffix(filename)
    if stem.endswith("_0000"):
        stem = stem[:-5]
    return stem


def toothfairy_cohort_subset(case_key: str) -> str:
    """Extract non-identifying challenge sub-cohort tag (e.g. 'TF3F', 'TF3P', 'TF3S', 'TF2F')."""
    m = re.search(r"toothfairy(\d+)([a-zA-Z]+)", case_key, flags=re.IGNORECASE)
    if not m:
        return "unknown"
    return f"TF{m.group(1)}{m.group(2).upper()}"


def _canonicalize_array_to_ras_zyx(
    arr_xyz: np.ndarray,
    m_ras_3x3: np.ndarray,
) -> Tuple[np.ndarray, Tuple[float, float, float], Tuple[str, str, str]]:
    """Reorient a 3D array (I, J, K) with 3x3 RAS+ linear map to canonical RAS+ (Z, Y, X)."""
    arr = np.asarray(arr_xyz)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {arr.shape}")

    m = np.asarray(m_ras_3x3, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) linear matrix, got {m.shape}")

    col_norms = np.linalg.norm(m, axis=0)
    q = m / np.maximum(col_norms, 1e-12)[None, :]
    u, _, vt = np.linalg.svd(q)
    orth = u @ vt

    # Find bijection from input voxel axis j in {0,1,2} to RAS axis r in {0=R,1=A,2=S}
    best_perm: Tuple[int, int, int] = (0, 1, 2)
    best_score = -1.0
    for perm in itertools.permutations((0, 1, 2)):
        score = sum(abs(float(orth[perm[j], j])) for j in range(3))
        if score > best_score:
            best_score = score
            best_perm = perm

    pos_codes = ("R", "A", "S")
    neg_codes = ("L", "P", "I")
    orig_axcodes: List[str] = []
    flip_axes: List[int] = []
    for j in range(3):
        ras_axis = best_perm[j]
        sign = 1.0 if orth[ras_axis, j] >= 0.0 else -1.0
        orig_axcodes.append(pos_codes[ras_axis] if sign > 0.0 else neg_codes[ras_axis])
        if sign < 0.0:
            flip_axes.append(j)

    if flip_axes:
        arr = np.flip(arr, axis=tuple(flip_axes))

    # inv_perm[r] = input axis corresponding to RAS axis r (0=X/R, 1=Y/A, 2=Z/S)
    inv_perm = (best_perm.index(0), best_perm.index(1), best_perm.index(2))
    arr_ras_xyz = np.transpose(arr, inv_perm)
    spacing_xyz = (
        float(col_norms[inv_perm[0]]),
        float(col_norms[inv_perm[1]]),
        float(col_norms[inv_perm[2]]),
    )

    arr_zyx = np.transpose(arr_ras_xyz, (2, 1, 0)).copy()
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    return arr_zyx, spacing_zyx, (orig_axcodes[0], orig_axcodes[1], orig_axcodes[2])


def load_mha_ras_zyx(path: Path) -> CanonicalVolume:
    """Load an .mha/.mhd MetaImage volume via SimpleITK and canonicalize to RAS+ (Z, Y, X)."""
    import SimpleITK as sitk

    img = sitk.ReadImage(str(path))
    d_lps = np.array(img.GetDirection(), dtype=np.float64).reshape(3, 3)
    sp_xyz = np.array(img.GetSpacing(), dtype=np.float64)
    # ITK physical coordinates are LPS; convert to RAS+ by negating L and P axes
    m_ras = np.diag([-1.0, -1.0, 1.0]) @ d_lps @ np.diag(sp_xyz)

    arr_kji = sitk.GetArrayFromImage(img)
    if arr_kji.ndim == 4 and arr_kji.shape[-1] == 1:
        arr_kji = arr_kji[..., 0]
    if arr_kji.ndim != 3:
        raise ValueError(f"Expected 3D MetaImage volume, got shape {arr_kji.shape} in {Path(path).name}")

    arr_ijk = np.transpose(arr_kji, (2, 1, 0))
    arr_zyx, spacing_zyx, orig_axcodes = _canonicalize_array_to_ras_zyx(arr_ijk, m_ras)
    return CanonicalVolume(
        data_zyx=arr_zyx,
        spacing_zyx_mm=spacing_zyx,
        orig_axcodes=orig_axcodes,
    )


def load_volume_ras_zyx(path: Path) -> CanonicalVolume:
    """Load a NIfTI (.nii/.nii.gz) or MetaImage (.mha/.mhd) volume in canonical RAS+ (Z, Y, X)."""
    p = Path(path)
    low = p.name.lower()
    if low.endswith(".nii.gz") or low.endswith(".nii"):
        return load_nifti_ras_zyx(p)
    if low.endswith(".mha") or low.endswith(".mhd"):
        return load_mha_ras_zyx(p)
    raise ValueError(f"Unsupported CBCT volume format: {p.name}")


def convert_mha_to_nifti(mha_path: Path, out_nii_path: Path) -> Path:
    """Convert an .mha/.mhd volume to .nii.gz via SimpleITK preserving exact physical geometry."""
    import SimpleITK as sitk

    out_p = Path(out_nii_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img = sitk.ReadImage(str(mha_path))
    sitk.WriteImage(img, str(out_p))
    return out_p


def _normalize_label_name(name: str) -> str:
    cleaned = re.sub(r"[_\-]+", " ", str(name).strip().lower())
    return " ".join(cleaned.split())


def parse_toothfairy_label_ids(dataset_json: Dict[str, object]) -> Dict[str, object]:
    """Parse ToothFairy2 / ToothFairy3 dataset.json into mandible, IAN canals, lower teeth, and implants."""
    labels_map = dataset_json.get("labels", {})
    name_to_id: Dict[str, int] = {}
    if isinstance(labels_map, dict):
        for k, v in labels_map.items():
            if isinstance(v, int):
                name_to_id[_normalize_label_name(k)] = int(v)
            elif isinstance(k, str) and k.isdigit() and isinstance(v, str):
                name_to_id[_normalize_label_name(v)] = int(k)

    if not name_to_id:
        return {
            "mandible": 1,
            "r_canal": 4,
            "l_canal": 3,
            "combined_canal": None,
            "lower_teeth": [],
            "implants": [],
        }

    mandible_id: Optional[int] = None
    r_canal_id: Optional[int] = None
    l_canal_id: Optional[int] = None
    combined_canal_id: Optional[int] = None
    lower_teeth: List[int] = []
    implants: List[int] = []

    mandible_exclude = ("canal", "nerve", "tooth", "pulp", "foramen", "incisive", "lingual", "implant")
    canal_exclude = ("incisive", "lingual", "nasopalatine", "mental", "sinus", "foramen", "pulp")
    teeth_exclude = (
        "pulp",
        "root canal",
        "implant",
        "bridge",
        "crown",
        "jawbone",
        "mandible",
        "maxilla",
        "canal",
        "sinus",
        "pharynx",
        "nerve",
        "background",
        "foramen",
    )
    tooth_words = ("incisor", "canine", "premolar", "molar", "wisdom")

    for norm, lid in name_to_id.items():
        if "implant" in norm:
            implants.append(lid)

        if (
            ("lower jawbone" in norm or "mandible" in norm)
            and not any(bad in norm for bad in mandible_exclude)
        ):
            mandible_id = lid

        is_ian_canal = (
            "inferior alveolar canal" in norm
            or "mandibular canal" in norm
            or re.search(r"\b(iac|ian)\b", norm) is not None
        ) and not any(bad in norm for bad in canal_exclude)
        if is_ian_canal:
            if re.search(r"\bright\b", norm) is not None or norm.startswith("r ") or " r " in norm:
                r_canal_id = lid
            elif re.search(r"\bleft\b", norm) is not None or norm.startswith("l ") or " l " in norm:
                l_canal_id = lid
            else:
                combined_canal_id = lid

        if not any(bad in norm for bad in teeth_exclude):
            has_english_lower_tooth = ("lower" in norm) and any(w in norm for w in tooth_words)
            has_fdi_lower_tooth = re.search(r"\b([34][1-8])\b", norm) is not None
            if has_english_lower_tooth or has_fdi_lower_tooth:
                lower_teeth.append(lid)

    return {
        "mandible": mandible_id,
        "r_canal": r_canal_id,
        "l_canal": l_canal_id,
        "combined_canal": combined_canal_id,
        "lower_teeth": sorted(set(lower_teeth)),
        "implants": sorted(set(implants)),
    }


def extract_toothfairy_structures(
    label_zyx: np.ndarray,
    label_ids: Dict[str, object],
) -> Dict[str, np.ndarray]:
    """Split a ToothFairy multi-label 3D mask into boolean masks for canals, mandible, lower teeth, and implants."""
    arr = np.asarray(label_zyx)
    mandible_id = label_ids.get("mandible")
    r_id = label_ids.get("r_canal")
    l_id = label_ids.get("l_canal")
    comb_id = label_ids.get("combined_canal")
    lower_tooth_ids = list(label_ids.get("lower_teeth") or [])
    implant_ids = list(label_ids.get("implants") or [])

    if r_id is not None or l_id is not None:
        gt_right = (arr == int(r_id)) if r_id is not None else np.zeros(arr.shape, dtype=bool)
        gt_left = (arr == int(l_id)) if l_id is not None else np.zeros(arr.shape, dtype=bool)
    elif comb_id is not None:
        comb = arr == int(comb_id)
        if np.any(comb):
            # Canonical RAS+: X increases L -> R; split by foreground X-centroid
            mid_x = float(np.mean(np.where(comb)[2]))
            x_grid = np.arange(arr.shape[2], dtype=np.float64)[None, None, :]
            gt_right = comb & (x_grid >= mid_x)
            gt_left = comb & (x_grid < mid_x)
        else:
            gt_right = np.zeros(arr.shape, dtype=bool)
            gt_left = np.zeros(arr.shape, dtype=bool)
    else:
        gt_right = np.zeros(arr.shape, dtype=bool)
        gt_left = np.zeros(arr.shape, dtype=bool)

    mandible = (arr == int(mandible_id)) if mandible_id is not None else np.zeros(arr.shape, dtype=bool)
    lower_teeth = np.isin(arr, lower_tooth_ids) if lower_tooth_ids else np.zeros(arr.shape, dtype=bool)
    implants = np.isin(arr, implant_ids) if implant_ids else np.zeros(arr.shape, dtype=bool)

    return {
        "gt_right": gt_right,
        "gt_left": gt_left,
        "mandible": mandible,
        "lower_teeth": lower_teeth,
        "implants": implants,
    }


def _is_valid_vol_member(path_str: str, folder_tokens: Tuple[str, ...]) -> bool:
    norm = "/" + path_str.replace("\\", "/").lower().lstrip("/")
    name = Path(path_str).name
    if "/__macosx/" in norm or name.startswith("._"):
        return False
    if not any(norm.endswith(ext) for ext in _SUPPORTED_VOL_EXTS):
        return False
    return any(seg in norm for seg in folder_tokens)


def is_toothfairy_label_member(path_str: str) -> bool:
    return _is_valid_vol_member(path_str, ("/labelstr/", "/labelsts/", "/labels/", "/label/"))


def is_toothfairy_image_member(path_str: str) -> bool:
    return _is_valid_vol_member(path_str, ("/imagestr/", "/imagests/", "/images/", "/image/"))


def inspect_toothfairy_archive(toothfairy_path: Path) -> Dict[str, object]:
    """Inspect a ToothFairy .zip or extracted folder without decompressing any 3D volumes."""
    p = Path(toothfairy_path)
    img_members: List[str] = []
    lbl_members: List[str] = []
    dataset_json_path: Optional[str] = None
    raw_json: Dict[str, object] = {}

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            names = zf.namelist()
            for n in sorted(names):
                low = n.lower()
                if "__macosx" in low or Path(n).name.startswith("._"):
                    continue
                if low.endswith("dataset.json") and dataset_json_path is None:
                    dataset_json_path = n
                    raw_json = _loads_relaxed_json(zf.read(n).decode("utf-8"))
                elif is_toothfairy_image_member(n):
                    img_members.append(n)
                elif is_toothfairy_label_member(n):
                    lbl_members.append(n)
    else:
        json_cands = sorted(
            c for c in p.rglob("dataset.json") if "__macosx" not in str(c).lower() and not c.name.startswith("._")
        )
        if json_cands:
            dataset_json_path = str(json_cands[0])
            raw_json = _loads_relaxed_json(json_cands[0].read_text(encoding="utf-8"))
        for f in sorted(p.rglob("*")):
            if not f.is_file():
                continue
            s = str(f)
            if is_toothfairy_image_member(s):
                img_members.append(s)
            elif is_toothfairy_label_member(s):
                lbl_members.append(s)

    label_ids = parse_toothfairy_label_ids(raw_json)
    sample_names = lbl_members or img_members
    first_low = sample_names[0].lower() if sample_names else ""
    if first_low.endswith(".nii.gz"):
        vol_fmt = "nii.gz"
    elif first_low.endswith(".nii"):
        vol_fmt = "nii"
    elif first_low.endswith(".mha"):
        vol_fmt = "mha"
    elif first_low.endswith(".mhd"):
        vol_fmt = "mhd"
    else:
        vol_fmt = "unknown"

    subset_counts: Dict[str, int] = {}
    for m in lbl_members:
        sub = toothfairy_cohort_subset(toothfairy_case_key(m))
        subset_counts[sub] = subset_counts.get(sub, 0) + 1

    img_keys = {toothfairy_case_key(m) for m in img_members}
    lbl_keys = {toothfairy_case_key(m) for m in lbl_members}

    return {
        "format": vol_fmt,
        "dataset_json_path": dataset_json_path,
        "label_ids": label_ids,
        "n_images": len(img_members),
        "n_labels": len(lbl_members),
        "n_matched_pairs": len(img_keys & lbl_keys),
        "subset_counts": subset_counts,
        "image_members": img_members,
        "label_members": lbl_members,
    }


def iter_toothfairy_gt_labels(
    toothfairy_path: Path,
    *,
    only_keys: Optional[Set[str]] = None,
    max_scans: Optional[int] = None,
) -> Iterator[Tuple[str, CanonicalVolume, Dict[str, object]]]:
    """Lazily stream GT label volumes (canonical RAS+ ZYX) one scan at a time from a ToothFairy archive or folder."""
    p = Path(toothfairy_path)
    info = inspect_toothfairy_archive(p)
    label_ids = info["label_ids"]
    lbl_members: List[str] = list(info["label_members"])  # type: ignore[arg-type]

    if only_keys is not None:
        lbl_members = [m for m in lbl_members if toothfairy_case_key(m) in only_keys]
    if max_scans is not None:
        lbl_members = lbl_members[: int(max_scans)]

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf, tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for member in lbl_members:
                fname = Path(member).name
                case_key = toothfairy_case_key(fname)
                out_p = tmp / fname
                out_p.write_bytes(zf.read(member))
                try:
                    vol = load_volume_ras_zyx(out_p)
                finally:
                    out_p.unlink(missing_ok=True)
                yield case_key, vol, label_ids  # type: ignore[misc]
        return

    for member in lbl_members:
        fp = Path(member)
        yield toothfairy_case_key(fp.name), load_volume_ras_zyx(fp), label_ids  # type: ignore[misc]


def _index_pred_dir(pred_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for f in sorted(Path(pred_dir).iterdir()):
        if not f.is_file() or f.name.startswith("._"):
            continue
        low = f.name.lower()
        if any(low.endswith(ext) for ext in _SUPPORTED_VOL_EXTS):
            index[toothfairy_case_key(f.name)] = f
    return index


def resolve_toothfairy_scan_tags(
    toothfairy_path: Path,
    pred_dir: Path,
    *,
    max_scans: Optional[int] = None,
) -> Dict[str, str]:
    """Deterministically map anonymized scan_tag ('case_001', ...) to ToothFairy case_key in memory."""
    pred_index = _index_pred_dir(pred_dir)
    info = inspect_toothfairy_archive(Path(toothfairy_path))
    lbl_members: List[str] = list(info["label_members"])  # type: ignore[arg-type]
    matched_members = [m for m in lbl_members if toothfairy_case_key(m) in pred_index]
    if max_scans is not None:
        matched_members = matched_members[: int(max_scans)]
    return {
        f"case_{idx:03d}": toothfairy_case_key(m)
        for idx, m in enumerate(matched_members, start=1)
    }


def load_toothfairy_case_triplet(
    toothfairy_path: Path,
    pred_dir: Path,
    case_key: str,
) -> Tuple[CanonicalVolume, CanonicalVolume, CanonicalVolume, Dict[str, object]]:
    """Load (image_vol, gt_label_vol, pred_label_vol, label_ids) in canonical RAS+ ZYX for a single case_key."""
    p = Path(toothfairy_path)
    pred_index = _index_pred_dir(pred_dir)
    if case_key not in pred_index:
        raise KeyError(f"Prediction file for case_key '{case_key}' not found in {pred_dir}")

    info = inspect_toothfairy_archive(p)
    label_ids: Dict[str, object] = dict(info["label_ids"])  # type: ignore[arg-type]
    img_by_key = {toothfairy_case_key(m): m for m in info["image_members"]}  # type: ignore[attr-defined]
    lbl_by_key = {toothfairy_case_key(m): m for m in info["label_members"]}  # type: ignore[attr-defined]
    if case_key not in img_by_key or case_key not in lbl_by_key:
        raise KeyError(f"Image or label member for case_key '{case_key}' not found in {p}")

    img_member = img_by_key[case_key]
    lbl_member = lbl_by_key[case_key]
    pred_vol = load_volume_ras_zyx(pred_index[case_key])

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf, tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_p = tmp / f"img_{Path(img_member).name}"
            lbl_p = tmp / f"lbl_{Path(lbl_member).name}"
            try:
                img_p.write_bytes(zf.read(img_member))
                lbl_p.write_bytes(zf.read(lbl_member))
                img_vol = load_volume_ras_zyx(img_p)
                gt_vol = load_volume_ras_zyx(lbl_p)
            finally:
                img_p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
        return img_vol, gt_vol, pred_vol, label_ids

    img_vol = load_volume_ras_zyx(Path(img_member))
    gt_vol = load_volume_ras_zyx(Path(lbl_member))
    return img_vol, gt_vol, pred_vol, label_ids
