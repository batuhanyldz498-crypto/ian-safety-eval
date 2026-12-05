"""BYOD NIfTI and public CBCT dataset adapters (DentVoxel, ToothFairy2/3, clinical RAS+)."""

from ian_safety.adapters.nifti import (
    CanonicalVolume,
    extract_dentvoxel_structures,
    extract_pred_canal_mask,
    iter_dentvoxel_gt_labels,
    load_nifti_ras_zyx,
    parse_dentvoxel_label_ids,
    scan_numeric_key,
)
from ian_safety.adapters.toothfairy import (
    convert_mha_to_nifti,
    extract_toothfairy_structures,
    inspect_toothfairy_archive,
    iter_toothfairy_gt_labels,
    load_mha_ras_zyx,
    load_toothfairy_case_triplet,
    load_volume_ras_zyx,
    parse_toothfairy_label_ids,
    resolve_toothfairy_scan_tags,
    toothfairy_case_key,
    toothfairy_cohort_subset,
)

__all__ = [
    "CanonicalVolume",
    "convert_mha_to_nifti",
    "extract_dentvoxel_structures",
    "extract_pred_canal_mask",
    "extract_toothfairy_structures",
    "inspect_toothfairy_archive",
    "iter_dentvoxel_gt_labels",
    "iter_toothfairy_gt_labels",
    "load_mha_ras_zyx",
    "load_nifti_ras_zyx",
    "load_toothfairy_case_triplet",
    "load_volume_ras_zyx",
    "parse_dentvoxel_label_ids",
    "parse_toothfairy_label_ids",
    "resolve_toothfairy_scan_tags",
    "scan_numeric_key",
    "toothfairy_case_key",
    "toothfairy_cohort_subset",
]
