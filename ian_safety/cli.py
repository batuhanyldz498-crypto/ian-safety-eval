"""Command-line interface for `ian-safety-eval`."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ian_safety.adapters.nifti import (
    extract_dentvoxel_structures,
    extract_pred_canal_mask,
    iter_dentvoxel_gt_labels,
    load_nifti_ras_zyx,
    scan_numeric_key,
)
from ian_safety.adapters.toothfairy import (
    extract_toothfairy_structures,
    iter_toothfairy_gt_labels,
    load_volume_ras_zyx,
    toothfairy_case_key,
    toothfairy_cohort_subset,
)
from ian_safety.metrics import (
    evaluate_scan_bilateral,
    evaluate_single_canal,
    plot_global_vs_local_safety_svg,
    split_bilateral_prediction,
)


def _build_prediction_index(pred_dir: Path) -> Dict[str, Path]:
    """Index predicted NIfTI files by canonical numeric scan key (e.g. img0001.nii.gz -> '0001')."""
    index: Dict[str, Path] = {}
    for p in sorted(pred_dir.glob("*.nii*")):
        if p.name.startswith("._"):
            continue
        index[scan_numeric_key(p.name)] = p
    return index


def _build_case_prediction_index(pred_dir: Path) -> Dict[str, Path]:
    """Index predicted NIfTI or MetaImage files by normalized ToothFairy case key."""
    index: Dict[str, Path] = {}
    supported = (".nii.gz", ".nii", ".mha", ".mhd")
    for p in sorted(pred_dir.iterdir()):
        if not p.is_file() or p.name.startswith("._"):
            continue
        low = p.name.lower()
        if any(low.endswith(ext) for ext in supported):
            index[toothfairy_case_key(p.name)] = p
    return index


def summarize_cohort(side_rows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Compute privacy-safe aggregate cohort statistics (mean, SD, min, P10, median, P90, worst) across canals."""
    df = pd.DataFrame(side_rows)
    metric_cols = [
        "dice_3d_pct",
        "cldice_3d_pct",
        "hd95_3d_mm",
        "mean_surface_dist_mm",
        "full_dropout_pct",
        "full_max_contiguous_dropout_mm",
        "full_signed_sup_mean_mm",
        "full_signed_inf_mean_mm",
        "full_canal_height_bias_mean_mm",
        "full_center_z_shift_mean_mm",
        "full_unsafe_sup_p95_mm",
        "full_unsafe_sup_max_mm",
        "full_unsafe_ge_1_5mm_pct",
        "full_unsafe_ge_2_0mm_pct",
        "full_crest_height_mae_mm",
        "full_unsafe_plan_flip_pct",
        "full_unsafe_material_plan_flip_pct",
        "body_dropout_pct",
        "body_max_contiguous_dropout_mm",
        "body_signed_sup_mean_mm",
        "body_signed_inf_mean_mm",
        "body_canal_height_bias_mean_mm",
        "body_center_z_shift_mean_mm",
        "body_unsafe_sup_p95_mm",
        "body_unsafe_sup_max_mm",
        "body_unsafe_ge_1_5mm_pct",
        "body_unsafe_ge_2_0mm_pct",
        "body_crest_height_mae_mm",
        "body_unsafe_plan_flip_pct",
        "body_unsafe_material_plan_flip_pct",
        "ramus_dropout_pct",
        "ramus_unsafe_sup_max_mm",
        "mental10mm_dropout_pct",
        "mental10mm_unsafe_sup_max_mm",
        "edentulous_dropout_pct",
        "edentulous_unsafe_sup_max_mm",
        "edentulous_unsafe_plan_flip_pct",
        "edentulous_unsafe_material_plan_flip_pct",
        "worst_window_max_unsafe_mm",
        "worst_window_mean_unsafe_mm",
        "worst_window_dropout_pct",
        "worst_window_plan_flip_pct",
        "worst_window_material_plan_flip_pct",
    ]
    rows: List[Dict[str, Any]] = []
    for col in metric_cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        rows.append(
            {
                "metric": col,
                "n_canals": int(len(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(np.min(vals)),
                "p10": float(np.percentile(vals, 10)),
                "median": float(np.median(vals)),
                "p90": float(np.percentile(vals, 90)),
                "worst_max": float(np.max(vals)),
                "frac_ge_1_5mm_pct": float(100.0 * np.mean(vals >= 1.5)) if col.endswith("_mm") else float("nan"),
                "frac_ge_2_0mm_pct": float(100.0 * np.mean(vals >= 2.0)) if col.endswith("_mm") else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def cmd_audit_dentvoxel(args: argparse.Namespace) -> int:
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canal_labels = [int(x.strip()) for x in str(args.pred_canal_labels).split(",") if x.strip()]

    pred_index = _build_prediction_index(pred_dir)
    if not pred_index:
        raise RuntimeError(f"No predicted NIfTI files found in {pred_dir}.")

    gt_items = iter_dentvoxel_gt_labels(
        Path(args.dentvoxel_dir),
        only_keys=set(pred_index.keys()),
        max_scans=args.max_scans,
    )

    all_sides: List[Dict[str, Any]] = []
    matched = 0
    for idx, (stem, gt_vol, label_ids) in enumerate(gt_items):
        pred_path = pred_index.get(scan_numeric_key(stem))
        if pred_path is None:
            continue
        matched += 1
        pr_vol = load_nifti_ras_zyx(pred_path)
        if pr_vol.data_zyx.shape != gt_vol.data_zyx.shape:
            raise ValueError(
                f"Shape mismatch for scan #{idx + 1}: GT {gt_vol.data_zyx.shape} vs Pred {pr_vol.data_zyx.shape}"
            )
        structs = extract_dentvoxel_structures(gt_vol.data_zyx, label_ids=label_ids)
        pred_canal = extract_pred_canal_mask(pr_vol.data_zyx, canal_labels=canal_labels)
        side_rows, _ = evaluate_scan_bilateral(
            gt_right=structs["gt_right"],
            gt_left=structs["gt_left"],
            pred_canal=pred_canal,
            spacing_mm=gt_vol.spacing_zyx_mm,
            scan_tag=f"case_{matched:03d}",  # anonymized index; never writes raw scan IDs to public CSVs
            mandible_mask=structs["mandible"],
            lower_teeth_mask=structs["lower_teeth"],
        )
        all_sides.extend(side_rows)

    if not all_sides:
        raise RuntimeError(f"No matching predicted NIfTI files found in {pred_dir}.")

    summary_df = summarize_cohort(all_sides)
    summary_csv = out_dir / "cohort_summary.csv"
    sides_csv = out_dir / "per_canal_metrics.csv"
    svg_path = out_dir / "global_dice_vs_local_safety.svg"

    summary_df.to_csv(summary_csv, index=False)
    pd.DataFrame(all_sides).to_csv(sides_csv, index=False)
    plot_global_vs_local_safety_svg(all_sides, svg_path, title=args.title)

    print(f"Audited {matched} scans ({len(all_sides)} canals).")
    print(f"Saved aggregate summary: {summary_csv}")
    print(f"Saved anonymized per-canal CSV: {sides_csv}")
    print(f"Saved SVG figure: {svg_path}")
    return 0


def cmd_audit_toothfairy(args: argparse.Namespace) -> int:
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canal_labels = [int(x.strip()) for x in str(args.pred_canal_labels).split(",") if x.strip()]

    pred_index = _build_case_prediction_index(pred_dir)
    if not pred_index:
        raise RuntimeError(f"No predicted NIfTI or MetaImage files found in {pred_dir}.")

    all_sides: List[Dict[str, Any]] = []
    matched = 0
    skipped_stubs = 0

    for case_key, gt_vol, label_ids in iter_toothfairy_gt_labels(
        Path(args.toothfairy_dir),
        only_keys=set(pred_index.keys()),
        max_scans=args.max_scans,
    ):
        pred_path = pred_index.get(case_key)
        if pred_path is None:
            continue
        matched += 1
        pr_vol = load_volume_ras_zyx(pred_path)
        if pr_vol.data_zyx.shape != gt_vol.data_zyx.shape:
            raise ValueError(
                f"Shape mismatch for scan #{matched}: GT {gt_vol.data_zyx.shape} vs Pred {pr_vol.data_zyx.shape}"
            )
        structs = extract_toothfairy_structures(gt_vol.data_zyx, label_ids=label_ids)
        pred_canal = extract_pred_canal_mask(pr_vol.data_zyx, canal_labels=canal_labels)

        gt_right = structs["gt_right"]
        gt_left = structs["gt_left"]
        pr_r, pr_l = split_bilateral_prediction(pred_canal, gt_right=gt_right, gt_left=gt_left)
        scan_tag = f"case_{matched:03d}"  # anonymized index; never writes raw scan IDs to public CSVs
        subset = toothfairy_cohort_subset(case_key)

        for side, gt_s, pr_s in (("R", gt_right, pr_r), ("L", gt_left, pr_l)):
            if not np.any(gt_s):
                continue
            if int(np.count_nonzero(gt_s)) < 20:
                skipped_stubs += 1
                continue
            try:
                s_sum, _ = evaluate_single_canal(
                    gt_canal=gt_s,
                    pred_canal=pr_s,
                    spacing_mm=gt_vol.spacing_zyx_mm,
                    side=side,
                    mandible_mask=structs["mandible"],
                    lower_teeth_mask=structs["lower_teeth"],
                )
            except ValueError:
                skipped_stubs += 1
                continue
            s_sum["scan_tag"] = scan_tag
            s_sum["cohort_subset"] = subset
            all_sides.append(s_sum)

    if not all_sides:
        raise RuntimeError(f"No evaluable bilateral canals found for matching predictions in {pred_dir}.")

    summary_df = summarize_cohort(all_sides)
    summary_csv = out_dir / "cohort_summary.csv"
    sides_csv = out_dir / "per_canal_metrics.csv"
    svg_path = out_dir / "global_dice_vs_local_safety.svg"

    summary_df.to_csv(summary_csv, index=False)
    pd.DataFrame(all_sides).to_csv(sides_csv, index=False)
    plot_global_vs_local_safety_svg(all_sides, svg_path, title=args.title)

    subsets = sorted({str(r["cohort_subset"]) for r in all_sides})
    if len(subsets) > 1:
        subset_frames: List[pd.DataFrame] = []
        for sub_name in subsets:
            sub_rows = [r for r in all_sides if str(r["cohort_subset"]) == sub_name]
            sub_df = summarize_cohort(sub_rows)
            sub_df.insert(0, "cohort_subset", sub_name)
            subset_frames.append(sub_df)
        subset_csv = out_dir / "cohort_summary_by_subset.csv"
        pd.concat(subset_frames, ignore_index=True).to_csv(subset_csv, index=False)
        print(f"Saved subset breakdown summary: {subset_csv}")

    print(f"Audited {matched} scans ({len(all_sides)} canals).")
    if skipped_stubs > 0:
        print(f"Skipped {skipped_stubs} degenerate partial-FOV GT canal stub(s) (<20 voxels or <1 mm).")
    print(f"Saved aggregate summary: {summary_csv}")
    print(f"Saved anonymized per-canal CSV: {sides_csv}")
    print(f"Saved SVG figure: {svg_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ian-safety", description="Mandibular canal clinical-safety evaluator.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dv = sub.add_parser("audit-dentvoxel", help="Audit predicted NIfTI masks against DentVoxel GT labels.")
    p_dv.add_argument("--dentvoxel-dir", required=True, help="Path to DentVoxel.zip or extracted folder.")
    p_dv.add_argument("--pred-dir", required=True, help="Folder of predicted NIfTI masks.")
    p_dv.add_argument("--pred-canal-labels", default="5", help="Comma-separated predicted canal label IDs (default: 5 for DentalSegmentator v100).")
    p_dv.add_argument("--out-dir", required=True, help="Output directory for aggregate CSVs and SVG figure.")
    p_dv.add_argument("--max-scans", type=int, default=None, help="Optional cap on number of scans for fast smoke tests.")
    p_dv.add_argument("--title", default="DentalSegmentator v100 on DentVoxel: Global Dice vs. Local Canal Safety")
    p_dv.set_defaults(func=cmd_audit_dentvoxel)

    p_tf = sub.add_parser("audit-toothfairy", help="Audit predicted masks against ToothFairy2/3 GT labels (CC BY-NC-SA 4.0).")
    p_tf.add_argument("--toothfairy-dir", required=True, help="Path to ToothFairy2/3 .zip or extracted folder.")
    p_tf.add_argument("--pred-dir", required=True, help="Folder of predicted NIfTI or MetaImage masks.")
    p_tf.add_argument("--pred-canal-labels", default="5", help="Comma-separated predicted canal label IDs (default: 5 for DentalSegmentator v100).")
    p_tf.add_argument("--out-dir", required=True, help="Output directory for aggregate CSVs and SVG figure.")
    p_tf.add_argument("--max-scans", type=int, default=None, help="Optional cap on number of scans for fast smoke tests.")
    p_tf.add_argument("--title", default="DentalSegmentator v100 on ToothFairy: Global Dice vs. Local Canal Safety")
    p_tf.set_defaults(func=cmd_audit_toothfairy)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
