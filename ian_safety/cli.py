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
from ian_safety.metrics import evaluate_scan_bilateral, plot_global_vs_local_safety_svg


def _build_prediction_index(pred_dir: Path) -> Dict[str, Path]:
    """Index predicted NIfTI files by canonical numeric scan key (e.g. img0001.nii.gz -> '0001')."""
    index: Dict[str, Path] = {}
    for p in sorted(pred_dir.glob("*.nii*")):
        if p.name.startswith("._"):
            continue
        index[scan_numeric_key(p.name)] = p
    return index


def summarize_cohort(side_rows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Compute privacy-safe aggregate cohort statistics (mean, SD, median, P90, worst) across canals."""
    df = pd.DataFrame(side_rows)
    metric_cols = [
        "dice_3d_pct",
        "cldice_3d_pct",
        "hd95_3d_mm",
        "mean_surface_dist_mm",
        "full_dropout_pct",
        "full_max_contiguous_dropout_mm",
        "full_signed_sup_mean_mm",
        "full_unsafe_sup_p95_mm",
        "full_unsafe_sup_max_mm",
        "full_unsafe_ge_1_5mm_pct",
        "full_unsafe_ge_2_0mm_pct",
        "full_crest_height_mae_mm",
        "full_unsafe_plan_flip_pct",
        "mental10mm_dropout_pct",
        "mental10mm_unsafe_sup_max_mm",
        "edentulous_dropout_pct",
        "edentulous_unsafe_sup_max_mm",
        "edentulous_unsafe_plan_flip_pct",
        "worst_window_max_unsafe_mm",
        "worst_window_mean_unsafe_mm",
        "worst_window_dropout_pct",
        "worst_window_plan_flip_pct",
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
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
