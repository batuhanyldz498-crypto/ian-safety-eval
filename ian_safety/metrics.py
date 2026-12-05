"""Unified 3D global + 1 mm arch-aligned local clinical-safety evaluation for mandibular canals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from scipy.spatial import cKDTree

from ian_safety.geometry import (
    CanalCenterline,
    CrossSectionStation,
    extract_ordered_centerline_mm,
    sample_cross_sections,
)
from ian_safety.roi import (
    compute_sliding_window_worst_case,
    detect_edentulous_station_mask,
    detect_mental_foramen_zone_mask,
)


def compute_global_3d_metrics(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    spacing_mm: Tuple[float, float, float],
) -> Dict[str, float]:
    """Compute whole-canal 3D Dice, soft-ridge clDice proxy, mean surface/centerline distance, and HD95 (mm)."""
    gt = np.asarray(gt_mask, dtype=bool)
    pr = np.asarray(pred_mask, dtype=bool)
    gt_sum = int(gt.sum())
    pr_sum = int(pr.sum())
    if gt_sum == 0 and pr_sum == 0:
        return {
            "dice_3d_pct": 100.0,
            "cldice_3d_pct": 100.0,
            "hd95_3d_mm": 0.0,
            "max_hd_3d_mm": 0.0,
            "mean_surface_dist_mm": 0.0,
        }
    if gt_sum == 0 or pr_sum == 0:
        return {
            "dice_3d_pct": 0.0,
            "cldice_3d_pct": 0.0,
            "hd95_3d_mm": float("nan"),
            "max_hd_3d_mm": float("nan"),
            "mean_surface_dist_mm": float("nan"),
        }

    inter = int(np.logical_and(gt, pr).sum())
    dice = 100.0 * (2.0 * inter) / float(gt_sum + pr_sum)

    # Ridge-core clDice proxy (topological recall & precision of tubular cores)
    spacing = np.array(spacing_mm, dtype=np.float64)
    gt_edt = distance_transform_edt(gt, sampling=spacing)
    pr_edt = distance_transform_edt(pr, sampling=spacing)
    gt_core = gt & (gt_edt >= max(0.5 * float(gt_edt.max()), 0.5 * float(spacing.min())))
    pr_core = pr & (pr_edt >= max(0.5 * float(pr_edt.max()), 0.5 * float(spacing.min())))
    tprec = float(np.logical_and(pr_core, gt).sum()) / max(1, int(pr_core.sum()))
    tsens = float(np.logical_and(gt_core, pr).sum()) / max(1, int(gt_core.sum()))
    cldice = 100.0 * (2.0 * tprec * tsens / max(tprec + tsens, 1e-12))

    # Surface distances in physical mm via 3D boundary voxels
    gt_surf = gt & (~binary_erosion(gt))
    pr_surf = pr & (~binary_erosion(pr))
    gt_pts = np.argwhere(gt_surf).astype(np.float64) * spacing[None, :]
    pr_pts = np.argwhere(pr_surf).astype(np.float64) * spacing[None, :]
    d_gt_to_pr, _ = cKDTree(pr_pts).query(gt_pts, k=1)
    d_pr_to_gt, _ = cKDTree(gt_pts).query(pr_pts, k=1)
    all_d = np.concatenate([d_gt_to_pr, d_pr_to_gt])

    return {
        "dice_3d_pct": float(dice),
        "cldice_3d_pct": float(cldice),
        "hd95_3d_mm": float(np.percentile(all_d, 95)),
        "max_hd_3d_mm": float(np.max(all_d)),
        "mean_surface_dist_mm": float(np.mean(all_d)),
    }


def _clean_corridor_v_coords(
    mask_2d: np.ndarray,
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    u_corridor_mm: float,
) -> np.ndarray:
    """Return physical v_mm coordinates of foreground pixels inside |u| <= u_corridor_mm after speckle cleanup."""
    u_ok = np.abs(u_coords) <= u_corridor_mm
    sub = mask_2d[:, u_ok]
    if not np.any(sub):
        return np.empty(0, dtype=np.float64)
    # Remove single-pixel speckles if a larger component exists
    labeled, n = label(sub)
    if n > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        # Keep components with at least 3 pixels (or largest if all small)
        keep = counts >= 3
        keep[0] = False
        if not np.any(keep):
            keep[int(np.argmax(counts))] = True
        sub = keep[labeled]
    v_idx, _ = np.where(sub)
    if len(v_idx) == 0:
        return np.empty(0, dtype=np.float64)
    return v_coords[v_idx]


def _roof_v_mm(mask_2d: np.ndarray, u_coords: np.ndarray, v_coords: np.ndarray, u_corridor_mm: float) -> float:
    """Compute the superior-most canal roof height (98th percentile of foreground v_mm inside |u| <= corridor)."""
    v_vals = _clean_corridor_v_coords(mask_2d, u_coords, v_coords, u_corridor_mm=u_corridor_mm)
    if len(v_vals) == 0:
        return float("nan")
    return float(np.percentile(v_vals, 98.0))


def _floor_v_mm(mask_2d: np.ndarray, u_coords: np.ndarray, v_coords: np.ndarray, u_corridor_mm: float) -> float:
    """Compute the inferior-most canal floor height (2nd percentile of foreground v_mm inside |u| <= corridor)."""
    v_vals = _clean_corridor_v_coords(mask_2d, u_coords, v_coords, u_corridor_mm=u_corridor_mm)
    if len(v_vals) == 0:
        return float("nan")
    return float(np.percentile(v_vals, 2.0))


def _alveolar_crest_v_mm(
    mandible_2d: np.ndarray,
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    gt_roof_mm: float,
    u_corridor_mm: float = 2.5,
) -> float:
    """Measure the superior alveolar bone crest directly above the canal centerline."""
    u_ok = np.abs(u_coords) <= u_corridor_mm
    v_ok = v_coords >= gt_roof_mm
    sub = mandible_2d[np.ix_(v_ok, u_ok)]
    if not np.any(sub):
        return float("nan")
    v_sub = v_coords[v_ok]
    v_idx, _ = np.where(sub)
    return float(np.percentile(v_sub[v_idx], 98.0))


def _max_contiguous_true_mm(flags: np.ndarray, step_mm: float = 1.0) -> float:
    best = 0
    cur = 0
    for f in flags:
        if f:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best * step_mm)


def evaluate_single_canal(
    gt_canal: np.ndarray,
    pred_canal: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    *,
    side: str = "R",
    mandible_mask: np.ndarray | None = None,
    lower_teeth_mask: np.ndarray | None = None,
    step_mm: float = 1.0,
    pred_corridor_mm: float = 6.0,
    safety_margin_mm: float = 2.0,
    implant_length_thresholds_mm: Tuple[float, ...] = (8.0, 10.0),
    material_flip_min_err_mm: float = 1.0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate one hemimandible canal (R or L) on global 3D + 1 mm arch-CPR clinical safety metrics."""
    global_m = compute_global_3d_metrics(gt_canal, pred_canal, spacing_mm=spacing_mm)
    centerline = extract_ordered_centerline_mm(gt_canal, spacing_mm=spacing_mm, step_mm=step_mm)
    stations = sample_cross_sections(
        centerline,
        gt_canal=gt_canal,
        pred_canal=pred_canal,
        spacing_mm=spacing_mm,
        mandible_mask=mandible_mask,
        lower_teeth_mask=lower_teeth_mask,
    )

    station_rows: List[Dict[str, Any]] = []
    for st in stations:
        gt_roof = _roof_v_mm(st.gt_canal_2d, st.u_coords_mm, st.v_coords_mm, u_corridor_mm=pred_corridor_mm)
        if not np.isfinite(gt_roof):
            continue
        gt_floor = _floor_v_mm(st.gt_canal_2d, st.u_coords_mm, st.v_coords_mm, u_corridor_mm=pred_corridor_mm)
        pr_roof = _roof_v_mm(st.pred_canal_2d, st.u_coords_mm, st.v_coords_mm, u_corridor_mm=pred_corridor_mm)
        is_dropout = not np.isfinite(pr_roof)
        pr_floor = (
            _floor_v_mm(st.pred_canal_2d, st.u_coords_mm, st.v_coords_mm, u_corridor_mm=pred_corridor_mm)
            if not is_dropout
            else float("nan")
        )

        gt_canal_h = float(max(0.0, gt_roof - gt_floor)) if np.isfinite(gt_floor) else float("nan")

        if is_dropout:
            signed_sup = float("nan")
            unsafe_err = float("nan")
            cons_err = float("nan")
            pr_canal_h = float("nan")
            signed_inf = float("nan")
            canal_h_bias = float("nan")
            center_z_shift = float("nan")
        else:
            # e_sup < 0 => pred roof is deeper (inferior) than GT => UNSAFE nerve-injury risk
            signed_sup = float(pr_roof - gt_roof)
            unsafe_err = float(max(0.0, -signed_sup))
            cons_err = float(max(0.0, signed_sup))
            if np.isfinite(pr_floor) and np.isfinite(gt_floor):
                pr_canal_h = float(max(0.0, pr_roof - pr_floor))
                signed_inf = float(pr_floor - gt_floor)
                canal_h_bias = float(pr_canal_h - gt_canal_h)
                center_z_shift = float(0.5 * ((pr_roof + pr_floor) - (gt_roof + gt_floor)))
            else:
                pr_canal_h = float("nan")
                signed_inf = float("nan")
                canal_h_bias = float("nan")
                center_z_shift = float("nan")

        crest_v_val = float("nan")
        gt_crest_h = float("nan")
        pr_crest_h = float("nan")
        crest_err = float("nan")
        unsafe_plan_flip: bool | None = None
        unsafe_material_plan_flip: bool | None = None
        if st.mandible_2d is not None:
            crest_v = _alveolar_crest_v_mm(st.mandible_2d, st.u_coords_mm, st.v_coords_mm, gt_roof_mm=gt_roof)
            if np.isfinite(crest_v):
                crest_v_val = float(crest_v)
                gt_crest_h = float(max(0.0, crest_v - gt_roof))
                if not is_dropout:
                    pr_crest_h = float(max(0.0, crest_v - pr_roof))
                    crest_err = float(pr_crest_h - gt_crest_h)  # >0 means over-estimated available bone (unsafe)
                    # Flag unsafe false-feasible plan flip at any standard implant length threshold
                    flipped = False
                    for imp_len in implant_length_thresholds_mm:
                        gt_fits = (gt_crest_h - safety_margin_mm) >= imp_len
                        pr_fits = (pr_crest_h - safety_margin_mm) >= imp_len
                        if pr_fits and not gt_fits:
                            flipped = True
                    unsafe_plan_flip = flipped
                    unsafe_material_plan_flip = bool(
                        flipped and np.isfinite(unsafe_err) and unsafe_err >= material_flip_min_err_mm
                    )
                else:
                    unsafe_plan_flip = True  # Missing canal at a bone-bearing site is a critical safety failure
                    unsafe_material_plan_flip = True

        has_overlying_tooth = False
        if st.lower_teeth_2d is not None:
            u_ok = np.abs(st.u_coords_mm) <= 4.0
            v_ok = st.v_coords_mm >= gt_roof
            has_overlying_tooth = bool(np.any(st.lower_teeth_2d[np.ix_(v_ok, u_ok)]))

        station_rows.append(
            {
                "side": side,
                "station_idx": st.station_idx,
                "arc_length_mm": st.arc_length_mm,
                "is_body": st.is_body,
                "gt_roof_v_mm": gt_roof,
                "pred_roof_v_mm": pr_roof,
                "gt_floor_v_mm": gt_floor,
                "pred_floor_v_mm": pr_floor,
                "gt_canal_height_mm": gt_canal_h,
                "pred_canal_height_mm": pr_canal_h,
                "is_dropout": is_dropout,
                "signed_sup_err_mm": signed_sup,
                "signed_inf_err_mm": signed_inf,
                "canal_height_bias_mm": canal_h_bias,
                "center_z_shift_mm": center_z_shift,
                "unsafe_sup_err_mm": unsafe_err,
                "conservative_sup_err_mm": cons_err,
                "has_mandible_mask": st.mandible_2d is not None,
                "has_teeth_mask": st.lower_teeth_2d is not None,
                "gt_crest_height_mm": gt_crest_h,
                "pred_crest_height_mm": pr_crest_h,
                "crest_v_mm": crest_v_val,
                "crest_height_err_mm": crest_err,
                "unsafe_plan_flip": unsafe_plan_flip,
                "unsafe_material_plan_flip": unsafe_material_plan_flip,
                "has_overlying_tooth": has_overlying_tooth,
            }
        )

    def _agg_subset(rows: Sequence[Dict[str, Any]], prefix: str) -> Dict[str, float]:
        if not rows:
            return {
                f"{prefix}n_stations": 0,
                f"{prefix}dropout_pct": float("nan"),
                f"{prefix}max_contiguous_dropout_mm": float("nan"),
                f"{prefix}signed_sup_mean_mm": float("nan"),
                f"{prefix}signed_inf_mean_mm": float("nan"),
                f"{prefix}canal_height_bias_mean_mm": float("nan"),
                f"{prefix}center_z_shift_mean_mm": float("nan"),
                f"{prefix}unsafe_sup_max_mm": float("nan"),
                f"{prefix}unsafe_sup_p95_mm": float("nan"),
                f"{prefix}conservative_sup_max_mm": float("nan"),
                f"{prefix}unsafe_ge_1_5mm_pct": float("nan"),
                f"{prefix}unsafe_ge_2_0mm_pct": float("nan"),
                f"{prefix}crest_height_mae_mm": float("nan"),
                f"{prefix}unsafe_plan_flip_pct": float("nan"),
                f"{prefix}unsafe_material_plan_flip_pct": float("nan"),
            }
        drop_flags = np.array([bool(r["is_dropout"]) for r in rows], dtype=bool)
        signed = np.array([float(r["signed_sup_err_mm"]) for r in rows if np.isfinite(r["signed_sup_err_mm"])], dtype=np.float64)
        signed_inf_arr = np.array([float(r["signed_inf_err_mm"]) for r in rows if np.isfinite(r["signed_inf_err_mm"])], dtype=np.float64)
        h_bias_arr = np.array([float(r["canal_height_bias_mm"]) for r in rows if np.isfinite(r["canal_height_bias_mm"])], dtype=np.float64)
        z_shift_arr = np.array([float(r["center_z_shift_mm"]) for r in rows if np.isfinite(r["center_z_shift_mm"])], dtype=np.float64)
        unsafe = np.array([float(r["unsafe_sup_err_mm"]) for r in rows if np.isfinite(r["unsafe_sup_err_mm"])], dtype=np.float64)
        cons = np.array([float(r["conservative_sup_err_mm"]) for r in rows if np.isfinite(r["conservative_sup_err_mm"])], dtype=np.float64)
        crest = np.array([abs(float(r["crest_height_err_mm"])) for r in rows if np.isfinite(r["crest_height_err_mm"])], dtype=np.float64)
        flips = np.array([1.0 if bool(r["unsafe_plan_flip"]) else 0.0 for r in rows if r["unsafe_plan_flip"] is not None], dtype=np.float64)
        mat_flips = np.array(
            [1.0 if bool(r["unsafe_material_plan_flip"]) else 0.0 for r in rows if r.get("unsafe_material_plan_flip") is not None],
            dtype=np.float64,
        )

        # Stations with >=1.5mm or >=2.0mm unsafe error OR complete drop-out count as critical failures
        crit_15 = float(100.0 * np.mean([bool(r["is_dropout"]) or (np.isfinite(r["unsafe_sup_err_mm"]) and r["unsafe_sup_err_mm"] >= 1.5) for r in rows]))
        crit_20 = float(100.0 * np.mean([bool(r["is_dropout"]) or (np.isfinite(r["unsafe_sup_err_mm"]) and r["unsafe_sup_err_mm"] >= 2.0) for r in rows]))

        return {
            f"{prefix}n_stations": len(rows),
            f"{prefix}dropout_pct": float(100.0 * np.mean(drop_flags)),
            f"{prefix}max_contiguous_dropout_mm": _max_contiguous_true_mm(drop_flags, step_mm=step_mm),
            f"{prefix}signed_sup_mean_mm": float(np.mean(signed)) if len(signed) else float("nan"),
            f"{prefix}signed_inf_mean_mm": float(np.mean(signed_inf_arr)) if len(signed_inf_arr) else float("nan"),
            f"{prefix}canal_height_bias_mean_mm": float(np.mean(h_bias_arr)) if len(h_bias_arr) else float("nan"),
            f"{prefix}center_z_shift_mean_mm": float(np.mean(z_shift_arr)) if len(z_shift_arr) else float("nan"),
            f"{prefix}unsafe_sup_max_mm": float(np.max(unsafe)) if len(unsafe) else float("nan"),
            f"{prefix}unsafe_sup_p95_mm": float(np.percentile(unsafe, 95)) if len(unsafe) else float("nan"),
            f"{prefix}conservative_sup_max_mm": float(np.max(cons)) if len(cons) else float("nan"),
            f"{prefix}unsafe_ge_1_5mm_pct": crit_15,
            f"{prefix}unsafe_ge_2_0mm_pct": crit_20,
            f"{prefix}crest_height_mae_mm": float(np.mean(crest)) if len(crest) else float("nan"),
            f"{prefix}unsafe_plan_flip_pct": float(100.0 * np.mean(flips)) if len(flips) else float("nan"),
            f"{prefix}unsafe_material_plan_flip_pct": float(100.0 * np.mean(mat_flips)) if len(mat_flips) else float("nan"),
        }

    # Dual-tier ROIs
    edent_mask, edent_zones = detect_edentulous_station_mask(station_rows, step_mm=step_mm)
    mental_mask = detect_mental_foramen_zone_mask(station_rows, zone_length_mm=10.0)
    for i, r in enumerate(station_rows):
        r["is_edentulous_roi"] = bool(edent_mask[i])
        r["is_mental_zone"] = bool(mental_mask[i])

    body_rows = [r for r in station_rows if bool(r["is_body"])]
    ramus_rows = [r for r in station_rows if not bool(r["is_body"])]
    edent_rows = [r for i, r in enumerate(station_rows) if edent_mask[i]]
    mental_rows = [r for i, r in enumerate(station_rows) if mental_mask[i]]
    worst_win = compute_sliding_window_worst_case(station_rows, window_mm=10.0, step_mm=step_mm, body_only=True)

    summary: Dict[str, Any] = {
        "side": side,
        "canal_length_mm": float(centerline.arc_length_mm[-1]),
        "n_edentulous_zones": len(edent_zones),
        **global_m,
        **_agg_subset(station_rows, prefix="full_"),
        **_agg_subset(body_rows, prefix="body_"),
        **_agg_subset(ramus_rows, prefix="ramus_"),
        **_agg_subset(mental_rows, prefix="mental10mm_"),
        **_agg_subset(edent_rows, prefix="edentulous_"),
        **worst_win,
    }
    return summary, station_rows


def split_bilateral_prediction(
    pred_canal: np.ndarray,
    gt_right: np.ndarray,
    gt_left: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Partition a single-class bilateral predicted canal mask into Right vs. Left by sagittal midline."""
    pr = np.asarray(pred_canal, dtype=bool)
    has_r = bool(np.any(gt_right))
    has_l = bool(np.any(gt_left))
    if not has_r:
        return np.zeros_like(pr, dtype=bool), pr.copy()
    if not has_l:
        return pr.copy(), np.zeros_like(pr, dtype=bool)

    rx = float(np.mean(np.where(gt_right)[2]))
    lx = float(np.mean(np.where(gt_left)[2]))
    mid_x = 0.5 * (rx + lx)
    x_grid = np.arange(pr.shape[2], dtype=np.float64)[None, None, :]
    if rx >= lx:
        # Canonical RAS+: X increases L -> R
        pr_r = pr & (x_grid >= mid_x)
        pr_l = pr & (x_grid < mid_x)
    else:
        pr_r = pr & (x_grid <= mid_x)
        pr_l = pr & (x_grid > mid_x)
    return pr_r, pr_l


def evaluate_scan_bilateral(
    gt_right: np.ndarray,
    gt_left: np.ndarray,
    pred_canal: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    *,
    scan_tag: str = "scan",
    pred_right: np.ndarray | None = None,
    pred_left: np.ndarray | None = None,
    mandible_mask: np.ndarray | None = None,
    lower_teeth_mask: np.ndarray | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluate both R and L mandibular canals of a scan; accepts either single-class or split predictions."""
    if pred_right is None or pred_left is None:
        pr_r, pr_l = split_bilateral_prediction(pred_canal, gt_right=gt_right, gt_left=gt_left)
    else:
        pr_r = np.asarray(pred_right, dtype=bool)
        pr_l = np.asarray(pred_left, dtype=bool)

    side_summaries: List[Dict[str, Any]] = []
    all_stations: List[Dict[str, Any]] = []
    for side, gt_s, pr_s in (("R", gt_right, pr_r), ("L", gt_left, pr_l)):
        if not np.any(gt_s):
            continue
        s_sum, s_rows = evaluate_single_canal(
            gt_canal=gt_s,
            pred_canal=pr_s,
            spacing_mm=spacing_mm,
            side=side,
            mandible_mask=mandible_mask,
            lower_teeth_mask=lower_teeth_mask,
        )
        s_sum["scan_tag"] = scan_tag
        for r in s_rows:
            r["scan_tag"] = scan_tag
        side_summaries.append(s_sum)
        all_stations.extend(s_rows)
    return side_summaries, all_stations


def plot_global_vs_local_safety_svg(
    side_rows: Sequence[Dict[str, Any]],
    out_svg: Path,
    title: str = "Global 3D Dice vs. Worst-Case Local Mandibular Canal Safety Error",
) -> Path:
    """Export a clean aggregate SVG comparing whole-scan Dice against worst-10mm unsafe superior error."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dice = np.array([float(r["dice_3d_pct"]) for r in side_rows], dtype=np.float64)
    worst_unsafe = np.array([float(r["worst_window_max_unsafe_mm"]) for r in side_rows], dtype=np.float64)
    mental_unsafe = np.array([float(r["mental10mm_unsafe_sup_max_mm"]) for r in side_rows], dtype=np.float64)
    edent_unsafe = np.array([float(r["edentulous_unsafe_sup_max_mm"]) for r in side_rows], dtype=np.float64)
    full_unsafe = np.array([float(r["full_unsafe_sup_p95_mm"]) for r in side_rows], dtype=np.float64)
    body_unsafe = np.array([float(r.get("body_unsafe_sup_p95_mm", float("nan"))) for r in side_rows], dtype=np.float64)
    dropouts = np.array([float(r["full_dropout_pct"]) for r in side_rows], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor="#FFFFFF")

    # Panel 1: Scatter Global Dice vs Worst-10mm Unsafe Superior Error
    valid = np.isfinite(dice) & np.isfinite(worst_unsafe)
    drop_vmax = max(20.0, float(np.nanmax(dropouts[valid]))) if np.any(valid) else 20.0
    sc = ax1.scatter(
        dice[valid],
        worst_unsafe[valid],
        c=np.clip(dropouts[valid], 0.0, drop_vmax),
        cmap="viridis_r",
        vmin=0.0,
        vmax=drop_vmax,
        s=44,
        alpha=0.85,
        edgecolors="#0F172A",
        linewidths=0.5,
        zorder=3,
    )
    ax1.axhline(1.5, color="#D97706", linestyle="--", lw=1.2, label="1.5 mm unsafe roof error")
    ax1.axhline(2.0, color="#DC2626", linestyle="-", lw=1.4, label="2.0 mm nerve-margin breach")
    y_top = max(2.6, float(np.nanmax(worst_unsafe[valid])) * 1.14) if np.any(valid) else 2.6
    ax1.set_ylim(-0.2, y_top)
    ax1.set_xlabel("Whole-Canal 3D Dice (%)", fontweight="bold")
    ax1.set_ylabel("Worst 10 mm Window Unsafe Roof Error (mm)", fontweight="bold")
    ax1.set_title("A. High Global Dice Can Hide Local Nerve Risk", loc="left", fontweight="bold", fontsize=10.5)
    ax1.grid(True, color="#E2E8F0", lw=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.88,
        edgecolor="#E2E8F0",
        fontsize=8.5,
        loc="upper right",
    )
    n_total_dropout = int(np.sum((~np.isfinite(worst_unsafe)) & np.isfinite(dropouts) & (dropouts >= 99.9)))
    if n_total_dropout > 0:
        ax1.text(
            0.02,
            0.96,
            f"Note: {n_total_dropout} canal(s) had 100% drop-out (no finite roof error)",
            transform=ax1.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
        )
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("Station Drop-Out (%)", fontsize=8.5)

    # Panel 2: Zone Comparison Boxplot
    zone_data = [
        full_unsafe[np.isfinite(full_unsafe)],
        body_unsafe[np.isfinite(body_unsafe)],
        mental_unsafe[np.isfinite(mental_unsafe)],
        worst_unsafe[np.isfinite(worst_unsafe)],
        edent_unsafe[np.isfinite(edent_unsafe)],
    ]
    zone_labels = [
        "Full Canal\n(P95)",
        "Body Only\n(P95)",
        "Mental Zone\n(Max)",
        "Worst 10 mm\nWindow (Max)",
        "Edentulous\nSites (Max)",
    ]
    non_empty = [(d, l) for d, l in zip(zone_data, zone_labels) if len(d) > 0]
    if non_empty:
        ax2.boxplot([x[0] for x in non_empty], tick_labels=[x[1] for x in non_empty], patch_artist=True,
                    boxprops=dict(facecolor="#DBEAFE", color="#1D4ED8"),
                    medianprops=dict(color="#0F172A", lw=1.8))
    ax2.axhline(1.5, color="#D97706", linestyle="--", lw=1.2)
    ax2.axhline(2.0, color="#DC2626", linestyle="-", lw=1.4)
    ax2.set_ylabel("Unsafe Superior-Border Error (mm)", fontweight="bold")
    ax2.set_title("B. Unsafe Roof Error by Anatomical Zone", loc="left", fontweight="bold", fontsize=10.5)
    ax2.grid(True, axis="y", color="#E2E8F0", lw=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_svg = Path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor="#FFFFFF")
    plt.close(fig)
    return out_svg
