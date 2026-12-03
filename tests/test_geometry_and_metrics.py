"""Millimeter-exact synthetic 3D tests for arch-aligned CPR canal safety evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pytest

from ian_safety.adapters.nifti import (
    extract_dentvoxel_structures,
    load_nifti_ras_zyx,
    parse_dentvoxel_label_ids,
)
from ian_safety.geometry import extract_ordered_centerline_mm
from ian_safety.metrics import (
    evaluate_scan_bilateral,
    evaluate_single_canal,
    plot_global_vs_local_safety_svg,
)


def _make_curved_mandible_phantom(
    spacing_mm: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    shape_zyx: Tuple[int, int, int] = (72, 130, 120),
    canal_radius_mm: float = 1.6,
    pred_canal_radius_mm: float | None = None,
    pred_z_shift_fn: Callable[[float], float] | None = None,
    dropout_y_range_mm: Tuple[float, float] | None = None,
    missing_tooth_y_range_mm: Tuple[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Create a realistic curved 3D right hemimandible phantom in physical mm (Z, Y, X).

    The canal runs posteriorly from Y=10 mm to anteriorly Y=52 mm (length ~44 mm), curving smoothly
    in X (like a mandibular arch) at Z=16 mm. Mandible bone extends from Z=8 mm to Z=26 mm
    (so true crest-to-canal-roof height H_gt = 26 - (16 + 1.6) = 8.4 mm).
    """
    dz, dy, dx = spacing_mm
    nz, ny, nx = shape_zyx
    zz = (np.arange(nz) * dz)[:, None, None]
    yy = (np.arange(ny) * dy)[None, :, None]
    xx = (np.arange(nx) * dx)[None, None, :]

    # Canal curve along Y in [10, 52] mm, gentle mandibular arch curve in X
    y_min, y_max = 10.0, 52.0
    in_y = (yy >= y_min) & (yy <= y_max)
    # Smooth medial curve toward anterior mental foramen
    t_norm = np.clip((yy - y_min) / (y_max - y_min), 0.0, 1.0)
    cx_mm = 42.0 - 10.0 * (t_norm ** 1.7)
    cz_gt_mm = np.full_like(yy, 16.0)

    dist_gt = np.sqrt((zz - cz_gt_mm) ** 2 + (xx - cx_mm) ** 2)
    gt_canal = in_y & (dist_gt <= canal_radius_mm)

    # Prediction: apply optional localized vertical shift (mm) and/or drop-out gap
    if pred_z_shift_fn is None:
        cz_pr_mm = cz_gt_mm
    else:
        y_1d = np.arange(ny) * dy
        shifts = np.array([pred_z_shift_fn(float(yv)) for yv in y_1d], dtype=np.float64)[None, :, None]
        cz_pr_mm = cz_gt_mm + shifts

    pr_radius = canal_radius_mm if pred_canal_radius_mm is None else float(pred_canal_radius_mm)
    dist_pr = np.sqrt((zz - cz_pr_mm) ** 2 + (xx - cx_mm) ** 2)
    pred_canal = in_y & (dist_pr <= pr_radius)
    if dropout_y_range_mm is not None:
        lo, hi = dropout_y_range_mm
        pred_canal = pred_canal & (~((yy >= lo) & (yy <= hi)))

    # Mandible bone block surrounding canal from Z=8 to Z=26 mm (width +/-5 mm around arch)
    mandible = in_y & (zz >= 8.0) & (zz <= 26.0) & (np.abs(xx - cx_mm) <= 5.0)

    # Lower teeth sitting above Z=23..33 mm along Y=[14, 48] mm, except optional edentulous gap
    lower_teeth = (yy >= 14.0) & (yy <= 48.0) & (zz >= 23.0) & (zz <= 33.0) & (np.abs(xx - cx_mm) <= 3.5)
    if missing_tooth_y_range_mm is not None:
        lo, hi = missing_tooth_y_range_mm
        lower_teeth = lower_teeth & (~((yy >= lo) & (yy <= hi)))

    return {
        "gt_canal": gt_canal,
        "pred_canal": pred_canal,
        "mandible": mandible,
        "lower_teeth": lower_teeth,
    }


def test_uniform_unsafe_inferior_shift_recovered_in_mm_anisotropic():
    """A uniform -1.5 mm inferior (deeper) prediction error must be recovered accurately in mm."""
    spacing = (0.5, 0.4, 0.4)  # anisotropic physical spacing!
    phantom = _make_curved_mandible_phantom(
        spacing_mm=spacing,
        shape_zyx=(76, 160, 150),
        pred_z_shift_fn=lambda y: -1.5,  # 1.5 mm deeper = UNSAFE nerve-injury risk
    )
    summary, _ = evaluate_single_canal(
        gt_canal=phantom["gt_canal"],
        pred_canal=phantom["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=phantom["mandible"],
        lower_teeth_mask=phantom["lower_teeth"],
    )
    assert summary["full_dropout_pct"] == pytest.approx(0.0, abs=1e-6)
    assert summary["full_signed_sup_mean_mm"] == pytest.approx(-1.5, abs=0.25)
    assert summary["worst_window_max_unsafe_mm"] == pytest.approx(1.5, abs=0.35)
    assert summary["full_conservative_sup_max_mm"] <= 0.35
    # True crest height = 26.0 - 17.6 = 8.4 mm (8 mm implant does NOT fit with 2 mm margin: 8.4-2 = 6.4 < 8)
    # Pred crest height = 26.0 - 16.1 = 9.9 mm (9.9-2 = 7.9 < 8 -> still false; check MAE ~ 1.5 mm!)
    assert summary["full_crest_height_mae_mm"] == pytest.approx(1.5, abs=0.25)


def test_localized_implant_site_failure_hidden_by_high_global_dice():
    """A localized -2.2 mm deep miss on an 8 mm edentulous gap keeps global Dice high while triggering critical local error & plan flip."""
    spacing = (0.4, 0.5, 0.5)
    gap = (24.0, 34.0)  # 10 mm edentulous posterior gap

    # Localized -2.2 mm deep miss inside the edentulous gap only -> H_pred = 8.4 + 2.2 = 10.6 mm -> 10.6-2 = 8.6 >= 8.0 mm (UNSAFE PLAN FLIP!)
    phantom = _make_curved_mandible_phantom(
        spacing_mm=spacing,
        shape_zyx=(90, 130, 120),
        pred_z_shift_fn=lambda y: -2.2 if (gap[0] <= y <= gap[1]) else 0.0,
        missing_tooth_y_range_mm=gap,
    )
    summary, _ = evaluate_single_canal(
        gt_canal=phantom["gt_canal"],
        pred_canal=phantom["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=phantom["mandible"],
        lower_teeth_mask=phantom["lower_teeth"],
    )

    # Core scientific demonstration: global Dice looks respectable (>75%), yet local safety fails critically!
    assert summary["dice_3d_pct"] > 72.0
    assert summary["n_edentulous_zones"] >= 1
    assert summary["edentulous_n_stations"] >= 6
    assert summary["edentulous_unsafe_sup_max_mm"] >= 1.9
    assert summary["edentulous_unsafe_plan_flip_pct"] >= 50.0
    assert summary["worst_window_max_unsafe_mm"] >= 1.9
    assert summary["worst_window_plan_flip_pct"] >= 50.0


def test_canal_dropout_never_silently_skipped():
    """An 8 mm missing segment must report explicit drop-out rate & contiguous drop-out length."""
    spacing = (0.5, 0.5, 0.5)
    phantom = _make_curved_mandible_phantom(
        spacing_mm=spacing,
        dropout_y_range_mm=(25.0, 33.0),  # 8 mm gap along mandibular body
    )
    summary, _ = evaluate_single_canal(
        gt_canal=phantom["gt_canal"],
        pred_canal=phantom["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=phantom["mandible"],
        lower_teeth_mask=phantom["lower_teeth"],
    )
    assert summary["full_dropout_pct"] > 12.0
    assert 6.0 <= summary["full_max_contiguous_dropout_mm"] <= 12.0
    assert summary["worst_window_dropout_pct"] >= 60.0
    assert summary["full_unsafe_ge_2_0mm_pct"] >= summary["full_dropout_pct"]


def test_bilateral_single_class_split_and_svg_export(tmp_path: Path):
    """Single-class bilateral prediction (DentalSegmentator class 5) splits cleanly into R/L and renders SVG."""
    spacing = (0.5, 0.5, 0.5)
    ph_r = _make_curved_mandible_phantom(spacing_mm=spacing, pred_z_shift_fn=lambda y: -1.0)
    # Mirror X for Left canal (X_left < X_right in canonical RAS+)
    gt_r = ph_r["gt_canal"]
    gt_l = gt_r[:, :, ::-1].copy()
    # Combine single-class prediction: R shifted -1.0 mm, L perfect
    pred_combined = ph_r["pred_canal"] | gt_l

    side_rows, _ = evaluate_scan_bilateral(
        gt_right=gt_r,
        gt_left=gt_l,
        pred_canal=pred_combined,
        spacing_mm=spacing,
        scan_tag="case_001",
    )
    assert len(side_rows) == 2
    by_side = {r["side"]: r for r in side_rows}
    assert by_side["R"]["full_signed_sup_mean_mm"] == pytest.approx(-1.0, abs=0.25)
    assert abs(by_side["L"]["full_signed_sup_mean_mm"]) <= 0.25

    svg_path = plot_global_vs_local_safety_svg(side_rows, tmp_path / "safety.svg")
    assert svg_path.is_file()
    assert "<svg" in svg_path.read_text(encoding="utf-8")


def test_lps_nifti_canonicalization_preserves_ras_orientation_and_spacing(tmp_path: Path):
    """Verify LPS NIfTI is reoriented to RAS+ (Z/I->S, Y/P->A, X/L->R) with exact physical spacing."""
    nib = pytest.importorskip("nibabel")
    # Create an LPS volume (X: R->L negative diag, Y: A->P negative diag, Z: I->S positive diag)
    arr_lps = np.zeros((20, 24, 16), dtype=np.uint8)
    # Put a marker at physical RAS+ (X=+18*0.3, Y=+20*0.4, Z=+10*0.5) -> LPS index (x=1, y=3, z=10)
    arr_lps[1, 3, 10] = 35
    affine_lps = np.diag([-0.3, -0.4, 0.5, 1.0])
    p = tmp_path / "lps_test.nii.gz"
    nib.save(nib.Nifti1Image(arr_lps, affine_lps), str(p))

    canon = load_nifti_ras_zyx(p)
    assert canon.orig_axcodes == ("L", "P", "S")
    assert canon.spacing_zyx_mm == pytest.approx((0.5, 0.4, 0.3), abs=1e-6)
    assert canon.data_zyx.shape == (16, 24, 20)
    # In RAS+, X and Y were flipped: x_ras = 19 - 1 = 18, y_ras = 23 - 3 = 20, z_ras = 10
    assert canon.data_zyx[10, 20, 18] == 35


def test_parse_dentvoxel_label_ids_supports_v2_manifest():
    manifest = {
        "labels": {
            "background": 0,
            "maxilla": 1,
            "mandible": 2,
            "tooth_11": 3,
            "tooth_36": 24,
            "tooth_46": 32,
            "r_mandibular_canal": 35,
            "l_mandibular_canal": 36,
        }
    }
    ids = parse_dentvoxel_label_ids(manifest)
    assert ids["mandible"] == 2
    assert ids["r_canal"] == 35
    assert ids["l_canal"] == 36
    assert ids["lower_teeth"] == [24, 32]
    fake = np.zeros((4, 4, 4), dtype=np.uint8)
    fake[0, 0, 0] = 35
    fake[1, 1, 1] = 36
    fake[2, 2, 2] = 24
    structs = extract_dentvoxel_structures(fake, ids)
    assert structs["gt_right"].sum() == 1
    assert structs["gt_left"].sum() == 1
    assert structs["lower_teeth"].sum() == 1


def test_relaxed_json_trailing_comma_and_numeric_key_matching():
    from ian_safety.adapters.nifti import _loads_relaxed_json, scan_numeric_key

    bad_json = '{"labels": {"mandible": 2, "r_mandibular_canal": 35, "l_mandibular_canal": 36,},}'
    parsed = _loads_relaxed_json(bad_json)
    ids = parse_dentvoxel_label_ids(parsed)
    assert ids["r_canal"] == 35
    assert ids["l_canal"] == 36
    assert scan_numeric_key("img0001.nii.gz") == "0001"
    assert scan_numeric_key("label0001.nii.gz") == "0001"
    assert scan_numeric_key("img0001_0000.nii.gz") == "0001"


def test_cli_parser_and_cohort_summary():
    from ian_safety.cli import build_parser, summarize_cohort

    args = build_parser().parse_args([
        "audit-dentvoxel",
        "--dentvoxel-dir", "data/DentVoxel.zip",
        "--pred-dir", "preds",
        "--out-dir", "out",
    ])
    assert args.pred_canal_labels == "5"

    rows = [
        {"dice_3d_pct": 82.0, "worst_window_max_unsafe_mm": 0.8, "full_dropout_pct": 0.0},
        {"dice_3d_pct": 79.0, "worst_window_max_unsafe_mm": 2.3, "full_dropout_pct": 5.0},
    ]
    df = summarize_cohort(rows)
    w = df.loc[df["metric"] == "worst_window_max_unsafe_mm"].iloc[0]
    assert w["n_canals"] == 2
    assert w["worst_max"] == pytest.approx(2.3)
    assert w["frac_ge_2_0mm_pct"] == pytest.approx(50.0)


def test_lumen_thinning_vs_spatial_shift_and_body_ramus_metrics():
    """Distinguish symmetric lumen thinning from downward displacement and verify body/ramus breakdown."""
    from ian_safety.cli import summarize_cohort

    spacing = (0.25, 0.5, 0.5)
    shape = (144, 130, 120)

    # Case A: Pure thinner lumen (GT radius 2.0 mm vs Pred radius 1.2 mm, zero center shift)
    ph_thin = _make_curved_mandible_phantom(
        spacing_mm=spacing,
        shape_zyx=shape,
        canal_radius_mm=2.0,
        pred_canal_radius_mm=1.2,
    )
    sum_thin, _ = evaluate_single_canal(
        gt_canal=ph_thin["gt_canal"],
        pred_canal=ph_thin["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=ph_thin["mandible"],
        lower_teeth_mask=ph_thin["lower_teeth"],
    )
    assert sum_thin["body_n_stations"] > 0
    assert sum_thin["ramus_n_stations"] == 0
    assert sum_thin["body_signed_sup_mean_mm"] == pytest.approx(-0.8, abs=0.25)
    assert sum_thin["body_signed_inf_mean_mm"] == pytest.approx(0.8, abs=0.25)
    assert sum_thin["body_canal_height_bias_mean_mm"] == pytest.approx(-1.6, abs=0.30)
    assert abs(sum_thin["body_center_z_shift_mean_mm"]) <= 0.25

    # Case B: Pure downward shift (-1.0 mm, identical radius 1.6 mm)
    ph_shift = _make_curved_mandible_phantom(
        spacing_mm=spacing,
        shape_zyx=shape,
        canal_radius_mm=1.6,
        pred_z_shift_fn=lambda y: -1.0,
    )
    sum_shift, _ = evaluate_single_canal(
        gt_canal=ph_shift["gt_canal"],
        pred_canal=ph_shift["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=ph_shift["mandible"],
        lower_teeth_mask=ph_shift["lower_teeth"],
    )
    assert sum_shift["body_signed_sup_mean_mm"] == pytest.approx(-1.0, abs=0.25)
    assert sum_shift["body_signed_inf_mean_mm"] == pytest.approx(-1.0, abs=0.25)
    assert abs(sum_shift["body_canal_height_bias_mean_mm"]) <= 0.25
    assert sum_shift["body_center_z_shift_mean_mm"] == pytest.approx(-1.0, abs=0.25)

    # Verify summarize_cohort surfaces the new body_* decomposition metrics
    cohort_df = summarize_cohort([sum_thin, sum_shift])
    metrics_present = set(cohort_df["metric"])
    assert "body_canal_height_bias_mean_mm" in metrics_present
    assert "body_center_z_shift_mean_mm" in metrics_present
    assert "body_unsafe_sup_p95_mm" in metrics_present


