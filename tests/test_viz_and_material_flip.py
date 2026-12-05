"""Unit tests for grayscale CBCT CPR sampling, material plan flips, case-tag resolution, and viz plots."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ian_safety.adapters.toothfairy import resolve_toothfairy_scan_tags
from ian_safety.cli import summarize_cohort
from ian_safety.geometry import extract_ordered_centerline_mm, sample_cross_sections
from ian_safety.metrics import evaluate_single_canal
from ian_safety.viz import (
    plot_canal_safety_ribbon,
    plot_cpr_failure_montage,
    plot_forensic_diagnostics_svg,
)


def _make_borderline_phantom(
    *,
    spacing_mm=(0.25, 0.5, 0.5),
    shape_zyx=(144, 130, 120),
    mandible_top_z_mm: float = 27.4,
    pred_z_shift_fn=None,
    dropout_y_range_mm=None,
    missing_tooth_y_range_mm=(24.0, 34.0),
):
    dz, dy, dx = spacing_mm
    nz, ny, nx = shape_zyx
    zz = (np.arange(nz) * dz)[:, None, None]
    yy = (np.arange(ny) * dy)[None, :, None]
    xx = (np.arange(nx) * dx)[None, None, :]

    y_min, y_max = 10.0, 52.0
    in_y = (yy >= y_min) & (yy <= y_max)
    t_norm = np.clip((yy - y_min) / (y_max - y_min), 0.0, 1.0)
    cx_mm = 42.0 - 10.0 * (t_norm ** 1.7)
    cz_gt_mm = np.full_like(yy, 16.0)
    radius = 1.6

    gt_canal = in_y & (np.sqrt((zz - cz_gt_mm) ** 2 + (xx - cx_mm) ** 2) <= radius)
    if pred_z_shift_fn is None:
        cz_pr_mm = cz_gt_mm
    else:
        y_1d = np.arange(ny) * dy
        shifts = np.array([pred_z_shift_fn(float(yv)) for yv in y_1d], dtype=np.float64)[None, :, None]
        cz_pr_mm = cz_gt_mm + shifts

    pred_canal = in_y & (np.sqrt((zz - cz_pr_mm) ** 2 + (xx - cx_mm) ** 2) <= radius)
    if dropout_y_range_mm is not None:
        lo, hi = dropout_y_range_mm
        pred_canal = pred_canal & (~((yy >= lo) & (yy <= hi)))

    mandible = in_y & (zz >= 8.0) & (zz <= mandible_top_z_mm) & (np.abs(xx - cx_mm) <= 5.0)
    lower_teeth = (yy >= 14.0) & (yy <= 48.0) & (zz >= 24.0) & (zz <= 34.0) & (np.abs(xx - cx_mm) <= 3.5)
    if missing_tooth_y_range_mm is not None:
        lo, hi = missing_tooth_y_range_mm
        lower_teeth = lower_teeth & (~((yy >= lo) & (yy <= hi)))

    # Synthetic HU-like CBCT image: bone=800, canal=-200, soft tissue=0
    image_zyx = np.zeros(shape_zyx, dtype=np.float32)
    image_zyx[mandible] = 800.0
    image_zyx[lower_teeth] = 1500.0
    image_zyx[gt_canal] = -200.0

    return {
        "gt_canal": gt_canal,
        "pred_canal": pred_canal,
        "mandible": mandible,
        "lower_teeth": lower_teeth,
        "image_zyx": image_zyx,
    }


def test_grayscale_cpr_sampling_populates_image_2d():
    spacing = (0.25, 0.5, 0.5)
    ph = _make_borderline_phantom(spacing_mm=spacing)
    cl = extract_ordered_centerline_mm(ph["gt_canal"], spacing_mm=spacing, step_mm=1.0)
    stations = sample_cross_sections(
        cl,
        gt_canal=ph["gt_canal"],
        pred_canal=ph["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=ph["mandible"],
        lower_teeth_mask=ph["lower_teeth"],
        image_zyx=ph["image_zyx"],
    )
    assert len(stations) > 10
    mid = stations[len(stations) // 2]
    assert mid.image_2d is not None
    assert mid.image_2d.shape == mid.gt_canal_2d.shape
    # Center of canal (u=0, v=0) should reflect negative canal HU, while bone above is positive
    assert float(mid.image_2d.min()) < 0.0
    assert float(mid.image_2d.max()) > 500.0


def test_material_plan_flip_filters_sub_millimeter_jitter_and_catches_large_breach():
    from ian_safety.cli import summarize_cohort as _sum

    spacing = (0.25, 0.5, 0.5)

    # 1. Borderline -0.35 mm shift: gt_crest ~9.8 mm (<10 mm threshold), pr_crest ~10.15 mm (>=10 mm threshold)
    #    Raw unsafe_plan_flip triggers, but unsafe_sup_err < 1.0 mm so material flip stays 0%.
    ph_jitter = _make_borderline_phantom(
        spacing_mm=spacing,
        mandible_top_z_mm=27.4,
        pred_z_shift_fn=lambda y: -0.35,
    )
    sum_j, _ = evaluate_single_canal(
        gt_canal=ph_jitter["gt_canal"],
        pred_canal=ph_jitter["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=ph_jitter["mandible"],
        lower_teeth_mask=ph_jitter["lower_teeth"],
    )
    assert sum_j["body_unsafe_plan_flip_pct"] > 50.0
    assert sum_j["body_unsafe_material_plan_flip_pct"] == pytest.approx(0.0)
    assert sum_j["worst_window_material_plan_flip_pct"] == pytest.approx(0.0)

    # 2. Localized -2.2 mm miss inside edentulous gap (with crest ~26.0 mm => gt_crest 8.4 mm, pr_crest 10.6 mm)
    gap = (24.0, 34.0)
    ph_breach = _make_borderline_phantom(
        spacing_mm=spacing,
        mandible_top_z_mm=26.0,
        pred_z_shift_fn=lambda y: -2.2 if (gap[0] <= y <= gap[1]) else 0.0,
        missing_tooth_y_range_mm=gap,
    )
    sum_b, _ = evaluate_single_canal(
        gt_canal=ph_breach["gt_canal"],
        pred_canal=ph_breach["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=ph_breach["mandible"],
        lower_teeth_mask=ph_breach["lower_teeth"],
    )
    assert sum_b["edentulous_unsafe_material_plan_flip_pct"] >= 50.0
    assert sum_b["worst_window_material_plan_flip_pct"] >= 50.0

    df = _sum([sum_j, sum_b])
    for col in (
        "full_unsafe_material_plan_flip_pct",
        "body_unsafe_material_plan_flip_pct",
        "edentulous_unsafe_material_plan_flip_pct",
        "worst_window_material_plan_flip_pct",
    ):
        assert col in set(df["metric"])


def test_viz_montage_ribbon_and_forensic_diagnostics_render(tmp_path: Path):
    spacing = (0.25, 0.5, 0.5)
    gap = (24.0, 34.0)
    ph = _make_borderline_phantom(
        spacing_mm=spacing,
        mandible_top_z_mm=26.0,
        pred_z_shift_fn=lambda y: -2.2 if (gap[0] <= y <= gap[1]) else 0.0,
        missing_tooth_y_range_mm=gap,
    )
    cl = extract_ordered_centerline_mm(ph["gt_canal"], spacing_mm=spacing, step_mm=1.0)
    stations = sample_cross_sections(
        cl,
        gt_canal=ph["gt_canal"],
        pred_canal=ph["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=ph["mandible"],
        lower_teeth_mask=ph["lower_teeth"],
        image_zyx=ph["image_zyx"],
    )
    c_sum, st_rows = evaluate_single_canal(
        gt_canal=ph["gt_canal"],
        pred_canal=ph["pred_canal"],
        spacing_mm=spacing,
        mandible_mask=ph["mandible"],
        lower_teeth_mask=ph["lower_teeth"],
    )
    c_sum["scan_tag"] = "case_001"
    c_sum["dice_3d_pct"] = 80.1
    c_sum["hd95_3d_mm"] = 0.60

    best_i = int(np.nanargmax([float(r.get("unsafe_sup_err_mm", -1.0)) for r in st_rows]))
    st_idx = int(st_rows[best_i]["station_idx"])
    st_match = next(s for s in stations if s.station_idx == st_idx)

    # Also test a drop-out panel alongside the breach panel
    drop_row = dict(st_rows[0], is_dropout=True, unsafe_plan_flip=True)
    drop_st = stations[0]

    png_p = plot_cpr_failure_montage(
        [
            {"station": st_match, "row": st_rows[best_i], "panel_title": "case_001 R (TF3P)", "subtitle": "Breach"},
            {"station": drop_st, "row": drop_row, "panel_title": "case_002 L (TF3F)", "subtitle": "Drop-Out"},
        ],
        tmp_path / "montage.png",
    )
    svg_p = plot_cpr_failure_montage(
        [{"station": st_match, "row": st_rows[best_i], "panel_title": "case_001 R", "subtitle": "Breach"}],
        tmp_path / "montage.svg",
    )
    assert png_p.is_file() and png_p.stat().st_size > 1000
    assert svg_p.is_file() and "<svg" in svg_p.read_text(encoding="utf-8")

    rib_p = plot_canal_safety_ribbon(st_rows, c_sum, tmp_path / "ribbon.svg")
    assert rib_p.is_file() and "<svg" in rib_p.read_text(encoding="utf-8")

    forensic_p = plot_forensic_diagnostics_svg([c_sum], tmp_path / "forensic.svg")
    assert forensic_p.is_file() and "<svg" in forensic_p.read_text(encoding="utf-8")


def test_resolve_toothfairy_scan_tags_deterministic(tmp_path: Path):
    zip_path = tmp_path / "ToothFairy3.zip"
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ToothFairy3/dataset.json", json.dumps({"labels": {"Lower Jawbone": 1}}))
        zf.writestr("ToothFairy3/labelsTr/ToothFairy3F_001.nii.gz", b"x")
        zf.writestr("ToothFairy3/labelsTr/ToothFairy3P_002.nii.gz", b"x")
        zf.writestr("ToothFairy3/labelsTr/ToothFairy3S_003.nii.gz", b"x")

    (pred_dir / "ToothFairy3F_001.nii.gz").write_bytes(b"p")
    (pred_dir / "ToothFairy3S_003.nii.gz").write_bytes(b"p")

    tag_map = resolve_toothfairy_scan_tags(zip_path, pred_dir)
    assert tag_map == {
        "case_001": "ToothFairy3F_001",
        "case_002": "ToothFairy3S_003",
    }
    assert resolve_toothfairy_scan_tags(zip_path, pred_dir, max_scans=1) == {
        "case_001": "ToothFairy3F_001",
    }
