"""Unit tests for ToothFairy2/3 adapter, orientation canonicalization, CLI, and SVG dropout reporting."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ian_safety.adapters.toothfairy import (
    _canonicalize_array_to_ras_zyx,
    extract_toothfairy_structures,
    inspect_toothfairy_archive,
    parse_toothfairy_label_ids,
    toothfairy_case_key,
    toothfairy_cohort_subset,
)
from ian_safety.cli import build_parser, summarize_cohort
from ian_safety.metrics import plot_global_vs_local_safety_svg


def test_canonicalize_array_to_ras_zyx_lps_ras_and_permuted():
    # 1. Identity RAS volume: shape (I=4, J=5, K=6) -> ZYX (6, 5, 4)
    arr_ras = np.zeros((4, 5, 6), dtype=np.uint8)
    arr_ras[1, 2, 3] = 7
    m_ras = np.diag([0.3, 0.4, 0.5])
    zyx, sp, ax = _canonicalize_array_to_ras_zyx(arr_ras, m_ras)
    assert ax == ("R", "A", "S")
    assert sp == pytest.approx((0.5, 0.4, 0.3))
    assert zyx.shape == (6, 5, 4)
    assert zyx[3, 2, 1] == 7

    # 2. LPS volume: shape (I=20, J=24, K=16) with L, P flipped
    arr_lps = np.zeros((20, 24, 16), dtype=np.uint8)
    arr_lps[1, 3, 10] = 35
    m_lps = np.diag([-0.3, -0.4, 0.5])
    zyx_lps, sp_lps, ax_lps = _canonicalize_array_to_ras_zyx(arr_lps, m_lps)
    assert ax_lps == ("L", "P", "S")
    assert sp_lps == pytest.approx((0.5, 0.4, 0.3))
    assert zyx_lps.shape == (16, 24, 20)
    assert zyx_lps[10, 20, 18] == 35

    # 3. Axis-permuted volume: input axis 0 -> S (-0.5), input axis 1 -> R (+0.3), input axis 2 -> P (-0.4)
    arr_perm = np.zeros((10, 12, 14), dtype=np.uint8)
    arr_perm[2, 5, 3] = 42
    m_perm = np.array(
        [
            [0.0, 0.3, 0.0],   # R comes from input axis 1 (+)
            [0.0, 0.0, -0.4],  # A comes from input axis 2 (-)
            [-0.5, 0.0, 0.0],  # S comes from input axis 0 (-)
        ],
        dtype=np.float64,
    )
    zyx_p, sp_p, ax_p = _canonicalize_array_to_ras_zyx(arr_perm, m_perm)
    assert ax_p == ("I", "R", "P")
    assert sp_p == pytest.approx((0.5, 0.4, 0.3))
    assert zyx_p.shape == (10, 14, 12)
    # z = 9 - 2 = 7, y = 13 - 3 = 10, x = 5
    assert zyx_p[7, 10, 5] == 42


def test_toothfairy_case_key_and_cohort_subset_no_collisions():
    k_3f = toothfairy_case_key("ToothFairy3F_001_0000.nii.gz")
    k_3p = toothfairy_case_key("ToothFairy3P_001.nii.gz")
    k_3s = toothfairy_case_key("ToothFairy3S_001_0000.nii.gz")
    k_2f = toothfairy_case_key("ToothFairy2F_001_0000.mha")
    k_2p = toothfairy_case_key("ToothFairy2P_001.MHA")

    assert k_3f == "ToothFairy3F_001"
    assert k_3p == "ToothFairy3P_001"
    assert k_3s == "ToothFairy3S_001"
    assert k_2f == "ToothFairy2F_001"
    assert k_2p == "ToothFairy2P_001"
    assert len({k_3f, k_3p, k_3s, k_2f, k_2p}) == 5

    assert toothfairy_cohort_subset(k_3f) == "TF3F"
    assert toothfairy_cohort_subset(k_3p) == "TF3P"
    assert toothfairy_cohort_subset(k_3s) == "TF3S"
    assert toothfairy_cohort_subset(k_2f) == "TF2F"
    assert toothfairy_cohort_subset(k_2p) == "TF2P"
    assert toothfairy_cohort_subset("clinical_case_01") == "unknown"


def test_parse_toothfairy2_and_toothfairy3_label_schemas_v1_and_v2():
    # ToothFairy2 (nnU-Net v2 format: name -> id)
    tf2_json = {
        "labels": {
            "background": 0,
            "Lower Jawbone": 1,
            "Upper Jawbone": 2,
            "Left Inferior Alveolar Canal": 3,
            "Right Inferior Alveolar Canal": 4,
            "Left Maxillary Sinus": 5,
            "Right Maxillary Sinus": 6,
            "Pharynx": 7,
            "Bridge": 8,
            "Crown": 9,
            "Implant": 10,
            "Upper Right Central Incisor": 11,
            "Lower Left Central Incisor": 31,
            "Lower Left First Molar": 36,
            "Lower Right Second Premolar": 45,
            "Lower Right Wisdom Tooth": 48,
        }
    }
    ids2 = parse_toothfairy_label_ids(tf2_json)
    assert ids2["mandible"] == 1
    assert ids2["l_canal"] == 3
    assert ids2["r_canal"] == 4
    assert ids2["combined_canal"] is None
    assert ids2["lower_teeth"] == [31, 36, 45, 48]
    assert ids2["implants"] == [10]

    # ToothFairy3 (nnU-Net v1 format: id -> name, includes Pulp, Incisive/Lingual canals)
    tf3_json = {
        "labels": {
            "0": "background",
            "1": "Lower_Jawbone",
            "2": "Upper_Jawbone",
            "3": "Left_Inferior_Alveolar_Canal",
            "4": "Right_Inferior_Alveolar_Canal",
            "43": "Incisive_Canal",
            "44": "Lingual_Canal",
            "45": "Tooth_36",
            "46": "Tooth_46",
            "47": "Pulp_36",
            "48": "Pulp_46",
            "49": "Lower_Left_First_Molar_Pulp",
            "50": "Dental_Implant_1",
        }
    }
    ids3 = parse_toothfairy_label_ids(tf3_json)
    assert ids3["mandible"] == 1
    assert ids3["l_canal"] == 3
    assert ids3["r_canal"] == 4
    assert ids3["lower_teeth"] == [45, 46]  # Pulp/Incisive/Lingual excluded!
    assert ids3["implants"] == [50]


def test_extract_toothfairy_structures_split_and_combined_fallback():
    lbl = np.zeros((4, 4, 10), dtype=np.uint8)
    lbl[1, 1, 2] = 3  # left
    lbl[1, 1, 8] = 4  # right
    lbl[2, 2, 5] = 1  # mandible
    lbl[3, 2, 5] = 45  # lower tooth
    lbl[3, 3, 7] = 50  # implant

    ids = {
        "mandible": 1,
        "r_canal": 4,
        "l_canal": 3,
        "combined_canal": None,
        "lower_teeth": [45],
        "implants": [50],
    }
    st = extract_toothfairy_structures(lbl, ids)
    assert st["gt_left"].sum() == 1 and st["gt_left"][1, 1, 2]
    assert st["gt_right"].sum() == 1 and st["gt_right"][1, 1, 8]
    assert st["mandible"].sum() == 1
    assert st["lower_teeth"].sum() == 1
    assert st["implants"].sum() == 1

    # Single combined canal fallback splits by X centroid in RAS+ (L < mid_x <= R)
    lbl_comb = np.zeros((4, 4, 10), dtype=np.uint8)
    lbl_comb[1, 1, 1] = 9
    lbl_comb[1, 1, 8] = 9
    st_comb = extract_toothfairy_structures(
        lbl_comb,
        {"mandible": None, "r_canal": None, "l_canal": None, "combined_canal": 9, "lower_teeth": [], "implants": []},
    )
    assert st_comb["gt_left"][1, 1, 1] and not st_comb["gt_left"][1, 1, 8]
    assert st_comb["gt_right"][1, 1, 8] and not st_comb["gt_right"][1, 1, 1]


def test_inspect_toothfairy_archive_on_synthetic_zip(tmp_path: Path):
    zip_path = tmp_path / "ToothFairy3_mini.zip"
    ds_json = {
        "labels": {
            "background": 0,
            "Lower Jawbone": 1,
            "Left Inferior Alveolar Canal": 3,
            "Right Inferior Alveolar Canal": 4,
            "Lower Left First Molar": 36,
        }
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ToothFairy3/dataset.json", json.dumps(ds_json))
        zf.writestr("ToothFairy3/imagesTr/ToothFairy3F_001_0000.nii.gz", b"dummy")
        zf.writestr("ToothFairy3/imagesTr/ToothFairy3P_001_0000.nii.gz", b"dummy")
        zf.writestr("ToothFairy3/labelsTr/ToothFairy3F_001.nii.gz", b"dummy")
        zf.writestr("ToothFairy3/labelsTr/ToothFairy3P_001.nii.gz", b"dummy")
        zf.writestr("__MACOSX/ToothFairy3/labelsTr/._ToothFairy3F_001.nii.gz", b"junk")

    info = inspect_toothfairy_archive(zip_path)
    assert info["format"] == "nii.gz"
    assert info["n_images"] == 2
    assert info["n_labels"] == 2
    assert info["n_matched_pairs"] == 2
    assert info["subset_counts"] == {"TF3F": 1, "TF3P": 1}
    assert info["label_ids"]["mandible"] == 1
    assert info["label_ids"]["r_canal"] == 4
    assert info["label_ids"]["l_canal"] == 3
    assert info["label_ids"]["lower_teeth"] == [36]


def test_cli_audit_toothfairy_parser_summary_cols_and_svg_dropout_note(tmp_path: Path):
    args = build_parser().parse_args([
        "audit-toothfairy",
        "--toothfairy-dir", "data/ToothFairy3.zip",
        "--pred-dir", "preds",
        "--out-dir", "out",
    ])
    assert args.command == "audit-toothfairy"
    assert args.pred_canal_labels == "5"

    rows = [
        {
            "dice_3d_pct": 88.0,
            "worst_window_max_unsafe_mm": 2.4,
            "mental10mm_unsafe_sup_max_mm": 1.1,
            "edentulous_unsafe_sup_max_mm": 0.9,
            "full_unsafe_sup_p95_mm": 1.8,
            "full_dropout_pct": 0.0,
        },
        {
            "dice_3d_pct": 0.0,
            "worst_window_max_unsafe_mm": float("nan"),
            "mental10mm_unsafe_sup_max_mm": float("nan"),
            "edentulous_unsafe_sup_max_mm": float("nan"),
            "full_unsafe_sup_p95_mm": float("nan"),
            "full_dropout_pct": 100.0,
        },
    ]
    df = summarize_cohort(rows)
    for col in ("min", "p10", "median", "p90", "worst_max"):
        assert col in df.columns

    w = df.loc[df["metric"] == "worst_window_max_unsafe_mm"].iloc[0]
    assert w["n_canals"] == 1
    assert w["min"] == pytest.approx(2.4)
    assert w["p10"] == pytest.approx(2.4)

    svg_path = plot_global_vs_local_safety_svg(rows, tmp_path / "dropout_note.svg")
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "1 canal(s) had 100% drop-out" in svg_text


def test_cmd_audit_toothfairy_end_to_end_with_stub_skip_and_subset_summary(tmp_path: Path, monkeypatch):
    from ian_safety.adapters.nifti import CanonicalVolume
    from ian_safety.cli import cmd_audit_toothfairy
    import ian_safety.cli as cli_mod
    import pandas as pd

    pred_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    pred_dir.mkdir()
    (pred_dir / "ToothFairy3F_001.nii.gz").write_bytes(b"pred1")
    (pred_dir / "ToothFairy3P_002.nii.gz").write_bytes(b"pred2")

    # Build a minimal valid bilateral canal volume (40 mm along Y at 1 mm isotropic)
    gt1 = np.zeros((24, 48, 32), dtype=np.uint8)
    gt1[10:13, 6:42, 22:25] = 4  # R canal (valid)
    gt1[10:13, 6:42, 7:10] = 3   # L canal (valid)
    gt1[6:18, 4:44, 5:27] = gt1[6:18, 4:44, 5:27]  # keep canals intact
    gt1[15:20, 10:40, 20:26] = np.where(gt1[15:20, 10:40, 20:26] == 0, 1, gt1[15:20, 10:40, 20:26])

    gt2 = np.zeros((24, 48, 32), dtype=np.uint8)
    gt2[10:13, 6:42, 22:25] = 4  # R canal (valid)
    gt2[10:12, 10:12, 8:10] = 3  # L canal degenerate stub (< 20 voxels)

    pr1 = np.zeros((24, 48, 32), dtype=np.uint8)
    pr1[10:13, 6:42, 22:25] = 5
    pr1[10:13, 6:42, 7:10] = 5

    pr2 = np.zeros((24, 48, 32), dtype=np.uint8)
    pr2[10:13, 6:42, 22:25] = 5

    lbl_ids = {"mandible": 1, "r_canal": 4, "l_canal": 3, "combined_canal": None, "lower_teeth": [], "implants": []}
    gt_vols = {
        "ToothFairy3F_001": CanonicalVolume(gt1, (1.0, 1.0, 1.0), ("R", "A", "S")),
        "ToothFairy3P_002": CanonicalVolume(gt2, (1.0, 1.0, 1.0), ("R", "A", "S")),
    }
    pr_vols = {
        "ToothFairy3F_001.nii.gz": CanonicalVolume(pr1, (1.0, 1.0, 1.0), ("R", "A", "S")),
        "ToothFairy3P_002.nii.gz": CanonicalVolume(pr2, (1.0, 1.0, 1.0), ("R", "A", "S")),
    }

    monkeypatch.setattr(
        cli_mod,
        "iter_toothfairy_gt_labels",
        lambda path, only_keys=None, max_scans=None: iter(
            [(k, v, lbl_ids) for k, v in gt_vols.items() if only_keys is None or k in only_keys]
        ),
    )
    monkeypatch.setattr(
        cli_mod,
        "load_volume_ras_zyx",
        lambda p: pr_vols[Path(p).name],
    )

    args = build_parser().parse_args([
        "audit-toothfairy",
        "--toothfairy-dir", str(tmp_path / "ToothFairy3.zip"),
        "--pred-dir", str(pred_dir),
        "--out-dir", str(out_dir),
    ])
    rc = cmd_audit_toothfairy(args)
    assert rc == 0
    assert (out_dir / "cohort_summary.csv").is_file()
    assert (out_dir / "cohort_summary_by_subset.csv").is_file()
    assert (out_dir / "per_canal_metrics.csv").is_file()
    assert (out_dir / "global_dice_vs_local_safety.svg").is_file()

    per_canal = pd.read_csv(out_dir / "per_canal_metrics.csv")
    assert len(per_canal) == 3  # 2 from TF3F + 1 from TF3P (degenerate L stub skipped)
    assert set(per_canal["cohort_subset"]) == {"TF3F", "TF3P"}

