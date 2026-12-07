"""Prediction-only scores, followed by separate reference-based outcome measurement."""

import numpy as np
import pandas as pd

from ian_safety.adapters.nifti import load_nifti_ras_zyx
from ian_safety.adapters.toothfairy import extract_toothfairy_structures
from ian_safety.geometry import extract_ordered_centerline_mm, sample_cross_sections
from ian_safety.metrics import _roof_v_mm, evaluate_scan_bilateral


def grid(path):
    """Check alignment in physical space. Stage 1 assumes rectilinear RAS+ axes."""
    import nibabel as nib

    img = nib.load(path)
    aff = img.affine
    if (
        len(img.shape) != 3
        or not np.isfinite(aff).all()
        or img.header.get_xyzt_units()[0] not in ("mm", "unknown")
    ):
        raise ValueError("Expected a finite 3D millimetre grid")
    axes = nib.orientations.io_orientation(aff)
    canonical = aff @ nib.orientations.inv_ornt_aff(axes, img.shape)
    order = np.argsort(axes[:, 0])
    spacing = np.asarray(img.header.get_zooms())[order]
    if not np.allclose(canonical[:3, :3], np.diag(spacing), rtol=0, atol=1e-5):
        raise ValueError("Oblique/sheared image. Review the geometry before measuring roof Z")
    return tuple(np.asarray(img.shape)[order]), canonical


def check_grids(paths):
    shape, aff = grid(paths[0])
    for path in paths[1:]:
        other_shape, other = grid(path)
        if (
            shape != other_shape
            or not np.allclose(aff[:3, :3], other[:3, :3], atol=1e-5, rtol=0)
            or not np.allclose(aff[:3, 3], other[:3, 3], atol=1e-3, rtol=0)
        ):
            raise ValueError("Image, reference and predictions must have the same physical grid")


def roofs(line, mask, spacing):
    # u and v bins inside the corridor are identical to the Stage-1 bins.
    stations = sample_cross_sections(line, mask, mask, spacing, u_half_mm=6.0)
    return np.array(
        [
            st.center_mm[0] + _roof_v_mm(st.pred_canal_2d, st.u_coords_mm, st.v_coords_mm, 6.0)
            for st in stations
        ]
    )


SCORE_COLS = [
    "side",
    "p_idx",
    "pred_body",
    "z_mm",
    "y_mm",
    "x_mm",
    "tta_roof_mm",
    "n_present",
    "std_mm",
    "missing",
]


def prediction_scores(tta, views, spacing):
    """No reference inputs. Coordinates are relative to the canonical image origin."""
    if len(views) < 2 or any(v.shape != tta.shape for v in views):
        raise ValueError("Need co-registered mirror views")
    count_x = (tta == 2).sum(axis=(0, 1))
    cols = SCORE_COLS + [f"view_{i}_roof_mm" for i in range(len(views))]
    rows, status = [], {}
    if not count_x.any():
        return pd.DataFrame(columns=cols), {"L": "no_mandible", "R": "no_mandible"}
    x = np.arange(tta.shape[-1])
    right = x >= np.average(x, weights=count_x)
    for side, half in [("R", right), ("L", ~right)]:
        summary_mask = (tta == 5) & half
        if np.count_nonzero(summary_mask) < 20:
            status[side] = "absent_or_stub"
            continue
        try:
            line = extract_ordered_centerline_mm(summary_mask, spacing)
        except ValueError:
            status[side] = "no_path"
            continue
        status[side] = "localized"
        pred_z = roofs(line, summary_mask, spacing)
        z = np.array([roofs(line, v & half, spacing) for v in views])
        for i, pt in enumerate(line.points_mm):
            n = int(np.isfinite(z[:, i]).sum())
            missing = n != len(views) or not np.isfinite(pred_z[i])
            sd = round(float(np.std(z[:, i], ddof=0)), 6) if not missing else np.nan
            rows.append(
                [side, i, bool(line.is_body_station[i]), *pt, pred_z[i], n, sd, missing, *z[:, i]]
            )
    return pd.DataFrame(rows, columns=cols), status


def localize(point, scores):
    """Nearest ipsilateral XY station within 2 mm. Do not use roof Z for matching."""
    if scores.empty:
        return None
    dist = np.linalg.norm(scores[["y_mm", "x_mm"]].to_numpy() - point[1:], axis=1)
    k = int(dist.argmin())
    if dist[k] > 2.0:
        return None
    row = scores.iloc[k]
    ambiguous = (np.abs(scores.p_idx - row.p_idx) > 4) & (dist <= dist[k] + 0.5)
    if ambiguous.any():
        return None
    return row


def audit(tag, image, label, cached, native, views, ids, expected):
    """Return private research tables. 'cached' and 'identity' are distinct comparators."""
    check_grids([image, label, cached, native, *views])
    agg = load_nifti_ras_zyx(native)
    masks = [load_nifti_ras_zyx(p).data_zyx == 5 for p in views]
    scores, status = prediction_scores(agg.data_zyx, masks, agg.spacing_zyx_mm)
    identity = masks[0]
    del masks
    historical = load_nifti_ras_zyx(cached).data_zyx == 5
    changed = int(np.count_nonzero(identity != historical))
    gt = load_nifti_ras_zyx(label)
    ref = extract_toothfairy_structures(gt.data_zyx, ids)
    r, l = ref["gt_right"], ref["gt_left"]
    if min(r.sum(), l.sum()) < 20 or np.where(r)[2].mean() <= np.where(l)[2].mean():
        raise ValueError(f"{tag}: review RAS laterality and bilateral annotation")
    if not ref["mandible"].any():
        raise ValueError(f"{tag}: no reference mandible")

    def evaluate(mask):
        canals, stations = evaluate_scan_bilateral(
            r,
            l,
            mask,
            gt.spacing_zyx_mm,
            scan_tag=tag,
            mandible_mask=ref["mandible"],
            lower_teeth_mask=ref["lower_teeth"],
        )
        return pd.DataFrame(canals).set_index("side"), pd.DataFrame(stations).set_index(
            ["side", "station_idx"], verify_integrity=True
        )

    prior = evaluate(historical)
    # Reject a swapped anonymous tag or stale source, even if the subset name agrees.
    # Material metrics were added late in Stage 1, so older caches can lack them.
    for col in prior[0].columns.intersection(expected.columns).difference(["scan_tag"]):
        if not np.allclose(
            prior[0][col], expected.loc[prior[0].index, col], equal_nan=True, rtol=0, atol=1e-4
        ):
            raise ValueError(f"{tag}: cached baseline disagrees with Stage-1B CSV on {col}")
    results = {
        "cached": prior,
        "identity": prior if not changed else evaluate(identity),
        "tta": evaluate(agg.data_zyx == 5),
    }
    tables = []
    stations = prior[1][
        ["arc_length_mm", "is_body", "is_edentulous_roi", "is_mental_zone", "gt_roof_v_mm"]
    ].copy()
    for arm, (canals, loc) in results.items():
        if not loc.index.equals(stations.index):
            raise ValueError("Reference stations changed between arms")
        tables.append(canals.assign(arm=arm).reset_index())
        for col in ("is_dropout", "signed_sup_err_mm", "unsafe_material_plan_flip"):
            stations[f"{arm}_{col}"] = loc[col]
    anchors = []
    for side, canal in [("R", r), ("L", l)]:
        points = extract_ordered_centerline_mm(canal, gt.spacing_zyx_mm).points_mm
        same_side = scores[scores.side == side]
        for idx in stations.loc[side].index:
            row = localize(points[idx], same_side)
            anchors.append((side, idx, int(row.p_idx) if row is not None else -1))
    index = pd.DataFrame(anchors, columns=["side", "station_idx", "p_idx"])
    stations = stations.reset_index().merge(index, validate="one_to_one")
    canals = pd.concat(tables, ignore_index=True)
    canals["identity_changed_voxels_scan"] = changed
    canals["path_status"] = canals.side.map(status)
    return {
        "canals": canals,
        "stations": stations.assign(scan_tag=tag),
        "scores": scores.assign(scan_tag=tag),
    }
