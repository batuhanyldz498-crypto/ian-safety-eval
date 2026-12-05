"""3D physical-coordinate mandibular canal centerline extraction and 1 mm arch-aligned CPR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class CanalCenterline:
    """Arc-length parameterized 3D canal centerline in canonical RAS+ physical mm (Z, Y, X)."""

    arc_length_mm: np.ndarray      # (N,) 0.0, step_mm, ..., L_mm
    points_mm: np.ndarray          # (N, 3) physical (z, y, x) in mm
    tangents: np.ndarray           # (N, 3) unit 3D tangent (tz, ty, tx)
    horiz_tangents: np.ndarray     # (N, 3) unit horizontal arch tangent (0, ty, tx)
    buccolingual_axes: np.ndarray  # (N, 3) unit transverse axis (0, -tx, ty)
    is_body_station: np.ndarray    # (N,) bool: True in mandibular body (non-vertical ramus)


@dataclass(frozen=True)
class CrossSectionStation:
    """2D arch-aligned cross-sectional slice centered at a 1 mm canal station."""

    station_idx: int
    arc_length_mm: float
    center_mm: np.ndarray          # (3,) (z, y, x)
    is_body: bool
    u_coords_mm: np.ndarray        # (Nu,) bucco-lingual offsets in mm
    v_coords_mm: np.ndarray        # (Nv,) inferior->superior offsets in mm
    gt_canal_2d: np.ndarray        # (Nv, Nu) bool
    pred_canal_2d: np.ndarray      # (Nv, Nu) bool
    mandible_2d: np.ndarray | None # (Nv, Nu) bool or None
    lower_teeth_2d: np.ndarray | None  # (Nv, Nu) bool or None
    image_2d: np.ndarray | None = None # (Nv, Nu) float32 grayscale CBCT or None


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, n = label(mask > 0)
    if n <= 1:
        return mask > 0
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    return labeled == best


def _extract_geodesic_core_path_mm(
    canal_mask: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    max_nodes: int = 4000,
) -> np.ndarray:
    """Extract an ordered 3D core path (posterior -> anterior) in physical mm."""
    mask = np.asarray(canal_mask, dtype=bool)
    if not np.any(mask):
        raise ValueError("GT canal mask is empty.")

    dz, dy, dx = map(float, spacing_mm)
    spacing = np.array([dz, dy, dx], dtype=np.float64)

    # Distance transform keeps nodes centered inside the tubular canal
    edt = distance_transform_edt(mask, sampling=spacing)
    max_edt = float(edt.max())
    ridge = mask & (edt >= max(0.35 * max_edt, 0.5 * float(np.min(spacing))))
    if int(ridge.sum()) < 8:
        ridge = mask

    coords_vox = np.argwhere(ridge)
    pts_mm = coords_vox.astype(np.float64) * spacing[None, :]

    # Deterministic voxel-stride subsampling if a very large/thick canal exceeds max_nodes
    if len(pts_mm) > max_nodes:
        step = max(1, len(pts_mm) // max_nodes)
        pts_mm = pts_mm[::step]

    n = len(pts_mm)
    if n < 3:
        order = np.argsort(pts_mm[:, 1])
        return pts_mm[order]

    # Build sparse k-NN graph in physical mm
    tree = cKDTree(pts_mm)
    k = min(14, n)
    dists, nbrs = tree.query(pts_mm, k=k)

    rows = np.repeat(np.arange(n), k - 1)
    cols = nbrs[:, 1:].ravel()
    w = dists[:, 1:].ravel()
    # Keep local edges up to 3.5 mm (or at least 3 nearest neighbors to guarantee connectivity)
    radius_cap = max(3.5, 4.0 * float(np.max(spacing)))
    local_mask = (w <= radius_cap) | (np.tile(np.arange(k - 1), n) < 3)
    graph = csr_matrix((w[local_mask], (rows[local_mask], cols[local_mask])), shape=(n, n))
    graph = graph.maximum(graph.T)

    # Check connected components and bridge if fragmented
    from scipy.sparse.csgraph import connected_components

    n_comp, comp_labels = connected_components(graph, directed=False)
    if n_comp > 1:
        extra_r, extra_c, extra_w = [], [], []
        # Connect each smaller component to the closest point in component 0 (largest)
        comp_counts = np.bincount(comp_labels)
        main_comp = int(np.argmax(comp_counts))
        main_idx = np.where(comp_labels == main_comp)[0]
        main_tree = cKDTree(pts_mm[main_idx])
        for cid in range(n_comp):
            if cid == main_comp:
                continue
            c_idx = np.where(comp_labels == cid)[0]
            d_c, nearest_main = main_tree.query(pts_mm[c_idx], k=1)
            best_local = int(np.argmin(d_c))
            u = int(c_idx[best_local])
            v = int(main_idx[int(nearest_main[best_local])])
            dist_uv = float(d_c[best_local])
            extra_r.extend([u, v])
            extra_c.extend([v, u])
            extra_w.extend([dist_uv, dist_uv])
        bridge = csr_matrix((extra_w, (extra_r, extra_c)), shape=(n, n))
        graph = graph + bridge

    # Double-Dijkstra tree diameter finds true tube endpoints even under 90-deg ramus bend
    seed_idx = int(np.argmin(pts_mm[:, 1]))  # posterior-most voxel
    d1 = shortest_path(graph, directed=False, indices=seed_idx)
    ep_a = int(np.argmax(np.where(np.isfinite(d1), d1, -1.0)))
    d2, preds = shortest_path(graph, directed=False, indices=ep_a, return_predecessors=True)
    ep_b = int(np.argmax(np.where(np.isfinite(d2), d2, -1.0)))

    # Reconstruct path ep_a -> ep_b
    path_idx = []
    cur = ep_b
    guard = 0
    while cur != -9999 and cur != ep_a and guard <= n:
        path_idx.append(cur)
        cur = int(preds[cur])
        guard += 1
    path_idx.append(ep_a)
    path_idx.reverse()
    path_mm = pts_mm[np.array(path_idx, dtype=int)]

    # Orient strictly posterior (low Y) -> anterior (high Y, mental foramen)
    if path_mm[-1, 1] < path_mm[0, 1]:
        path_mm = path_mm[::-1].copy()
    return path_mm


def extract_ordered_centerline_mm(
    canal_mask: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    step_mm: float = 1.0,
    smooth_sigma_mm: float = 2.0,
) -> CanalCenterline:
    """Extract a 1 mm arc-length parameterized smooth centerline in canonical RAS+ mm."""
    raw_path = _extract_geodesic_core_path_mm(canal_mask, spacing_mm=spacing_mm)
    if len(raw_path) < 2:
        raise ValueError("GT canal path too short to parameterize (<2 points).")

    # Cumulative arc length along raw core path
    diffs = np.diff(raw_path, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seg_lens > 1e-6])
    raw_path = raw_path[keep]
    seg_lens = np.linalg.norm(np.diff(raw_path, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])
    if total_len < step_mm:
        raise ValueError(f"GT canal length ({total_len:.2f} mm) is shorter than step_mm ({step_mm}).")

    # Resample on fine uniform 0.5 mm grid, smooth in physical coordinates, then sample every step_mm
    fine_step = min(0.5, step_mm / 2.0)
    s_fine = np.arange(0.0, total_len + 1e-6, fine_step)
    s_fine[-1] = min(s_fine[-1], total_len)
    pts_fine = np.column_stack([
        interp1d(cum_s, raw_path[:, d], kind="linear")(s_fine) for d in range(3)
    ])

    if smooth_sigma_mm > 0.0 and len(pts_fine) >= 5:
        sigma_pts = smooth_sigma_mm / fine_step
        pts_smooth = np.column_stack([
            gaussian_filter1d(pts_fine[:, d], sigma=sigma_pts, mode="nearest")
            for d in range(3)
        ])
        # Preserve exact endpoints
        pts_smooth[0] = pts_fine[0]
        pts_smooth[-1] = pts_fine[-1]
    else:
        pts_smooth = pts_fine

    # Recompute exact arc length after smoothing and resample at exact step_mm intervals
    s_smooth = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_smooth, axis=0), axis=1))])
    smooth_len = float(s_smooth[-1])
    arc_s = np.arange(0.0, smooth_len + 1e-6, step_mm)
    if arc_s[-1] > smooth_len:
        arc_s = arc_s[:-1]
    if len(arc_s) < 2:
        arc_s = np.array([0.0, smooth_len], dtype=np.float64)

    points_mm = np.column_stack([
        interp1d(s_smooth, pts_smooth[:, d], kind="linear")(arc_s) for d in range(3)
    ])

    # Compute 3D tangents, horizontal arch tangents, and bucco-lingual normals
    grad = np.gradient(points_mm, arc_s, axis=0)
    gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
    tangents = grad / np.maximum(gnorm, 1e-8)

    # Mandibular body stations have predominantly horizontal trajectory (|tz| <= 0.60)
    is_body = np.abs(tangents[:, 0]) <= 0.60

    # Horizontal arch tangent (0, ty, tx); smoothly borrow nearest body tangent in steep ramus
    horiz = np.zeros_like(tangents)
    horiz[:, 1:] = tangents[:, 1:]
    hnorm = np.linalg.norm(horiz[:, 1:], axis=1)
    valid_h = hnorm >= 0.20
    if np.any(valid_h):
        horiz[valid_h] = horiz[valid_h] / hnorm[valid_h, None]
        # Nearest-neighbor fill for vertical ramus stations
        valid_idx = np.where(valid_h)[0]
        for i in range(len(arc_s)):
            if not valid_h[i]:
                nearest = valid_idx[int(np.argmin(np.abs(valid_idx - i)))]
                horiz[i] = horiz[nearest]
    else:
        horiz[:, 1] = 1.0

    # Bucco-lingual unit normal in the axial plane: e_z x t_xy = [0, -tx, ty]
    bl_axes = np.zeros_like(horiz)
    bl_axes[:, 1] = -horiz[:, 2]
    bl_axes[:, 2] = horiz[:, 1]
    bl_norm = np.linalg.norm(bl_axes, axis=1, keepdims=True)
    bl_axes = bl_axes / np.maximum(bl_norm, 1e-8)

    return CanalCenterline(
        arc_length_mm=arc_s,
        points_mm=points_mm,
        tangents=tangents,
        horiz_tangents=horiz,
        buccolingual_axes=bl_axes,
        is_body_station=is_body,
    )


def sample_cross_sections(
    centerline: CanalCenterline,
    gt_canal: np.ndarray,
    pred_canal: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    mandible_mask: np.ndarray | None = None,
    lower_teeth_mask: np.ndarray | None = None,
    image_zyx: np.ndarray | None = None,
    u_half_mm: float = 10.0,
    v_inf_mm: float = 8.0,
    v_sup_mm: float = 28.0,
    inplane_res_mm: float = 0.25,
) -> list[CrossSectionStation]:
    """Sample 2D arch-aligned cross-sectional planes P(s) at every 1 mm station."""
    dz, dy, dx = map(float, spacing_mm)
    inv_spacing = np.array([1.0 / dz, 1.0 / dy, 1.0 / dx], dtype=np.float64)

    u_coords = np.arange(-u_half_mm, u_half_mm + 1e-6, inplane_res_mm, dtype=np.float64)
    v_coords = np.arange(-v_inf_mm, v_sup_mm + 1e-6, inplane_res_mm, dtype=np.float64)
    vv, uu = np.meshgrid(v_coords, u_coords, indexing="ij")  # (Nv, Nu)

    gt_u8 = (np.asarray(gt_canal) > 0).astype(np.uint8)
    pr_u8 = (np.asarray(pred_canal) > 0).astype(np.uint8)
    mb_u8 = (np.asarray(mandible_mask) > 0).astype(np.uint8) if mandible_mask is not None else None
    lt_u8 = (np.asarray(lower_teeth_mask) > 0).astype(np.uint8) if lower_teeth_mask is not None else None
    img_f32 = np.asarray(image_zyx, dtype=np.float32) if image_zyx is not None else None

    e_z = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    stations: list[CrossSectionStation] = []

    for i in range(len(centerline.arc_length_mm)):
        c = centerline.points_mm[i]
        n_bl = centerline.buccolingual_axes[i]
        # Physical grid coordinates (3, Nv, Nu)
        pz = c[0] + vv * e_z[0] + uu * n_bl[0]
        py = c[1] + vv * e_z[1] + uu * n_bl[1]
        px = c[2] + vv * e_z[2] + uu * n_bl[2]
        vox_coords = np.array([pz * inv_spacing[0], py * inv_spacing[1], px * inv_spacing[2]])

        gt_2d = map_coordinates(gt_u8, vox_coords, order=0, mode="constant", cval=0) > 0
        pr_2d = map_coordinates(pr_u8, vox_coords, order=0, mode="constant", cval=0) > 0
        mb_2d = (
            map_coordinates(mb_u8, vox_coords, order=0, mode="constant", cval=0) > 0
            if mb_u8 is not None
            else None
        )
        lt_2d = (
            map_coordinates(lt_u8, vox_coords, order=0, mode="constant", cval=0) > 0
            if lt_u8 is not None
            else None
        )
        img_2d = (
            map_coordinates(img_f32, vox_coords, order=1, mode="nearest")
            if img_f32 is not None
            else None
        )

        stations.append(
            CrossSectionStation(
                station_idx=i,
                arc_length_mm=float(centerline.arc_length_mm[i]),
                center_mm=c.copy(),
                is_body=bool(centerline.is_body_station[i]),
                u_coords_mm=u_coords,
                v_coords_mm=v_coords,
                gt_canal_2d=gt_2d,
                pred_canal_2d=pr_2d,
                mandible_2d=mb_2d,
                lower_teeth_2d=lt_2d,
                image_2d=img_2d,
            )
        )
    return stations
