"""Dual-tier local implant-site ROI identification (edentulous gaps, mental zone, sliding window)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class EdentulousZone:
    """A contiguous posterior mandibular ridge segment without overlying teeth."""

    start_idx: int
    end_idx: int          # inclusive station index
    start_arc_mm: float
    end_arc_mm: float
    length_mm: float


def detect_edentulous_station_mask(
    station_rows: Sequence[Dict[str, float]],
    *,
    min_gap_mm: float = 5.0,
    min_bone_height_mm: float = 4.0,
    step_mm: float = 1.0,
) -> tuple[np.ndarray, List[EdentulousZone]]:
    """Identify tooth-free mandibular-body stations (named "edentulous" in outputs).

    These are auto-detected from reference labels, include retromolar bone and are not
    validated implant sites. A station is tooth-free if:
    1. It lies in the mandibular body (`is_body == True`),
    2. Intact alveolar mandible bone exists above the GT canal (`gt_crest_height_mm >= min_bone_height_mm`),
    3. No lower tooth root/crown occupies the superior corridor above the canal (`has_overlying_tooth == False`),
    4. It belongs to a contiguous run of at least `min_gap_mm` (minimum implant mesio-distal width).
    """
    n = len(station_rows)
    if n == 0:
        return np.zeros(0, dtype=bool), []

    raw = np.zeros(n, dtype=bool)
    for i, r in enumerate(station_rows):
        if not bool(r.get("is_body", False)):
            continue
        if not bool(r.get("has_teeth_mask", False)) or not bool(r.get("has_mandible_mask", False)):
            continue
        h_gt = float(r.get("gt_crest_height_mm", np.nan))
        has_tooth = bool(r.get("has_overlying_tooth", True))
        if np.isfinite(h_gt) and h_gt >= min_bone_height_mm and not has_tooth:
            raw[i] = True

    min_len_stations = max(1, int(round(min_gap_mm / step_mm)))
    final_mask = np.zeros(n, dtype=bool)
    zones: List[EdentulousZone] = []

    i = 0
    while i < n:
        if not raw[i]:
            i += 1
            continue
        j = i
        while j < n and raw[j]:
            j += 1
        run_len = j - i
        if run_len >= min_len_stations:
            final_mask[i:j] = True
            s0 = float(station_rows[i]["arc_length_mm"])
            s1 = float(station_rows[j - 1]["arc_length_mm"])
            zones.append(
                EdentulousZone(
                    start_idx=i,
                    end_idx=j - 1,
                    start_arc_mm=s0,
                    end_arc_mm=s1,
                    length_mm=float(s1 - s0 + step_mm),
                )
            )
        i = j

    return final_mask, zones


def detect_mental_foramen_zone_mask(
    station_rows: Sequence[Dict[str, float]],
    *,
    zone_length_mm: float = 10.0,
) -> np.ndarray:
    """Flag the anterior-most `zone_length_mm` of the canal (mental foramen / anterior loop zone)."""
    n = len(station_rows)
    if n == 0:
        return np.zeros(0, dtype=bool)
    arc = np.array([float(r["arc_length_mm"]) for r in station_rows], dtype=np.float64)
    max_s = float(arc[-1])
    return arc >= (max_s - zone_length_mm - 1e-6)


def compute_sliding_window_worst_case(
    station_rows: Sequence[Dict[str, float]],
    *,
    window_mm: float = 10.0,
    step_mm: float = 1.0,
    body_only: bool = True,
) -> Dict[str, float]:
    """Slide a `window_mm` arc-length window across stations and return worst-window clinical risks."""
    if not station_rows:
        return {
            "worst_window_max_unsafe_mm": float("nan"),
            "worst_window_mean_unsafe_mm": float("nan"),
            "worst_window_p95_abs_sup_mm": float("nan"),
            "worst_window_dropout_pct": float("nan"),
            "worst_window_plan_flip_pct": float("nan"),
            "worst_window_material_plan_flip_pct": float("nan"),
            "worst_window_start_arc_mm": float("nan"),
        }

    subset = [r for r in station_rows if (not body_only or bool(r.get("is_body", True)))]
    if len(subset) < 2:
        subset = list(station_rows)

    win_n = max(1, min(len(subset), int(round(window_mm / step_mm)) + 1))

    best_max_unsafe = -1.0
    best_mean_unsafe = -1.0
    best_p95_abs = -1.0
    best_dropout = -1.0
    best_flip = -1.0
    best_mat_flip = -1.0
    best_start_s = float(subset[0]["arc_length_mm"])

    for start in range(0, len(subset) - win_n + 1):
        win = subset[start : start + win_n]
        dropouts = np.array([1.0 if bool(r["is_dropout"]) else 0.0 for r in win], dtype=np.float64)
        drop_pct = float(100.0 * np.mean(dropouts))
        if drop_pct > best_dropout:
            best_dropout = drop_pct

        unsafe = np.array([float(r["unsafe_sup_err_mm"]) for r in win if np.isfinite(r["unsafe_sup_err_mm"])], dtype=np.float64)
        abs_sup = np.array([abs(float(r["signed_sup_err_mm"])) for r in win if np.isfinite(r["signed_sup_err_mm"])], dtype=np.float64)
        flips = np.array([1.0 if bool(r["unsafe_plan_flip"]) else 0.0 for r in win if r["unsafe_plan_flip"] is not None], dtype=np.float64)
        mat_flips = np.array(
            [1.0 if bool(r.get("unsafe_material_plan_flip")) else 0.0 for r in win if r.get("unsafe_material_plan_flip") is not None],
            dtype=np.float64,
        )

        if len(unsafe) > 0:
            cur_max = float(np.max(unsafe))
            cur_mean = float(np.mean(unsafe))
            if cur_max > best_max_unsafe:
                best_max_unsafe = cur_max
                best_start_s = float(win[0]["arc_length_mm"])
            if cur_mean > best_mean_unsafe:
                best_mean_unsafe = cur_mean
        if len(abs_sup) > 0:
            cur_p95 = float(np.percentile(abs_sup, 95))
            if cur_p95 > best_p95_abs:
                best_p95_abs = cur_p95
        if len(flips) > 0:
            cur_flip = float(100.0 * np.mean(flips))
            if cur_flip > best_flip:
                best_flip = cur_flip
        if len(mat_flips) > 0:
            cur_mat_flip = float(100.0 * np.mean(mat_flips))
            if cur_mat_flip > best_mat_flip:
                best_mat_flip = cur_mat_flip

    return {
        "worst_window_max_unsafe_mm": best_max_unsafe if best_max_unsafe >= 0.0 else float("nan"),
        "worst_window_mean_unsafe_mm": best_mean_unsafe if best_mean_unsafe >= 0.0 else float("nan"),
        "worst_window_p95_abs_sup_mm": best_p95_abs if best_p95_abs >= 0.0 else float("nan"),
        "worst_window_dropout_pct": best_dropout if best_dropout >= 0.0 else float("nan"),
        "worst_window_plan_flip_pct": best_flip if best_flip >= 0.0 else float("nan"),
        "worst_window_material_plan_flip_pct": best_mat_flip if best_mat_flip >= 0.0 else float("nan"),
        "worst_window_start_arc_mm": best_start_s,
    }
