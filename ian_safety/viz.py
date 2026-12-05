"""Publication-grade CBCT cross-sectional failure montage, safety ribbons, and forensic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ian_safety.adapters.nifti import extract_pred_canal_mask
from ian_safety.adapters.toothfairy import (
    extract_toothfairy_structures,
    load_toothfairy_case_triplet,
    resolve_toothfairy_scan_tags,
)
from ian_safety.geometry import (
    CrossSectionStation,
    extract_ordered_centerline_mm,
    sample_cross_sections,
)
from ian_safety.metrics import evaluate_single_canal, split_bilateral_prediction


def _save_figure(fig: Any, out_path: Path) -> Path:
    import matplotlib.pyplot as plt

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fmt = "svg" if out_p.suffix.lower() == ".svg" else "png"
    kwargs: Dict[str, Any] = {
        "format": fmt,
        "facecolor": "#FFFFFF",
        "bbox_inches": "tight",
        "pad_inches": 0.18,
    }
    if fmt == "png":
        kwargs["dpi"] = 300
    fig.savefig(out_p, **kwargs)
    plt.close(fig)
    return out_p


def _contiguous_true_spans(arc: np.ndarray, flags: np.ndarray, step_fallback: float = 1.0) -> List[Tuple[float, float]]:
    spans: List[Tuple[float, float]] = []
    n = len(arc)
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        left = float(arc[i]) - 0.5 * step_fallback
        right = float(arc[j - 1]) + 0.5 * step_fallback
        spans.append((left, right))
        i = j
    return spans


def plot_cpr_failure_montage(
    panels: Sequence[Dict[str, Any]],
    out_path: Path,
    title: str = "CBCT Arch-Aligned Cross-Sections: High Global Dice Can Hide Local Implant-Site Nerve Risk",
) -> Path:
    """Render a multi-panel montage of 1 mm arch-aligned CBCT cross-sections with GT/Pred/Crest/Implant overlays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    if not panels:
        raise ValueError("plot_cpr_failure_montage requires at least 1 panel.")

    n_panels = len(panels)
    if n_panels <= 3:
        nrows, ncols = 1, n_panels
        figsize = (4.9 * n_panels, 5.4)
    else:
        nrows, ncols = 2, 2
        figsize = (10.8, 9.8)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor="#FFFFFF", squeeze=False)
    flat_axes = list(axes.ravel())

    for idx, ax in enumerate(flat_axes):
        if idx >= n_panels:
            ax.axis("off")
            continue

        panel = panels[idx]
        st: CrossSectionStation = panel["station"]
        row: Dict[str, Any] = panel.get("row", {})
        u = st.u_coords_mm
        v = st.v_coords_mm
        extent = [float(u[0]), float(u[-1]), float(v[0]), float(v[-1])]

        if st.image_2d is not None and np.any(np.isfinite(st.image_2d)):
            finite = st.image_2d[np.isfinite(st.image_2d)]
            lo, hi = np.percentile(finite, [2.0, 99.5])
            if hi <= lo:
                hi = lo + 1.0
            ax.imshow(
                st.image_2d,
                origin="lower",
                extent=extent,
                cmap="gray",
                vmin=float(lo),
                vmax=float(hi),
                aspect="equal",
                interpolation="bilinear",
                zorder=1,
            )
        else:
            backdrop = np.full(st.gt_canal_2d.shape, 0.12, dtype=np.float32)
            if st.mandible_2d is not None:
                backdrop[st.mandible_2d] = 0.42
            if st.lower_teeth_2d is not None:
                backdrop[st.lower_teeth_2d] = 0.72
            ax.imshow(
                backdrop,
                origin="lower",
                extent=extent,
                cmap="slate" if "slate" in plt.colormaps() else "gray",
                vmin=0.0,
                vmax=1.0,
                aspect="equal",
                zorder=1,
            )

        if np.any(st.gt_canal_2d):
            ax.contour(u, v, st.gt_canal_2d.astype(float), levels=[0.5], colors=["#22C55E"], linewidths=1.9, zorder=4)
        if np.any(st.pred_canal_2d):
            ax.contour(u, v, st.pred_canal_2d.astype(float), levels=[0.5], colors=["#F97316"], linewidths=1.9, zorder=5)

        gt_roof = float(row.get("gt_roof_v_mm", np.nan))
        pr_roof = float(row.get("pred_roof_v_mm", np.nan))
        crest_v = float(row.get("crest_v_mm", np.nan))
        is_dropout = bool(row.get("is_dropout", False)) or not np.any(st.pred_canal_2d)

        if np.isfinite(crest_v):
            ax.plot([-6.0, 6.0], [crest_v, crest_v], color="#FACC15", linestyle="--", lw=1.6, zorder=6)
            if bool(row.get("unsafe_plan_flip", False)):
                pr_crest_h = float(row.get("pred_crest_height_mm", np.nan))
                imp_len = 10.0 if (np.isfinite(pr_crest_h) and (pr_crest_h - 2.0) >= 10.0) else 8.0
                imp_w = 4.0
                imp_rect = Rectangle(
                    (-0.5 * imp_w, crest_v - imp_len),
                    imp_w,
                    imp_len,
                    facecolor="#38BDF8",
                    alpha=0.24,
                    edgecolor="#0284C7",
                    linewidth=1.3,
                    zorder=3,
                )
                buf_rect = Rectangle(
                    (-0.5 * imp_w, crest_v - imp_len - 2.0),
                    imp_w,
                    2.0,
                    facecolor="#EF4444",
                    alpha=0.25,
                    edgecolor="#DC2626",
                    linestyle=":",
                    linewidth=1.1,
                    zorder=3,
                )
                ax.add_patch(imp_rect)
                ax.add_patch(buf_rect)

        if np.isfinite(gt_roof):
            ax.plot([-2.8, 2.8], [gt_roof, gt_roof], color="#22C55E", lw=1.2, alpha=0.85, zorder=6)

        if is_dropout:
            ax.text(
                0.04,
                0.08,
                "CANAL DROP-OUT",
                transform=ax.transAxes,
                fontsize=8.5,
                fontweight="bold",
                color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#DC2626", edgecolor="#7F1D1D", alpha=0.92),
                zorder=8,
            )
        elif np.isfinite(gt_roof) and np.isfinite(pr_roof):
            ax.plot([-2.8, 2.8], [pr_roof, pr_roof], color="#F97316", lw=1.2, alpha=0.85, zorder=6)
            signed_sup = float(row.get("signed_sup_err_mm", pr_roof - gt_roof))
            x_bar = 3.2
            ax.plot([x_bar, x_bar], [pr_roof, gt_roof], color="#EF4444", lw=2.0, zorder=7)
            ax.plot([x_bar - 0.5, x_bar + 0.5], [gt_roof, gt_roof], color="#EF4444", lw=1.6, zorder=7)
            ax.plot([x_bar - 0.5, x_bar + 0.5], [pr_roof, pr_roof], color="#EF4444", lw=1.6, zorder=7)
            y_mid = 0.5 * (gt_roof + pr_roof)
            ax.text(
                x_bar + 0.7,
                y_mid,
                f"e_sup\n{signed_sup:+.2f} mm",
                fontsize=7.8,
                fontweight="bold",
                color="#FEE2E2",
                va="center",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#7F1D1D", edgecolor="#EF4444", alpha=0.9),
                zorder=8,
            )

        y_lo = max(float(v[0]), (gt_roof - 6.5) if np.isfinite(gt_roof) else float(v[0]))
        y_top_ref = crest_v if np.isfinite(crest_v) else ((gt_roof + 14.0) if np.isfinite(gt_roof) else float(v[-1]))
        y_hi = min(float(v[-1]), max(y_top_ref + 3.0, y_lo + 14.0))
        ax.set_xlim(-9.5, 9.5)
        ax.set_ylim(y_lo, y_hi)

        p_title = str(panel.get("panel_title", f"Station s={st.arc_length_mm:.0f} mm"))
        p_sub = str(panel.get("subtitle", ""))
        ax.set_title(f"{p_title}\n{p_sub}" if p_sub else p_title, fontsize=8.6, fontweight="bold", loc="left")
        ax.set_xlabel("Bucco-Lingual Offset u (mm)", fontsize=8.5)
        ax.set_ylabel("Superior-Inferior Offset v (mm)", fontsize=8.5)
        ax.tick_params(labelsize=8.0)

    handles = [
        Line2D([0], [0], color="#22C55E", lw=2.0, label="GT Canal"),
        Line2D([0], [0], color="#F97316", lw=2.0, label="Predicted Canal"),
        Line2D([0], [0], color="#FACC15", lw=1.8, linestyle="--", label="Alveolar Crest"),
        Line2D([0], [0], color="#EF4444", lw=2.2, label="Roof Error (e_sup)"),
        Patch(facecolor="#38BDF8", alpha=0.35, edgecolor="#0284C7", label="Simulated Implant + 2 mm Buffer (Plan Flip)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.3)
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.94])
    return _save_figure(fig, out_path)


def plot_canal_safety_ribbon(
    station_rows: Sequence[Dict[str, Any]],
    canal_summary: Dict[str, Any],
    out_path: Path,
    title: str | None = None,
) -> Path:
    """Plot a two-track along-the-canal safety profile: residual crest height & signed roof error vs. arc length."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if not station_rows:
        raise ValueError("plot_canal_safety_ribbon requires non-empty station_rows.")

    arc = np.array([float(r["arc_length_mm"]) for r in station_rows], dtype=np.float64)
    is_body = np.array([bool(r.get("is_body", True)) for r in station_rows], dtype=bool)
    is_edent = np.array([bool(r.get("is_edentulous_roi", False)) for r in station_rows], dtype=bool)
    is_mental = np.array([bool(r.get("is_mental_zone", False)) for r in station_rows], dtype=bool)
    is_drop = np.array([bool(r.get("is_dropout", False)) for r in station_rows], dtype=bool)
    h_gt = np.array([float(r.get("gt_crest_height_mm", np.nan)) for r in station_rows], dtype=np.float64)
    h_pr = np.array([float(r.get("pred_crest_height_mm", np.nan)) for r in station_rows], dtype=np.float64)
    e_sup = np.array([float(r.get("signed_sup_err_mm", np.nan)) for r in station_rows], dtype=np.float64)
    raw_flip = np.array([bool(r.get("unsafe_plan_flip")) for r in station_rows], dtype=bool)
    mat_flip = np.array([bool(r.get("unsafe_material_plan_flip")) for r in station_rows], dtype=bool)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11.0, 5.8), sharex=True, facecolor="#FFFFFF")

    ramus_spans = _contiguous_true_spans(arc, ~is_body)
    edent_spans = _contiguous_true_spans(arc, is_edent)
    mental_spans = _contiguous_true_spans(arc, is_mental)

    for ax in (ax_top, ax_bot):
        for a0, a1 in ramus_spans:
            ax.axvspan(a0, a1, color="#E2E8F0", alpha=0.55, zorder=0)
        for a0, a1 in edent_spans:
            ax.axvspan(a0, a1, color="#FEF3C7", alpha=0.80, zorder=0)
        for a0, a1 in mental_spans:
            ax.axvspan(a0, a1, color="#CFFAFE", alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color="#E2E8F0", lw=0.7)

    win_start = float(canal_summary.get("worst_window_start_arc_mm", np.nan))
    if np.isfinite(win_start):
        for ax in (ax_top, ax_bot):
            ax.axvline(win_start, color="#DC2626", linestyle=":", lw=1.2, alpha=0.85, zorder=2)
            ax.axvline(win_start + 10.0, color="#DC2626", linestyle=":", lw=1.2, alpha=0.85, zorder=2)

    # Top track: alveolar crest-to-canal height
    ax_top.plot(arc, h_gt, color="#0F172A", lw=2.0, label="GT Crest-to-Canal Height (mm)", zorder=4)
    ax_top.plot(arc, h_pr, color="#F97316", lw=1.8, linestyle="--", label="Pred Crest-to-Canal Height (mm)", zorder=4)
    ax_top.axhline(10.0, color="#D97706", linestyle="--", lw=1.1, label="10 mm (8 mm implant + 2 mm margin)", zorder=2)
    ax_top.axhline(12.0, color="#9333EA", linestyle="-.", lw=1.1, label="12 mm (10 mm implant + 2 mm margin)", zorder=2)

    raw_only = raw_flip & (~mat_flip) & np.isfinite(h_pr)
    if np.any(raw_only):
        ax_top.scatter(arc[raw_only], h_pr[raw_only], s=34, facecolors="none", edgecolors="#DC2626", lw=1.4, zorder=6, label="Borderline Flip (<1 mm err)")
    if np.any(mat_flip & np.isfinite(h_pr)):
        idx_m = mat_flip & np.isfinite(h_pr)
        ax_top.scatter(arc[idx_m], h_pr[idx_m], s=38, color="#DC2626", zorder=7, label="Material Unsafe Plan Flip (>=1 mm err)")
    ax_top.set_ylabel("Bone Height Above Canal (mm)", fontweight="bold", fontsize=9.2)
    ax_top.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#E2E8F0", fontsize=7.8, ncol=2)

    # Bottom track: signed superior-border error
    finite_e = np.isfinite(e_sup)
    ax_bot.axhline(0.0, color="#475569", lw=1.0, zorder=2)
    ax_bot.axhline(-1.5, color="#D97706", linestyle="--", lw=1.2, label="-1.5 mm unsafe roof threshold", zorder=2)
    ax_bot.axhline(-2.0, color="#DC2626", linestyle="-", lw=1.4, label="-2.0 mm nerve-margin breach", zorder=2)
    if np.any(finite_e):
        ax_bot.plot(arc[finite_e], e_sup[finite_e], color="#0F172A", lw=1.6, zorder=4)
        e_safe = np.where(finite_e, e_sup, 0.0)
        ax_bot.fill_between(arc, e_safe, 0.0, where=finite_e & (e_safe < 0.0), color="#EF4444", alpha=0.32, interpolate=True, zorder=3)
        ax_bot.fill_between(arc, e_safe, 0.0, where=finite_e & (e_safe >= 0.0), color="#3B82F6", alpha=0.22, interpolate=True, zorder=3)
    for a0, a1 in _contiguous_true_spans(arc, is_drop):
        ax_bot.axvspan(a0, a1, color="#991B1B", alpha=0.55, zorder=5)

    zone_patches = [
        Patch(facecolor="#E2E8F0", alpha=0.7, label="Ramus"),
        Patch(facecolor="#FEF3C7", alpha=0.9, label="Edentulous Gap"),
        Patch(facecolor="#CFFAFE", alpha=0.7, label="Mental 10 mm Zone"),
        Patch(facecolor="#991B1B", alpha=0.6, label="Canal Drop-Out"),
    ]
    h_bot, l_bot = ax_bot.get_legend_handles_labels()
    ax_bot.legend(handles=h_bot + zone_patches, loc="lower left", frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#E2E8F0", fontsize=7.8, ncol=3)
    ax_bot.set_xlabel("Canal Arc Length Posterior -> Anterior (mm)", fontweight="bold", fontsize=9.5)
    ax_bot.set_ylabel("Signed Roof Error e_sup (mm)", fontweight="bold", fontsize=9.2)

    if title is None:
        tag = canal_summary.get("scan_tag", "scan")
        side = canal_summary.get("side", "?")
        dice = float(canal_summary.get("dice_3d_pct", np.nan))
        hd95 = float(canal_summary.get("hd95_3d_mm", np.nan))
        wmax = float(canal_summary.get("worst_window_max_unsafe_mm", np.nan))
        title = f"{tag} {side} Safety Profile — Dice {dice:.1f}%, HD95 {hd95:.2f} mm, Worst 10 mm Unsafe {wmax:.2f} mm"
    fig.suptitle(title, fontsize=11.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_figure(fig, out_path)


def plot_forensic_diagnostics_svg(
    side_rows: Sequence[Dict[str, Any]],
    out_svg: Path,
    title: str = "Forensic Diagnostics: HD95 Blind Spot & Lumen-Thinning vs. Spatial Displacement",
) -> Path:
    """Plot cohort HD95 blind-spot scatter and body lumen-thickness vs. vertical midpoint shift scatter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    hd95 = np.array([float(r.get("hd95_3d_mm", np.nan)) for r in side_rows], dtype=np.float64)
    worst_unsafe = np.array([float(r.get("worst_window_max_unsafe_mm", np.nan)) for r in side_rows], dtype=np.float64)
    edent_unsafe = np.array([float(r.get("edentulous_unsafe_sup_max_mm", np.nan)) for r in side_rows], dtype=np.float64)

    h_bias = np.array(
        [
            float(r.get("body_canal_height_bias_mean_mm", r.get("full_canal_height_bias_mean_mm", np.nan)))
            for r in side_rows
        ],
        dtype=np.float64,
    )
    z_shift = np.array(
        [
            float(r.get("body_center_z_shift_mean_mm", r.get("full_center_z_shift_mean_mm", np.nan)))
            for r in side_rows
        ],
        dtype=np.float64,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), facecolor="#FFFFFF")

    # Panel A: HD95 Blind Spot / Silent Failure Quadrant
    valid_a = np.isfinite(hd95) & np.isfinite(worst_unsafe)
    x_cap = 3.5
    if np.any(valid_a):
        p98 = float(np.percentile(hd95[valid_a], 98))
        x_cap = max(3.5, min(5.0, p98 * 1.15))
    n_clipped = int(np.sum(valid_a & (hd95 > x_cap)))
    x_disp = np.clip(hd95, 0.0, x_cap)

    is_edent_breach = valid_a & np.isfinite(edent_unsafe) & (edent_unsafe >= 1.5)
    normal_a = valid_a & (~is_edent_breach)

    y_top_a = max(3.2, float(np.nanmax(worst_unsafe[valid_a])) * 1.12) if np.any(valid_a) else 3.2
    ax1.add_patch(Rectangle((0.0, 1.5), 1.0, y_top_a - 1.5, facecolor="#FEE2E2", alpha=0.5, zorder=0))
    ax1.text(0.05, y_top_a - 0.12, "Silent Failure Zone\n(HD95 <= 1.0 mm, Unsafe >= 1.5 mm)", fontsize=7.8, color="#991B1B", va="top", ha="left")

    ax1.scatter(x_disp[normal_a], worst_unsafe[normal_a], s=36, color="#3B82F6", alpha=0.75, edgecolors="#0F172A", lw=0.4, label="Other Canals", zorder=3)
    if np.any(is_edent_breach):
        ax1.scatter(x_disp[is_edent_breach], worst_unsafe[is_edent_breach], marker="*", s=160, color="#DC2626", edgecolors="#0F172A", lw=0.6, label="Edentulous Breach (>= 1.5 mm)", zorder=5)
    ax1.axvline(1.0, color="#64748B", linestyle=":", lw=1.1)
    ax1.axhline(1.5, color="#D97706", linestyle="--", lw=1.2)
    ax1.axhline(2.0, color="#DC2626", linestyle="-", lw=1.3)
    ax1.set_xlim(-0.05, x_cap + 0.15)
    ax1.set_ylim(-0.15, y_top_a)
    if n_clipped > 0:
        ax1.text(0.98, 0.04, f"Note: {n_clipped} canal(s) with HD95 > {x_cap:.1f} mm clipped at right edge", transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.6, color="#475569")
    ax1.set_xlabel("Whole-Canal 3D HD95 (mm)", fontweight="bold")
    ax1.set_ylabel("Worst 10 mm Body Window Unsafe Roof Error (mm)", fontweight="bold")
    ax1.set_title("A. 3D HD95 Blind Spot at Implant Sites", loc="left", fontweight="bold", fontsize=10.5)
    ax1.grid(True, color="#E2E8F0", lw=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#E2E8F0", fontsize=8.0)

    # Panel B: Protocol Thinning vs. Spatial Shift
    valid_b = np.isfinite(h_bias) & np.isfinite(z_shift)
    ax2.axhline(0.0, color="#94A3B8", lw=1.0, zorder=1)
    ax2.axvline(0.0, color="#94A3B8", lw=1.0, zorder=1)
    if np.any(valid_b):
        ax2.scatter(h_bias[valid_b], z_shift[valid_b], s=38, color="#0EA5E9", alpha=0.8, edgecolors="#0F172A", lw=0.45, zorder=3)
        x_min = min(-1.2, float(np.nanmin(h_bias[valid_b])) - 0.15)
        x_max = max(0.6, float(np.nanmax(h_bias[valid_b])) + 0.15)
        xs = np.linspace(x_min, x_max, 50)
        ax2.plot(xs, -0.5 - 0.5 * xs, color="#D97706", linestyle="--", lw=1.1, label="Mean e_sup = -0.5 mm")
        ax2.plot(xs, -1.0 - 0.5 * xs, color="#DC2626", linestyle="-", lw=1.2, label="Mean e_sup = -1.0 mm")
        ax2.set_xlim(x_min, x_max)
        y_abs = max(0.6, float(np.nanmax(np.abs(z_shift[valid_b]))) * 1.15)
        ax2.set_ylim(-y_abs, y_abs)
        ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#E2E8F0", fontsize=8.0)
    ax2.set_xlabel("Canal Height Bias H_pred - H_gt (mm) [<0 = Thinner]", fontweight="bold")
    ax2.set_ylabel("Vertical Midpoint Z-Shift (mm) [<0 = Shifted Deeper]", fontweight="bold")
    ax2.set_title("B. Lumen Thinning vs. True Spatial Shift (Body)", loc="left", fontweight="bold", fontsize=10.5)
    ax2.grid(True, color="#E2E8F0", lw=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=11.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_figure(fig, out_svg)


def _select_signature_cases(df: pd.DataFrame) -> List[Tuple[str, str, str]]:
    """Select up to 4 forensic (scan_tag, side, role) cases from per_canal_metrics.csv."""
    selected: List[Tuple[str, str, str]] = []
    used: set[Tuple[str, str]] = set()

    if df.empty:
        return selected

    # 1. Worst body / edentulous unsafe roof error
    work = df.copy()
    if "n_edentulous_zones" not in work.columns:
        work["n_edentulous_zones"] = 0
    s1 = work.sort_values(
        ["worst_window_max_unsafe_mm", "n_edentulous_zones"],
        ascending=[False, False],
        na_position="last",
    )
    if len(s1) >= 1:
        r0 = s1.iloc[0]
        k0 = (str(r0["scan_tag"]), str(r0["side"]))
        selected.append((*k0, "body_worst"))
        used.add(k0)

    # 2. Second worst body failure (prefer material plan flip / plan flip)
    flip_col = "worst_window_material_plan_flip_pct" if "worst_window_material_plan_flip_pct" in work.columns else "worst_window_plan_flip_pct"
    s2 = work.sort_values(
        ["worst_window_max_unsafe_mm", flip_col],
        ascending=[False, False],
        na_position="last",
    )
    for _, r in s2.iterrows():
        k = (str(r["scan_tag"]), str(r["side"]))
        if k not in used:
            selected.append((*k, "body_flip"))
            used.add(k)
            break

    # 3. Worst mental10mm outlier
    if "mental10mm_unsafe_sup_max_mm" in work.columns:
        s3 = work.sort_values(["mental10mm_unsafe_sup_max_mm"], ascending=[False], na_position="last")
        for _, r in s3.iterrows():
            k = (str(r["scan_tag"]), str(r["side"]))
            if k not in used and np.isfinite(r["mental10mm_unsafe_sup_max_mm"]):
                selected.append((*k, "mental"))
                used.add(k)
                break

    # 4. Worst ramus outlier with clean mandibular body (body <= 0.75 mm)
    if "ramus_unsafe_sup_max_mm" in work.columns and "body_unsafe_sup_max_mm" in work.columns:
        clean_body = work[work["body_unsafe_sup_max_mm"] <= 0.75]
        pool = clean_body if not clean_body.empty else work
        s4 = pool.sort_values(["ramus_unsafe_sup_max_mm"], ascending=[False], na_position="last")
        for _, r in s4.iterrows():
            k = (str(r["scan_tag"]), str(r["side"]))
            if k not in used and np.isfinite(r["ramus_unsafe_sup_max_mm"]):
                selected.append((*k, "ramus"))
                used.add(k)
                break

    return selected


def _pick_station_index(station_rows: Sequence[Dict[str, Any]], role: str) -> int:
    def _score(idx: int, r: Dict[str, Any]) -> Tuple[int, float, int]:
        is_body = bool(r.get("is_body", True))
        is_edent = bool(r.get("is_edentulous_roi", False))
        is_mental = bool(r.get("is_mental_zone", False))
        is_flip = bool(r.get("unsafe_plan_flip", False))
        is_drop = bool(r.get("is_dropout", False))
        u_err = float(r.get("unsafe_sup_err_mm", 0.0))
        eff_err = 99.0 if is_drop else (u_err if np.isfinite(u_err) else -1.0)
        if role == "mental":
            in_zone = 1 if is_mental else 0
            return (in_zone, eff_err, 1 if is_flip else 0)
        if role == "ramus":
            in_zone = 1 if (not is_body) else 0
            return (in_zone, eff_err, 0)
        in_zone = 1 if is_body else 0
        return (in_zone * 2 + (1 if is_edent else 0), eff_err, 1 if is_flip else 0)

    best_i = 0
    best_key = (-1, -1e9, -1)
    for i, r in enumerate(station_rows):
        k = _score(i, r)
        if k > best_key:
            best_key = k
            best_i = i
    return best_i


def generate_toothfairy_forensic_figures(
    toothfairy_path: Path,
    pred_dir: Path,
    audit_dir: Path,
    out_fig_dir: Path,
    *,
    pred_canal_labels: Sequence[int] = (5,),
) -> Dict[str, Path]:
    """Generate publication figures (CBCT CPR montage, safety ribbons, HD95/protocol scatter) from cached ToothFairy predictions."""
    audit_p = Path(audit_dir)
    out_p = Path(out_fig_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(audit_p / "per_canal_metrics.csv")
    side_rows = df.to_dict(orient="records")
    outputs: Dict[str, Path] = {}

    fig3 = plot_forensic_diagnostics_svg(side_rows, out_p / "fig3_forensic_hd95_and_protocol_bias.svg")
    outputs["fig3_forensic_hd95_and_protocol_bias"] = fig3

    selected = _select_signature_cases(df)
    tag_map = resolve_toothfairy_scan_tags(Path(toothfairy_path), Path(pred_dir))

    # Cache loaded/evaluated triplets by scan_tag to avoid reloading when both R/L are needed
    case_cache: Dict[str, Tuple[Any, Any, Any, Dict[str, object]]] = {}
    montage_panels: List[Dict[str, Any]] = []
    ribbon_count = 0

    for scan_tag, side, role in selected:
        case_key = tag_map.get(scan_tag)
        if case_key is None:
            continue
        if scan_tag not in case_cache:
            case_cache[scan_tag] = load_toothfairy_case_triplet(Path(toothfairy_path), Path(pred_dir), case_key)
        img_vol, gt_vol, pred_vol, label_ids = case_cache[scan_tag]

        structs = extract_toothfairy_structures(gt_vol.data_zyx, label_ids=label_ids)
        pred_canal = extract_pred_canal_mask(pred_vol.data_zyx, canal_labels=pred_canal_labels)
        pr_r, pr_l = split_bilateral_prediction(pred_canal, gt_right=structs["gt_right"], gt_left=structs["gt_left"])
        gt_s = structs["gt_right"] if side == "R" else structs["gt_left"]
        pr_s = pr_r if side == "R" else pr_l
        if not np.any(gt_s):
            continue

        centerline = extract_ordered_centerline_mm(gt_s, spacing_mm=gt_vol.spacing_zyx_mm, step_mm=1.0)
        stations = sample_cross_sections(
            centerline,
            gt_canal=gt_s,
            pred_canal=pr_s,
            spacing_mm=gt_vol.spacing_zyx_mm,
            mandible_mask=structs["mandible"],
            lower_teeth_mask=structs["lower_teeth"],
            image_zyx=img_vol.data_zyx,
        )
        c_sum, st_rows = evaluate_single_canal(
            gt_canal=gt_s,
            pred_canal=pr_s,
            spacing_mm=gt_vol.spacing_zyx_mm,
            side=side,
            mandible_mask=structs["mandible"],
            lower_teeth_mask=structs["lower_teeth"],
        )
        csv_row = df[(df["scan_tag"] == scan_tag) & (df["side"] == side)].iloc[0].to_dict()
        c_sum["scan_tag"] = scan_tag

        best_i = _pick_station_index(st_rows, role=role)
        # Map station_idx back to stations list
        st_idx = int(st_rows[best_i]["station_idx"])
        matched_st = next((s for s in stations if s.station_idx == st_idx), stations[min(best_i, len(stations) - 1)])

        subset = str(csv_row.get("cohort_subset", ""))
        dice = float(csv_row.get("dice_3d_pct", np.nan))
        hd95 = float(csv_row.get("hd95_3d_mm", np.nan))
        err_val = float(st_rows[best_i].get("unsafe_sup_err_mm", np.nan))
        is_drop = bool(st_rows[best_i].get("is_dropout", False)) or not np.isfinite(err_val)
        err_str = "DROP-OUT" if is_drop else f"Unsafe {err_val:.2f} mm"
        role_label = {"body_worst": "Body/Edentulous Breach", "body_flip": "Implant Plan-Flip", "mental": "Mental Zone Outlier", "ramus": "Ramus Boundary (Clean Body)"}.get(role, role)

        montage_panels.append(
            {
                "station": matched_st,
                "row": st_rows[best_i],
                "panel_title": f"{scan_tag} {side} ({subset}) — {role_label}",
                "subtitle": f"Dice {dice:.1f}% | HD95 {hd95:.2f} mm | {err_str} @ s={matched_st.arc_length_mm:.0f} mm",
            }
        )

        if role in ("body_worst", "body_flip") and ribbon_count < 2:
            ribbon_count += 1
            rib_p = plot_canal_safety_ribbon(
                st_rows,
                c_sum,
                out_p / f"fig2_canal_safety_ribbon_{ribbon_count}.svg",
            )
            outputs[f"fig2_canal_safety_ribbon_{ribbon_count}"] = rib_p

    if montage_panels:
        outputs["fig1_cbct_cpr_failure_montage_png"] = plot_cpr_failure_montage(
            montage_panels,
            out_p / "fig1_cbct_cpr_failure_montage.png",
        )
        outputs["fig1_cbct_cpr_failure_montage_svg"] = plot_cpr_failure_montage(
            montage_panels,
            out_p / "fig1_cbct_cpr_failure_montage.svg",
        )

    return outputs
