"""Cross-tabulate local roof disagreement against whole-canal Dice and HD95.

Reads the Stage-1B ``per_canal_metrics.csv`` written by ``ian-safety audit-toothfairy`` and
answers one question: among canals whose local roof disagreed with the reference by at least
1.5 mm (or 2.0 mm), how many still looked good on the global metrics?

Usage::

    python -X utf8 scripts/global_vs_local_crosstab.py path/to/per_canal_metrics.csv [--examples 8]

Prints aggregate counts only, plus a short list of example canals (scan tag, side, metrics) for
the user's own review. The CSV holds results derived from ToothFairy3 (CC BY-NC-SA 4.0); keep it
out of Git.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FINGERPRINT = (1052, 61, 721, 22, 69)

ENDPOINTS = (
    ("body", "body_unsafe_sup_max_mm"),
    ("tooth-free ridge", "edentulous_unsafe_sup_max_mm"),
    ("mental 10 mm", "mental10mm_unsafe_sup_max_mm"),
    ("worst 10 mm window", "worst_window_max_unsafe_mm"),
)


def check_fingerprint(df: pd.DataFrame) -> None:
    counts = (
        len(df),
        int((df.body_unsafe_sup_max_mm >= 1.5).sum()),
        int((df.edentulous_n_stations > 0).sum()),
        int((df.edentulous_unsafe_sup_max_mm >= 1.5).sum()),
        int((df.mental10mm_unsafe_sup_max_mm >= 1.5).sum()),
    )
    if counts != FINGERPRINT:
        sys.exit(f"Not the published Stage-1B table: counts {counts} != {FINGERPRINT}")


def crosstab(df: pd.DataFrame) -> pd.DataFrame:
    hd95 = pd.to_numeric(df.hd95_3d_mm, errors="coerce")
    dice = pd.to_numeric(df.dice_3d_pct, errors="coerce")
    median_hd95 = float(np.nanmedian(hd95))
    rows = []
    for label, col in ENDPOINTS:
        err = pd.to_numeric(df[col], errors="coerce")
        evaluable = int(err.notna().sum())
        for thr in (1.5, 2.0):
            pos = err >= thr
            n = int(pos.sum())
            rows.append(
                {
                    "region": label,
                    "threshold_mm": thr,
                    "canals_evaluable": evaluable,
                    "canals_positive": n,
                    "with_hd95_le_1mm": int((pos & (hd95 <= 1.0)).sum()),
                    "with_hd95_le_median": int((pos & (hd95 <= median_hd95)).sum()),
                    "with_dice_ge_80": int((pos & (dice >= 80.0)).sum()),
                    "with_both_hd95_le_1mm_dice_ge_80": int((pos & (hd95 <= 1.0) & (dice >= 80.0)).sum()),
                }
            )
    out = pd.DataFrame(rows)
    out.attrs["median_hd95_mm"] = median_hd95
    return out


def body_dropout(df: pd.DataFrame) -> dict:
    hd95 = pd.to_numeric(df.hd95_3d_mm, errors="coerce")
    drop = pd.to_numeric(df.body_dropout_pct, errors="coerce")
    pos = drop > 0
    return {
        "canals_with_any_body_dropout": int(pos.sum()),
        "of_which_hd95_le_1mm": int((pos & (hd95 <= 1.0)).sum()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--examples", type=int, default=8, help="example canals to list (0 = none)")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.csv)
    check_fingerprint(df)
    table = crosstab(df)
    pd.set_option("display.width", 200)
    print(f"Canals: {len(df)}  median HD95: {table.attrs['median_hd95_mm']:.3f} mm")
    print(table.to_string(index=False))
    print("Body drop-out:", body_dropout(df))

    edent = pd.to_numeric(df.edentulous_n_stations, errors="coerce")
    has = edent > 0
    print(
        "Tooth-free ridge stations per canal (canals with any):",
        f"n={int(has.sum())}, median={float(edent[has].median()):.0f}, "
        f"P10={float(edent[has].quantile(0.1)):.0f}, P90={float(edent[has].quantile(0.9)):.0f}",
    )

    if args.examples:
        hd95 = pd.to_numeric(df.hd95_3d_mm, errors="coerce")
        cols = ["scan_tag", "side", "dice_3d_pct", "hd95_3d_mm", "body_unsafe_sup_max_mm",
                "edentulous_unsafe_sup_max_mm", "mental10mm_unsafe_sup_max_mm", "body_dropout_pct"]
        cols = [c for c in cols if c in df.columns]
        quiet = df[(hd95 <= 1.0) & (pd.to_numeric(df.body_unsafe_sup_max_mm, errors="coerce") >= 1.5)]
        print(f"\nLargest body roof disagreement among canals with HD95 <= 1.0 mm (top {args.examples}):")
        print(quiet.sort_values("body_unsafe_sup_max_mm", ascending=False)[cols].head(args.examples).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
