"""Known-answer tests for scripts/global_vs_local_crosstab.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "global_vs_local_crosstab.py"
_spec = importlib.util.spec_from_file_location("global_vs_local_crosstab", SCRIPT)
xt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xt)


def _table(n=1052):
    """Synthetic per-canal table that matches the published Stage-1B fingerprint."""
    body = np.zeros(n)
    body[:61] = 1.5
    body[:33] = 2.0
    hd95 = np.full(n, 2.0)
    hd95[:37] = 0.6  # 37 of the 61 breaches have HD95 <= 1 mm
    dice = np.full(n, 70.0)
    dice[:22] = 85.0  # 22 of those also have Dice >= 80 %
    edent_n = np.zeros(n)
    edent_n[:721] = 10
    edent = np.full(n, np.nan)
    edent[:721] = 0.0
    edent[:22] = 1.6
    mental = np.zeros(n)
    mental[:69] = 1.6
    mental[-2:] = np.nan
    return pd.DataFrame({
        "scan_tag": [f"case_{i // 2:03d}" for i in range(n)],
        "side": ["R", "L"] * (n // 2),
        "dice_3d_pct": dice,
        "hd95_3d_mm": hd95,
        "body_unsafe_sup_max_mm": body,
        "edentulous_n_stations": edent_n,
        "edentulous_unsafe_sup_max_mm": edent,
        "mental10mm_unsafe_sup_max_mm": mental,
        "worst_window_max_unsafe_mm": body,
        "body_dropout_pct": np.zeros(n),
    })


def test_crosstab_counts_match_known_answer():
    df = _table()
    xt.check_fingerprint(df)
    tab = xt.crosstab(df).set_index(["region", "threshold_mm"])
    body15 = tab.loc[("body", 1.5)]
    assert body15.canals_positive == 61
    assert body15.with_hd95_le_1mm == 37
    assert body15.with_both_hd95_le_1mm_dice_ge_80 == 22
    assert tab.loc[("body", 2.0)].canals_positive == 33
    assert tab.loc[("tooth-free ridge", 1.5)].canals_evaluable == 721
    assert tab.loc[("mental 10 mm", 1.5)].canals_evaluable == 1050


def test_fingerprint_mismatch_exits():
    df = _table()
    df.loc[100, "body_unsafe_sup_max_mm"] = 3.0
    with pytest.raises(SystemExit):
        xt.check_fingerprint(df)
