"""Paired transitions and held-out alert performance for an enriched challenge set."""

import numpy as np
import pandas as pd

from .cohort import SEED

KEY = ["scan_tag", "side"]
REGIONS = {"body": "is_body", "edentulous": "is_edentulous_roi", "mental10mm": "is_mental_zone"}
BUDGETS = (0.05, 0.10, 0.20)


def windows(indices):
    """Slices in a sorted ROI. Never bridge excluded or invalid stations."""
    if len(indices):
        runs = np.split(np.arange(len(indices)), np.flatnonzero(np.diff(indices) != 1) + 1)
        for r in runs:
            for offset in range(max(1, len(r) - 10)):
                yield slice(r[0] + offset, min(r[0] + offset + 11, r[-1] + 1))


def predicted_windows(scores, column):
    out = []
    for _, sub in scores[scores.pred_body.eq(True)].groupby(KEY):
        sub = sub.sort_values("p_idx")
        values = sub[column].fillna(-np.inf).to_numpy()
        out.extend(values[win].max() for win in windows(sub.p_idx.to_numpy()))
    return np.asarray(out, dtype=float)


def calibrate(values, budget):
    """Strict score > cutoff. +inf requires review. Ties stay together."""
    if not len(values) or np.isneginf(values).all():
        return np.inf, False
    slots = int(np.floor(len(values) * budget))
    feasible = np.isposinf(values).sum() <= slots
    cutoff = max(0.0, float(np.sort(values)[::-1][slots])) if feasible else np.inf
    return cutoff, bool(feasible)


def events(df, arm, threshold):
    drop = df[arm + "_is_dropout"].to_numpy(dtype=bool)
    roof = df[arm + "_signed_sup_err_mm"].to_numpy() <= -threshold
    return {"roof": roof, "dropout": drop, "composite": roof | drop}


def transitions(stations):
    """A rescue at the same reference site is different from a clean canal."""
    rows = []
    for (tag, side), sub in stations.groupby(KEY):
        for region, flag in REGIONS.items():
            a = sub[sub[flag]]
            if a.empty:
                continue
            for comparator in ("cached", "identity"):
                for threshold in (1.5, 2.0):
                    before = events(a, comparator, threshold)
                    after = events(a, "tta", threshold)
                    for kind, y in before.items():
                        z = after[kind]
                        rows.append(
                            {
                                "scan_tag": tag,
                                "side": side,
                                "region": region,
                                "comparator": comparator,
                                "threshold_mm": threshold,
                                "event": kind,
                                "before": bool(y.any()),
                                "after": bool(z.any()),
                                "same_site": int((y & z).sum()),
                                "resolved_sites": int((y & ~z).sum()),
                                "new_sites": int((~y & z).sum()),
                            }
                        )
    return pd.DataFrame(rows)


def labeled_windows(frame):
    records = []
    for (tag, side), g in frame.groupby(KEY):
        for region, flag in REGIONS.items():
            df = g[g[flag]].sort_values("station_idx")
            idx = df.station_idx.to_numpy()
            risk = df.priority.fillna(-np.inf).to_numpy()
            for limit in (1.5, 2.0):
                e = events(df, "tta", limit)
                for win in windows(idx):
                    v = risk[win]
                    sd = np.where(np.isfinite(v), v, -np.inf)
                    y = e["composite"][win]
                    records.append(
                        {
                            "scan_tag": tag,
                            "side": side,
                            "region": region,
                            "threshold_mm": limit,
                            "start": int(idx[win.start]),
                            "end": int(idx[win.stop - 1]),
                            "span": "10mm" if len(v) == 11 else "short",
                            "positive": bool(y.any()),
                            "roof": bool(e["roof"][win].any()),
                            "dropout": bool(e["dropout"][win].any()),
                            "priority": v.max(),
                            "at_event": v[y].max() if y.any() else -np.inf,
                            "sd_max": sd.max(),
                            "sd_at_event": sd[y].max() if y.any() else -np.inf,
                            **{
                                f"{col}_{part}": values[e[part][win]].max(initial=-np.inf)
                                for col, values in [("priority", v), ("std_mm", sd)]
                                for part in ("roof", "dropout")
                            },
                            "localized": bool((v > -np.inf).all()),
                            "sd_available": bool(np.isfinite(v).all()),
                        }
                    )
    return pd.DataFrame(records)


def alerts(v, cutoff):
    return (v > cutoff) | np.isposinf(v)


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b != 0)


def auc_draws(frame, weights, units):
    """Pair-cluster weighted AUROC via concordant (positive, negative) pairs."""
    if frame.empty:
        return np.full(len(weights), np.nan)

    def counts(pos):
        return (
            pd.crosstab(
                frame.cluster, frame.priority, values=(frame.positive == pos).astype(int), aggfunc="sum"
            )
            .reindex(units)
            .fillna(0)
            .to_numpy(dtype=float)
        )

    p, n = counts(True), counts(False)
    # crosstab sorts scores ascending. Half credit for exact ties.
    m = p @ (n.cumsum(axis=1) - 0.5 * n).T
    return ratio(
        ((weights @ m) * weights).sum(axis=1), (weights @ p.sum(axis=1)) * (weights @ n.sum(axis=1))
    )


def summarize_draws(name, v):
    boot = v[1:][np.isfinite(v[1:])]
    lo, hi = np.quantile(boot, [0.025, 0.975]) if len(boot) >= 2 else (np.nan, np.nan)
    return {name: float(v[0]), name + "_low": lo, name + "_high": hi, name + "_valid_draws": len(boot)}


def resamples(units, n_boot):
    n = len(units)
    if n < 2:
        return np.ones((1, n))
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=n_boot)
    return np.vstack((np.ones(n), draws))


def totals(frame, values, units, w):
    s = pd.Series(np.asarray(values, dtype=float)).groupby(frame.cluster.to_numpy()).sum()
    return w @ s.reindex(units, fill_value=0).to_numpy()


def paired_summary(paired, n_boot):
    df = paired[paired.split != "illustration"]
    units = sorted(df.cluster.unique())
    w = resamples(units, n_boot)
    records = []
    keys = ["comparator", "region", "threshold_mm", "event", "role"]
    for fields, g in df.groupby(keys):
        a, b = g.before, g.after
        change = totals(g, b.astype(int) - a.astype(int), units, w)
        size = totals(g, np.ones(len(g)), units, w)
        records.append(
            dict(
                zip(keys, fields),
                n_canals=len(g),
                persistent=int((a & b).sum()),
                same_site_canals=int(g.same_site.gt(0).sum()),
                resolved=int((a & ~b).sum()),
                new=int((~a & b).sum()),
                neither=int((~a & ~b).sum()),
                **summarize_draws("paired_change", ratio(change, size)),
            )
        )
    return pd.DataFrame(records)


def performance(wins, thresholds, units, n_boot):
    weights = resamples(units, n_boot)
    results = []
    for (region, span, limit), sub in wins.groupby(["region", "span", "threshold_mm"]):
        for stratum, g in [("all", sub), ("tta_hd95_le_1mm", sub[sub.tta_hd95_mm <= 1])]:
            if g.empty:
                continue
            base = {
                "region": region,
                "span": span,
                "threshold_mm": limit,
                "stratum": stratum,
                "n_windows": len(g),
                "n_positive": int(g.positive.sum()),
                "n_roof": int(g.roof.sum()),
                "n_dropout": int(g.dropout.sum()),
                "n_positive_canals": len(g[g.positive].drop_duplicates(KEY)),
                "n_positive_clusters": g[g.positive].cluster.nunique(),
                "n_unlocalized": int((~g.localized).sum()),
            }
            for name, filter_ in [("sd_auc", g.sd_available), ("gate_auc", g.localized)]:
                subset = g[filter_]
                base[name + "_n"] = len(subset)
                base[name + "_pos"] = int(subset.positive.sum())
                base.update(summarize_draws(name, auc_draws(subset, weights, units)))
            positives = totals(g, g.positive, units, weights)
            for rule, (col, cutoff) in thresholds.items():
                warned = alerts(g.priority if col == "priority" else g.sd_max, cutoff)
                hit = alerts(g.at_event if col == "priority" else g.sd_at_event, cutoff)
                sensitivity = ratio(totals(g, hit, units, weights), positives)
                results.append(
                    dict(
                        base,
                        rule=rule,
                        window_alert_rate=warned.mean(),
                        any_hit=int((warned & g.positive).sum()),
                        local_hit=int(hit.sum()),
                        local_miss=int((~hit & g.positive).sum()),
                        roof_hits=int(alerts(g[col + "_roof"], cutoff).sum()),
                        dropout_hits=int(alerts(g[col + "_dropout"], cutoff).sum()),
                        canals_with_miss=len(g[~hit & g.positive].drop_duplicates(KEY)),
                        **summarize_draws("local_sensitivity", sensitivity),
                    )
                )
    return pd.DataFrame(results)


def report(manifest, canals, stations, scores, n_boot=1000):
    """Fit budgets on calibration predictions only, then assess held-out TTA events."""
    meta = manifest[["scan_tag", "cluster", "cohort_subset", "role", "split", "sentinel"]]

    def annotate(df):
        return df.merge(meta, on="scan_tag", validate="many_to_one")

    canals = annotate(canals)
    tta = canals[canals.arm == "tta"]
    scores = annotate(scores)
    scores["priority"] = np.where(scores.missing.eq(True), np.inf, scores.std_mm).astype(float)
    rules = {"missing_only": ("priority", np.inf)}
    budgets = []
    scores["std_mm"] = scores.std_mm.astype(float)
    for prefix, col in [("combined", "priority"), ("sd_only", "std_mm")]:
        cal = predicted_windows(scores[scores.split == "calibration"], col)
        test = predicted_windows(scores[scores.split == "evaluation"], col)
        for b in BUDGETS:
            cutoff, feasible = calibrate(cal, b)
            name = f"{prefix}_{int(b * 100)}pct"
            if feasible:
                rules[name] = col, cutoff
            budgets.append(
                {
                    "rule": name,
                    "target": b,
                    "feasible": feasible,
                    "cutoff_mm": cutoff,
                    "calibration_n": len(cal),
                    "evaluation_n": len(test),
                    "calibration_rate": alerts(cal, cutoff).mean() if len(cal) else np.nan,
                    "evaluation_rate": alerts(test, cutoff).mean() if len(test) else np.nan,
                }
            )
    for rule, (col, cutoff) in rules.items():
        scores[rule] = alerts(scores[col], cutoff)

    sides = tta[KEY + ["hd95_3d_mm", "path_status"]].rename(columns={"hd95_3d_mm": "tta_hd95_mm"})
    matched = stations.merge(
        scores[KEY + ["p_idx", "std_mm", "missing", "priority", *rules]],
        on=KEY + ["p_idx"],
        how="left",
        validate="many_to_one",
    )
    if not matched.priority.isna().equals(matched.p_idx.eq(-1)):
        raise ValueError("Missing or corrupt prediction station")
    aligned = annotate(matched).merge(sides, on=KEY, validate="many_to_one")
    paired = annotate(transitions(stations))
    wins = annotate(labeled_windows(matched)).merge(sides, on=KEY, validate="many_to_one")
    holdout = wins[wins.split == "evaluation"]
    units = sorted(tta.loc[tta.split == "evaluation", "cluster"].unique())
    fails = aligned[events(aligned, "tta", 1.5)["composite"]].copy()
    for rule, (col, cutoff) in rules.items():
        fails[rule + "_miss"] = ~alerts(fails[col], cutoff)
    return {
        "budgets": pd.DataFrame(budgets),
        "performance": performance(holdout, rules, units, n_boot),
        "paths": tta.groupby(["split", "path_status"]).size().reset_index(name="n_sides"),
        "paired_summary": paired_summary(paired, n_boot),
        "paired_canals": paired,
        "canals": canals,
        "scores": scores,
        "windows": wins,
        "failures": fails,
        "stations": aligned,
        "sentinel_stations": aligned[aligned.side == aligned.sentinel],
    }
