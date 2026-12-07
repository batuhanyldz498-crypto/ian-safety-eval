"""Freeze the targeted study before observing any TTA results."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ian_safety.adapters.toothfairy import toothfairy_case_key, toothfairy_cohort_subset

SEED = 10829675
SENTINELS = {"case_405": "R", "case_501": "R", "case_210": "L"}


def index_unique(paths):
    indexed = {}
    for path in paths:
        key = toothfairy_case_key(str(path))
        if key in indexed:
            raise ValueError("Duplicate ToothFairy case key")
        indexed[key] = path
    return indexed


def resolve(info, predictions, sides):
    """Enumerate the same sorted, matched labels as Notebook 02 BEFORE subsetting."""
    images = index_unique(info["image_members"])
    labels = index_unique(sorted(info["label_members"]))
    preds = index_unique(p for p in predictions.glob("*.nii.gz") if not p.name.startswith("._"))
    if not preds.keys() <= labels.keys() & images.keys():
        raise ValueError("Unmatched prediction, image or label")
    keys = [k for k in labels if k in preds]
    tags = {f"case_{i:03d}": k for i, k in enumerate(keys, 1)}
    if len(tags) != 526 or set(sides.scan_tag) != set(tags):
        raise ValueError("Restore the original 526 Stage-1B predictions and full CSV")
    if not (sides.scan_tag.map(lambda t: toothfairy_cohort_subset(tags[t])) == sides.cohort_subset).all():
        raise ValueError("Source subset order differs from Stage 1B")
    return {t: (images[k], labels[k], preds[k]) for t, k in tags.items()}


def validate_stage1(sides):
    counts = (
        len(sides),
        int((sides.body_unsafe_sup_max_mm >= 1.5).sum()),
        int((sides.edentulous_n_stations > 0).sum()),
        int((sides.edentulous_unsafe_sup_max_mm >= 1.5).sum()),
        int((sides.mental10mm_unsafe_sup_max_mm >= 1.5).sum()),
    )
    if counts != (1052, 61, 721, 22, 69):
        raise ValueError(f"Stage-1B fingerprint mismatch: {counts}")
    check = sides.set_index(["scan_tag", "side"], verify_integrity=True)
    if not (
        np.isclose(check.loc[("case_405", "R"), "edentulous_unsafe_sup_max_mm"], 6)
        and check.loc[("case_501", "R"), "body_dropout_pct"] > 0
        and check.loc[("case_210", "L"), "mental10mm_unsafe_sup_max_mm"] >= 1.5
    ):
        raise ValueError("Stage-1B sentinel mismatch")


def select(sides, groups=None, sentinels=SENTINELS):
    """Match one distinct control per breach scan, then split intact pair/group clusters."""
    rows = []
    for tag, df in sides.groupby("scan_tag", sort=True):
        if sorted(df.side) != ["L", "R"] or df.cohort_subset.nunique(dropna=False) != 1:
            raise ValueError(f"{tag}: expected a bilateral pair from one subset")
        subset = df.cohort_subset.iloc[0]
        if subset not in ("TF3F", "TF3P", "TF3S"):
            raise ValueError("Only TF3F, TF3P and TF3S are eligible")
        roof = df.body_unsafe_sup_max_mm
        drop = df.body_dropout_pct
        if not (
            df.body_n_stations.gt(0).all()
            and df.canal_length_mm.gt(0).all()
            and df.edentulous_n_stations.between(0, df.body_n_stations).all()
            and drop.between(0, 100).all()
            and ((np.isfinite(roof) & roof.ge(0) & drop.lt(100)) | (roof.isna() & drop.eq(100))).all()
        ):
            raise ValueError(f"{tag}: missing or invalid body metrics")
        breaches = int(roof.ge(1.5).sum())
        role = "breach" if breaches else "other"
        if not breaches and tag not in sentinels and drop.eq(0).all():
            role = "control"
        rows.append(
            {
                "scan_tag": tag,
                "cohort_subset": subset,
                "role": role,
                "n_breach": breaches,
                "n_edent": int(df.edentulous_n_stations.gt(0).sum()),
                "length_mm": df.canal_length_mm.mean(),
                "sentinel": sentinels.get(tag, ""),
            }
        )
    scans = pd.DataFrame(rows).set_index("scan_tag")
    if groups is None:
        groups = {t: t for t in scans.index}
    if set(groups) != set(scans.index) or any(
        not isinstance(g, str) or not g.strip() for g in groups.values()
    ):
        raise ValueError("Supply a nonempty group ID for every scan")
    pairs = {}
    for subset, pool in scans.groupby("cohort_subset", sort=True):
        cases = pool[pool.role == "breach"]
        controls = pool[pool.role == "control"]
        if len(controls) < len(cases):
            raise ValueError(f"Not enough body-clean bilateral controls in {subset}")
        # Lexicographic cost: total edentulous-count mismatch, then total length mismatch.
        dist = np.abs(np.subtract.outer(cases.length_mm.to_numpy(), controls.length_mm.to_numpy()))
        gap = np.abs(np.subtract.outer(cases.n_edent.to_numpy(), controls.n_edent.to_numpy()))
        cost = gap + dist / (1 + dist.sum())
        for i, j in zip(*linear_sum_assignment(cost)):
            case = cases.index[i]
            pairs[case] = pairs[controls.index[j]] = case
    # Shared patient or duplicate groups connect matched pairs transitively.
    clusters = {p: p for p in pairs.values()}
    seen = {}
    for tag, pair in pairs.items():
        other = seen.setdefault(groups[tag].strip(), pair)
        old, new = clusters[pair], clusters[other]
        if old != new:
            clusters = {p: new if c == old else c for p, c in clusters.items()}
    units = sorted(set(clusters.values()))
    if len(units) < 2:
        raise ValueError("Need independent calibration and evaluation clusters")
    cal = set(np.random.default_rng(SEED).permutation(units)[: max(1, len(units) // 3)])
    selected = scans.loc[sorted(set(pairs) | set(sentinels))].copy()
    selected["pair"] = [pairs.get(t, "") for t in selected.index]
    selected["cluster"] = [clusters.get(p, "") for p in selected.pair]
    selected["split"] = [
        "illustration" if not c else "calibration" if c in cal else "evaluation" for c in selected.cluster
    ]
    selected.loc[selected.split == "illustration", "role"] = "sentinel_only"
    return selected.reset_index()
