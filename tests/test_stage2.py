"""Synthetic research workflow tests. No clinical data or checkpoints."""

import json
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ian_safety.metrics import evaluate_scan_bilateral
from ian_safety.stage2 import analysis as a
from ian_safety.stage2 import cohort, geometry, inference, run


def stage1_rows():
    out = []
    for i in range(1, 527):
        subset = "TF3F" if i <= 126 else "TF3P" if i <= 424 else "TF3S"
        for j, side in enumerate("RL"):
            ix = 2 * (i - 1) + j
            body = 2 if ix < 60 else 6 if ix == 808 else 0
            ed = ix < 720 or ix == 808
            out.append(
                {
                    "scan_tag": f"case_{i:03d}",
                    "side": side,
                    "cohort_subset": subset,
                    "body_n_stations": 50,
                    "body_unsafe_sup_max_mm": body,
                    "body_dropout_pct": 2 if i == 501 else 0,
                    "canal_length_mm": 63,
                    "edentulous_n_stations": 10 if ed else 0,
                    "edentulous_unsafe_sup_max_mm": body if ix < 21 or ix == 808 else 0,
                    "mental10mm_unsafe_sup_max_mm": 3 if ix < 68 or ix == 419 else 0,
                }
            )
    return pd.DataFrame(out)


def test_manifest_counts_bilateral_once_never_splits_groups():
    df = stage1_rows()
    cohort.validate_stage1(df)
    groups = {tag: tag for tag in df.scan_tag}
    groups["case_001"] = groups["case_002"]
    out = cohort.select(df, groups)
    pd.testing.assert_frame_equal(out, cohort.select(df.sample(frac=1, random_state=11), groups))
    assert out.role.value_counts().to_dict() == {"breach": 31, "control": 31, "sentinel_only": 2}
    assert out.n_breach.sum() == 61 and out.scan_tag.is_unique
    assert out.groupby("pair").split.nunique().max() == 1
    assert out.groupby("cluster").split.nunique().max() == 1
    assert out[(out.scan_tag == "case_001") | (out.scan_tag == "case_002")].cluster.nunique() == 1
    assert out[out.role != "sentinel_only"].groupby("pair").cohort_subset.nunique().max() == 1
    assert out[out.scan_tag == "case_501"].split.item() == "illustration"
    with pytest.raises(ValueError):
        cohort.select(df.iloc[:-1])
    with pytest.raises(ValueError):
        cohort.validate_stage1(df.iloc[1:])


@pytest.fixture
def metadata(tmp_path):
    preds = tmp_path / "preds"
    preds.mkdir()
    data = tmp_path / "data.zip"
    rows = stage1_rows()
    csv = tmp_path / "cohort.csv"
    rows.to_csv(csv, index=False)
    with zipfile.ZipFile(data, "w") as z:
        z.writestr(
            "dataset.json",
            json.dumps({"labels": {"mandible": 1, "left IAN": 3, "right IAN": 4, "tooth 31": 31}}),
        )
        for row in rows.drop_duplicates("scan_tag").iloc[::-1].itertuples():
            k = f"ToothFairy3{row.cohort_subset[-1]}_{row.scan_tag[-3:]}"
            z.writestr(f"imagesTr/{k}_0000.nii.gz", k)
            z.writestr(f"labelsTr/{k}.nii.gz", k)
            (preds / (k + ".nii.gz")).touch()
    return data, csv, preds


def test_prepare_binds_original_order_without_reading_volumes(tmp_path, metadata):
    data, csv, preds = metadata
    root = tmp_path / "result"
    s = run.prepare(data, csv, preds, root)
    assert s.locations["case_405"][2].name == "ToothFairy3P_405.nii.gz"
    assert "ToothFairy3P_405" not in (root / "selection.csv").read_text()
    assert s.study_id == run.prepare(data, csv, preds, root).study_id
    with pytest.raises(ValueError, match="changed"):
        run.freeze(root / "protocol.json", b"mismatch")
    s.locations["case_405"][2].unlink()
    with pytest.raises(ValueError, match="526"):
        run.prepare(data, csv, preds, root)


def test_standalone_prepare_runs_offline_without_weights(tmp_path, metadata):
    builder = Path(__file__).resolve().parents[1] / "scripts" / "build_stage2_colab.py"
    nb = runpy.run_path(str(builder))["build"]()
    code = [
        "import tempfile, sys, types",
        "sys.modules['google.colab'] = types.SimpleNamespace(drive=types.SimpleNamespace(mount=lambda p:None))",
        "tempfile.tempdir = '.'",
        "def display(table): print(table.to_string())",
    ]
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        source = "".join(cell["source"])
        if cell["id"] == "stage2-2":
            paths = [*metadata, tmp_path / "results"]
            config = "\n".join(
                f"{param} = Path({str(path)!r})"
                for param, path in zip(["TF3", "CANALS", "CACHE", "OUTPUT"], paths)
            )
            source = source.replace('MODE = "prepare"', config + '\nMODE = "prepare"')
        code.append(source)
    code.append("assert 'torch' not in sys.modules and not (OUTPUT / 'runtime.json').exists()")
    entry = tmp_path / "colab.py"
    entry.write_text("\n".join(code), encoding="utf-8")
    r = subprocess.run(
        [sys.executable, str(entry)], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert "64 selected scans" in r.stdout and "61 baseline body roof breaches" in r.stdout


def test_mirror_inverse_and_missing_metadata():
    x = np.arange(2 * 4 * 5 * 7).reshape(1, 2, 4, 5, 7)
    views = inference.mirror_views((0, 1, 2))
    assert len(views) == 8 and views[0] == ()
    for v in views:
        np.testing.assert_array_equal(inference.view_logits(lambda a: a * 2, x, v, np.flip), x * 2)
    np.testing.assert_array_equal(
        inference.view_logits(lambda a: np.broadcast_to(np.arange(7), a.shape), x, (2,), np.flip),
        np.broadcast_to(np.arange(6, -1, -1), x.shape),
    )
    for axes in ((), None, [0, 0], [0, 3]):
        with pytest.raises(ValueError):
            inference.mirror_views(axes)


def test_release_rejected_before_deserialization(tmp_path):
    p = tmp_path / "wrong.zip"
    p.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="Zenodo"):
        inference.unpack_release(p, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_threshold_ties_budget_and_disjoint_windows():
    v = np.array([0.0, 0.3, 0.3, 1.0, np.inf])
    assert a.calibrate(v, 0.1) == (np.inf, False)
    c, feasible = a.calibrate(v, 0.6)
    assert feasible and a.alerts(v, c).sum() == 2
    assert list(a.windows([*range(12), 15, 16])) == [slice(0, 11), slice(1, 12), slice(12, 14)]


def test_roc_cluster_resampling_ties_single_class():
    df = pd.DataFrame(
        {
            "priority": [0.0, 1.0, 1.0, np.inf],
            "cluster": ["a", "a", "b", "b"],
            "positive": [False, True, False, True],
        }
    )
    w = np.array([[1, 1], [2, 0], [0, 2]])
    assert a.auc_draws(df, w, ["a", "b"]) == pytest.approx([0.875, 1.0, 1.0])
    assert np.isnan(a.auc_draws(df[df.positive], w, ["a", "b"])).all()


def test_resolution_at_one_site_does_not_mask_new_error_on_same_side():
    frame = pd.DataFrame(
        {
            "scan_tag": "case_002",
            "side": "L",
            "is_body": True,
            "is_mental_zone": False,
            "is_edentulous_roi": True,
            "tta_is_dropout": [False, True],
            "tta_signed_sup_err_mm": [0.0, np.nan],
        }
    )
    for arm in ("identity", "cached"):
        frame[arm + "_is_dropout"] = False
        frame[arm + "_signed_sup_err_mm"] = [-2.0, 0.0]
    rates = a.transitions(frame)
    composite = rates[rates.event == "composite"]
    assert (composite.before & composite.after).all()
    assert composite.same_site.eq(0).all() and composite.new_sites.eq(1).all()
    assert composite.resolved_sites.eq(1).all()


def test_unmatched_and_out_of_site_alerts_are_local_misses():
    df = pd.DataFrame(
        {
            "scan_tag": "case_001",
            "side": "R",
            "station_idx": np.arange(11),
            "is_body": True,
            "is_mental_zone": False,
            "is_edentulous_roi": True,
            "tta_is_dropout": False,
            "tta_signed_sup_err_mm": [-6.0, *[0] * 10],
            "priority": [np.nan, 3.0, *[0.0] * 9],
        }
    )
    w = a.labeled_windows(df).assign(cluster="a", tta_hd95_mm=0.9)
    r = a.performance(w, {"test": ("priority", 0.25)}, ["a"], 10)
    assert r.any_hit.eq(1).all() and r.local_hit.eq(0).all() and r.local_miss.eq(1).all()
    assert r.gate_auc.isna().all()


def phantom():
    tta = np.full((18, 21, 28), 2, dtype=np.uint8)
    tta[5:7, 2:19, 4:6] = 5
    tta[5:7, 2:19, 21:23] = 5
    return tta


def test_scores_missing_view_and_untraceable_side():
    agg = phantom()
    m = agg == 5
    shifted = np.roll(m, 2, axis=0)
    shifted[:, :, :14] = False
    scores, _ = geometry.prediction_scores(agg, [m, shifted], (0.5, 1.0, 1.0))
    left = scores[scores.side == "L"]
    assert left.missing.all() and left.std_mm.isna().all()
    right = scores[scores.side == "R"]
    np.testing.assert_allclose(right.std_mm, 0.5, atol=1e-6)
    assert geometry.localize([0.0, 500.0, 22.0], right) is None
    agg[:, :, 14:] = 2
    scores, status = geometry.prediction_scores(agg, [m, m], (1.0, 1.0, 1.0))
    assert status["R"] == "absent_or_stub" and "R" not in scores.side.to_list()
    assert scores.std_mm.eq(0).all()


def test_mismatched_affine_rejected(tmp_path):
    nib = pytest.importorskip("nibabel")
    paths = [tmp_path / f"{i}.nii.gz" for i in range(2)]
    for i, path in enumerate(paths):
        aff = np.eye(4)
        aff[0, 3] = i
        nib.save(nib.Nifti1Image(phantom(), aff), path)
    with pytest.raises(ValueError, match="physical grid"):
        geometry.check_grids(paths)


def test_synthetic_end_to_end_including_cache_readback_and_report(tmp_path, monkeypatch):
    nib = pytest.importorskip("nibabel")
    ids = {"mandible": 1, "l_canal": 3, "r_canal": 4, "lower_teeth": [31]}
    native = phantom()
    # Both predictions agree on a right canal 2 mm too deep.
    reference = np.ones_like(native)
    reference[5:7, 2:19, 4:6] = 3
    reference[7:9, 2:19, 21:23] = 4
    cached = tmp_path / "pred.nii.gz"
    gt = tmp_path / "gt.nii.gz"
    for p, arr in [(cached, native), (gt, reference)]:
        nib.save(nib.Nifti1Image(arr.T, np.eye(4)), p)
    baseline, _ = evaluate_scan_bilateral(
        reference == 4,
        reference == 3,
        native == 5,
        (1.0, 1.0, 1.0),
        mandible_mask=reference == 1,
        lower_teeth_mask=reference == 31,
    )
    monkeypatch.setattr(run, "infer", lambda *args: (cached, [cached, cached]))
    p = tmp_path / "study.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.write(gt, "reference")
        z.write(gt, "image")
    tags = ["case_001", "case_005", "case_010"]
    manifest = pd.DataFrame(
        {
            "scan_tag": tags,
            "split": ["calibration", "evaluation", "evaluation"],
            "cluster": tags,
            "role": "breach",
            "cohort_subset": "TF3P",
            "sentinel": "R",
        }
    )
    sides = pd.concat([pd.DataFrame(baseline).assign(scan_tag=t) for t in tags])
    s = run.Study(
        p, {t: ("image", "reference", cached) for t in tags}, ids, sides, manifest, tmp_path, "id"
    )
    runtime = {"study_id": "id"}
    run_id = run.fingerprint(runtime)
    run.freeze(tmp_path / "runtime.json", run.encode(runtime))
    with pytest.raises(ValueError, match="outstanding"):
        run.finish(s)
    with zipfile.ZipFile(p) as z:
        for tag in tags:
            (tmp_path / tag).mkdir()
            run.process_case(s, z, tag, tmp_path / tag, None, run_id)
    out = run.finish(s)
    assert (tmp_path / "complete.json").is_file()
    assert out["budgets"].evaluation_rate.eq(0).all()
    perf = out["performance"].query("region == 'body' and stratum == 'all' and threshold_mm == 1.5")
    assert len(perf) and perf.local_sensitivity.eq(0).all() and perf.sd_auc.eq(0.5).all()
    assert out["failures"].combined_10pct_miss.all()
    assert set(out["sentinel_stations"].side) == {"R"}
    assert out["canals"].identity_changed_voxels_scan.eq(0).all()
    # No localized side anywhere must not manufacture coverage or local hits.
    empty = out["scores"].iloc[:0][["scan_tag", *geometry.SCORE_COLS]]
    stations = pd.concat([run.read_case(s, t, run_id)[1]["stations"] for t in tags])
    canals = pd.concat([run.read_case(s, t, run_id)[1]["canals"] for t in tags])
    abstained = a.report(manifest, canals, stations.assign(p_idx=-1), empty, 20)
    assert not abstained["budgets"].feasible.any()
    assert abstained["performance"].local_hit.eq(0).all()
    # A test-score shift must not change the frozen calibration threshold.
    shift = out["scores"][["scan_tag", *geometry.SCORE_COLS]].copy()
    shift.loc[shift.scan_tag != tags[0], "std_mm"] = 3.0
    altered = a.report(manifest, canals, stations, shift, 20)
    pd.testing.assert_series_equal(out["budgets"].cutoff_mm, altered["budgets"].cutoff_mm)
    assert altered["budgets"].evaluation_rate.eq(1).all()
    # Even same-size mutations of a cached prediction cannot silently change comparators.
    cached.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        run.read_case(s, tags[0], run_id)
