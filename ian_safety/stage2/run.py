"""Owner-run, single-writer Colab workflow for the archived Stage-1B inputs."""

import hashlib
import io
import json
import platform
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from ian_safety.adapters.toothfairy import inspect_toothfairy_archive

from .analysis import report
from .cohort import resolve, select, validate_stage1
from .geometry import audit, check_grids
from .inference import digest, infer, initialize, mirror_views, unpack_release


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=2).encode()


def fingerprint(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def freeze(path, data):
    """Refuse a changed protocol in a populated run."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path.name} changed. Start in a fresh results directory.")
    else:
        with path.open("xb") as out:
            out.write(data)


@dataclass
class Study:
    dataset: Path
    locations: dict
    ids: dict
    sides: pd.DataFrame
    manifest: pd.DataFrame
    root: Path
    study_id: str


def prepare(dataset, csv, cached_predictions, root, group_csv=None):
    """Index ZIP metadata only. Keep raw case keys and patient groups out of reports."""
    root = Path(root).resolve()
    if any((p / ".git").exists() for p in [root, *root.parents]) or root.is_relative_to(
        Path(cached_predictions).resolve()
    ):
        raise ValueError("Choose a private results folder outside Git and the prediction cache")
    sides = pd.read_csv(csv, float_precision="round_trip")
    validate_stage1(sides)
    info = inspect_toothfairy_archive(dataset)
    ids = info["label_ids"]
    if not all(ids[k] for k in ("mandible", "lower_teeth", "r_canal", "l_canal")):
        raise ValueError("Missing bilateral canal, mandible or lower-tooth label IDs")
    locations = resolve(info, Path(cached_predictions), sides)
    groups = None
    if group_csv is not None:
        g = pd.read_csv(group_csv, dtype=str, keep_default_na=False)
        groups = g.set_index("scan_tag", verify_integrity=True).group_id.to_dict()
    manifest = select(sides, groups)
    # CRC + size bind the mapping to the original archive members without decoding volumes.
    inventory, seen = {}, {}
    with zipfile.ZipFile(dataset) as z:
        for tag, (image, label, pred) in locations.items():
            if not all(n.endswith(".nii.gz") for n in (image, label)):
                raise ValueError("Use the original ToothFairy3 .nii.gz archive")
            signatures = [(z.getinfo(m).CRC, z.getinfo(m).file_size) for m in (image, label)]
            group = groups[tag].strip() if groups else tag
            if seen.setdefault(signatures[0], group) != group:
                raise ValueError("Repeated image in different groups. Review the private group CSV")
            inventory[tag] = [image, label, signatures, pred.name, pred.stat().st_size]
    source = Path(__file__).resolve().parents[1]
    code = {p.relative_to(source).as_posix(): digest(p) for p in source.rglob("*.py")}
    selection = manifest.to_csv(index=False).encode()
    protocol = {
        "method": "DentalSegmentator v100 fold 0 mirror TTA",
        "use": "academic research only",
        "stage1_commit": "cb4d4287fdd69783524232386864330302542189",
        "stage1_csv": digest(csv),
        "label_ids": ids,
        "archive_index": fingerprint(inventory),
        "source": fingerprint(code),
        "groups": digest(group_csv) if group_csv else "scan-only",
        "selection": hashlib.sha256(selection).hexdigest(),
    }
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "protocol.json", encode(protocol))
    freeze(root / "selection.csv", selection)
    return Study(Path(dataset), locations, ids, sides, manifest, root, fingerprint(protocol))


def case_path(s, tag):
    return s.root / (tag + ".zip")


def read_case(s, tag, run_id):
    with zipfile.ZipFile(case_path(s, tag)) as z:
        meta = json.loads(z.read("receipt.json"))
        if meta["tag"] != tag or meta["run_id"] != run_id or z.testzip() is not None:
            raise ValueError(f"{tag}: invalid or stale saved case")
        if digest(s.locations[tag][2]) != meta["cached_sha256"]:
            raise ValueError(f"{tag}: baseline prediction has changed")
        frames = {
            k: pd.read_csv(io.BytesIO(z.read(k + ".csv")), float_precision="round_trip")
            for k in ("canals", "stations", "scores")
        }
    return meta, frames


def process_case(s, z, tag, scratch, predictor, run_id):
    start = time.monotonic()
    image, label, cached = s.locations[tag]
    img, gt, prior = [scratch / f"{f}.nii.gz" for f in ("image_0000", "reference", "cached")]
    for src, dst in [(image, img), (label, gt)]:
        with z.open(src) as member, dst.open("xb") as out:
            shutil.copyfileobj(member, out)
    shutil.copyfile(cached, prior)
    check_grids([img, gt, prior])
    expected = s.sides[s.sides.scan_tag == tag].set_index("side")
    native, views = infer(predictor, img, scratch)
    frames = audit(tag, img, gt, prior, native, views, s.ids, expected)
    receipt = {
        "tag": tag,
        "run_id": run_id,
        "cached_sha256": digest(prior),
        "image_sha256": digest(img),
        "reference_sha256": digest(gt),
        "tta_sha256": digest(native),
        "view_sha256": [digest(p) for p in views],
        "seconds": time.monotonic() - start,
    }
    # Commit only a complete case. Interrupted .partial files are never read as results.
    final = case_path(s, tag)
    tmp = final.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as case:
        case.writestr("receipt.json", encode(receipt))
        for name, df in frames.items():
            case.writestr(name + ".csv", df.to_csv(index=False))
        case.write(native, "tta.nii.gz", compress_type=zipfile.ZIP_STORED)
    if final.exists():
        raise FileExistsError(final)
    tmp.replace(final)
    return receipt["seconds"]


def run(s, weights_zip, limit=1):
    """One case for timing by default. Resume complete cases only. Use one notebook at a time."""
    import torch

    if limit is not None and limit < 1:
        raise ValueError("limit must be positive or None")
    with tempfile.TemporaryDirectory() as modeltmp, zipfile.ZipFile(s.dataset) as z:
        folder = Path(modeltmp)
        unpack_release(weights_zip, folder)
        predictor = initialize(folder)
        views = mirror_views(predictor.allowed_mirroring_axes)
        runtime = {
            "study_id": s.study_id,
            "fold": 0,
            "views": views,
            "checkpoint": digest(folder / "fold_0/checkpoint_final.pth"),
            "release_sha256": digest(weights_zip),
            "python": platform.python_version(),
            "versions": {
                k: version(k)
                for k in (
                    "torch",
                    "nnunetv2",
                    "numpy",
                    "scipy",
                    "pandas",
                    "nibabel",
                    "SimpleITK",
                    "dynamic-network-architectures",
                )
            },
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        }
        freeze(s.root / "runtime.json", encode(runtime))
        run_id = fingerprint(runtime)
        tags = s.manifest.sort_values(["split", "scan_tag"]).scan_tag.tolist()
        pending = [tag for tag in tags if not case_path(s, tag).exists()]
        print(f"{len(views)} views of one checkpoint. {len(pending)} cases pending.")
        elapsed = []
        for tag in pending[:limit]:
            with tempfile.TemporaryDirectory() as tmp:
                seconds = process_case(s, z, tag, Path(tmp), predictor, run_id)
            elapsed.append(seconds)
            hours = sum(elapsed) / len(elapsed) * (len(pending) - len(elapsed)) / 3600
            print(f"{tag} saved in {seconds / 60:.1f} min. Roughly {hours:.1f} h remaining.")


def finish(s):
    """Validate all frozen cases before reporting. No GPU or weights needed."""
    runtime = json.loads((s.root / "runtime.json").read_text())
    if runtime["study_id"] != s.study_id:
        raise ValueError("Stage-2 protocol mismatch")
    run_id = fingerprint(runtime)
    missing = sum(not case_path(s, t).is_file() for t in s.manifest.scan_tag)
    if missing:
        raise ValueError(f"Resume inference first. {missing} cases outstanding.")
    parts = [read_case(s, t, run_id)[1] for t in s.manifest.scan_tag]
    tables = {k: pd.concat([v[k] for v in parts], ignore_index=True) for k in parts[0]}
    output = report(s.manifest, **tables)
    for name, df in output.items():
        freeze(s.root / (name + ".csv"), df.to_csv(index=False).encode())
    freeze(
        s.root / "complete.json",
        encode(
            {
                "run_id": run_id,
                "n_cases": len(parts),
                "reports": {key: digest(s.root / (key + ".csv")) for key in output},
            }
        ),
    )
    return output
