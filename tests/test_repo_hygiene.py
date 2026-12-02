"""Repository hygiene checks: zero raw CBCT scans, weights, or uncleared notebooks in Git."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = (".nii", ".nii.gz", ".mha", ".mhd", ".dcm", ".nrrd", ".zip", ".pth", ".pt", ".png", ".jpg")
SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", "data", "runs", "weights", "predictions"}


def test_no_raw_medical_data_or_weights_in_repo():
    bad = []
    for p in REPO_ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts) or not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith(".private.json") or any(low.endswith(ext) for ext in FORBIDDEN_SUFFIXES):
            bad.append(str(p.relative_to(REPO_ROOT)))
    assert not bad, f"Forbidden data/image/weight files found: {bad}"


def test_notebooks_have_cleared_outputs():
    nbs = list((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nbs) >= 1
    for nb_p in nbs:
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                assert cell.get("outputs") == [], f"Uncleared outputs in {nb_p.name}"
                assert cell.get("execution_count") is None, f"Uncleared execution_count in {nb_p.name}"
