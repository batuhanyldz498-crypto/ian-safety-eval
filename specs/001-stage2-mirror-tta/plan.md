# Implementation Plan: Stage-2 Mirror-TTA & Local Canal Warning Study

> **Historical planning record (v0.2.0 wording).** Superseded by the README and `docs/`; see the v0.2.1 release notes for corrections. "Unsafe"/"breach" here means disagreement with the reference annotation, and "edentulous" means auto-detected tooth-free body segments.

**Branch**: `codex/stage2-uncertainty` | **Date**: 2026-12-09 | **Spec**: [spec.md](spec.md)

## Summary

Execute and finalize the within-model mirror test-time augmentation (TTA) study of `DentalSegmentator v100` (`fold_0`) on the `113`-scan frozen `ToothFairy3` cohort using the verified standalone Colab notebook (`dist/03_stage2_toothfairy3_mirror_tta.ipynb`), then merge results, update project documentation, and proceed to the methods preprint + Stage-3 blinded dual-clinician study.

## Technical Context

- **Language / Version:** Python `>=3.10` (local `.venv` Python `3.11.9`; Colab Python `3.13` with `nnunetv2==2.6.2`, `nibabel>=5.1`)
- **Primary Modules:** `ian_safety/stage2/{cohort.py,geometry.py,inference.py,analysis.py,run.py}`, `notebooks/03_stage2_toothfairy3_mirror_tta.ipynb`, `scripts/build_stage2_colab.py`
- **Private Colab Storage (Outside Git):**
  - `TF3`: `/content/drive/MyDrive/CBCT_Data/ToothFairy3.zip`
  - `CACHE`: `/content/drive/MyDrive/CBCT_Data/preds_dentalsegmentator_v100_ToothFairy3` (`526` no-TTA masks)
  - `CANALS`: `/content/drive/MyDrive/CBCT_Data/runs_stage1b_toothfairy/ToothFairy3/per_canal_metrics.csv` (`1,052` rows)
  - `WEIGHTS`: `/content/drive/MyDrive/CBCT_Data/Dataset112_DentalSegmentator_v100.zip` (MD5 `b71cd5230168d28a4f71b078265b76be`)
  - `OUTPUT`: `/content/drive/MyDrive/CBCT_Data/research_stage2_mirror_v1`
- **Testing:** `pytest` (`34` tests across `tests/test_geometry_and_metrics.py`, `tests/test_repo_hygiene.py`, `tests/test_stage2.py`, `tests/test_toothfairy_adapter.py`, `tests/test_viz_and_material_flip.py`)

## Constitution Check

- **License & data separation:** PASS — TF3 and Stage-2 outputs live strictly under `MyDrive/CBCT_Data/research_stage2_mirror_v1`; MIT repo contains code/spec/tests only; unrelated repositories untouched.
- **Zero-Leakage Hygiene:** PASS — `tests/test_repo_hygiene.py` enforces zero CBCTs, weights, `.png`/`.jpg`, or uncleared notebook outputs in Git.
- **Protocol Freeze:** PASS — `protocol.json`, `selection.csv`, and `runtime.json` locked on `case_074` pilot (`113` total cases, `8` mirror views, `0` changed no-TTA replay voxels).
- **Verification Gate:** PASS — `34 passed` locally after latest Notebook 03 + builder changes.

## Execution Phases

### Phase A — Colab Batch Inference (`MODE = "resume"`, Same GPU Type)
1. Keep `MODE = "resume"` and `RESEARCH_AND_GROUPS_REVIEWED = True` in Cell 1 of `03_stage2_toothfairy3_mirror_tta.ipynb`.
2. Set `RESUME_LIMIT = 35` (or `40`) so each Colab GPU session runs ~2.1–2.4 hours across the remaining `112` scans (`~6.8 h` total estimated at `3.6 min/scan`).
3. Run from top on the **same GPU type** used for `case_074` (`runtime.json` lock) across ~3 sessions until Cell 4 prints `113 of 113 case archives present`.

### Phase B — CPU Cohort Validation & Report Generation (`MODE = "report"`)
1. Switch Colab to a **CPU** runtime (no GPU needed).
2. Set `MODE = "report"` in Cell 1 and run all cells.
3. Verify `complete.json` is written and inspect:
   - `paired_summary.csv` (persistent, resolved, new errors across `cached` vs. `identity` vs. `tta`)
   - `budgets.csv` & `performance.csv` (10% budget threshold, realized alert rate, AUROC, localized sensitivity, missed windows, cluster-bootstrap CIs)
   - `paths.csv`, `failures.csv`, and `sentinel_stations.csv` (`case_405 R`, `case_501 R`, `case_210 L`)
   - Per-canal material plan-flip comparison (`edentulous_unsafe_material_plan_flip_pct`, `worst_window_material_plan_flip_pct`)

### Phase C — Forensic Audit, Documentation, & Preprint / Stage-3 Transition
1. Visually inspect any severe residual `tta` errors with zero/low view disagreement (`failures.csv`) on grayscale CBCT slices.
2. Document verified aggregate Stage-2 findings in `docs/BLUEPRINT.md`, `docs/STAGE2.md`, and `README.md` (keeping raw case IDs and private Drive paths out of Git).
3. Merge `codex/stage2-uncertainty` cleanly into `main` after `pytest` verification and push to GitHub.
4. Draft the methods preprint (Stage 1A + Stage 1B + Stage 2), deferring custom training, verifying TotalSegmentator training-case disjointness only if a comparison is later attempted, and planning the Stage-3 `20–30` scan blinded dual-clinician tracing protocol.
