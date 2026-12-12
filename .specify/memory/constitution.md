# `ian-safety-eval` Constitution

## Core Principles

### I. License & Commercial Firewall (NON-NEGOTIABLE)
`ian-safety-eval` source code is MIT-licensed and strictly separated from non-commercial datasets and weights. `ToothFairy2` / `ToothFairy3` (`CC BY-NC-SA 4.0`) and `TotalSegmentator -ta teeth` (academic key, trained on `ToothFairy3`) MUST remain confined to the open academic research project and MUST NEVER be mixed into any commercial weights or pipelines. Unrelated sibling repositories MUST remain untouched.

### II. BYOD & Zero-Leakage Repository Hygiene (NON-NEGOTIABLE)
Raw CBCT volumes, patient identifiers, model weights, raster images (`.png`, `.jpg`), `.private.json`, and uncleared Colab notebook outputs MUST NEVER be committed to Git (`tests/test_repo_hygiene.py` enforces this gate). All public outputs are anonymized aggregate CSVs or vector/diagnostic plots stored outside Git on private storage until explicitly scrubbed for publication.

### III. Physical-Coordinate Clinical Truth
All evaluation runs in canonical RAS+ physical millimeters using real voxel spacing `(dz, dy, dx)` without downsampled voxel approximations. Local drop-outs MUST be explicitly audited (never silently skipped), implant-bearing mandibular body (`body_*`) MUST be stratified separately from ascending ramus (`ramus_*`), superior-vs-inferior border decomposition (`canal_height_bias_mm` vs. `center_z_shift_mm`) MUST distinguish protocol lumen thinning from vertical displacement, and plan-flip reporting MUST include clinically material flips (`>= 1.0 mm` error or drop-out).

### IV. Scientific Conservatism & Protocol Freeze
Cohorts, pairing rules, calibration/evaluation splits, and operating-point budgets MUST be frozen (`protocol.json`, `selection.csv`) before observing evaluation outcomes. Reports MUST disclose persistent, resolved, and newly introduced errors, selection enrichment bias (regression to the mean), and single-checkpoint mirror-TTA limitations (correlated views of one fold cannot measure between-model uncertainty or unselected population prevalence). Independent zero-shot comparisons against `TotalSegmentator` require verified training-case disjointness from `ToothFairy3`.

### V. Reproducible Verification & Packaging Gate
Every code or notebook change MUST pass the full `pytest` suite (including `tests/test_repo_hygiene.py` and `tests/test_stage2.py`). Whenever `ian_safety/` Stage-2 modules or `notebooks/03_stage2_toothfairy3_mirror_tta.ipynb` are modified, `scripts/build_stage2_colab.py` MUST rebuild `dist/03_stage2_toothfairy3_mirror_tta.ipynb` (kept outside Git via `.gitignore`) and pass offline standalone verification before committing.

## Scope & Prioritization Constraints

- **Current Phase:** Stage 2 complete (mirror-TTA evaluation on the frozen `113`-scan `ToothFairy3` cohort, `DentalSegmentator v100` `fold_0`, merged into `main`); Stage 3 protocol drafted.
- **Deferred Scope:** Custom model training (`DentVoxel` ↔ `ToothFairy3` loss ablations) is explicitly deferred until after Stage 2 and the methods preprint.
- **Post-Stage-2 Priority:** Methods preprint covering Stage 1A/1B + Stage 2 findings (including high-agreement severe errors), followed by Stage 3 blinded dual-clinician tracings from scratch (no AI pre-labels) on `20–30` external scans.

## Development Workflow & Quality Gates

- Execute Stage-2 Colab runs through single-writer atomic `.zip` receipts (`case_XXX.zip`) locked to `study_id` and `runtime.json` (`gpu`, `nnunetv2==2.6.2`, `RELEASE_MD5`).
- Do not modify `ian_safety/stage2/` code during an active `resume` run without starting a clean output directory (`protocol.json` / `runtime.json` freeze guard).
- Non-clinical disclaimer applies to every script, notebook, and publication artifact: research evaluation toolkit only, not a cleared medical device.

## Governance

This constitution supersedes ad-hoc changes across `ian-safety-eval`. Amendments require updating this file, aligning active feature specs under `specs/`, and passing the full `pytest` verification suite.

**Version**: 1.0.0 | **Ratified**: 2026-12-09 | **Last Amended**: 2026-12-09
