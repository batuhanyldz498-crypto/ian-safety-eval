# Feature Specification: Stage-2 Mirror-TTA & Local Canal Warning Study

> **Historical planning record (v0.2.0 wording).** Superseded by the README and `docs/`; see the v0.2.1 release notes for corrections. "Unsafe"/"breach" here means disagreement with the reference annotation, and "edentulous" means auto-detected tooth-free body segments.

**Feature Branch**: `codex/stage2-uncertainty`
**Created**: 2026-12-09
**Status**: Stage 2 Complete (`T001`–`T012` Verified; Preprint `T013` & Stage-3 Protocol `T014` Pending)
**Input**: Stage-2 mirror test-time augmentation (TTA) and local 1 mm cross-sectional uncertainty warning evaluation on `ToothFairy3` (`DentalSegmentator v100` fold 0).

---

## Background & Prior Verified Baselines

1. **Stage 1A (`DentVoxel`, 100 scans / 200 canals, `DentalSegmentator v100` `fold_0 --disable_tta`):**
   - Labels initialised with the same model (agreement, not an independent test): whole-canal 3D Dice `94.29 ± 7.27%` (median & P90 HD95 = `0.300 mm` = 1 voxel) exceeded solid mandible Dice (`84.98–90.92%`).
   - Still surfaced `1/200` total drop-out (`35.0 mm`), `3.02%` (`6/199`) canals with `≥ 2.0 mm` unsafe roof error (max `4.25 mm`), and up to `81.82%` worst-10mm-window plan flips.
2. **Stage 1B (`ToothFairy3`, 526 scans / 1,052 canals / 721 edentulous canals, `TF3F` + `TF3P` + `TF3S`):**
   - Cross-dataset audit (no known training overlap; not confirmed with the model authors): whole-canal Dice `83.11 ± 6.42%`, median HD95 `0.520 mm` (P90 `0.900 mm`).
   - Surfaced **`61/1,052` (`5.80%`)** mandibular-body canals breaching `≥ 1.5 mm` roof difference (`33/1,052` = `3.14%` `≥ 2.0 mm`, max `9.00 mm`), **`22/721` (`3.05%`)** canals with tooth-free body segments breaching `≥ 1.5 mm` (max `6.00 mm`), **`69/1,050` (`6.57%`)** mental-zone breaches `≥ 1.5 mm`, and **`1.22%` edentulous / `4.02%` worst-window** clinically material (`≥ 1.0 mm` or drop-out) plan flips.
   - Visually verified on grayscale CBCT cross-sections (`ian_safety/viz.py`): `case_405 R` (`-6.00 mm` edentulous breach), `case_501 R` (mid-body drop-out at `s=58 mm`), and `case_210 L` (`-6.13 mm` incisive branch vs. superior mental-foramen exit).
3. **Why Fold-0 Mirror TTA:**
   - `DentalSegmentator v100` (Zenodo `10829675`) released only `fold_0`; the author confirmed only one fold was trained. Stage 2 evaluates whether standard 8-view mirror TTA resolves local errors and whether inter-view roof disagreement at 1 mm stations flags remaining failures.

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Deterministic Cohort Freeze & Stage-1B Reconciliation (Priority: P1) [COMPLETE]

Freeze the exact Stage-2 paired cohort (`selection.csv`, `protocol.json`) from the full `526`-scan / `1,052`-canal Stage-1B inputs without inspecting any TTA outputs, and regenerate `per_canal_metrics.csv` deterministically on CPU when missing from Drive.

**Independent Test**: Verified by `tests/test_stage2.py::test_prepare_binds_original_order_without_reading_volumes`, `test_standalone_prepare_runs_offline_without_weights`, and owner execution of `MODE = "prepare"` in Colab yielding **`113` total cases** (`1` completed pilot + `112` pending) from the `526`-scan cache.

**Acceptance Scenarios**:
1. **Given** `ToothFairy3.zip`, `526` cached no-TTA masks, and `per_canal_metrics.csv`, **When** `MODE = "prepare"` runs on CPU, **Then** every distinct scan containing one of the `61` body-breach canals is enrolled alongside `1` subset-matched clean control, preserving `case_405 R`, `case_501 R`, and `case_210 L`.
2. **Given** `per_canal_metrics.csv` is absent on Drive, **When** Cell 3 runs with `AUTO_REGENERATE_CANALS = True`, **Then** it stages masks to local SSD, evaluates in parallel with Drive checkpoints every 25 scans, and produces the exact `1,052`-row fingerprint (`61` body, `22` edentulous, `69` mental breaches).

---

### User Story 2 - 1-Scan GPU Pilot & Deterministic No-TTA Replay Check (Priority: P1) [COMPLETE]

Run `MODE = "pilot"` on 1 scan under locked `runtime.json` (`nnunetv2==2.6.2`, Zenodo `10829675` MD5-verified) to measure wall-clock runtime, inspect allowed mirror axes, and verify fresh identity replay matches the archived Stage-1B mask.

**Independent Test**: Owner GPU pilot completed on `case_074` (`2026-12-09`) with:
- `8` views across axes `[[], [0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]]`
- Elapsed time: **`3.6 min`** (`~6.8 h` estimated for remaining `112` cases on the same GPU)
- `Canal voxels changed on no-TTA replay`: **`0`**
- `Path status`: **`['localized', 'localized']`**

---

### User Story 3 - Resumable Full-Cohort Mirror-TTA Inference & Final Report (Priority: P1) [COMPLETE]

Run `MODE = "resume"` in resumable batches on the **exact same Colab GPU type** until all `113/113` `case_XXX.zip` archives are written, then run `MODE = "report"` on CPU to produce all primary and secondary evaluation tables.

**Independent Test**: `finish(study)` validated all `113` receipts, ZIP CRCs, `run_id` (`58421fb96bac93b0...`), and cached prediction SHA-256 hashes (`226/226` canals `localized`, `0` runtime drift between `cached` and `identity`), and wrote `complete.json` plus all 11 CSV tables.

**Acceptance Scenarios**:
1. **Given** `113/113` valid case archives in `OUTPUT`, **When** `MODE = "report"` executes on CPU, **Then** `paired_summary.csv` quantifies persistent, resolved, and new `≥ 1.5 mm` / `≥ 2.0 mm` / drop-out events comparing `cached` vs. `identity` vs. `tta` (verified: apparent body roof-only reduction `−8.04%` at `≥ 2.0 mm` masked `+8.93%` new drop-outs; composite body `≥ 1.5 mm` `+4.46%` on breaches and `+6.25%` new harm on controls, `+6.33%` on control edentulous ridges).
2. **Given** calibration thresholds locked to the `10%` predicted-body-window alert budget on calibration clusters (seed `10829675`), **When** evaluated on held-out clusters, **Then** `performance.csv` reports realized window alert rate, AUROC, localized sensitivity, missed windows, and 1,000-draw cluster-bootstrap 95% CIs (`edentulous 10 mm ≥ 1.5 mm`: `gate_auc = 0.929`, `combined_10pct` `14.9%` sensitivity at `3.88%` alert rate due to `8.68%` calibration missingness; `sd_only_10pct` `52.2%`; `combined_20pct` `61.2%`), plus exact station rows for `case_405 R`, `case_501 R`, and `case_210 L` in `sentinel_stations.csv` and CBCT forensic verification (`T011`).

---

### User Story 4 - Post-Stage-2 Publication & Stage-3 Clinical Path (Priority: P2) [PENDING]

Synthesize Stage 1A/1B + Stage 2 findings into a methods preprint (including any severe errors where all mirror views agree) and plan Stage-3 validation while keeping TF3 isolated from any commercial work and unrelated repositories untouched.

**Explicit Scope Exclusions & Constraints**:
- **Custom training is deferred** beyond Stage 2 and the methods preprint.
- **TotalSegmentator (`-ta teeth`) disclaimer:** TotalSegmentator documents that its `teeth` task is based on `ToothFairy3`; any future comparison on `ToothFairy3` requires verified training-case disjointness for that checkpoint before claiming an independent zero-shot comparison.
- **Next clinical step after Stage 2:** Prioritize **`20–30` external scans traced independently from scratch by two blinded clinicians** (zero AI pre-labels) to benchmark worst-case model roof error against human inter-observer variability.

---

## Edge Cases & Operational Risks

- **GPU runtime lock (`runtime.json`):** Switching GPU models mid-run fails the `run_id` / `runtime.json` consistency check; all `MODE = "resume"` sessions MUST use the exact GPU type used in the `case_074` pilot.
- **Session timeout budget:** At `3.6 min/scan`, `112` pending scans require `~6.8 h` total GPU wall time; run in safe batches (`RESUME_LIMIT = 35` or `40`, ~2.1–2.4 h per batch).
- **Infeasible 10% budget:** If predicted view-missingness alone exceeds the `10%` calibration budget, `budgets.csv` reports infeasibility and the missingness-only rate without relaxing cutoffs post-hoc.
