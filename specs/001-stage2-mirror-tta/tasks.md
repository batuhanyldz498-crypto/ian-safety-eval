---
description: "Ordered Stage-2 execution and post-Stage-2 publication task checklist for ian-safety-eval"
---

# Tasks: Stage-2 Mirror-TTA & Local Canal Warning Study

> **Historical planning record (v0.2.0 wording).** Superseded by the README and `docs/`; see the v0.2.1 release notes for corrections. "Unsafe"/"breach" here means disagreement with the reference annotation, and "edentulous" means auto-detected tooth-free body segments.

**Input**: Design documents in `specs/001-stage2-mirror-tta/`
**Branch**: `codex/stage2-uncertainty` (merged into `main`)

---

## Phase 1: Completed Stage-1 & Stage-2 Foundation

- [x] T001 Complete Stage-1A `DentVoxel` 100-scan (`200`-canal) circularity & human-edit audit (`94.29%` Dice, `0.300 mm` median/P90 HD95)
- [x] T002 Complete Stage-1B `ToothFairy3` 526-scan (`1,052`-canal / `721` with tooth-free segments) cross-dataset audit (`61` body breaches, `22` edentulous breaches, `69` mental breaches) and publish `cb4d428` to GitHub (`batuhanyldz498-crypto/ian-safety-eval`)
- [x] T003 [P] Implement `ian_safety/stage2/{cohort.py,geometry.py,inference.py,analysis.py,run.py}`, `docs/STAGE2.md`, `scripts/build_stage2_colab.py`, and `tests/test_stage2.py` (commit `47cf707`)
- [x] T004 Upgrade `notebooks/03_stage2_toothfairy3_mirror_tta.ipynb` and `scripts/build_stage2_colab.py` with `ian_safety/cli.py` bundling plus parallel, local-SSD, checkpointed Stage-1B CSV regeneration (`34 passed`)
- [x] T005 Execute `MODE = "prepare"` in Colab (`ToothFairy3.zip`, `526`-mask cache, regenerated `1,052`-row CSV) locking **`113` selected scans** in `research_stage2_mirror_v1/protocol.json` and `selection.csv`
- [x] T006 Execute 1-scan GPU `MODE = "pilot"` on `case_074`: verified **`3.6 min`** elapsed (`~6.8 h` remaining for `112` cases), **`8` views** across `[0, 1, 2]`, **`0` changed voxels** on no-TTA replay, and **`['localized', 'localized']`** path status
- [x] T007 Initialize Spec Kit (`.specify/memory/constitution.md` and `specs/001-stage2-mirror-tta/{spec,plan,tasks}.md`) and commit clean state on `codex/stage2-uncertainty`

---

## Phase 2: Complete Stage-2 Mirror-TTA Inference & Report (Owner Colab Run)

- [x] T008 Run `MODE = "resume"` in Colab on the **exact same GPU type** used for `case_074` (`RESEARCH_AND_GROUPS_REVIEWED = True`, `RESUME_LIMIT = 35` or `40` per ~2.1–2.4 h session) until `113 of 113 case archives present` *(verified `113/113` archives)*
- [x] T009 Switch Colab to **CPU** runtime, set `MODE = "report"`, run all cells, and verify `complete.json` plus all output CSVs under `MyDrive/CBCT_Data/research_stage2_mirror_v1/` *(verified `complete.json` `run_id` `58421fb9...`, `226/226` `localized`)*
- [x] T010 Analyze `paired_summary.csv`, `budgets.csv`, `performance.csv`, `paths.csv`, `failures.csv`, `sentinel_stations.csv`, and material plan-flip shifts (`cached` vs. `identity` vs. `tta`) *(0 runtime drift; roof-to-dropout reversal `+8.93%` body drop-out; control harm `+6.25%` body / `+6.33%` edentulous; `gate_auc = 0.929` vs. `14.9%` `combined_10pct` sensitivity)*
- [x] T011 Inspect top residual high-agreement severe `tta` failures (`failures.csv`) on grayscale CBCT cross-sections to separate true failure modes from GT/branch ambiguity *(6-panel CBCT audit verified unanimous/low-SD edentulous omissions `case_107 R`, `case_273 L`, `case_124 R`, TTA washout of superior mental exits `case_417 R`/`case_150 R`, and TTA trabecular drop-out `case_501 R`)*

---

## Phase 3: Repository Finalization, Preprint, & Stage-3 Transition

- [x] T012 Update `docs/STAGE2.md`, `docs/BLUEPRINT.md`, and `README.md` with verified aggregate Stage-2 metrics (zero raw CBCTs/IDs), verify `pytest` passes (`34+` tests), merge `codex/stage2-uncertainty` into `main`, and push to GitHub
- [ ] T013 Draft methods preprint covering Stage 1A circularity, Stage 1B HD95 blind spots + lumen-vs-shift decomposition, and Stage 2 mirror-TTA persistence + local warning performance (including any high-agreement failures); keep custom training deferred
- [x] T014 Design Stage-3 clinical calibration protocol: `20–30` external scans traced independently from scratch by two blinded clinicians (no AI pre-labels), keeping `ToothFairy3` strictly isolated from any commercial weights (`TotalSegmentator` excluded from independent claims unless training-case disjointness is verified) *(protocol published in [`docs/STAGE3_PROTOCOL.md`](../../docs/STAGE3_PROTOCOL.md))*
