# `ian-safety-eval` — Local Clinical-Safety Evaluation for 3D Mandibular Canal (IAN) Tracing

> **Why this exists:** Whole-scan 3D Dice or mean centerline error can look strong (>80% Dice) while hiding a `1.5–2.0+ mm` local miss — or a complete canal drop-out — on the few cross-sectional slices directly beneath a planned posterior mandibular implant where a `2.0 mm` safety margin determines whether the treatment plan must change.

**Research & Non-Clinical Disclaimer:** This package is an open-source **evaluation and auditing toolkit** for 3D mandibular canal / inferior alveolar nerve (IAN) segmentation research. It is **not** a cleared medical device and must not be used for clinical diagnosis or surgical planning. Raw CBCT scans, patient identifiers, and commercial weights are strictly Bring-Your-Own-Data (BYOD) and never stored in Git.

![Clinical-safety evaluation schematic for automated mandibular implant planning](docs/assets/cpr_safety_schematic.svg)

## Results at a Glance

| Stage & Cohort | Global Metrics | Local Implant-Site Safety & Key Takeaway |
|---|---|---|
| **Stage 1A · `DentVoxel`** (`100` scans / `200` canals, `DentalSegmentator v100` `fold_0`) | `94.29 ± 7.27%` Dice · `0.300 mm` median/P90 HD95 | **AI pre-labeling circularity** still hid `3.02%` (`6/199`) canals `≥ 2.0 mm` unsafe roof error (max `4.25 mm`), `1/200` total drop-out (`35.0 mm`), and up to `81.82%` worst-window plan flips. |
| **Stage 1B · `ToothFairy3`** (`526` scans / `1,052` canals / `721` edentulous) | `83.11 ± 6.42%` Dice · `0.520 mm` median HD95 (P90 `0.900 mm`) | Sub-mm HD95 masked **`5.80%`** (`61/1,052`) body, **`3.05%`** (`22/721`) edentulous, and **`6.57%`** (`69/1,050`) mental-zone `≥ 1.5 mm` breaches; `4.02%` worst-window material plan flips. |
| **Stage 2 · `ToothFairy3` Mirror-TTA** (`113` matched scans / `226` canals) | `0` `cached` vs. `identity` drift · `226/226` `localized` | Apparent `−8.04%` body `≥ 2.0 mm` roof fix masked **`+8.93%` new body drop-outs**; clean controls degraded (`+6.25%` body, `+6.33%` edentulous `≥ 1.5 mm`); `gate_auc = 0.929` vs. `14.9%` at `combined_10pct`, with `std = 0.000` silent misses. |

---

## Core Metrics (Physical Millimeters, Canonical RAS+)

Every scan is canonicalized to RAS+ and evaluated in **true physical millimeters** using its real voxel spacing `(dz, dy, dx)` (no downsampled voxel metrics):

1. **Arch-Aligned `1.0 mm` Cross-Sections (CPR):**
   - Evaluates **right (`R`) and left (`L`) canals separately**, fitting a smooth 3D arc-length centerline from mandibular foramen (posterior) to mental foramen (anterior) sampled every `1.0 mm`.
   - Builds implant-planning cross-sectional planes perpendicular to the horizontal arch tangent at every station `s`.
2. **Explicit Canal Drop-Out Auditing (Never Silently Skipped):**
   - Reports **Station Drop-Out Rate (%)** and **Max Contiguous Drop-Out Length (mm)** wherever the prediction misses the canal locally.
3. **Signed Superior-Border (Roof) Error (`e_sup` in mm):**
   - `e_sup(s) = z_roof_pred(s) − z_roof_gt(s)`:
     - **`e_sup < 0` (Unsafe Inferior Underestimation):** Model predicts the canal *deeper* than reality → **nerve-injury risk** (`unsafe_err = max(0, −e_sup)`).
     - **`e_sup > 0` (Conservative Superior Overestimation):** Model predicts the canal *higher* than reality → risks unnecessarily shortening or rejecting an implant.
4. **Alveolar Crest-to-Canal Bone Height & Plan-Flip Simulation:**
   - When a mandible bone mask is provided, computes residual bone height from canal roof to alveolar crest (`H_gt`, `H_pred`) and flags both raw **unsafe plan-threshold flips** and **clinically material plan flips** (plan flip with `≥ 1.0 mm` unsafe roof error or drop-out, under a `2.0 mm` nerve clearance margin at `8 mm` and `10 mm` implant thresholds).
5. **Dual-Tier Local Implant-Site ROIs & Forensic Visualization (`ian_safety/viz.py`):**
   - **Body vs. Ramus Stratification:** Separates horizontal implant-bearing mandibular body (`body_*`) from ascending ramus (`ramus_*`) and decomposes roof vs. floor error (`canal_height_bias_mm` vs. `center_z_shift_mm`).
   - **Tier 1A — Edentulous Posterior Mandibular Gaps:** Automatically detects missing permanent posterior mandibular teeth (`FDI 34–37`, `44–47`) above the canal and evaluates the local implant-candidate zone.
   - **Tier 1B — Mental Foramen / Anterior Loop Zone:** Anterior-most `10 mm` of each canal.
   - **Tier 2 — Every-Scan `10 mm` Sliding Worst-Case Window:** Worst-window max unsafe roof error, material plan-flip rate, and worst-window drop-out rate across every scan, plus grayscale CBCT CPR failure montages and longitudinal safety ribbons.
6. **Whole-Scan Reference Metrics (Side-by-Side):**
   - Whole-scan 3D Dice, clDice (centerline topology), Mean Centerline Distance (mm), and 3D HD95 (mm) — enabling direct **Whole-Scan Dice vs. Worst-Case Local Unsafe Error (mm)** audits.

---

## Staged Benchmark Plan

- **Stage 1A (DentVoxel Circularity & Human-Edit Audit — Complete, 100 Scans / 200 Canals):** Audited `DentalSegmentator v100` (Zenodo `10829675`, `nnU-Net v2`) on `DentVoxel` (`0.3 mm` isotropic) via [`notebooks/01_stage1_dentalsegmentator_dentvoxel_audit.ipynb`](notebooks/01_stage1_dentalsegmentator_dentvoxel_audit.ipynb). Whole-canal Dice (`94.29 ± 7.27%`, median & P90 HD95 = `0.300 mm` = 1 voxel) exceeded mandible Dice (`84.98–90.92%`). The [dataset authors](https://www.nature.com/articles/s41597-026-08868-8) document DentalSegmentator pre-labeling. Despite this shared provenance, `ian-safety-eval` caught `1/200` total drop-out (`35.0 mm` max contiguous drop-out, `6.00%` `≥ 2.0 mm`), `3.02%` (`6/199`) canals with `≥ 2.0 mm` unsafe roof error (max `4.25 mm`), and up to `45.45–81.82%` worst-10mm-window plan flips (e.g., `case_042 R` at `89.23%` Dice with `2.00 mm` unsafe roof error).
- **Stage 1B (Cross-dataset Audit — Complete, 526 Scans / 1,052 Canals):** Audited `DentalSegmentator v100` on `ToothFairy3` via [`notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb`](notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb) (`ian-safety audit-toothfairy` + `ian_safety/viz.py`). Despite `83.11 ± 6.42%` Dice and `0.520 mm` median HD95 (P90 `0.900 mm`), **`5.80%`** (`61/1,052`) of mandibular-body canals breached `≥ 1.5 mm` unsafe roof error (`2.00%` `≥ 2.0 mm`, max `9.00 mm`), **`3.05%`** (`22/721`) of edentulous implant canals breached `≥ 1.5 mm` (max `6.00 mm`), **`6.57%`** (`69/1,050`) breached `≥ 1.5 mm` in the mental exit zone, and clinically material (`≥ 1.0 mm` / drop-out) plan flips averaged `1.22%` (edentulous) to `4.02%` (worst 10 mm window, P90 `9.09%`, max `100%`). Body roof/floor decomposition (`-0.219 mm` height bias vs. `-0.029 mm` midpoint Z-shift) and CBCT cross-section overlays separated systematic lumen thinning from real tracking failures (`case_405 R`, `case_501 R`, `case_210 L`).
- **Stage 2 (Mirror-TTA & Local Uncertainty Audit — Complete, 113 Scans / 226 Canals):** Evaluated stock 8-view mirror TTA of `DentalSegmentator v100` (`fold_0`; [only fold 0 was trained](https://github.com/gaudot/SlicerDentalSegmentator/issues/35#issuecomment-4516492204)) on `113` frozen `ToothFairy3` scans ([Notebook 03](notebooks/03_stage2_toothfairy3_mirror_tta.ipynb), [STAGE2.md](docs/STAGE2.md)). Mirror TTA **did not rescue** severe canal errors (`0` drift between `cached` and `identity` replay): apparent roof-only reductions (`−8.04%` body `≥ 2.0 mm`) masked a **`+8.93%` rise in body drop-outs** (composite body `≥ 1.5 mm` `+4.46%`) and **statistically significant degradation of clean matched controls** (`+6.25%` body, `+6.33%` edentulous `≥ 1.5 mm`; worst-window material plan flips `0.325% → 0.812%`). Inter-view disagreement strongly ranked held-out edentulous errors (`gate_auc = 0.929`, `0.949` within `HD95 ≤ 1.0 mm`), yet pre-specified `combined_10pct` caught only `14.9%` (`52.2%` `sd_only_10pct`, `61.2%` `combined_20pct`), mental-zone discrimination fell (`gate_auc = 0.658`), and CBCT forensic checks confirmed zero-SD silent edentulous misses (`case_107 R` `−2.40 mm`), TTA mental-exit washouts (`case_417 R`, `case_150 R`), and trabecular drop-outs (`case_501 R`).
- **Stage 3 (Multi-Clinician Clinical Calibration — Protocol Ready):** Evaluate against blinded **dual-clinician tracings from scratch** (zero AI pre-labels) on `20–30` external multi-scanner CBCT scans (`≥ 2` scanners) to benchmark worst-case model error directly against inter-clinician variability. See the [Stage-3 clinical calibration protocol](docs/STAGE3_PROTOCOL.md).

> **Dataset Licensing Notice:** Public datasets are BYOD. Note that `ToothFairy2` and `ToothFairy3` are licensed under **CC BY-NC-SA 4.0 (Non-Commercial)** and must be used strictly for non-commercial academic research.

---

## Quickstart

```bash
pip install -e ".[toothfairy,dev]"
pytest -v

# Audit predicted NIfTI masks against DentVoxel ground truth
ian-safety audit-dentvoxel \
  --dentvoxel-dir data/DentVoxel.zip \
  --pred-dir predictions/dentalsegmentator_v100 \
  --pred-canal-labels 5 \
  --out-dir runs/stage1a_dentvoxel

# Audit predicted masks against ToothFairy2 (.mha) or ToothFairy3 (.nii.gz) ground truth
ian-safety audit-toothfairy \
  --toothfairy-dir data/ToothFairy3.zip \
  --pred-dir predictions/dentalsegmentator_v100_tf3 \
  --pred-canal-labels 5 \
  --out-dir runs/stage1b_toothfairy3
```

---

## Automated Implant Planning Scope & Bring-Your-Own-Model

- **Model-agnostic evaluation:** Any 3D volumetric segmentation model that exports NIfTI or MetaImage masks (`nnU-Net`, `SwinUNETR`, `MedNeXt`, `Vista3D`, `MedSAM 2`, or in-house research checkpoints) can be audited directly via `ian-safety` CLI or Python APIs in canonical RAS+ physical millimeters.
- **Clinical boundary:** This toolkit specifically audits **posterior mandibular vertical nerve safety** — superior-border (`e_sup`) roof underestimation, explicit canal drop-outs, edentulous alveolar crest-to-canal height, `8/10 mm + 2 mm` plan-threshold flips, mental `10 mm` exit zone misses, and local cross-sectional uncertainty gating. Full automated surgical implant planning additionally requires bucco-lingual ridge width, lingual undercut clearance, adjacent tooth-root clearance, prosthetic axis alignment, and maxillary sinus/nasal landmarks.
- **Further reading & citation:** See [docs/BLUEPRINT.md](docs/BLUEPRINT.md), [docs/STAGE2.md](docs/STAGE2.md), and [CITATION.cff](CITATION.cff).
