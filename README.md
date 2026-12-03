# `ian-safety-eval` — Local Clinical-Safety Evaluation for 3D Mandibular Canal (IAN) Tracing

> **Why this exists:** Whole-scan 3D Dice or mean centerline error can look strong (>80% Dice) while hiding a `1.5–2.0+ mm` local miss — or a complete canal drop-out — on the few cross-sectional slices directly beneath a planned posterior mandibular implant where a `2.0 mm` safety margin determines whether the treatment plan must change.

**Research & Non-Clinical Disclaimer:** This package is an open-source **evaluation and auditing toolkit** for 3D mandibular canal / inferior alveolar nerve (IAN) segmentation research. It is **not** a cleared medical device and must not be used for clinical diagnosis or surgical planning. Raw CBCT scans, patient identifiers, and commercial weights are strictly Bring-Your-Own-Data (BYOD) and never stored in Git.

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
   - When a mandible bone mask is provided, computes residual bone height from canal roof to alveolar crest (`H_gt`, `H_pred`) and flags **unsafe plan-threshold flips** (under a `2.0 mm` nerve clearance margin at `8 mm` and `10 mm` implant thresholds, plus `≥ 1.5 mm` and `≥ 2.0 mm` unsafe local roof error).
5. **Dual-Tier Local Implant-Site ROIs:**
   - **Tier 1A — Edentulous Posterior Mandibular Gaps:** Automatically detects missing permanent posterior mandibular teeth (`FDI 34–37`, `44–47`) above the canal and evaluates the `±5 mm` local implant-candidate zone.
   - **Tier 1B — Mental Foramen / Anterior Loop Zone:** Anterior-most `10 mm` of each canal.
   - **Tier 2 — Every-Scan `10 mm` Sliding Worst-Case Window:** Worst-window max unsafe roof error, P95 unsafe error, and worst-window drop-out rate across every scan.
6. **Whole-Scan Reference Metrics (Side-by-Side):**
   - Whole-scan 3D Dice, clDice (centerline topology), Mean Centerline Distance (mm), and 3D HD95 (mm) — enabling direct **Whole-Scan Dice vs. Worst-Case Local Unsafe Error (mm)** audits.

---

## Staged Benchmark Plan

- **Stage 1A (DentVoxel Circularity & Human-Edit Audit — Complete, 100 Scans / 200 Canals):** Audited `DentalSegmentator v100` (Zenodo `10829675`, `nnU-Net v2`) on `DentVoxel` (`0.3 mm` isotropic) via [`notebooks/01_stage1_dentalsegmentator_dentvoxel_audit.ipynb`](notebooks/01_stage1_dentalsegmentator_dentvoxel_audit.ipynb). Whole-canal Dice (`94.29 ± 7.27%`, median & P90 HD95 = `0.300 mm` = 1 voxel) exceeded mandible Dice (`84.98–90.92%`), proving DentVoxel canals were pre-labeled with DentalSegmentator; even so, `ian-safety-eval` caught `1/200` total drop-out (`35.0 mm` max contiguous drop-out, `6.00%` `≥ 2.0 mm`), `3.02%` (`6/199`) canals with `≥ 2.0 mm` unsafe roof error (max `4.25 mm`), and up to `45.45–81.82%` worst-10mm-window plan flips (e.g., `case_042 R` at `89.23%` Dice with `2.00 mm` unsafe roof error).
- **Stage 1B (Circularity-Free Zero-Shot External Audit — Ready):** Audit `DentalSegmentator v100` on independently annotated `ToothFairy3` (`.nii.gz`) / `ToothFairy2` (`.mha`) using [`notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb`](notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb) (`ian-safety audit-toothfairy`).
- **Stage 2 (Cross-Scanner Study):** Train controlled 3D models (`ToothFairy2/3` ↔ `DentVoxel`) comparing Dice+CE vs. topology/superior-weighted loss and evaluating whether local uncertainty (TTA / ensemble variance) reliably flags worst-case local implant-site failures.
- **Stage 3 (Multi-Clinician Clinical Calibration):** Evaluate against multi-reader clinician tracings on external multi-scanner clinical CBCT cohorts to benchmark model worst-case local error directly against inter-clinician disagreement.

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
