# `ian-safety-eval` — Technical & Research Blueprint

**Core Thesis:** Whole-scan overlap metrics (3D Dice, mean centerline distance) mask clinically decisive **local failures** along the inferior alveolar nerve / mandibular canal (IAN). A model can exceed 80% global Dice while under-estimating the superior (coronal) roof of the canal by `≥ 1.5–2.0 mm` — or dropping out completely — on the handful of cross-sectional slices directly beneath a planned implant site.

---

## 1. Verified Open-Source Models & Public CBCT Datasets (License-Audited)

| Asset | Source & Format | Mandibular Canal Labels | License & Commercial Boundary | Role in Benchmark |
|---|---|---|---|---|
| **DentVoxel** | Figshare (`10.6084/m9.figshare.31239889`), 100 CBCT NIfTI, `0.3 mm` isotropic | `35` (R canal), `36` (L canal), `2` (mandible), `3..34` (32 FDI teeth) | Public Figshare dataset terms (BYOD) | **Circularity / Human-Edit Audit + Cross-Scanner Target** |
| **ToothFairy2 / ToothFairy3** | Grand Challenge / UNIMORE (`ditto.ing.unimore.it`), `.mha` (TF2) / `.nii.gz` (TF3), `0.3 mm` isotropic | Bilateral IAN + jaws + FDI teeth (+ implants/restorations in TF3) | **CC BY-NC-SA 4.0 (Non-Commercial!)** — strictly academic benchmark only; never mix into commercial product weights | **Independent External Cross-Scanner Benchmark** |
| **DentalSegmentator (`v100`)** | Zenodo `10829675` (`Dataset112_DentalSegmentator_v100.zip`, Dot et al., *J. Dentistry* 2024), `nnU-Net v2` | Class `5`: Mandibular canal (+ Class `2`: Mandible, `3/4`: Teeth) | Open Zenodo weights + Apache-2.0 `nnU-Net v2` | **Stage-1 Zero-Shot SOTA Audit** |
| **TotalSegmentator (`-ta teeth`)** *(optional)* | `TotalSegmentator` CLI, `nnU-Net` (trained primarily on clinical CT) | `left/right_inferior_alveolar_canal` + FDI teeth | **Academic license key (`aca_...`) — Non-Commercial only** | **Optional CT→CBCT Domain-Shift Audit** |

---

## 2. Preliminary Forensic Finding (10-Scan DentVoxel Smoke Test)

Running `DentalSegmentator v100` (`fold_0 --disable_tta`) on the first 10 `DentVoxel` scans (`20` canals) revealed **AI-assisted pre-labeling circularity**:
- Whole-canal 3D Dice = **`94.89 ± 1.51%`** (max `97.22%`), clDice = **`99.82%`**, median HD95 = **`0.300 mm`** (`1.0` voxel on `18/20` canals), drop-out = `0.00%`.
- Paradoxically, solid **mandible** Dice (`84.98–90.92%`) was **lower** than thin mandibular canal Dice (`94.61–97.22%`), confirming that DentVoxel's mandibular canals were bootstrapped with `DentalSegmentator` in 3D Slicer with sparse local manual edits.
- Even so, `ian-safety-eval` isolated **5 posterior edentulous implant ridges** and detected **`1.25 mm`** local unsafe roof error (`case_009 L`, Dice `90.66%`) and an **`18.18%`** worst-10mm-window plan-flip rate (`case_002 R`, Dice `94.61%`, `0.50 mm` roof shift near borderline bone height).

**Methodological consequence:** Evaluating `DentalSegmentator` on `DentVoxel` is an *AI-prelabel circularity & human-edit audit*, **not** an independent zero-shot test. True external zero-shot auditing requires independently annotated ground truth (`ToothFairy2/3` and future multi-clinician clinical cohorts).

---

## 3. Exact Geometric & Clinical Safety Specification

All metrics run in **canonical RAS+ physical millimeter coordinates** using real NIfTI voxel spacing `(dz, dy, dx)`:
- **Per-side 1 mm arch-aligned cross-sections (`P(s)`):** Smooth geodesic core centerline ordered posterior → anterior (`mandibular foramen → mental foramen`), sampled every `1.0 mm`, resampled onto cross-sectional planes perpendicular to the horizontal arch tangent (`0.25 mm` in-plane).
- **Explicit drop-out auditing:** Station Drop-Out Rate (%) and Max Contiguous Drop-Out Length (mm) — missing predictions are never silently skipped.
- **Signed Superior-Border Error (`e_sup = z_roof_pred − z_roof_gt`):** `e_sup < 0` is **unsafe inferior underestimation** (nerve-injury risk); `e_sup > 0` is conservative overestimation.
- **Alveolar Crest-to-Canal Height & Unsafe Plan-Flip Rate:** Residual bone height above canal roof under a `2.0 mm` safety margin at `8 mm` and `10 mm` implant thresholds.
- **Dual-Tier ROIs:** (1A) Automatically detected posterior edentulous mandibular ridges (`≥ 5 mm` wide, bone `≥ 4 mm`, no overlying tooth), (1B) Mental Foramen / Anterior Loop (`10 mm`), (2) Every-scan `10 mm` sliding worst-case window — reported alongside global 3D Dice, clDice, mean surface distance, and HD95.

---

## 4. Staged Roadmap

1. **Stage 1 (Public Audits):**
   - `1A`: Complete 100-scan `DentVoxel` circularity & human-edit audit (`DentalSegmentator v100`).
   - `1B`: Add `ToothFairy2/3` adapter (`ian_safety/adapters/toothfairy.py`) + run true circularity-free zero-shot audit of `DentalSegmentator v100` on `ToothFairy2/3`.
   - `1C` *(optional)*: Audit `TotalSegmentator -ta teeth` (CT→CBCT domain shift) on `DentVoxel`.
2. **Stage 2 (Cross-Scanner Modeling & Uncertainty):**
   - Release `ian-safety-eval v0.1.0` publicly on GitHub.
   - Train clean 3D models (`ToothFairy3` ↔ `DentVoxel`) comparing Dice+CE vs. topology/superior-roof-weighted loss and evaluating local ensemble/TTA uncertainty for flagging `≥ 1.5 mm` unsafe implant windows.
3. **Stage 3 (Multi-Clinician Clinical Calibration & Paper):**
   - Collect multi-scanner clinical CBCT (`50–150` scans, `2+` scanners), keeping commercial weights strictly isolated from `CC BY-NC-SA 4.0` datasets.
   - Collect blind **dual-clinician tracings from scratch** (NO AI pre-labels) on `20–30` scans to calibrate model worst-case error directly against inter-clinician disagreement.
