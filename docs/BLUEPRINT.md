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

## 2. Stage-1A Empirical Finding (100-Scan / 200-Canal DentVoxel Audit)

Running `DentalSegmentator v100` (`fold_0 --disable_tta`) across all `100` `DentVoxel` scans (`200` canals) confirmed **AI-assisted pre-labeling circularity** while proving that high global Dice still hides severe local implant-site failures:
- **Circularity signature:** Whole-canal 3D Dice = **`94.29 ± 7.27%`** (median `95.67%`, P90 `96.43%`, max `97.22%`), clDice = **`99.08 ± 7.22%`** (median & P90 `100.00%`), and both median and P90 3D HD95 = **`0.300 mm`** (`1.0` voxel across >90% of canals; mean `1.20 ± 7.48 mm`, worst `80.34 mm`). Paradoxically, solid **mandible** Dice (`84.98–90.92%` on checked scans) remained lower than thin mandibular canal GT recall (`92.27–95.17%`), confirming DentVoxel canals were bootstrapped with `DentalSegmentator` and sparsely edited manually.
- **Hidden local clinical failures even inside circular ground truth:**
  - **Drop-outs:** `1/200` canal suffered a **100% complete drop-out** (max contiguous drop-out `35.0 mm`; **`6.00%`** of canals had `≥ 2.0 mm` contiguous drop-out; `5/200` canals had `100%` mental-zone drop-out).
  - **Unsafe roof underestimation (`e_sup < 0`):** **`3.52%`** (`7/199`) of evaluable canals had `≥ 1.5 mm` and **`3.02%`** (`6/199`) had `≥ 2.0 mm` full-canal unsafe roof error (max `4.25 mm`); **`2.51%`** (`5/199`) breached `≥ 2.0 mm` within their worst 10 mm mandibular-body window.
  - **High-Dice local misses & plan flips:** `case_033 L` (`84.45%` Dice) had `3.75 mm` worst-window unsafe roof error (`36.36%` plan flip); `case_042 R` (`89.23%` Dice) had `2.00 mm` unsafe roof error (`27.27%` plan flip); `case_018 R` (`88.77%` Dice) had `1.25 mm` unsafe roof error and **`45.45%`** worst-window plan flip (cohort max worst-window plan flip **`81.82%`**).
  - **Edentulous ridges:** `44/200` canals (`22.0%`) exhibited automatically detected posterior edentulous ridges (max `0.50 mm` unsafe roof error, max `16.67%` plan flip inside this circular cohort).

**Methodological consequence:** Evaluating `DentalSegmentator` on `DentVoxel` is an *AI-prelabel circularity & human-edit audit*, **not** an independent zero-shot test. True external zero-shot auditing requires independently annotated ground truth (`ToothFairy2/3` in Stage 1B and future multi-clinician clinical cohorts in Stage 3).

### Stage-1B Smoke-Test Finding (20-Scan / 40-Canal `ToothFairy3` Zero-Shot Audit)

Running `DentalSegmentator v100` (`fold_0 --disable_tta`) on `20` stratified `ToothFairy3` scans (`40` canals across `TF3F`, `TF3P`, `TF3S`) confirmed an independent, circularity-free external evaluation and decomposed the physical error mechanisms:
- **Circularity control passed:** On `9/10` checked scans, solid **mandible** Dice (`78.29–90.73%`) exceeded thin canal Dice (`60.44–87.18%`), the exact inverse of `DentVoxel`.
- **Global zero-shot shift:** Whole-canal 3D Dice dropped to **`81.92 ± 6.65%`** (median `83.28%`, min `55.00%`), and median 3D HD95 doubled to **`0.600 mm`** (`2.0` voxels; P90 `0.958 mm`, max `2.30 mm`).
- **Lumen-thickness protocol shift vs. spatial displacement (mandibular body, `n = 40`):** `body_signed_sup_mean_mm = -0.137 ± 0.155 mm` and `body_signed_inf_mean_mm = +0.094 ± 0.118 mm` (opposite signs), giving `body_canal_height_bias_mean_mm = -0.231 ± 0.216 mm` (P90 `-0.020 mm`) while midpoint `body_center_z_shift_mean_mm = -0.022 ± 0.086 mm`. Thus `DentalSegmentator v100` is vertically well-centered (`~0.02 mm`), and ~84% of its systematic roof underestimation in the mandibular body reflects predicting a thinner canal lumen than `ToothFairy3` ground truth.
- **Mandibular body vs. ascending ramus separation:** `ramus_unsafe_sup_max_mm` reached **`5.66 mm`** (`50% ≥ 1.5 mm`, `ramus_dropout_pct = 3.03%`), whereas implant-bearing **`body_unsafe_sup_max_mm` stayed `≤ 1.26 mm`** (`body_unsafe_sup_p95_mm ≤ 1.00 mm`, `body_dropout_pct = 0.33%`), with one `4.83 mm` outlier in `mental10mm` (`5.0% ≥ 2.0 mm`).
- **Clinical plan-flip impact:** Even with `body_unsafe_sup_max_mm ≤ 1.26 mm`, the `-0.14 mm` roof bias pushed borderline bone heights across implant thresholds, causing **`3.70%`** body, **`4.69%`** edentulous (`23/40` canals; P90 `19.32%`, max `26.92%`), and **`8.64%`** worst-10mm-window unsafe plan flips (max `45.45%` on `case_016 R` at `82.30%` Dice).
- **Intra-dataset cohort shift:** `TF3F` (`14` canals) was substantially harder (`78.43%` Dice, `2.65%` mean drop-out, max `11.43%`) than `TF3S` (`12` canals; `0.00%` worst-window drop-out, `15.10%` mean edentulous plan flip).

---

## 3. Exact Geometric & Clinical Safety Specification

All metrics run in **canonical RAS+ physical millimeter coordinates** using real NIfTI/MetaImage voxel spacing `(dz, dy, dx)`:
- **Per-side 1 mm arch-aligned cross-sections (`P(s)`):** Smooth geodesic core centerline ordered posterior → anterior (`mandibular foramen → mental foramen`), sampled every `1.0 mm`, resampled onto cross-sectional planes perpendicular to the horizontal arch tangent (`0.25 mm` in-plane).
- **Mandibular-body vs. ramus stratification (`body_*` / `ramus_*`):** Separates the horizontal implant-bearing mandibular body (`|t_z| ≤ 0.60`) from the steep ascending ramus so mandibular-foramen termination differences do not inflate implant-site roof error.
- **Explicit drop-out auditing:** Station Drop-Out Rate (%) and Max Contiguous Drop-Out Length (mm) — missing predictions are never silently skipped.
- **Signed Roof/Floor Error & Vertical Thickness Decomposition:** `e_sup = z_roof_pred − z_roof_gt` (`e_sup < 0` = **unsafe inferior underestimation** / nerve-injury risk; `e_sup > 0` = conservative overestimation), paired with inferior-border error (`e_inf = z_floor_pred − z_floor_gt`), `canal_height_bias_mm` (`H_pred − H_gt`), and `center_z_shift_mm` (vertical midpoint displacement).
- **Alveolar Crest-to-Canal Height & Unsafe Plan-Flip Rate:** Residual bone height above canal roof under a `2.0 mm` safety margin at `8 mm` and `10 mm` implant thresholds.
- **Dual-Tier ROIs:** (1A) Automatically detected posterior edentulous mandibular ridges (`≥ 5 mm` wide, bone `≥ 4 mm`, no overlying tooth), (1B) Mental Foramen / Anterior Loop (`10 mm`), (2) Every-scan `10 mm` sliding worst-case window — reported alongside global 3D Dice, clDice, mean surface distance, and HD95.

---

## 4. Staged Roadmap

1. **Stage 1 (Public Audits):**
   - `1A` *(Complete)*: 100-scan (`200`-canal) `DentVoxel` circularity & human-edit audit (`DentalSegmentator v100`, Notebook 01).
   - `1B` *(Ready to run)*: `ToothFairy2/3` adapter (`ian_safety/adapters/toothfairy.py`) + `ian-safety audit-toothfairy` + Notebook 02 (`notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb`) for true circularity-free zero-shot audit of `DentalSegmentator v100` on `ToothFairy3` / `ToothFairy2`.
   - `1C` *(optional)*: Audit `TotalSegmentator -ta teeth` (CT→CBCT domain shift) on `DentVoxel`.
2. **Stage 2 (Cross-Scanner Modeling & Uncertainty):**
   - Release `ian-safety-eval v0.1.0` publicly on GitHub.
   - Train clean 3D models (`ToothFairy3` ↔ `DentVoxel`) comparing Dice+CE vs. topology/superior-roof-weighted loss and evaluating local ensemble/TTA uncertainty for flagging `≥ 1.5 mm` unsafe implant windows.
3. **Stage 3 (Multi-Clinician Clinical Calibration & Paper):**
   - Collect multi-scanner clinical CBCT (`50–150` scans, `2+` scanners), keeping commercial weights strictly isolated from `CC BY-NC-SA 4.0` datasets.
   - Collect blind **dual-clinician tracings from scratch** (NO AI pre-labels) on `20–30` scans to calibrate model worst-case error directly against inter-clinician disagreement.
