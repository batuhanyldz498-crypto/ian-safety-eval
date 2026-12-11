# `ian-safety-eval` — Technical & Research Blueprint

**Core Thesis:** Whole-scan overlap metrics (3D Dice, mean centerline distance) mask clinically decisive **local failures** along the inferior alveolar nerve / mandibular canal (IAN). A model can exceed 80% global Dice while under-estimating the superior (coronal) roof of the canal by `≥ 1.5–2.0 mm` — or dropping out completely — on the handful of cross-sectional slices directly beneath a planned implant site.

---

## 1. Verified Open-Source Models & Public CBCT Datasets (License-Audited)

| Asset | Source & Format | Mandibular Canal Labels | License & Commercial Boundary | Role in Benchmark |
|---|---|---|---|---|
| **DentVoxel** | Figshare (`10.6084/m9.figshare.31239889`), 100 CBCT NIfTI, `0.3 mm` isotropic | `35` (R canal), `36` (L canal), `2` (mandible), `3..34` (32 FDI teeth) | Public Figshare dataset terms (BYOD) | **Circularity / Human-Edit Audit + Cross-Scanner Target** |
| **ToothFairy2 / ToothFairy3** | Grand Challenge / UNIMORE (`ditto.ing.unimore.it`), `.mha` (TF2) / `.nii.gz` (TF3), `0.3 mm` isotropic | Bilateral IAN + jaws + FDI teeth (+ implants/restorations in TF3) | **CC BY-NC-SA 4.0 (Non-Commercial!)** — strictly academic benchmark only; never mix into commercial product weights | **Cross-dataset benchmark** |
| **DentalSegmentator (`v100`)** | Zenodo `10829675` (`Dataset112_DentalSegmentator_v100.zip`, Dot et al., *J. Dentistry* 2024), `nnU-Net v2` | Class `5`: Mandibular canal (+ Class `2`: Mandible, `3/4`: Teeth) | [CC BY 4.0 weights](https://zenodo.org/records/10829675) + Apache-2.0 `nnU-Net v2` | **Stage 1 and single-checkpoint Stage 2 audit** |
| **TotalSegmentator (`-ta teeth`)** *(deferred)* | [Task documentation](https://github.com/wasserth/TotalSegmentator#subtasks) identifies ToothFairy3 as its source | `left/right_inferior_alveolar_canal` + FDI teeth | **Project restriction to academic research only.** Verify the exact release and terms before use. | **Potential training overlap with TF3** |

---

## 2. Stage-1A Empirical Finding (100-Scan / 200-Canal DentVoxel Audit)

The [DentVoxel authors](https://www.nature.com/articles/s41597-026-08868-8) report using DentalSegmentator for initial segmentation before manual annotation. Evaluating `fold_0 --disable_tta` on these 100 scans revealed local errors despite high global agreement.
- **Circularity signature:** Whole-canal 3D Dice = **`94.29 ± 7.27%`** (median `95.67%`, P90 `96.43%`, max `97.22%`), clDice = **`99.08 ± 7.22%`** (median & P90 `100.00%`), and both median and P90 3D HD95 = **`0.300 mm`** (`1.0` voxel across >90% of canals; mean `1.20 ± 7.48 mm`, worst `80.34 mm`). The overlap statistics alone cannot identify the model or quantify human editing.
- **Hidden local clinical failures even inside circular ground truth:**
  - **Drop-outs:** `1/200` canal suffered a **100% complete drop-out** (max contiguous drop-out `35.0 mm`; **`6.00%`** of canals had `≥ 2.0 mm` contiguous drop-out; `5/200` canals had `100%` mental-zone drop-out).
  - **Unsafe roof underestimation (`e_sup < 0`):** **`3.52%`** (`7/199`) of evaluable canals had `≥ 1.5 mm` and **`3.02%`** (`6/199`) had `≥ 2.0 mm` full-canal unsafe roof error (max `4.25 mm`); **`2.51%`** (`5/199`) breached `≥ 2.0 mm` within their worst 10 mm mandibular-body window.
  - **High-Dice local misses & plan flips:** `case_033 L` (`84.45%` Dice) had `3.75 mm` worst-window unsafe roof error (`36.36%` plan flip); `case_042 R` (`89.23%` Dice) had `2.00 mm` unsafe roof error (`27.27%` plan flip); `case_018 R` (`88.77%` Dice) had `1.25 mm` unsafe roof error and **`45.45%`** worst-window plan flip (cohort max worst-window plan flip **`81.82%`**).
  - **Edentulous ridges:** `44/200` canals (`22.0%`) exhibited automatically detected posterior edentulous ridges (max `0.50 mm` unsafe roof error, max `16.67%` plan flip inside this circular cohort).

Treat DentVoxel as an audit of agreement with AI-assisted annotations. Establish annotation provenance and possible training overlap separately for every external cohort.

### Stage-1B Completed Finding (526-Scan / 1,052-Canal `ToothFairy3` Zero-Shot Audit)

Running `DentalSegmentator v100` (`fold_0 --disable_tta`) across **`526` `ToothFairy3` scans (`1,052` canals** across `TF3F` [`126`], `TF3P`, and `TF3S` [`102`], including **`721` edentulous implant-candidate canals**) yielded the following cross-dataset results.
- **Circularity control passed:** On checked scans, solid **mandible** Dice (`78.29–90.73%`) exceeded thin canal Dice (`60.44–87.18%`) on the majority of cases, inverting the `DentVoxel` pattern.
- **Global zero-shot shift:** Whole-canal 3D Dice was **`83.11 ± 6.42%`** (median `84.58%`, min `0.40%`), clDice **`97.69 ± 5.15%`**, and 3D HD95 **`0.70 ± 1.07 mm`** (median `0.520 mm`, P90 `0.900 mm`, max `19.02 mm`).
- **Silent implant-site failures hidden behind sub-millimeter HD95:**
  - **Mandibular body (`body_*`, `n = 1,052`):** **`5.80%`** (`61/1,052`) breached `≥ 1.5 mm` unsafe roof error (`2.00%` `≥ 2.0 mm`, max `9.00 mm`); `body_dropout_pct` averaged `0.97%` (max `83.33%`, max contiguous `23.0 mm`, `2.00%` `≥ 2.0 mm`).
  - **Posterior edentulous implant ridges (`n = 721/1,052`, `68.5%`):** **`3.05%`** (`22/721`) breached `≥ 1.5 mm` unsafe roof error (max `6.00 mm`), with edentulous drop-out up to `60.00%`.
  - **Mental `10 mm` exit zone (`n = 1,050`):** **`6.57%`** (`69/1,050`) breached `≥ 1.5 mm` (max `7.75 mm`).
- **Raw vs. clinically material (`≥ 1.0 mm` error or drop-out) plan flips:** Filtering out sub-millimeter threshold jitter reduced mean plan-flip rates from `3.70% → 1.26%` (body, max `82.14%`), `4.35% → 1.22%` (edentulous, max `78.57%`), and `10.39% → 4.02%` (worst 10 mm window; P90 `9.09%`, max `100.00%`).
- **Lumen-thickness protocol shift vs. spatial displacement (`body_*`, `n = 1,052`):** `body_signed_sup_mean_mm = -0.138 ± 0.210 mm` and `body_signed_inf_mean_mm = +0.081 ± 0.181 mm` (opposite signs), yielding `body_canal_height_bias_mean_mm = -0.219 ± 0.260 mm` while midpoint `body_center_z_shift_mean_mm = -0.029 ± 0.147 mm` (median `-0.018 mm`). Thus the model is well-centered overall while predicting a slightly thinner lumen on average, whereas severe tail errors stem from genuine local tracking failures.
- **Forensic CBCT visual verification (`ian_safety/viz.py`):** Direct inspection of 1 mm arch-aligned grayscale CBCT cross-sections verified `case_405 R` (`TF3P`, `72.5%` Dice, `2.30 mm` HD95, `-6.00 mm` breach directly inside an edentulous gap), `case_501 R` (`TF3S`, `79.0%` Dice, `1.08 mm` HD95, mid-body drop-out at `s=58 mm` + anterior miss), `case_210 L` (`TF3P`, `83.4%` Dice, `0.73 mm` HD95, `-6.13 mm` tracking the lower incisive branch instead of the superior mental-foramen exit), and `case_325 L` (`TF3P`, `-6.75 mm` ramus boundary with clean mandibular body).
- **Intra-dataset cohort shift:** `TF3S` (`102` canals) exhibited substantially higher local failure (`4.72%` mean worst-window drop-out, `5.79%` mean worst-window material plan flip, P90 `18.18%`).

### Stage-2 Completed Finding (113-Scan / 226-Canal `ToothFairy3` Mirror-TTA Audit)

Running 8-view mirror TTA (`DentalSegmentator v100` `fold_0`) across **`113` frozen `ToothFairy3` scans (`226` canals**, `36` calibration + `76` evaluation + `1` illustration scan; `226/226` sides `localized`, `0` runtime drift between `cached` and `identity` replay) showed:
- **Roof-only vs. drop-out washout reversal:** On mandibular-body breach canals (`n = 112`), roof-only `≥ 2.0 mm` appeared to decrease (`−8.04%`, CI `−15.18%` to `−0.89%`; `14` resolved vs. `5` new) only because logit averaging converted weak predictions into complete drop-outs (`+8.93%` body drop-out, CI `+3.57%` to `+14.29%`; `1` resolved vs. `11` new). On the composite endpoint (roof breach OR drop-out), body failures increased slightly (`+4.46%` at `≥ 1.5 mm`, `1` resolved vs. `6` new), and **clean controls degraded significantly** (`+6.25%` body `≥ 1.5 mm`, CI `+2.68%` to `+10.71%`; `+6.33%` edentulous `≥ 1.5 mm`, CI `+1.30%` to `+12.33%`; worst-window material plan flips `0.325% → 0.812%`).
- **Strong local ranking vs. brittle 10% gate & zero-SD silent misses:** Held-out primary (`edentulous 10 mm ≥ 1.5 mm`) discrimination was high (`gate_auc = 0.929`, CI `0.847–0.994`; `sd_auc = 0.905`; `gate_auc = 0.949` within `HD95 ≤ 1.0 mm`), yet pre-specified `combined_10pct` caught only **`14.9%`** (`10/67`, `3.88%` alert rate) because `8.68%` calibration missingness forced a `1.3807 mm` cutoff (`sd_only_10pct` `52.2%`; `combined_20pct` `61.2%`), while mental-zone discrimination collapsed (`gate_auc = 0.658`).
- **Forensic CBCT cross-section verification:** Visually confirmed unanimous/low-SD edentulous roof omissions (`case_107 R` `−2.40 mm`, `std = 0.000`; `case_273 L`; `case_124 R`), TTA washout of superior buccal mental exits preserved by no-TTA (`case_417 R` `+0.14 → −5.39 mm`, `std = 0.000`; control `case_150 R` `+0.25 → −5.50 mm`), and TTA-induced trabecular drop-out (`case_501 R` `s = 56 mm`). Full breakdown in [STAGE2.md](STAGE2.md).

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
   - `1B` *(Complete — 526 scans / 1,052 canals)*: `ToothFairy2/3` adapter (`ian_safety/adapters/toothfairy.py`), `ian-safety audit-toothfairy`, forensic CBCT visualizers (`ian_safety/viz.py`), and Notebook 02 (`notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb`) completed on `ToothFairy3`.
2. **Stage 2 (Mirror-TTA & Local Disagreement — Complete, `113` scans / `226` canals):**
   - Evaluated `DentalSegmentator v100` (`fold_0`; [author confirms only fold 0 was trained](https://github.com/gaudot/SlicerDentalSegmentator/issues/35#issuecomment-4516492204)) across `113` matched `ToothFairy3` scans: mirror TTA converted roof errors into drop-outs (`+8.93%` body drop-out), degraded clean controls (`+6.33%` edentulous `≥ 1.5 mm`), achieved `gate_auc = 0.929` on held-out edentulous windows, yet missed `85.1%` at the pre-specified `combined_10pct` gate and produced `std = 0.000 mm` severe errors. See [STAGE2.md](STAGE2.md).
   - Require evidence of disjoint training cases for an independent second-model comparison. Defer custom training.
3. **Stage 3 (Multi-Clinician Clinical Calibration & Paper — Protocol Ready):**
   - Collect multi-scanner clinical CBCT (`50–150` scans, `2+` scanners), keeping commercial weights strictly isolated from `CC BY-NC-SA 4.0` datasets.
   - Collect blind **dual-clinician tracings from scratch** (NO AI pre-labels) on `20–30` external scans to calibrate model worst-case error directly against inter-clinician disagreement; see [STAGE3_PROTOCOL.md](STAGE3_PROTOCOL.md).
