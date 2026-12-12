# `ian-safety-eval` — Technical & Research Blueprint

**Working hypothesis:** whole-canal overlap metrics (3D Dice, HD95, mean centreline distance) can look good while the predicted canal roof differs from the reference by `≥ 1.5–2.0 mm` (or the prediction is missing) on a few cross-sections. Those few cross-sections are what an implant-length decision depends on. Every "error" below means disagreement with the dataset's reference annotation; Stage 3 adds a human-variability baseline. Column names that say `edentulous` refer to the tooth-free body segments defined in Section 3.

---

## 1. Models and Public CBCT Datasets

| Asset | Source & Format | Mandibular Canal Labels | Licence | Role |
|---|---|---|---|---|
| **DentVoxel** | Figshare (`10.6084/m9.figshare.31239889`), 100 CBCT NIfTI, `0.3 mm` isotropic | `35` (R canal), `36` (L canal), `2` (mandible), `3..34` (32 FDI teeth) | CC BY 4.0 (DataCite) | Agreement with model-initialised, human-corrected labels |
| **ToothFairy2 / ToothFairy3** | UNIMORE ([ditto.ing.unimore.it/toothfairy3](https://ditto.ing.unimore.it/toothfairy3/)), `.mha` (TF2) / `.nii.gz` (TF3), `0.3 mm` isotropic | Bilateral IAN + jaws + FDI teeth (+ implants/restorations in TF3) | **CC BY-NC-SA 4.0 (non-commercial)**; cite the three papers listed in the README | Cross-dataset evaluation |
| **DentalSegmentator (`v100`)** | Zenodo `10829675` (`Dataset112_DentalSegmentator_v100.zip`, Dot et al., *J. Dentistry* 2024), `nnU-Net v2` | Class `5`: mandibular canal (+ class `2`: mandible, `3/4`: teeth) | [CC BY 4.0 weights](https://zenodo.org/records/10829675) + Apache-2.0 `nnU-Net v2` | Model under evaluation (Stages 1–2) |
| **TotalSegmentator (`-ta teeth`)** *(deferred)* | [Task documentation](https://github.com/wasserth/TotalSegmentator#subtasks) identifies ToothFairy3 as its source | `left/right_inferior_alveolar_canal` + FDI teeth | Check the release terms before use | **Likely training overlap with TF3**, so not an independent comparator on TF3 |

---

## 2. Stage-1A Finding (100-Scan / 200-Canal DentVoxel Audit)

The [DentVoxel authors](https://doi.org/10.1038/s41597-026-08868-8) initialised canal labels with DentalSegmentator and then had dentists refine them in 3D Slicer. Evaluating `fold_0 --disable_tta` on these 100 scans therefore measures agreement with model-initialised, human-corrected labels.

- **High global agreement, as expected for model-initialised labels:**
  - Whole-canal 3D Dice `94.29 ± 7.27%` (median `95.67%`, P90 `96.43%`, max `97.22%`).
  - clDice `99.08 ± 7.22%`.
  - Median and P90 3D HD95 `0.300 mm` (one voxel; mean `1.20 ± 7.48 mm`, worst `80.34 mm`).
- **Local disagreement remained:**
  - **Drop-out:** `1/200` canal was missing entirely (max contiguous drop-out `35.0 mm`), and `5/200` canals had a fully missing mental zone. The share of canals with a contiguous drop-out `≥ 2.0 mm` is being re-derived; the analogous Stage-1B figure was misreported in v0.2.0.
  - **Roof deeper than reference (`e_sup < 0`):** `7/199` evaluable canals (`3.52%`) at `≥ 1.5 mm` and `6/199` (`3.02%`) at `≥ 2.0 mm` (max `4.25 mm`). `5/199` (`2.51%`) reached `≥ 2.0 mm` within their worst 10 mm body window.
  - **Examples with high Dice:**
    - `case_033 L` (`84.45%` Dice): `3.75 mm` worst-window roof difference.
    - `case_042 R` (`89.23%` Dice): `2.00 mm`.
    - `case_018 R` (`88.77%` Dice): `1.25 mm` with a `45.45%` worst-window simulated plan flip.
  - **Tooth-free body segments:** found in `44/200` canals (`22.0%`), with a max roof difference of `0.50 mm`.

Establish annotation provenance and possible training overlap separately for every external cohort.

### Stage-1B Finding (526-Scan / 1,052-Canal `ToothFairy3` Cross-Dataset Audit)

Running `DentalSegmentator v100` (`fold_0 --disable_tta`) on **`526` `ToothFairy3` scans** gave the results below. That is `1,052` canals: `TF3P` `824`, `TF3F` `126`, `TF3S` `102`. Of these, `721` canals have an auto-detected tooth-free body segment.

DentalSegmentator was trained on `470` CT/CBCT scans whose sources are not listed publicly. No overlap with ToothFairy3 is known, but this has not been confirmed with the model authors.

- **Mandible vs. canal Dice:** on the checked scans, mandible Dice (`78.29–90.73%`) mostly exceeded canal Dice (`60.44–87.18%`), the reverse of the DentVoxel pattern. This is consistent with labels made independently of this model, but it does not prove independence.
- **Whole-canal scores:** 3D Dice `83.11 ± 6.42%` (median `84.58%`, min `0.40%`), clDice `97.69 ± 5.15%`, 3D HD95 `0.70 ± 1.07 mm` (median `0.520 mm`, P90 `0.900 mm`, max `19.02 mm`).
- **Local roof disagreement despite low HD95:**
  - **Mandibular body (`n = 1,052`):** `61/1,052` canals (`5.80%`, from `56` scans) had a predicted roof `≥ 1.5 mm` deeper than the reference at some station. `33/1,052` (`3.14%`) reached `≥ 2.0 mm`, with a max of `9.00 mm`.
    - Of the `61`, **`37` had HD95 `≤ 1.0 mm`**, `10` had HD95 at or below the cohort median, and **`22` had both HD95 `≤ 1.0 mm` and Dice `≥ 80%`**.
    - At `≥ 2.0 mm`: `13` of `33` had HD95 `≤ 1.0 mm`, and `7` also had Dice `≥ 80%`.
    - For context, `985/1,052` canals overall (`93.6%`) had HD95 `≤ 1.0 mm` and `79.8%` had Dice `≥ 80%`. HD95 `> 1.0 mm` flagged `24/61` of these canals vs. `43/991` of the rest, so HD95 helps but does not rule a local difference out.
    - Reproduce with `scripts/global_vs_local_crosstab.py`.
  - **Body drop-out:** `168` canals had at least one body station with no predicted canal within `±6 mm` (`137` of them with HD95 `≤ 1.0 mm`). `66/1,052` (`6.27%`) had a contiguous body drop-out `≥ 2.0 mm`, with a max of `23.0 mm`.
  - **Tooth-free body segments (`n = 721`):** `22/721` (`3.05%`) at `≥ 1.5 mm` and `15/721` (`2.08%`) at `≥ 2.0 mm` (max `6.00 mm`).
    - These segments are auto-detected from reference labels, with a median length of `18 mm` per canal, so they include retromolar bone.
    - They are not validated implant sites.
  - **Mental `10 mm` zone (`n = 1,050`):** `69/1,050` (`6.57%`) at `≥ 1.5 mm` (max `7.75 mm`). `60` of the `69` had HD95 `≤ 1.0 mm`.
    - The reference sometimes follows the incisive branch rather than the mental-foramen exit, so this count mixes model error with branch ambiguity.
- **Simulated plan flips:**
  - Requiring a coincident `≥ 1.0 mm` roof difference or drop-out lowers mean flip rates:
    - Body: `3.70% → 1.26%` (max `82.14%`).
    - Tooth-free segments: `4.35% → 1.22%` (max `78.57%`).
    - Worst 10 mm window: `10.39% → 4.02%` (P90 `9.09%`, max `100.00%`).
  - These are threshold simulations against the reference crest, not planned implants.
- **Roof vs. floor decomposition (`body_*`, `n = 1,052`):**
  - `body_signed_sup_mean_mm = -0.138 ± 0.210 mm` and `body_signed_inf_mean_mm = +0.081 ± 0.181 mm`.
  - These give `body_canal_height_bias_mean_mm = -0.219 ± 0.260 mm`, while the midpoint `body_center_z_shift_mean_mm = -0.029 ± 0.147 mm`.
  - On average, the prediction is well centred and slightly thinner than the reference. The small mean bias shows the tail cases are not a global offset. It does not by itself show whether they are model errors or reference-label differences.
- **Visual review by the author (not clinician-adjudicated)** of 1 mm arch-aligned grayscale cross-sections (`ian_safety/viz.py`):
  - `case_405 R` (`TF3P`): `72.5%` Dice, `2.30 mm` HD95, `-6.00 mm` in a tooth-free segment. This canal's global scores are themselves poor.
  - `case_501 R` (`TF3S`): `79.0%` Dice, `1.08 mm` HD95, mid-body drop-out at `s = 58 mm` plus an anterior miss.
  - `case_210 L` (`TF3P`): `83.4%` Dice, `0.73 mm` HD95, `-6.13 mm`, where the reference follows the lower incisive branch rather than the mental-foramen exit.
  - `case_325 L` (`TF3P`): `-6.75 mm` at the ramus boundary, with a clean mandibular body.
- **Subset difference:** `TF3S` (`102` canals) showed more local disagreement: `4.72%` mean worst-window drop-out and `5.79%` mean worst-window material plan flip (P90 `18.18%`).

### Stage-2 Finding (113-Scan / 226-Canal `ToothFairy3` Mirror-TTA Audit, Exploratory)

**Design.** `56` scans with a body roof difference `≥ 1.5 mm` (breach) were each paired with a control scan that had none and no body drop-out. One extra illustration scan was added, for `113` scans and `226` canals. The pairs were split into `36` calibration and `76` evaluation scans. All `226/226` sides were localised. A fresh no-TTA replay reproduced Stage 1B exactly.

**Selection limits.**
- Selection favours apparent improvement among affected breach canals, which makes the observed `1/71` resolution conservative.
- Control counts can only rise from zero.
- The `6` new breach-side events came from `41` event-free canals that were not selected for being clean.
- The results below describe what TTA did to these canals; they are not a net effect estimate.

- **TTA did not rescue the selected errors.** Composite endpoint: body roof `≥ 1.5 mm` or any drop-out station.
  - Breach canals (`n = 112`): `70` persistent, `1` resolved, `6` new.
  - Control canals (`n = 112`): `0` before, `7` new.
  - On roof alone, counts looked better: `≥ 1.5 mm` `14` resolved vs. `7` new, and `≥ 2.0 mm` `14` resolved vs. `5` new. At least `13` of the `14` canals that fell below `1.5 mm` still had a drop-out station. Canals with body drop-out stations rose on the breach side (`47` persistent, `1` resolved, `11` new).
  - A station that becomes a drop-out has no roof height, so it leaves the roof-only count. The roof-only view should therefore not be read alone. Whether the same stations converted was not checked separately, and the logits were not analysed.
- **View disagreement as a warning signal** (primary endpoint: tooth-free `10 mm` windows `≥ 1.5 mm`).
  - **Ranking:** AUROC `0.929` for the combined score (roof SD across views, with missing views ranked highest; 95% CI `0.847–0.994`), `0.905` for SD alone, and `0.949` (combined) among canals with HD95 `≤ 1.0 mm`.
  - **Sample:** `67` positive windows from `11` canals in `10` clusters.
  - **Pre-specified rule:** the `combined_10pct` rule caught `10/67` windows (CI `0–35.7%`). Missing views took up most of the alert budget, so the rule behaved like the missingness-only rule.
  - **Secondary rules:** SD-only at `10%` caught `35/67` (`52.2%`, CI `14.1–83.7%`, `6.41%` alert rate); `combined_20pct` caught `41/67` (`61.2%`).
  - **Mental zone:** AUROC `0.658`.
- **Visual review by the author (not clinician-adjudicated).**
  - Low- or zero-disagreement tooth-free roof differences:
    - `case_107 R`: `−2.40 mm`, SD `0.000`.
    - `case_273 L`: SD `0.125`.
    - `case_124 R`: SD `0.108`.
  - Two mental exits captured without TTA but lost with TTA:
    - `case_417 R`: `+0.14 → −5.39 mm`.
    - Control `case_150 R`: `+0.25 → −5.50 mm`.
  - One TTA drop-out in low-contrast trabecular bone: `case_501 R` at `s = 56 mm`.
- Full counts, intervals and file guide: [STAGE2.md](STAGE2.md).

---

## 3. Geometric Specification

All metrics run in **canonical RAS+ physical millimetre coordinates** using real NIfTI/MetaImage voxel spacing `(dz, dy, dx)`:
- **Per-side 1 mm arch-aligned cross-sections (`P(s)`):** a smooth geodesic core centreline ordered posterior → anterior (`mandibular foramen → mental foramen`), sampled every `1.0 mm`. It is resampled onto cross-sectional planes perpendicular to the horizontal arch tangent (`0.25 mm` in-plane).
- **Mandibular body vs. ramus (`body_*` / `ramus_*`):** separates the horizontal mandibular body (`|t_z| ≤ 0.60`) from the steep ascending ramus, so differences in where the canal ends at the mandibular foramen do not inflate body results.
- **Explicit drop-out:** a station counts as a drop-out when no predicted canal pixel lies within `±6 mm` horizontally of the reference canal on the plane. Reported as station drop-out rate (%) and max contiguous drop-out length (mm).
- **Signed roof/floor error and thickness decomposition:**
  - `e_sup = z_roof_pred − z_roof_ref`, where the roof is the 98th percentile canal height within `±6 mm`. `e_sup < 0` means the predicted roof is deeper than the reference, overstating bone height; `e_sup > 0` is conservative.
  - Paired with `e_inf = z_floor_pred − z_floor_ref`, `canal_height_bias_mm` (`H_pred − H_ref`) and `center_z_shift_mm`.
- **Crest-to-canal height and simulated plan flip:** residual bone height above the canal roof, checked against `8 mm` and `10 mm` implant lengths with a `2.0 mm` margin.
- **Regions:**
  - **(1A) Tooth-free body segments:** `≥ 5 mm` long, reference bone `≥ 4 mm`, no reference tooth label above. Implant, crown and bridge labels do not count as teeth.
  - **(1B) Mental `10 mm` zone.**
  - **(2) Every-canal `10 mm` sliding worst-case window.**
  - All are reported alongside global 3D Dice, clDice, mean surface distance and HD95.

---

## 4. Roadmap

1. **Stage 1 (public audits):**
   - `1A` *(complete)*: 100-scan (`200`-canal) `DentVoxel` agreement audit (`DentalSegmentator v100`, Notebook 01).
   - `1B` *(complete, 526 scans / 1,052 canals)*: `ToothFairy2/3` adapter (`ian_safety/adapters/toothfairy.py`), `ian-safety audit-toothfairy`, visual-review figures (`ian_safety/viz.py`) and Notebook 02 on `ToothFairy3`.
2. **Stage 2 (mirror TTA and local disagreement; complete, exploratory, `113` scans / `226` canals):**
   - `DentalSegmentator v100` `fold_0` was used; [the author confirms only fold 0 was trained](https://github.com/gaudot/SlicerDentalSegmentator/issues/35#issuecomment-4516492204).
   - TTA did not rescue the selected errors and added drop-out stations.
   - View disagreement ranked held-out errors well, but the pre-specified `10%` rule caught `10/67` windows. See [STAGE2.md](STAGE2.md).
   - A second-model comparison needs evidence of disjoint training cases. Custom training is deferred.
3. **Stage 3 (blinded dual-clinician reference; protocol ready):**
   - Collect blinded **dual-clinician tracings from scratch** (no AI pre-labels) on `20–30` external multi-scanner scans.
   - Compare model–reference differences with reader–reader differences. See [STAGE3_PROTOCOL.md](STAGE3_PROTOCOL.md).
   - Later, collect a larger multi-scanner clinical CBCT set (`50–150` scans, `2+` scanners).
   - Keep `CC BY-NC-SA 4.0` data and any derived material in non-commercial research only.
