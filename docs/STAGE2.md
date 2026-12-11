# Stage 2 · Does mirror augmentation fix or reveal local canal errors?

**Status — Stage-2 audit complete (113 scans / 226 canals; verified aggregate summary below; raw outputs remain on private storage).** This study evaluates one checkpoint, one architecture and a retrospective subset selected using prior outcomes. Do not use it for diagnosis or surgical planning.

## Why this experiment

[Zenodo 10829675](https://zenodo.org/records/10829675) releases DentalSegmentator v100. Its [archive](https://zenodo.org/records/10829675/preview/Dataset112_DentalSegmentator_v100.zip?include_deleted=0) contains only fold 0. [The model author](https://github.com/gaudot/SlicerDentalSegmentator/issues/35#issuecomment-4516492204) confirms that only this fold was trained. A five-fold v100 estimate is unavailable. Mirror test-time augmentation (TTA) measures sensitivity to orientation. These correlated views cannot measure between-model uncertainty.

The [DentVoxel authors](https://www.nature.com/articles/s41597-026-08868-8) describe an initial DentalSegmentator segmentation before manual annotation. Exclude DentVoxel from this comparison. Keep [ToothFairy3](https://toothfairy3.grand-challenge.org/) subsets separate in the manifest. Document the reference release, annotation process and any unresolved training-set overlap before claiming independence.

## Run on private storage

Open [Notebook 03](../notebooks/03_stage2_toothfairy3_mirror_tta.ipynb) using a checkout of this branch, or run `python scripts/build_stage2_colab.py` and upload the standalone notebook from `dist/` to Colab. It includes the first-party Python sources, this protocol and the MIT license. A separate repository upload is unnecessary. The previous Drive checkout is read only for the Stage‑1B CSV.

| Mode | Required inputs and checks |
|---|---|
| `prepare` | Original TF3 NIfTI ZIP with label metadata, 526 archived no-TTA masks, complete Notebook 02 per-canal CSV and optional private grouping CSV. No checkpoint loading. |
| `pilot` | Explicit rights and grouping review, trusted original v100 ZIP, GPU and high system RAM. Time one pending scan. Verify scanner geometry, class IDs, cached metrics, replay differences and mirror axes. |
| `resume` | Same source, study inputs, GPU type and inference environment. Set an optional scan limit. Use one writer per directory. |
| `report` | All case archives. CPU only. Validates receipts, ZIP CRCs, study identity and cached prediction hashes before producing tables. |

No dataset or weight downloads. The only automated install in GPU modes is for software dependencies. nnU-Net deserializes checkpoints, so obtain the original archive from a trusted source. Its published MD5 checks release identity. It cannot establish that a file is safe to deserialize. Each finished scan is saved privately with its native TTA mask, station and canal tables, member roof heights and file hashes. Temporary view masks are discarded. A partial scan restarts. If a saved case is corrupt, preserve it separately before rerunning that case. Changed protocols or runtimes require a fresh directory. Treat every case and output table as restricted research data, even when case tags are anonymous.

## Cohort and comparators

1. Reconstruct the original tags from sorted, matched label members and the **full** prediction cache. Check both sides, subset labels, the 1,052 / 61 body, 721 / 22 edentulous and 69 mental breach counts, and the three examples. Recompute the archived canal metrics for every selected scan with absolute tolerance 0.0001 before accepting a case.
2. Enroll every distinct scan containing a measured body roof error ≥1.5 mm. The count of 61 is a **canal** count. Dropout alone cannot satisfy the roof criterion. Both sides travel together.
3. Assign a distinct control within each TF3 subset. Require both control canals to have body roof errors <1.5 mm and zero body dropout. Minimize total differences in the number of edentulous sides first, then mean canal length. Check achieved balance in `selection.csv`. Controls may have mental or ramus errors.
4. Preserve `case_405 R`, `case_501 R` and `case_210 L`. A sentinel outside the breach cohort is illustrative only and cannot become a control or contribute to pooled estimates. An enrolled sentinel remains in its assigned pair.
5. Connect pairs sharing supplied patient or duplicate-family IDs. Reserve one third of clusters for calibration with seed 10829675. Use the remainder for evaluation. Byte-level archive checks cannot exclude patient overlap or near duplicates. Supply `scan_tag,group_id` for all 526 scans when known. Without this mapping, describe the split as scan-grouped. The full cohort's baseline results have already been seen.

| Arm | Purpose |
|---|---|
| `cached` | Revisit the original severe errors and their exact reference stations. |
| `identity` | Fresh unmirrored prediction in the same runtime as TTA. Report changed canal voxels versus cached. |
| `tta` | Stock nnU-Net patch-level mirror logit averaging, Gaussian stitching and native-grid export. No island removal. |

The [pinned nnU-Net implementation](https://github.com/MIC-DKFZ/nnUNet/blob/v2.6.2/nnunetv2/inference/predict_from_raw_data.py) supplies the aggregate prediction. Separate passes invert every allowed patch reflection before stitching. Identity is view 0. Stop if no mirror axes are allowed. For three allowed axes, the aggregate plus eight individual passes cost 16 network evaluations per tile. Measure the pilot before budgeting time. Physical grids must agree, including origin. Oblique grids and inconsistent right/left labels require manual review. Unspecified NIfTI units are treated as mm, consistent with the expected TF3 release.

## Two separate measurements

**Error persistence.** Use the original Stage‑1B reference stations and anatomical regions. Define signed error as predicted roof minus reference roof. Count errors ≤−1.5 mm, errors ≤−2 mm, dropout, and the union of each threshold with dropout. A side with no eligible stations contributes no region outcome. A side can retain an event even when the original site resolves. Report both any-site and same-site persistence, resolved and new events by comparator and selection role. Review HD95, Dice and material plan flips from the original evaluator. These are geometric and simulation endpoints.

**Candidate warning.** Its inputs are the native TTA and per-view masks only. Split at the predicted mandible's X centroid on the canonical RAS+ grid. Trace each predicted canal and sample every 1 mm. On the same plane for every view, apply the Stage‑1 roof rule (98th percentile, 6 mm transverse half-width, 0.25 mm sampling). Record per-view Z in mm relative to the canonical image origin. Use population SD across all views, rounded to 0.000001 mm to keep numerical ties together. Missing native or view roof yields an unknown SD and a mandatory missingness flag. Absent mandible, untraceable path or fewer than 20 canal voxels on a side requires whole-side review.

For retrospective scoring only, associate each reference site with the nearest same-side predicted station in axial XY within 2 mm. Reject ambiguous matches when another candidate more than four indices away is within 0.5 mm of the nearest distance. Do not match on Z. A truncated tail or ambiguous site earns no local hit. Several reference sites can share a predicted station. Inspect branch errors and truncated ends on grayscale CBCT. These geometry rules are study assumptions. Their anatomical accuracy remains unvalidated.

## Operating point and uncertainty

- **Primary outcome** is a TTA roof error ≥1.5 mm or dropout in an edentulous 10 mm window. Include 11 consecutive 1 mm stations per sliding window. Report shorter contiguous runs once each in a separate stratum. Never span gaps. Body, anterior 10 mm zone, the 2 mm threshold and TTA HD95 ≤1 mm are secondary analyses.
- **Primary rule** is missingness or high roof SD at a 10% calibration budget. Additional budgets are 5% and 20%. Compare missingness alone and SD alone. Calibrate on maxima over all **predicted body** windows, including short runs, with no reference outcomes. Use strict exceedance, retain threshold ties, and never alert on zero SD alone. If missingness consumes more than the budget, report infeasibility and the missing-only rate. Do not relax the threshold after inspecting evaluation results.
- **Local sensitivity** divides windows with a warning at an affected station by all positive reference windows. Also count any warning within a positive window, roof-specific hits, dropout-specific hits and sides with a missed window. Full-side abstentions earn no local credit. Whole-side review burden is separate from the predicted-window budget. Report realized held-out rates on both predicted and reference windows.
- **AUROC** uses window maxima. SD AUROC requires a finite SD at every station. Combined AUROC requires every station localized and ranks missingness above all finite scores. Report the denominators for both. Missing scores must never imply safety. Single-class AUROC and sensitivity with no positive outcomes are undefined.
- **Intervals** are 95% percentile intervals from 1,000 cluster bootstrap draws, keeping both sides, matched pairs and shared groups together. Cutoffs are fixed during evaluation resampling. Report valid draws and positive-cluster counts. Many overlapping windows from a few canals do not establish precision. Degenerate intervals with zero misses or very few events do not support deployment.

## Reading the output

| Files | Question |
|---|---|
| `protocol.json`, `selection.csv`, `runtime.json`, `complete.json` | Which study, source, roles, split, checkpoint and outputs were used? |
| `paired_summary.csv`, `paired_canals.csv`, `canals.csv` | Did TTA fix the original sites, leave failures elsewhere or introduce new ones? |
| `budgets.csv`, `performance.csv`, `paths.csv` | At what measured workload did the rule catch localized errors? How often was review impossible to localize? |
| `failures.csv`, `sentinel_stations.csv` | Which errors remained unflagged, including cases with low HD95 or zero disagreement? |
| `scores.csv`, `stations.csv`, `windows.csv` | Can each result be traced to a predicted location, reference station and window? |

A blank SD is unknown. Internal ranking uses positive infinity for mandatory review and negative infinity for unavailable local evidence. These are never physical distances. A zero window hit count does not tell you whether a whole side was referred for review.

## Completed findings (113 scans / 226 canals)

- **Execution & reproducibility:** Completed **`113/113`** scans (`56` matched breach/control pairs = `36` calibration + `76` evaluation scans, plus `1` illustration scan `case_210`; **`226/226`** sides `localized`, `0` whole-side abstentions; `complete.json` `run_id` `58421fb96bac93b0...`). Fresh `identity` replay matched `cached` Stage-1B predictions identically across all `36` `paired_summary.csv` strata and material plan-flip means (`0` runtime drift).
- **Roof-only vs. drop-out washout reversal (`paired_summary.csv`, `1,000` cluster-bootstrap draws):**
  - On mandibular-body breach canals (`n = 112`), evaluating roof error alone created an **illusion of improvement** (`body ≥ 2.0 mm` roof-only: `−8.04%`, 95% CI `−15.18%` to `−0.89%`, `14` resolved vs. `5` new; `body ≥ 1.5 mm` roof-only: `−6.25%`, 95% CI `−12.50%` to `+0.02%`, `14` resolved vs. `7` new) **only because** 8-view mirror logit averaging washed weak foreground probabilities below threshold into complete drop-outs: body drop-out canals rose by **`+8.93%`** (95% CI **`+3.57%` to `+14.29%`**; `47` persistent, `1` resolved, **`11` new**).
  - On the clinical **composite** endpoint (roof breach OR drop-out):
    - `body ≥ 1.5 mm`: breach (`n = 112`) `70` persistent (`70` same-site), `1` resolved, `6` new (`+4.46%`, CI `0.00%` to `+9.82%`); **control (`n = 112`) `0` resolved vs. `7` new (`+6.25%`, CI `+2.68%` to `+10.71%`)**.
    - `body ≥ 2.0 mm`: breach (`n = 112`) `59` persistent (`59` same-site), `2` resolved, `8` new (`+5.36%`, CI `0.00%` to `+11.61%`); **control (`n = 112`) `0 → 5` new (`+4.46%`, CI `+0.89%` to `+8.04%`)**; body control drop-out `0 → 4` new (`+3.57%`, CI `+0.89%` to `+7.14%`).
    - `edentulous ≥ 1.5 mm` (`n = 79` each): breach `25` persistent (`25` same-site), `1` resolved, `2` new (`+1.27%`, CI `−2.63%` to `+6.03%`); **control `0 → 5` new (`+6.33%`, CI `+1.30%` to `+12.33%`)**.
    - `edentulous ≥ 2.0 mm` (`n = 79` each): breach `21` persistent (`21` same-site), `2` resolved, `1` new (`−1.27%`, CI `−6.03%` to `+2.67%`); control `0 → 3` new (`+3.80%`, CI `0.00%` to `+8.45%`).
    - `mental10mm ≥ 1.5 mm` (`n = 112` each): breach `24` persistent, `2` resolved, `4` new (`+1.79%`, CI `−2.68%` to `+7.14%`); control `6` persistent, `1` resolved, `4` new (`+2.68%`, CI `−0.89%` to `+7.14%`).
  - **Material plan flips (`≥ 1.0 mm` or drop-out):** breach edentulous `5.555% → 5.460%` (`n = 79`), breach worst-window `17.614% → 19.075%` (`n = 112`); control edentulous `0.145% → 0.420%` (`n = 79`), control worst-window `0.325% → 0.812%` (`n = 112`).
- **Calibration budgets & held-out local warning performance (`budgets.csv`, `performance.csv`):**
  - Calibration (`2,188` predicted body windows) vs. evaluation (`4,868`): view missingness consumed `8.68%` in calibration (`combined_5pct` infeasible, `cutoff = inf`; `combined_10pct` `cutoff = 1.3807 mm`, `cal_rate = 9.96%`) and shifted to `3.96%` in evaluation (`combined_10pct` eval rate `4.56%`; `sd_only_10pct` `cutoff = 0.3260 mm`, eval rate `7.25%`; `combined_20pct` `cutoff = 0.2480 mm`, eval rate `13.15%`).
  - **Primary (`edentulous 10 mm ≥ 1.5 mm`, `1,108` windows, `67` pos across `11` canals / `10` clusters, `30` unlocalized):** strong ranking (`gate_auc = 0.929`, CI `0.847–0.994`; `sd_auc = 0.905`, CI `0.828–0.997`; within `HD95 ≤ 1.0 mm`: `gate_auc = 0.949`, CI `0.892–1.000`), **but** pre-specified `combined_10pct` caught only **`14.9%`** (`10/67`, CI `0.0–35.7%`, `57` misses across `9` canals, `3.88%` edentulous alert rate — identical to `missing_only`). Secondary operating points: `sd_only_10pct` `52.2%` (`35/67`, CI `14.1–83.7%`, `6.41%` alert rate); `combined_20pct` `61.2%` (`41/67`, CI `21.3–100.0%`, `7.67%` alert rate).
  - **Secondary regions:** `body 10 mm ≥ 1.5 mm` (`4,719` windows, `248` pos / `23` clusters): `gate_auc = 0.911` (`0.846–0.959`), `combined_10pct` `42.3%` (`4.85%` alert rate), `combined_20pct` `70.2%` (`12.84%` alert rate; `94.1%` at `≥ 2.0 mm` inside `HD95 ≤ 1.0 mm`). `mental10mm ≥ 1.5 mm` (`152` windows, `24` pos / `16` clusters): `gate_auc = 0.658` (`0.521–0.771`), `sd_auc = 0.664` (`0.523–0.779`), `combined_10pct` `8.3%`.
- **Sentinels & CBCT forensic verification (`T011`):**
  - Sentinels: `case_405 R` (`evaluation`, edentulous `s = 18 mm`) worsened `−6.00 → −6.50 mm` (`std = 1.432 mm`, flagged by `combined_10pct`); `case_501 R` (`calibration`, body `s = 58 mm`) persisted as drop-out (flagged by `missing_only`, with anterior miss `s = 76–83 mm` unlocalized); `case_210 L` (`illustration`, mental `s = 74 mm`) persisted at `−6.13 mm` (`std = 0.094 mm`, missed by all rules).
  - Grayscale CBCT cross-section audit verified three distinct failure mechanisms among unflagged severe TTA errors: (1) high-agreement edentulous tracking displacement or omission of superiorly elongated canal roofs (`case_273 L` `−2.09 mm`, `std = 0.125 mm`; `case_107 R` `−2.40 mm`, `std = 0.000 mm`, `HD95 = 0.73 mm`; `case_124 R` `−2.25 mm`, `std = 0.108 mm`); (2) TTA washout of the superior buccal mental-foramen exit captured by baseline no-TTA (`case_417 R` `+0.14 → −5.39 mm`, `std = 0.000 mm`, `HD95 = 0.42 mm`; control `case_150 R` `+0.25 → −5.50 mm`, `std = 0.083 mm`, `HD95 = 0.60 mm`); and (3) TTA logit-averaging drop-out in low-contrast trabecular bone (`case_501 R` `s = 56 mm`, `+0.71 mm → DROP-OUT`).

## Publication limits

Selection by baseline failure enriches the tail and favors apparent improvement through regression to the mean. Report role-specific paired changes and new errors. These data cannot establish unselected failure prevalence, predictive values, clinical utility or inter-reader agreement. Do not pool DentVoxel and ToothFairy3 to estimate independent performance. Lock any retained rule before an unselected external audit and blinded dual-reader study. Training is outside this study.

[TotalSegmentator's task documentation](https://github.com/wasserth/TotalSegmentator#subtasks) identifies ToothFairy3 as the basis for `teeth`. A same-subset comparison cannot support an independent zero-shot claim without verifying disjoint training cases for the specific checkpoint. Prioritize the blinded dual-reader study if overlap cannot be resolved.

Cite [DentalSegmentator](https://doi.org/10.1016/j.jdent.2024.105130), [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z) and the [ToothFairy3 organizers](https://toothfairy3.grand-challenge.org/). The toolkit's MIT license covers its own code. Observe the separate rights and attribution requirements for weights, data and derived material. TF3 and all outputs here remain academic-only and isolated from commercial Lumben assets.
