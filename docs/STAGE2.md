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

No dataset or weight downloads. The only automated install in GPU modes is for software dependencies. nnU-Net deserializes checkpoints, so obtain the original archive from a trusted source. Its published MD5 checks release identity. It cannot establish that a file is safe to deserialize. Each finished scan is saved privately with its native TTA mask, station and canal tables, member roof heights and file hashes. Temporary view masks are discarded. A partial scan restarts. If a saved case is corrupt, preserve it separately before rerunning that case. Changed protocols or runtimes require a fresh directory. Treat every case and output table as restricted research data, even when case tags are anonymous. The documentation quotes aggregate counts and a few case-level values for illustration only.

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

## Completed findings (113 scans / 226 canals, exploratory)

All "errors" are differences from the ToothFairy3 reference annotation. "Edentulous" in file and column names means the auto-detected tooth-free body segments described in the README. Percentages in `paired_summary.csv` are percentage-point changes in the share of canals with an event. Counts are given here because the denominators are small.

- **Execution and reproducibility:**
  - `113/113` scans were completed: `56` breach/control pairs (`36` calibration + `76` evaluation scans) plus `1` illustration scan, `case_210`.
  - `226/226` sides were localised, with `0` whole-side abstentions. `complete.json` `run_id` `58421fb96bac93b0...`.
  - A fresh `identity` replay matched the cached Stage-1B predictions across all `36` `paired_summary.csv` strata and the material plan-flip means. This shows `0` runtime drift.
- **Selection limits (read first).**
  - Breach scans were selected for a body roof difference `≥ 1.5 mm`; controls were selected for having none and no body drop-out.
  - Selection on errors favours "resolved" counts among affected breach canals (regression to the mean), which makes the observed `1/71` resolution conservative. Control counts can only rise from zero.
  - The `6` new breach-side events came from `41` event-free canals (mostly contralateral sides) that were not selected for being clean, so they are not bounded by selection in the same way.
  - The composite endpoint is strict: before TTA, `48` of the `71` affected breach canals already had at least one drop-out station.
  - The counts below therefore describe what TTA did to these canals. A net effect of TTA requires an unselected sample.
  - Intervals are 1,000-draw cluster-bootstrap percentiles, with no correction across the `36` strata.
- **TTA did not rescue the selected errors.** Composite endpoint: roof difference at threshold or any drop-out station; `n = 112` canals per role (both sides of each scan).
  - **Body `≥ 1.5 mm`.**
    - Breach: `70` persistent (all same-site), `1` resolved, `6` new (`+4.46` pp, CI `0.00` to `+9.82`).
    - Control: `0` resolved, `7` new (`+6.25` pp, CI `+2.68` to `+10.71`).
  - **Body `≥ 2.0 mm`.**
    - Breach: `59` persistent, `2` resolved, `8` new.
    - Control: `5` new, of which `4` gained a body drop-out.
  - **Tooth-free segments `≥ 1.5 mm`** (`n = 79` canals per role).
    - Breach: `25` persistent, `1` resolved, `2` new.
    - Control: `5` new (`+6.33` pp, CI `+1.30` to `+12.33`).
  - **Mental `10 mm` zone `≥ 1.5 mm`.**
    - Breach: `24` persistent, `2` resolved, `4` new.
    - Control: `6` persistent, `1` resolved, `4` new.
- **The roof-only view is misleading on its own.**
  - Among breach canals, roof-only `≥ 1.5 mm` counts fell: `14` resolved vs. `7` new (`−6.25` pp, CI `−12.50` to `+0.02`). At least `13` of the `14` canals that fell below `1.5 mm` still had a drop-out station, because only `1` of `71` resolved on the composite.
  - Roof-only `≥ 2.0 mm` counts fell: `14` resolved vs. `5` new (`−8.04` pp, CI `−15.18` to `−0.89`).
  - Body drop-out rose: `47` persistent, `1` resolved, `11` new (`+8.93` pp, CI `+3.57` to `+14.29`).
  - A station that becomes a drop-out has no roof height and leaves the roof-only count. Whether the same stations converted was not checked separately, and the logits were not analysed.
- **Simulated material plan flips** (`≥ 1.0 mm` or drop-out), mean per canal:
  - Breach tooth-free: `5.555% → 5.460%` (`n = 79`).
  - Breach worst window: `17.614% → 19.075%` (`n = 112`).
  - Control tooth-free: `0.145% → 0.420%`.
  - Control worst window: `0.325% → 0.812%`.
- **View disagreement as a local warning** (`budgets.csv`, `performance.csv`).
  - **Budgets.**
    - Calibration used `2,188` predicted body windows; evaluation used `4,868`.
    - View missingness took `8.68%` of calibration windows. As a result, `combined_5pct` was infeasible, and `combined_10pct` set its cutoff at `1.3807 mm` (`9.96%` calibration rate).
    - Missingness fell to `3.96%` in evaluation.
    - Evaluation alert rates: `combined_10pct` `4.56%`; `sd_only_10pct` (`0.3260 mm`) `7.25%`; `combined_20pct` (`0.2480 mm`) `13.15%`.
  - **Primary endpoint** (tooth-free `10 mm` windows `≥ 1.5 mm`): `1,108` windows, of which `67` were positive, from `11` canals in `10` clusters; `30` windows were unlocalised.
    - Ranking: `gate_auc = 0.929` (combined score: roof SD across views, with missing views ranked highest; CI `0.847–0.994`) and `sd_auc = 0.905` (SD alone; CI `0.828–0.997`). Among canals with HD95 `≤ 1.0 mm`, `gate_auc = 0.949` (CI `0.892–1.000`).
    - The pre-specified `combined_10pct` rule caught `10/67` windows (`14.9%`, CI `0.0–35.7%`) at a `3.88%` alert rate. This is identical to `missing_only`: the SD term added nothing at this budget because missingness took the budget.
    - Secondary rules:
      - `sd_only_10pct`: `35/67` (`52.2%`, CI `14.1–83.7%`, `6.41%` alert rate).
      - `combined_20pct`: `41/67` (`61.2%`, CI `21.3–100.0%`, `7.67%` alert rate).
    - The cohort was enriched for errors, and many overlapping windows come from few canals. These figures are not deployment estimates.
  - **Secondary regions.**
    - **Body `10 mm` windows `≥ 1.5 mm`:** `4,719` windows, `248` positive from `23` clusters.
      - `gate_auc = 0.911` (`0.846–0.959`).
      - `combined_10pct` caught `42.3%` (`4.85%` alert rate); `combined_20pct` caught `70.2%` (`12.84%` alert rate).
    - **Mental `10 mm` windows:** `152` windows, `24` positive from `16` clusters.
      - `gate_auc = 0.658` (`0.521–0.771`).
      - `combined_10pct` caught `8.3%`.
- **Sentinels and visual review by the author (not clinician-adjudicated; `T011`):**
  - **Sentinels.**
    - `case_405 R` (evaluation): went from `−6.00` to `−6.50 mm` (SD `1.432 mm`), flagged by `combined_10pct`.
    - `case_501 R` (calibration): the drop-out persisted, flagged by `missing_only`. An anterior miss at `s = 76–83 mm` was unlocalised.
    - `case_210 L` (illustration): stayed at `−6.13 mm` (SD `0.094 mm`), missed by all rules. Here the reference follows the incisive branch.
  - **Grayscale cross-section review of unflagged TTA differences.**
    - Low- or zero-disagreement tooth-free roof differences:
      - `case_273 L`: `−2.09 mm`, SD `0.125`.
      - `case_107 R`: `−2.40 mm`, SD `0.000`, HD95 `0.73 mm`.
      - `case_124 R`: `−2.25 mm`, SD `0.108`.
    - Two mental exits present without TTA and lost with TTA:
      - `case_417 R`: `+0.14 → −5.39 mm`, SD `0.000`.
      - Control `case_150 R`: `+0.25 → −5.50 mm`, SD `0.083`.
    - One TTA drop-out in low-contrast trabecular bone: `case_501 R` at `s = 56 mm`.

## Publication limits

- **Unsupported claims.** These data cannot establish:
  - unselected failure prevalence;
  - a net TTA effect;
  - predictive values or clinical utility;
  - whether the model or the reference is right.
- **No human baseline.** The reference is a single annotation, and there is no inter-reader baseline yet; Stage 3 provides one.
- **Data use.** Do not pool DentVoxel and ToothFairy3 to estimate independent performance. Lock any retained warning rule before an unselected external audit and a blinded dual-reader study. Training is outside this study.
- **TotalSegmentator overlap.** [TotalSegmentator's task documentation](https://github.com/wasserth/TotalSegmentator#subtasks) identifies ToothFairy3 as the basis for `teeth`. A same-subset comparison cannot support an independent claim without verified disjoint training cases for that checkpoint.
- **Citations.** Cite [DentalSegmentator](https://doi.org/10.1016/j.jdent.2024.105130), [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z) and the three ToothFairy3 papers required by the [dataset terms](https://ditto.ing.unimore.it/toothfairy3/) (see the README and [REFERENCES.bib](REFERENCES.bib)).
- **Licences.** MIT covers the code and the documentation text. Numbers and case-level examples derived from ToothFairy3 are provided for non-commercial research only, in keeping with the dataset's CC BY-NC-SA 4.0 licence. Raw outputs stay private.
