# `ian-safety-eval` — Millimetre-Level Local Evaluation of 3D Mandibular Canal (IAN) Segmentation

> **Why this exists:** Whole-canal overlap scores such as 3D Dice and HD95 summarise a whole canal in one number. Implant length decisions depend on the canal roof at a few specific cross-sections. This toolkit measures, every `1 mm` along each canal, how far the predicted canal roof lies from the reference roof, where the prediction is missing, and whether the difference would change a simulated `8 / 10 mm` implant-length decision with a `2 mm` margin.

**Research use only.** This is independent, non-commercial research and an evaluation toolkit. It is **not** a medical device; do not use it for diagnosis or treatment planning. Throughout this repository, "error", "miss" and "breach" mean **disagreement with the dataset's reference annotation**. No clinician has yet judged which side is right; that is the purpose of [Stage 3](docs/STAGE3_PROTOCOL.md). Raw CBCT scans, masks and model weights are bring-your-own and are never stored in Git.

*Built with AI coding assistants (the `.agents/` and `.specify/` folders hold their workflow files). Every number reported here was produced by the code in this repository on the cited public data.*

![Schematic: how a local roof difference can change a simulated implant-length decision](docs/assets/cpr_safety_schematic.svg)

## Results at a Glance

Model: `DentalSegmentator v100` ([Dot et al. 2024](https://doi.org/10.1016/j.jdent.2024.105130); only fold 0 exists), run with `nnUNetv2_predict`, fold 0, **without test-time augmentation (TTA)** (`--disable_tta`), unless stated otherwise. No TTA is the default inference setting of the model's 3D Slicer extension. The extension's island-removal post-processing was not applied.

| Cohort | Whole-canal scores | Local findings (vs. the reference annotation) |
|---|---|---|
| **Stage 1A · DentVoxel** (`100` scans / `200` canals). Its canal labels were initialised with DentalSegmentator and then corrected by dentists, so high agreement is expected. | Dice `94.29 ± 7.27%`; median HD95 `0.30 mm` | `6/199` canals had a predicted roof `≥ 2.0 mm` deeper than the reference (max `4.25 mm`); `1/200` canal was missing entirely. |
| **Stage 1B · ToothFairy3** (`526` scans / `1,052` canals) | Dice `83.11 ± 6.42%`; median HD95 `0.52 mm` (P90 `0.90 mm`) | `61/1,052` canals (`5.8%`) had a predicted roof `≥ 1.5 mm` deeper than the reference somewhere in the mandibular body (`33` at `≥ 2.0 mm`; max `9.0 mm`). **`37` of these `61` had HD95 `≤ 1.0 mm`, and `22` also had Dice `≥ 80%`.** For context, `985/1,052` canals overall (`93.6%`) had HD95 `≤ 1.0 mm` and `79.8%` had Dice `≥ 80%`. HD95 `> 1.0 mm` flagged `24/61` of these canals vs. `43/991` of the rest, so HD95 helps but does not rule a local difference out. Tooth-free body segments: `22/721` (`3.1%`). Mental `10 mm` zone: `69/1,050` (`6.6%`, partly reference branch ambiguity; see Limitations). |
| **Stage 2 · ToothFairy3, mirror TTA on an error-enriched subset** (`113` scans / `226` canals) | A fresh no-TTA replay reproduced Stage 1B exactly | **TTA did not rescue the selected errors.** On the composite endpoint (body roof `≥ 1.5 mm` or any drop-out station), `1` of `71` affected canals resolved, while `13` canals without an event gained one (`6` breach-side, `7` controls). On roof alone, `14` canals fell below `1.5 mm` (vs. `7` new). At least `13` of those `14` still had a station with no predicted canal, and canals with drop-out stations rose (`1` resolved vs. `11` new). View disagreement (roof SD across views, with missing views ranked highest) ranked held-out errors well (AUROC `0.93`, 95% CI `0.85–0.99`, from `11` positive canals), but the pre-specified `10%` alert rule caught `10/67` positive windows. Exploratory; see [STAGE2.md](docs/STAGE2.md). |

Reproduce the Stage-1B cross-tabulation from your own `per_canal_metrics.csv` with `python scripts/global_vs_local_crosstab.py <csv>`.

---

## Core Metrics (Physical Millimetres, Canonical RAS+)

Every scan is canonicalised to RAS+ and evaluated in physical millimetres using its real voxel spacing `(dz, dy, dx)`.

1. **Arch-aligned `1.0 mm` cross-sections.** Right (`R`) and left (`L`) canals are evaluated separately. A smooth 3D centreline runs from the mandibular foramen (posterior) to the mental foramen (anterior), and a cross-sectional plane perpendicular to the horizontal arch tangent is sampled every `1.0 mm`.
2. **Explicit drop-out.** A station is a drop-out when no predicted canal pixel lies within `±6 mm` horizontally of the reference canal on that plane. This includes a prediction shifted sideways out of the corridor. Reported as station drop-out rate (%) and maximum contiguous drop-out length (mm); missing predictions are never silently skipped.
3. **Signed superior-border (roof) error.** `e_sup(s) = z_roof_pred(s) − z_roof_ref(s)`, where the roof is the 98th percentile height of canal voxels within `±6 mm` on the plane (`0.25 mm` sampling).
   - `e_sup < 0`: the predicted roof is **deeper** than the reference. This is the direction that would overstate the available bone height. `unsafe_err = max(0, −e_sup)`.
   - `e_sup > 0`: the predicted roof is higher than the reference (conservative).
4. **Simulated plan flip.** With a mandible mask, the residual bone height from canal roof to the reference alveolar crest (`H_ref`, `H_pred`) is checked against `8 mm` and `10 mm` implant lengths plus a `2.0 mm` margin. A flip counts as *material* when it coincides with a `≥ 1.0 mm` unsafe roof error or a drop-out. No implant is planned; this is a threshold simulation.
5. **Regions.**
   - **Body vs. ramus:** the horizontal mandibular body (`|t_z| ≤ 0.60`) is separated from the ascending ramus. Roof vs. floor error is decomposed into `canal_height_bias_mm` and `center_z_shift_mm`.
   - **Tooth-free body segments:** body stations with `≥ 4 mm` of reference bone above the canal and no reference tooth label above it, in runs `≥ 5 mm` long. Detected automatically from the reference labels. Implant, crown and bridge labels are not counted as teeth, and retromolar bone is included, so these are **not** validated edentulous implant sites.
   - **Mental `10 mm` zone:** the anterior-most `10 mm` of each canal.
   - **Worst `10 mm` window:** a sliding window over every canal reporting maximum unsafe roof error, drop-out and material plan flips. Includes grayscale CBCT cross-section montages for visual review.
6. **Whole-canal reference metrics** side by side: 3D Dice, clDice, mean surface distance and 3D HD95.

---

## Stages

- **Stage 1A — DentVoxel (complete, `100` scans / `200` canals).**
  - Notebook: [`notebooks/01_stage1_dentalsegmentator_dentvoxel_audit.ipynb`](notebooks/01_stage1_dentalsegmentator_dentvoxel_audit.ipynb).
  - Because the [DentVoxel authors](https://doi.org/10.1038/s41597-026-08868-8) initialised canal labels with DentalSegmentator, this stage measures agreement with model-initialised, human-corrected labels. It is not an independent test.
  - Canal Dice (`94.29%`) exceeded mandible Dice (`84.98–90.92%`), as expected for labels that started from the model.
- **Stage 1B — ToothFairy3 (complete, `526` scans / `1,052` canals).**
  - Notebook: [`notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb`](notebooks/02_stage1b_dentalsegmentator_toothfairy_audit.ipynb).
  - DentalSegmentator was trained on `470` CT/CBCT scans whose sources are not listed publicly. We know of no overlap with ToothFairy3, but this has not been confirmed with the model authors.
  - Findings are in the table above and in [docs/BLUEPRINT.md](docs/BLUEPRINT.md).
- **Stage 2 — mirror TTA and view disagreement (complete, `113` scans / `226` canals).**
  - Scans with a body roof error `≥ 1.5 mm` were paired with control scans without one.
  - Stock nnU-Net 8-view mirror TTA was compared with the no-TTA baseline, and view disagreement was tested as a local warning signal with a calibration/evaluation split.
  - Details, counts and confidence intervals: [docs/STAGE2.md](docs/STAGE2.md).
- **Stage 3 — blinded dual-clinician reference (protocol ready).** Two clinicians trace `20–30` external multi-scanner scans from scratch, without AI pre-labels, to compare model–reference differences with reader–reader differences. See the [Stage-3 protocol](docs/STAGE3_PROTOCOL.md). Clinical collaborators are welcome.

---

## Limitations (read before citing)

- **Reference standard.** Each scan has one reference label set and there is no inter-reader baseline yet. In a multi-grader study, expert pairs differed by a median `0.48–0.70 mm` mean curve distance ([Järnstedt et al. 2022](https://doi.org/10.1038/s41598-022-20605-w)). A worst-station difference `≥ 1.5 mm` between two human readers may not be rare. Stage 3 measures this.
- **Worst-station metric.** Canal-level counts use the maximum over all body stations of a canal (median `37` body stations). Roof heights are sampled at `0.25 mm`, and a sideways-shifted prediction counts as a drop-out.
- **Tooth-free segments** are auto-detected from reference labels (median `18 mm` per canal) and are not validated implant sites.
- **Mental zone.** The reference sometimes follows the incisive branch rather than the mental-foramen exit (for example `case_210 L`), so mental-zone counts mix model error with branch ambiguity.
- **Stage 2 is exploratory.**
  - Breach scans were selected *for* errors and controls for having none. Selection favours "resolved" counts among affected breach canals, which makes the observed `1/71` conservative. Control counts can only rise from zero.
  - The `6` new breach-side events came from `41` event-free canals (mostly contralateral sides) that were not selected for being clean.
  - The composite endpoint is strict: before TTA, `48` of the `71` affected canals already had at least one drop-out station.
  - A net TTA effect needs an unselected sample.
  - Intervals are cluster-bootstrap percentiles without correction across the 36 reported strata.
  - The uncertainty results rest on `11` positive canals.
- **One checkpoint, one dataset family.** The results say nothing about other models or about TTA in general.
- **Visual review** of CBCT cross-sections was done by the author, not by a clinician.

## Prior Work

Local and clinically oriented evaluation of mandibular canal segmentation is not new:
- Jaskari et al. 2020 ([doi](https://doi.org/10.1038/s41598-020-62321-3)) and Järnstedt et al. 2022 and 2023 ([doi](https://doi.org/10.1038/s41598-022-20605-w), [doi](https://doi.org/10.1038/s41598-023-40516-8)) report curve-distance and multi-grader analyses.
- The ToothFairy challenges ([Bolelli et al. 2025](https://doi.org/10.1109/TMI.2024.3523096); [ToothFairy2, 2026](https://doi.org/10.1016/j.media.2026.104095)) benchmark canal segmentation at scale.

This repository contributes an open, tested implementation of signed roof error, explicit drop-out, regional stratification and plan-flip simulation, plus first numbers on two public datasets.

## Data, Licences and Required Citations

| Asset | Licence | Cite |
|---|---|---|
| This toolkit (code) | MIT | [CITATION.cff](CITATION.cff) |
| [ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) | CC BY-NC-SA 4.0, non-commercial | As required by the dataset terms: Lumetti et al., *ToothFairy3: Scaling CBCT Maxillofacial Segmentation to 77 Classes with U-Mamba2*, MICCAI 2026; Bolelli et al., *Segmenting Maxillofacial Structures in CBCT Volumes*, CVPR 2025 ([doi](https://doi.org/10.1109/CVPR52734.2025.00494)); Lumetti et al., *Enhancing Patch-Based Learning for the Segmentation of the Mandibular Canal*, IEEE Access 2024 ([doi](https://doi.org/10.1109/ACCESS.2024.3408629)) |
| [DentVoxel](https://doi.org/10.6084/m9.figshare.31239889) | CC BY 4.0 | Zhou et al., *A dental cone-beam computed tomography dataset with instance-level annotations of 38 anatomical structures*, Scientific Data 2026 ([doi](https://doi.org/10.1038/s41597-026-08868-8)) |
| DentalSegmentator v100 weights | CC BY 4.0 ([Zenodo](https://doi.org/10.5281/zenodo.10829675)) | Dot et al., *DentalSegmentator: Robust open source deep learning-based CT and CBCT image segmentation*, J Dent 2024 ([doi](https://doi.org/10.1016/j.jdent.2024.105130)) |
| nnU-Net v2 | Apache-2.0 | Isensee et al., Nature Methods 2021 ([doi](https://doi.org/10.1038/s41592-020-01008-z)) |

- **ToothFairy3-derived values.** MIT covers the code and the documentation text. Numbers and case-level examples derived from ToothFairy3 are provided for non-commercial research only, in keeping with the dataset's CC BY-NC-SA 4.0 licence.
- **Raw outputs** stay private.
- **BibTeX** for every reference: [docs/REFERENCES.bib](docs/REFERENCES.bib).

---

## Quickstart

```bash
pip install -e ".[toothfairy,dev]"
pytest -v

# Audit predicted NIfTI masks against DentVoxel reference labels
ian-safety audit-dentvoxel \
  --dentvoxel-dir data/DentVoxel.zip \
  --pred-dir predictions/dentalsegmentator_v100 \
  --pred-canal-labels 5 \
  --out-dir runs/stage1a_dentvoxel

# Audit predicted masks against ToothFairy2 (.mha) or ToothFairy3 (.nii.gz) reference labels
ian-safety audit-toothfairy \
  --toothfairy-dir data/ToothFairy3.zip \
  --pred-dir predictions/dentalsegmentator_v100_tf3 \
  --pred-canal-labels 5 \
  --out-dir runs/stage1b_toothfairy3

# Whole-canal scores vs. local roof disagreement
python scripts/global_vs_local_crosstab.py runs/stage1b_toothfairy3/per_canal_metrics.csv
```

---

## Scope and Bring-Your-Own-Model

- **Model-agnostic.** Any 3D segmentation model that exports NIfTI or MetaImage masks can be audited through the `ian-safety` CLI or Python API, for example nnU-Net, SwinUNETR, MedNeXt, Vista3D, MedSAM 2 or in-house checkpoints.
- **Scope.** The toolkit covers vertical canal position in the posterior mandible: roof error, drop-out, crest-to-canal height, simulated `8/10 mm + 2 mm` thresholds, the mental `10 mm` zone and local view disagreement. Real implant planning also needs ridge width, lingual undercuts, root proximity, prosthetic axis and other landmarks.
- **Further reading.** [docs/BLUEPRINT.md](docs/BLUEPRINT.md), [docs/STAGE2.md](docs/STAGE2.md), [docs/STAGE3_PROTOCOL.md](docs/STAGE3_PROTOCOL.md) and [CITATION.cff](CITATION.cff).
