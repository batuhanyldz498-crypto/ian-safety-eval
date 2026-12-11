# Stage 3 · Blinded Dual-Clinician Clinical Calibration Protocol (`T014`)

**Status — open study protocol (awaiting external multi-scanner clinical tracings).** Non-clinical research evaluation toolkit only; not a cleared medical device.

---

## 1. Purpose & Clinical Question

Stages 1A–1B and Stage 2 established that a widely used public segmentation model (`DentalSegmentator v100`) exhibits `≥ 1.5 mm` unsafe canal-roof underestimation in `5.80%` of mandibular bodies (`3.05%` of edentulous ridges, `6.57%` of mental exit zones), that mirror TTA converts weak predictions into complete drop-outs (`+8.93%`) while degrading clean controls (`+6.33%` edentulous `≥ 1.5 mm`), and that zero-disagreement (`SD = 0.000 mm`) severe misses still occur.

Stage 3 answers the decisive clinical question: **How do worst-case automated roof errors, drop-outs, and material implant plan flips compare against normal inter-clinician disagreement when two specialists trace from scratch on unseen multi-scanner CBCTs?**

---

## 2. External Cohort & Inclusion Criteria

- **Sample size:** `20–30` adult mandibular CBCT scans (`40–60` bilateral canals).
- **Scanner & center diversity:** At least **`2` distinct CBCT scanners/centers**, strictly disjoint from `DentVoxel`, `ToothFairy2`, and `ToothFairy3` (zero training-set overlap).
- **Site enrichment:** At least `≥ 50%` of scans containing one or more posterior edentulous mandibular implant sites (`FDI 34–37` or `44–47`, ridge width `≥ 5 mm`, vertical bone `≥ 4 mm`).
- **Acquisition metadata:** Documented isotropic or near-isotropic voxel spacing (`≤ 0.4 mm` preferred), kVp/FOV, and explicit stratification for dental implants / metallic crown streak artifacts.

---

## 3. Blinded From-Scratch Tracing SOP (Anti-Circularity Rule)

1. **Two independent specialist readers:** Oral & maxillofacial radiologist and/or oral/implant surgeon (`≥ 5` years clinical CBCT interpretation experience).
2. **Zero AI pre-labels:** Both readers trace bilateral mandibular canals (plus mandible bone and lower teeth masks, or verified anatomical landmarks) **completely from scratch** (e.g., 3D Slicer Segment Editor) and export canonical RAS+ NIfTI masks on the exact native CBCT grid. AI-assisted initialization is prohibited to avoid the pre-labeling circularity demonstrated in Stage 1A (`DentVoxel`).
3. **Strict blinding:** Reader A and Reader B have zero access to each other's tracings or any model predictions/uncertainty maps during annotation.
4. **Pre-study 2-scan anatomical alignment:** Before tracing the `20–30` study scans, both readers review `2` separate non-study CBCT scans together solely to agree on standardized anatomical stopping rules at:
   - the **mandibular foramen** posteriorly, and
   - the **buccal mental-foramen cortical exit** vs. anterior **incisive branch** anteriorly (preventing the bifurcation ambiguity identified in Stage 1B/2 forensic audits).

---

## 4. Statistical & Evaluation Plan (`ian-safety-eval` Metrics)

All masks are evaluated in canonical RAS+ physical millimeters using the exact `ian-safety-eval` pipeline:

1. **Human inter-observer baseline (`Reader A` vs. `Reader B`):**
   - Symmetric absolute superior-border discrepancy (`|Δz_roof|` mean, P90, max) across `body`, `edentulous`, and `mental10mm` zones.
   - Proportion of canals with `≥ 1.5 mm` and `≥ 2.0 mm` inter-reader roof discordance.
   - `canal_height_bias_mm` vs. `center_z_shift_mm` decomposition, local drop-out rate, and `8/10 mm + 2.0 mm` material plan-flip discordance.
2. **Zero-shot AI vs. human reference:**
   - Evaluate `DentalSegmentator v100` (baseline no-TTA + frozen Stage-2 local warning cutoffs) and optional academic comparators (including `TotalSegmentator -ta teeth`, which is strictly academic-only and valid as a zero-shot comparator **only** on these external non-`ToothFairy3` scans) against each individual reader and against an adjudicated consensus reference (where a third/joint review resolves `≥ 1.5 mm` inter-reader discrepancies).
   - Report 95% confidence intervals via `1,000` scan-cluster bootstrap draws (keeping bilateral `R`/`L` sides together).

---

## 5. Ethics, Privacy, & Commercial Firewall

- Local IRB/ethics approval (or documented exempt de-identified retrospective review) and complete DICOM-to-NIfTI header scrubbing prior to analysis.
- Raw CBCT volumes, patient identifiers, and reader NIfTI masks remain strictly Bring-Your-Own-Data (BYOD) on private storage and are **never committed to Git**.
- `ToothFairy3` (`CC BY-NC-SA 4.0`) and academic-only checkpoints (including `TotalSegmentator -ta teeth`) remain strictly isolated from any commercial weights or products.

---

## 6. Collaborating on Stage 3

Oral & maxillofacial radiologists, implant surgeons, or dental imaging groups interested in contributing de-identified multi-scanner validation cohorts or blinded dual-reader tracings under this protocol can open an issue or reach out via the repository maintainer profile (`batuhanyldz498-crypto/ian-safety-eval`).
