# Stage 3 · Blinded Dual-Clinician Clinical Calibration Protocol (`T014`)

**Status — open study protocol (awaiting external multi-scanner clinical tracings).** Non-clinical research evaluation toolkit only; not a cleared medical device.

---

## 1. Purpose & Clinical Question

Stages 1A–1B and Stage 2 measured how a public segmentation model (`DentalSegmentator v100`) disagrees with **one reference annotation per scan**.
- **Stage 1B (ToothFairy3).** In `61/1,052` canals (`5.8%`) the predicted roof lay `≥ 1.5 mm` deeper than the reference somewhere in the mandibular body. `37` of these canals had a whole-canal HD95 `≤ 1.0 mm`.
- **Stage 2 (error-enriched subset, exploratory).** Mirror TTA did not clear these differences: `1` of `71` affected canals resolved (roof `≥ 1.5 mm` or any drop-out station), and canals with drop-out stations rose (`11` new vs. `1` resolved). Some large differences occurred where all mirror views agreed (`SD = 0.000 mm`).

None of these results says whether the model or the reference is right, or how large such differences are between two human experts.

Stage 3 asks: **How do the model's worst-case roof differences, drop-outs and simulated plan flips compare with the differences between two specialists who trace the same unseen multi-scanner CBCTs from scratch?**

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
   - the **buccal mental-foramen cortical exit** vs. anterior **incisive branch** anteriorly (to avoid the bifurcation ambiguity seen in the author's Stage 1B/2 case reviews).

---

## 4. Statistical & Evaluation Plan (`ian-safety-eval` Metrics)

All masks are evaluated in canonical RAS+ physical millimeters using the exact `ian-safety-eval` pipeline:

1. **Human inter-observer baseline (`Reader A` vs. `Reader B`):**
   - Symmetric absolute superior-border discrepancy (`|Δz_roof|` mean, P90, max) across `body`, `edentulous`, and `mental10mm` zones.
   - Proportion of canals with `≥ 1.5 mm` and `≥ 2.0 mm` inter-reader roof discordance.
   - `canal_height_bias_mm` vs. `center_z_shift_mm` decomposition, local drop-out rate, and `8/10 mm + 2.0 mm` material plan-flip discordance.
2. **Model vs. human reference (scans unseen by the model):**
   - Evaluate `DentalSegmentator v100` (baseline no-TTA + frozen Stage-2 local warning cutoffs) and optional academic comparators (including `TotalSegmentator -ta teeth`, which is strictly academic-only and valid as a zero-shot comparator **only** on these external non-`ToothFairy3` scans) against each individual reader and against an adjudicated consensus reference (where a third/joint review resolves `≥ 1.5 mm` inter-reader discrepancies).
   - Report 95% confidence intervals via `1,000` scan-cluster bootstrap draws (keeping bilateral `R`/`L` sides together).

---

## 5. Ethics, Privacy, and Data Use

- Local IRB/ethics approval (or documented exempt de-identified retrospective review) and complete DICOM-to-NIfTI header scrubbing prior to analysis.
- Raw CBCT volumes, patient identifiers, and reader NIfTI masks remain strictly Bring-Your-Own-Data (BYOD) on private storage and are **never committed to Git**.
- This is non-commercial research. `ToothFairy3`-derived material (`CC BY-NC-SA 4.0`) and academic-only checkpoints (including `TotalSegmentator -ta teeth`) are used for this research only.

---

## 6. Collaborating on Stage 3

Oral & maxillofacial radiologists, implant surgeons, or dental imaging groups interested in contributing de-identified multi-scanner validation cohorts or blinded dual-reader tracings under this protocol can open an issue or reach out via the repository maintainer profile (`batuhanyldz498-crypto/ian-safety-eval`).
