# Known limitations

Problems found while running the benchmarks, with their status. Each entry says
what happens, why (if known), whether it is fixed and where the evidence is.

Status: **Fixed**, **Workaround**, **Open** or **To confirm**.
Last updated: 14 December 2026.

## Models

### ARF: label generated apart from the features
- **Symptom:** the synthetic label had no link to the features, so classifiers trained on ARF data could not learn it.
- **Status:** Fixed. The label is now generated jointly with the features (`katabatic/models/arf/models.py`). The README's Label Handling section described the old behaviour and has been corrected.
- **Evidence:** `CHANGELOG.md` (Unreleased, Fixed); `tests/test_arf_label_dependence.py`.

### CTGAN: too few generator steps on small tables
- **Symptom:** utility on car was 0.01 with the default settings.
- **Cause:** training counts epochs, so car gets about 200 generator steps at 100 epochs and batch size 512.
- **Status:** Workaround. Benchmark scripts pass `min_total_steps=6000`; the library default is unchanged. Car utility becomes 0.57.
- **Evidence:** `katabatic/models/ctgan/README.md` (Training budget); `CHANGELOG.md`.
- **Action:** set `min_total_steps` when training CTGAN on small tables.

### CTGAN: adult results (integer columns, missing values)
- **Symptom:** diversity coverage of 0.0 for `education-num` on adult, and missing values in the synthetic data (deliverable S2).
- **Likely cause:** numeric columns coming back as text or with a different type, with unparseable values becoming NaN when converted back. **To confirm** that this is the S2 case.
- **Status:** Fixed. `align_numeric_dtypes` in `benchmarks/runner.py` converts text numbers back, reports the ones it can't parse, and integer columns are rounded and clipped to the training range before evaluation. Consistency also reports a clear error and is left out of the composite when data is incomplete.
- **Evidence:** `tests/test_synthetic_dtypes.py`; `CHANGELOG.md` (Unreleased, Fixed).

### CTGAN: weak utility on adult
- **Symptom:** utility on adult is 0.39, the weakest CTGAN score, while fidelity and stability are high. The marginals are close, but the link between the features and the label is only partly kept.
- **Status:** Open.
- **Evidence:** `katabatic/models/ctgan/README.md` (results).

### GReaT: adult and shuttle not run
- **Symptom:** no results for adult and shuttle. Adult at the paper's 310 epochs would take weeks on a laptop, and shuttle needs a GPU. Both show as untested in `benchmarks/coverage.py`.
- **Status:** Open. The protocol lists the epoch count for adult as an open question (deliverable 13). `benchmarks/great_timing.py` measures a short run and scales it to the full table.
- **Evidence:** `katabatic/models/great/README.md`; `benchmarks/protocol.md`.

### TabDDPM: local fallback instead of the published package
- **Symptom:** results are indicative and are not a reproduction of the published TabDDPM.
- **Cause:** the external `tabddpm` package can't be installed from PyPI (`_TABDDPM_EXTERNAL = False`), so a compact local DDPM in `utils.py` is used.
- **Status:** Open (documented). Benchmark scripts emit a `RuntimeWarning`. The scripts also trained for only 2,000 steps; they now use 10,000 (fixed).
- **Evidence:** `katabatic/experimental/models/tabddpm/README.md`; `CHANGELOG.md`; `tests/test_tabddpm_fallback.py`.
- **Action:** don't compare these results with published numbers.

### TabEBM: samples reproduce training rows
- **Symptom:** the energy gradient pulls each sample towards its nearest training row. On the all-categorical datasets, rounding snaps samples exactly onto that row, so 100% are exact copies. On mixed data (shuttle, adult) 100% are near-duplicates, and a classifier separates synthetic from real rows almost perfectly. Fidelity (0.96 to 0.99) is high largely because samples stay on or next to real rows.
- **Also:** stability is always 1.0, because `sample()` reuses the configured seed, so it says nothing about run-to-run variance.
- **Status:** Open. It passes the promotion contract but stays experimental until the sampler generates new rows. Don't use it where training records must not be disclosed.
- **Evidence:** the TabEBM README (Limitations); `docs/EXPERIMENTAL_MODELS.md`.

### GANBLR++: no integration test
- **Status:** Open. It is experimental and has no integration test yet.
- **Evidence:** `docs/EXPERIMENTAL_MODELS.md`.

### GANBLR: timeout on adult
- **Symptom:** the Sprint 2 plan lists GANBLR on adult among the runs not yet finished, and it has been reported as a timeout. Not yet confirmed from a log. `run_all.py` stops a job after `--timeout` seconds (default 2 hours) and records `timeout`, a known limitation and not a failure.
- **Not documented:** neither the GANBLR README nor `benchmarks/protocol.md` mentions it. GANBLR uses the standard training budget (100 epochs, 150 for large datasets; "to confirm" in the protocol), and training has no seed argument.
- **Cause:** **To confirm.**
- **Status:** Open. **To confirm** from the ganblr/adult entry in `run_all_status.json`.
- **Action:** record a safe setting, as was done for GReaT, or report the cell as a timeout, and add it to the GANBLR README.

## Evaluation and tooling

### The composite score rewards memorisation
- **Symptom:** the copy-floor baseline (exact copies of the training rows) scores a composite of 0.857 to 0.870 on every dataset, against 0.505 to 0.605 for the Histogram marginals floor.
- **Status:** Open. The copy floor is kept out of the registry and the benchmark grid, but a model that memorised its data would score the same way. Privacy carries 15% of the weight.
- **Evidence:** `benchmarks/export_results.py`; `katabatic/baselines/copyfloor/`.

### Historical privacy scores bottomed out at 0.333 for exact copies
- **Symptom:** the copy floor scores exactly 0.3333 on all five datasets (NNDR 0, 100% exact duplicates, 0% near-duplicates).
- **Cause:** the privacy score is the mean of three parts: NNDR, one minus the exact-duplicate rate, and one minus the near-duplicate rate. The near-duplicate count deliberately excludes distance 0, so it isn't double-counted with the exact-duplicate part. Exact copies therefore score 1.0 on that part: (0 + 0 + 1) / 3.
- **Status:** Fixed for new evaluations by task 7. The raw near-duplicate rate remains exclusive, but its score now includes exact matches. With `test_data`, privacy also calibrates overlap against held-out real rows. Saturated baselines are explicitly uninformative and excluded from the score. Historical result files retain the earlier formula until re-evaluated.
- **Evidence:** `katabatic/evaluate/privacy/evaluation.py` (`_compute_near_duplicates`).
- **Action:** read raw overlap rates, scoring mode and calibration status next to the privacy score; compare runs evaluated under the same formula. See `docs/tasks/ITEM7_PRIVACY_SCORING.md`.

### Suspicious-results checker: majority-class false positives
- **Symptom:** the copy floor is flagged on car for LR (0.691) and LinearSVM (0.704) against a majority baseline of 0.699, but on real data those classifiers score 0.688 and 0.702.
- **Status:** Open.
- **Action:** compare TSTR with the same classifier's TRTR, and don't flag it when TRTR is also at the majority level.

### No AUC for multiclass targets
- **Symptom:** the AUC check can't run on car, nursery and shuttle.
- **Evidence:** `python benchmarks/check_results.py --verbose` ("could not run").

### Rare classes in nursery and shuttle
- **Symptom:** imbalance ratios of about 2,160 and 4,559, so a split can lose a class, and accuracy hides it (majority baselines 0.333 and 0.786).
- **Evidence:** `scripts/dataset_difficulty_profile.py`.

### Dataset documentation: row and feature counts
- **Symptom:** the README gave adult 48,842 rows and shuttle 7 features, but the packaged files have 32,561 rows and 9 features.
- **Status:** Fixed. `katabatic/datasets/README.md` now states the packaged counts.
