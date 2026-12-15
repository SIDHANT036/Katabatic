# Deliverable 7: improve privacy scoring

Owner: Siddhardha. This change is separate from D2, the Gower range check.

## What to show the mentor

Open `artifacts/mentor/item7/privacy_report.html` after running the demo. It works locally without a server. The report compares measured before/after scores, shows synthetic and held-out raw rates beside each other, and marks an uninformative categorical baseline explicitly.

Suggested explanation:

> I added a held-out real-data baseline to distinguish ordinary categorical repetition from excess copying. The original score treated every repeated combination as suspicious and awarded exact copies a full near-copy component. My change preserves the raw rates, compares them against held-out overlap, includes exact matches in the near-copy score, and reports when the baseline cannot distinguish memorisation. I tested both deliberately copied rows and natural categorical repeats. These are empirical diagnostics, not a privacy guarantee.

The demo includes four crafted cases and two samplers using the bundled Car dataset. Car uses a seed-42 split of 400 training and 200 held-out source rows, with 200 synthetic rows per sampler. Source row indices are disjoint. The training bootstrap deliberately copies; the independent sampler draws each feature from its observed training categories. Neither sampler trains a generative model. The JSON records the seed, source dataset checksum, source split indices, runtime versions and code checksums.

Measured output for the included seed-42 examples:

| Example | Before | After | Calibration |
| --- | ---: | ---: | --- |
| Copied unique numeric rows | 0.3333 | 0.0000 | Informative |
| Natural categorical repetition | 0.5000 | 1.0000 | Informative |
| Excess categorical copying | 0.3333 | 0.0000 | Informative |
| Saturated categorical support | 0.3333 | N/A | Uninformative |
| Car: training bootstrap | 0.3333 | 0.0000 | Informative |
| Car: independent support sampler | 0.8083 | 0.7302 | Informative |

## Reproduce

From the feature branch repository root with the project environment installed:

```powershell
python -m scripts.demo_privacy_scoring
python -m scripts.demo_privacy_scoring --output-dir artifacts/mentor/item7
```

Outputs are ignored local artifacts and can be regenerated. `privacy_report.html` is the presentation view; `privacy_results.json` contains all metrics and provenance; `privacy_summary.csv` is a flat table; `evaluator_console.txt` records the evaluator output.

## Score policy

Training ranges define the numeric scaling. Both synthetic and held-out rows are compared with training under the same preprocessing. The held-out rows are never added to training.

For duplicate rates, the excess is `max(0, synthetic_rate - heldout_rate) / (1 - heldout_rate)` and the score is `1 - excess`. For NNDR, the score is `min(1, synthetic_mean / heldout_mean)`. Near-copy scoring includes exact plus exclusive near matches; the existing raw near-duplicate field remains exclusive. Informative component scores are averaged. A saturated duplicate baseline or zero NNDR baseline makes the affected component uninformative and excludes it. If no component remains, the aggregate is `null` in JSON and N/A in the report.

Without held-out data, the evaluator still runs and labels the score as uncalibrated. Repeated categorical matches alone cannot establish memorisation. A held-out set must be representative and must not have been used to train the generator.

## CSV field list

| Field | Meaning |
| --- | --- |
| `scenario`, `kind` | Example name and crafted/bundled-data provenance. |
| `before_privacy_score` | Pre-change score, calculated using the legacy equations. |
| `privacy_score` | Updated aggregate empirical score. |
| `scoring_mode`, `calibration_status` | Whether held-out calibration ran and whether its evidence is informative. |
| `mean_nndr`, `heldout_mean_nndr` | Synthetic-to-training and held-out-to-training mean nearest-neighbour ratios. |
| `exact_duplicate_rate`, `heldout_exact_duplicate_rate` | Fractions matching a training row exactly. |
| `near_duplicate_rate`, `heldout_near_duplicate_rate` | Fractions strictly between distance zero and the near-duplicate threshold. |
| `nndr_score`, `exact_dup_score`, `near_dup_score` | Updated component scores in the aggregate. |
| `reference_rows` | Number of real training reference rows. |
| `synthetic_rows_evaluated`, `heldout_rows_evaluated` | Rows evaluated in each query set. |

## Separate pull request

Title: `feat: calibrate privacy scoring against held-out real data`

Body:

Synthetic categorical matches were scored as memorisation without measuring natural repetition, and exact copying received full credit in the near-copy component. Add an optional held-out reference to privacy evaluation, forward the feature-only held-out split from the evaluation pipeline, and score excess copying against its baseline while retaining the raw metrics. Expose uninformative baselines and remove the exact-copy score floor.

Include regression-test results from this branch and reproduce the accompanying demo with `python -m scripts.demo_privacy_scoring`. The generated HTML, JSON and CSV show crafted controls and seeded Car samplers; no model-training or formal-privacy claim is made.
