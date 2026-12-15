# D2 — Gower range check (Siddhardha)

This is a separate feature branch, `siddhardha/d2-gower-range-check`, based on
`development`. It implements screenshot item D2. Task 7, held-out privacy
comparison and repeated categorical combinations, is a separate deliverable.

## Problem and change

Privacy evaluation scales continuous columns using the real training minimum
and maximum. Synthetic values can exceed that range. For training values 0 and
10, synthetic 100 becomes 10 after scaling. The old distances were 10 and 9,
despite the documented range being 0 to 1.

Each numeric contribution is now `min(abs(x-y) / training_range, 1)`, then all
numeric and categorical contributions are averaged. The coordinates themselves
are not clipped: clipping 100 to 10 would invent an exact duplicate. The cap
also applies before averaging, so an outlier cannot overwhelm other features.

For constant training columns, equality contributes 0 and any changed value
contributes 1. Missing, infinite or unparseable continuous values are rejected
clearly. The distance routine checks array shapes, nonempty inputs, shared
columns, finite values, categorical-mask length and a positive batch size.
Invalid evaluations are therefore visible to the existing pipeline error
handling instead of returning misleading NaN distances or duplicate rates.

This changes distances and potentially privacy scores for previously unbounded
outliers and constant-column mismatches. It does not change the privacy score
formula, weights, split protocol or model training. A bounded empirical
distance is not a formal privacy guarantee. Very distant values saturate at 1,
which deliberately removes information about how far beyond the range they lie.

## Mentor demonstration

From this branch's repository root:

```powershell
python -m scripts.demo_gower_range --output-dir artifacts/mentor/d2
python -m pytest tests/test_privacy_evaluation.py tests/test_privacy_gower_range.py -q
```

Open `artifacts/mentor/d2/gower_range_demo.html` in a browser. It is self-contained
and works offline. The JSON and CSV links refer to files beside it.

Expected measured outputs:

| Crafted scenario | Previous maximum | Updated minimum | Updated maximum |
| --- | ---: | ---: | ---: |
| In-range numeric | 1 | 0 | 1 |
| Above training maximum | 10 | 1 | 1 |
| Below training minimum | 11 | 1 | 1 |
| Mixed numeric and category | 5 | 0.5 | 1 |
| Constant column: same and different | 0 | 0 | 1 |

All five range checks pass. The constant scenario also demonstrates a correctness
fix: the old normaliser collapsed 5, 6 and -100 to the same coordinate when the
real data contained only 5; the updated code preserves only the true match.
These are crafted correctness fixtures, not outputs from trained generators.

Suggested one-minute explanation:

> I worked on D2, the Gower range guarantee. I reproduced a distance of 11 where
> the documented maximum was 1. I capped each numeric contribution before
> averaging, while retaining original coordinates so outliers do not become
> false copies. I also fixed constant-column comparisons and added explicit
> validation for invalid inputs. These before-and-after outputs are generated
> by a reproducible script and backed by regression tests.

## Output fields

`gower_range_results.json` contains task, data source, UTC computation time,
overall check status and the scenario list. Each scenario includes input rows,
the measured legacy and bounded matrices, minimum/maximum distances, range
check status and the evaluator's privacy metrics.

`gower_range_pairs.csv` contains:

| Field | Meaning |
| --- | --- |
| `scenario` | Crafted scenario name |
| `synthetic_row` | Zero-based row index in the synthetic fixture |
| `real_row` | Zero-based row index in the training fixture |
| `legacy_distance` | Distance measured using the previous algorithm |
| `bounded_distance` | Distance measured using the updated algorithm |
| `within_bounds` | Whether the updated distance is in [0, 1] |

## Pull request text

Title: `fix: keep privacy Gower distances within zero and one (D2)`

Synthetic numeric values outside the training range produced Gower distances
above 1. Cap each numeric contribution before averaging, preserve coordinates
to avoid false exact matches, and compare constant numeric columns by equality.
Reject invalid distance inputs with clear errors.

Includes focused regression tests and a reproducible before/after demonstration
that exports offline HTML, JSON and CSV. Targets `development`; task 7 privacy
calibration is a separate PR.
