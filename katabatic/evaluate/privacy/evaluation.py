import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from katabatic.evaluate.base_evaluation import Evaluation
from katabatic.utils.column_types import get_column_types, is_numerical


class PrivacyEvaluation(Evaluation):
    """
    Privacy dimension: measures whether the synthetic data leaks information
    about real individuals through memorisation or near-copying.

    Metrics
    -------
    - Nearest Neighbour Distance Ratio (NNDR): for each synthetic row, finds
      the two closest real rows (d1 = nearest, d2 = second nearest) and
      computes ratio = d1 / d2. A ratio close to 1 means the synthetic row
      has similar distances to two training rows. A ratio close to 0 can
      indicate one unusually close training row. Zero/zero ties are retained
      as 0 in the raw metric and interpreted against the held-out baseline.
      Without a holdout, the component is the raw mean NNDR.

    - Exact Duplicate Rate: % of synthetic rows that are identical to at
      least one real row (after normalisation). Without a holdout, score = 1 - rate.

    - Near-Duplicate Rate: % of synthetic rows whose Gower distance to the
      nearest real row is positive and below `near_dup_threshold`. Its score
      includes exact plus near matches; the raw rates remain disjoint.

    With ``test_data``, compare held-out real rows to the same training
    reference. Duplicate scores penalise overlap in excess of that baseline;
    NNDR is divided by the held-out NNDR and capped at 1. Components whose
    baseline leaves no headroom are uninformative and excluded from the mean.
    If all components are uninformative, privacy_score is None. Without a
    holdout the scores are explicitly uncalibrated. These empirical signals
    do not establish a formal privacy guarantee.

    The raw near-duplicate rate excludes exact matches for compatibility;
    near_dup_score uses exact plus near matches, removing the old 1/3 score
    floor for exact copies without a holdout. Calibrated scores depend on
    baseline headroom; saturated overlap is explicitly uninformative.

    Distance computations use proper Gower distance:
      - Continuous columns: normalised absolute difference |xi - xj| / range
      - Categorical columns: 0 if same category, 1 if different (true Gower)

    Parameters
    ----------
    real_data : pd.DataFrame
    synthetic_data : pd.DataFrame
    near_dup_threshold : float
        Gower distance threshold for near-duplicate detection (default: 0.01).
    sample_size : int or None
        If set, limits NNDR computation to a random sample of synthetic rows
        to keep runtime manageable for large datasets (default: 2000).
    categorical_cols : list[str], optional
        Columns to treat as categorical for Gower distance. Auto-detected from
        dtypes if neither list is given; non-numeric columns are always categorical.
    continuous_cols : list[str], optional
        Columns to treat as continuous for Gower distance.
    test_data : pd.DataFrame, optional
        Independent held-out real rows, never used to fit the generator.
        Must contain the training features. Scaling uses training ranges only.
    """

    def __init__(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        near_dup_threshold: float = 0.01,
        sample_size: int = 2000,
        categorical_cols: list = None,
        continuous_cols: list = None,
        test_data: pd.DataFrame = None,
    ):
        super().__init__(real_data, synthetic_data)
        self.near_dup_threshold = near_dup_threshold
        self.sample_size = sample_size
        self.test_data = test_data
        if not np.isfinite(near_dup_threshold) or not 0 < near_dup_threshold <= 1:
            raise ValueError("near_dup_threshold must be in (0, 1].")
        if sample_size is not None and (
            isinstance(sample_size, bool)
            or not isinstance(sample_size, (int, np.integer))
            or sample_size < 0
        ):
            raise ValueError("sample_size must be a non-negative integer or None.")
        if categorical_cols is None and continuous_cols is None:
            categorical_cols, continuous_cols = get_column_types(
                self.real_data, exclude_last=False
            )
        self.categorical_cols = categorical_cols or []
        self.continuous_cols = continuous_cols or []

    def evaluate(self) -> dict:
        self._validate_frame(self.real_data, "real_data")
        if len(self.real_data) < 2:
            raise ValueError("NNDR requires at least 2 real rows.")
        real_norm, synth_norm, cat_mask = self._normalise()
        synth_eval = self._sample(synth_norm)
        raw = self._summarise_distances(synth_eval, real_norm, cat_mask)
        near_or_exact = raw["exact_duplicate_rate"] + raw["near_duplicate_rate"]
        scores = {
            "nndr_score": raw["mean_nndr"],
            "exact_dup_score": 1.0 - raw["exact_duplicate_rate"],
            "near_dup_score": 1.0 - near_or_exact,
        }
        results = dict(raw)
        results.update(
            scoring_mode="uncalibrated",
            calibration_status="not_available",
            reference_rows=len(real_norm),
            synthetic_rows_evaluated=len(synth_eval),
            heldout_rows_evaluated=0,
        )
        if self.test_data is not None:
            holdout_reference, holdout_norm, holdout_mask = self._normalise(
                self.test_data
            )
            holdout_eval = self._sample(holdout_norm)
            baseline = self._summarise_distances(
                holdout_eval, holdout_reference, holdout_mask
            )
            scores = {
                "nndr_score": (
                    min(1.0, raw["mean_nndr"] / baseline["mean_nndr"])
                    if baseline["mean_nndr"] > 0
                    else None
                ),
                "exact_dup_score": self._overlap_score(
                    raw["exact_duplicate_rate"], baseline["exact_duplicate_rate"]
                ),
                "near_dup_score": self._overlap_score(
                    near_or_exact,
                    baseline["exact_duplicate_rate"] + baseline["near_duplicate_rate"],
                ),
            }
            available = sum(value is not None for value in scores.values())
            results.update({f"heldout_{key}": value for key, value in baseline.items()})
            results.update(
                scoring_mode="heldout_calibrated",
                calibration_status=(
                    "informative"
                    if available == 3
                    else "partially_informative"
                    if available
                    else "uninformative"
                ),
                heldout_rows_evaluated=len(holdout_eval),
            )
        informative = [value for value in scores.values() if value is not None]
        results.update(scores)
        results["privacy_score"] = float(np.mean(informative)) if informative else None
        results["uninformative_components"] = [
            key for key, value in scores.items() if value is None
        ]
        results = {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in results.items()
        }
        self._print_summary(results)
        return results

    @staticmethod
    def _overlap_score(observed, baseline):
        if baseline >= 1.0:
            return None
        return float(
            np.clip(1.0 - max(0.0, observed - baseline) / (1.0 - baseline), 0.0, 1.0)
        )

    def _sample(self, values):
        if self.sample_size and len(values) > self.sample_size:
            idx = np.random.default_rng(42).choice(
                len(values), self.sample_size, replace=False
            )
            return values[idx]
        return values

    def _summarise_distances(self, query, reference, cat_mask):
        # Retain summaries, not the full query x training matrix. All metrics
        # use exactly the same sampled rows, including the holdout baseline.
        totals = np.zeros(3, dtype=float)
        for start in range(0, len(query), 64):
            batch = query[start : start + 64]
            dist = self._gower_matrix(batch, reference, cat_mask, batch_size=64)
            totals += len(batch) * np.array(
                [
                    self._compute_nndr(dist),
                    self._compute_exact_duplicates(dist, batch),
                    self._compute_near_duplicates(dist, batch),
                ]
            )
        return dict(
            zip(
                ["mean_nndr", "exact_duplicate_rate", "near_duplicate_rate"],
                (totals / len(query)).tolist(),
                strict=True,
            )
        )

    @staticmethod
    def _validate_frame(data, name):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        if data.empty:
            raise ValueError(f"{name} must contain rows and feature columns.")
        if not data.columns.is_unique:
            raise ValueError(f"{name} has duplicate column names.")

    def _normalise(self, query=None):
        """
        Return normalised arrays and a categorical mask for Gower distance.

        Continuous columns: scaled using the real data range. Synthetic values
        may lie outside [0, 1]; the distance contribution is capped, not the data.
        Categorical columns: label-encoded to integer codes (used for == comparison).

        Returns
        -------
        real_out : np.ndarray
        synth_out : np.ndarray
        cat_mask : np.ndarray of bool
            True for categorical columns, False for continuous.
        """
        real = self.real_data.copy()
        source = self.synthetic_data if query is None else query
        name = "synthetic_data" if query is None else "test_data"
        self._validate_frame(real, "real_data")
        self._validate_frame(source, name)
        missing = [col for col in real.columns if col not in source.columns]
        if missing:
            raise ValueError(f"{name} is missing training columns: {missing}")
        synth = source.copy()

        shared_cols = [c for c in real.columns if c in synth.columns]
        real = real[shared_cols]
        synth = synth[shared_cols]

        real_out = np.zeros((len(real), len(shared_cols)), dtype=float)
        synth_out = np.zeros((len(synth), len(shared_cols)), dtype=float)
        cat_mask = np.zeros(len(shared_cols), dtype=bool)

        for i, col in enumerate(shared_cols):
            # A non-numeric column can't be min-max scaled, so compare it as a category.
            if col in self.categorical_cols or not is_numerical(real[col]):
                # Encode to integer codes for equality comparison in Gower
                cat_mask[i] = True
                le = LabelEncoder()
                real_keys, synth_keys = self._category_keys(real[col], synth[col])
                le.fit(pd.concat([real_keys, synth_keys]))
                real_out[:, i] = le.transform(real_keys).astype(float)
                synth_out[:, i] = le.transform(synth_keys).astype(float)
            else:
                # Continuous: min-max scale to [0, 1] using real data range
                real_num = pd.to_numeric(real[col], errors="coerce")
                synth_num = pd.to_numeric(synth[col], errors="coerce")
                if not (
                    np.isfinite(real_num.to_numpy(dtype=float)).all()
                    and np.isfinite(synth_num.to_numpy(dtype=float)).all()
                ):
                    raise ValueError(
                        f"Continuous column {col!r} must contain finite numeric values."
                    )
                col_min = float(real_num.min())
                col_max = float(real_num.max())
                col_range = col_max - col_min
                if not np.isfinite(col_range):
                    raise ValueError(
                        f"Continuous column {col!r} has an unsupported range."
                    )
                if col_range > 0:
                    real_out[:, i] = (
                        real_num.fillna(col_min).values - col_min
                    ) / col_range
                    synth_out[:, i] = (
                        synth_num.fillna(col_min).values - col_min
                    ) / col_range
                else:
                    # With no training range, use equality: differing synthetic
                    # values must not silently become exact copies of the constant.
                    synth_out[:, i] = (synth_num.to_numpy() != col_min).astype(float)

        return real_out, synth_out, cat_mask

    @staticmethod
    def _category_keys(real_col: pd.Series, synth_col: pd.Series):
        """String keys for comparing two columns as categories.

        Numeric columns compare by value, so a real 13 and a synthetic 13.0 are
        the same category.
        """

        def numeric_values(series):
            dtype = series.dtype
            if isinstance(dtype, pd.CategoricalDtype):
                dtype = series.cat.categories.dtype
            return pd.api.types.is_numeric_dtype(
                dtype
            ) and not pd.api.types.is_bool_dtype(dtype)

        numeric = numeric_values(real_col) and numeric_values(synth_col)

        def keys(series):
            values = series.astype(float) if numeric else series
            # Distinguish missing categories from literal strings such as 'nan'.
            return ("value:" + values.astype(str)).where(series.notna(), "missing:")

        return keys(real_col), keys(synth_col)

    @staticmethod
    def _gower_matrix(A, B, cat_mask, batch_size=500):
        """
        Compute pairwise Gower distance matrix between rows of A (n x d)
        and rows of B (m x d).

        Gower distance per column:
          - Categorical: 0 if A[i,j] == B[k,j], else 1
          - Continuous: min(|A[i,j] - B[k,j]|, 1), using training-range scaling

        Final distance = mean over all columns → value in [0, 1].

        Computed in batches to avoid memory issues on large datasets.
        """
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        cat_mask = np.asarray(cat_mask, dtype=bool)
        if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
            raise ValueError(
                "Gower inputs must be 2D arrays with the same column count."
            )
        n, d = A.shape
        m = B.shape[0]
        if d == 0:
            raise ValueError("Gower distance requires at least one shared column.")
        if n == 0 or m == 0:
            raise ValueError("Gower distance requires non-empty input rows.")
        if cat_mask.shape != (d,):
            raise ValueError("cat_mask must contain one entry per column.")
        if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if not np.isfinite(A).all() or not np.isfinite(B).all():
            raise ValueError("Gower inputs must contain finite values.")
        dist = np.zeros((n, m), dtype=np.float32)
        cont_mask = ~cat_mask

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            A_batch = A[start:end]  # (batch, d)

            batch_dist = np.zeros((end - start, m), dtype=np.float32)

            if np.any(cont_mask):
                # Continuous: absolute difference, shape (batch, m, n_cont)
                # Cap each contribution, preserving positive distances outside
                # the training range. Clipping coordinates would create copies.
                with np.errstate(over="ignore"):
                    cont_diff = np.abs(
                        A_batch[:, np.newaxis, :][:, :, cont_mask]
                        - B[np.newaxis, :, :][:, :, cont_mask]
                    )
                np.minimum(cont_diff, 1.0, out=cont_diff)
                batch_dist += cont_diff.sum(axis=2)

            if np.any(cat_mask):
                # Categorical: 0 same, 1 different, shape (batch, m, n_cat)
                cat_diff = (
                    A_batch[:, np.newaxis, :][:, :, cat_mask]
                    != B[np.newaxis, :, :][:, :, cat_mask]
                ).astype(np.float32)
                batch_dist += cat_diff.sum(axis=2)

            dist[start:end] = np.clip(batch_dist / d, 0.0, 1.0)

        return dist

    def _compute_nndr(self, dist: np.ndarray) -> float:
        """
        For each synthetic row find the 2 nearest real rows using Gower distance.
        NNDR = d1 / d2. Mean across all synthetic rows.
        Sampling and matrix computation are handled by the caller.
        """
        if dist.shape[1] < 2:
            raise ValueError(
                f"NNDR requires at least 2 real rows to compute a nearest-neighbour ratio, "
                f"but real_data only has {dist.shape[1]} row(s). "
                "Ensure the training split contains sufficient data."
            )
        partitioned = np.partition(dist, kth=1, axis=1)
        d1 = partitioned[:, 0]
        d2 = partitioned[:, 1]

        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(d2 > 0, d1 / d2, 0.0)

        return float(np.mean(ratios))

    def _compute_exact_duplicates(
        self, dist: np.ndarray, synth_norm: np.ndarray
    ) -> float:
        """
        % of synthetic rows with Gower distance == 0 to any real row.
        """
        exact = np.sum(dist.min(axis=1) == 0.0)
        return float(exact) / len(synth_norm)

    def _compute_near_duplicates(
        self, dist: np.ndarray, synth_norm: np.ndarray
    ) -> float:
        """
        % of synthetic rows whose nearest real neighbour Gower distance is in
        (0, near_dup_threshold). Exact duplicates (distance == 0) are excluded
        so they are not double-counted with the exact duplicate metric.
        """
        min_dists = dist.min(axis=1)
        near = np.sum((min_dists > 0) & (min_dists < self.near_dup_threshold))
        return float(near) / len(synth_norm)

    def _print_summary(self, results):
        print("\n=== Privacy Evaluation ===")
        score = results["privacy_score"]
        print(
            f"Overall privacy score: {score:.4f}"
            if score is not None
            else "Overall privacy score: unavailable (uninformative held-out baseline)"
        )
        print(
            f"Scoring mode: {results['scoring_mode']} ({results['calibration_status']})"
        )
        print(f"NNDR (mean ratio d1/d2): {results['mean_nndr']:.4f}")
        print(f"Exact duplicate rate: {results['exact_duplicate_rate']:.2%}")
        print(
            f"Near-duplicate rate (excluding exact): {results['near_duplicate_rate']:.2%}"
        )
        if self.test_data is not None:
            print(
                f"Held-out exact duplicate baseline: {results['heldout_exact_duplicate_rate']:.2%}"
            )
            if (
                results["exact_dup_score"] is not None
                and results["exact_dup_score"] < 0.99
            ):
                print("  [WARNING] Excess training overlap: possible memorisation.")
        elif results["exact_duplicate_rate"] > 0.01:
            print(
                "  [WARNING] Exact duplicates: possible memorisation; no held-out baseline."
            )
        print("Empirical overlap assessment; no formal privacy guarantee.")
