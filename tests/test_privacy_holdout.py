"""Held-out calibration, categorical repetition and pipeline regressions."""

import json

import numpy as np
import pandas as pd
import pytest

from katabatic.evaluate.privacy import PrivacyEvaluation
from katabatic.evaluate.report.composite import EvaluationReport
from katabatic.pipeline.evaluation_pipeline import SyntheticEvaluationPipeline


def test_unique_training_copies_have_zero_calibrated_score():
    train = pd.DataFrame({"x": [0.0, 10.0, 20.0, 30.0]})
    holdout = pd.DataFrame({"x": [5.0, 15.0, 25.0]})
    result = PrivacyEvaluation(train, train.copy(), test_data=holdout).evaluate()
    assert result["scoring_mode"] == "heldout_calibrated"
    assert result["calibration_status"] == "informative"
    assert result["heldout_mean_nndr"] == 1.0
    assert result["privacy_score"] == 0.0
    assert result["exact_duplicate_rate"] == 1.0
    assert result["near_duplicate_rate"] == 0.0
    assert result["near_dup_score"] == 0.0


def test_natural_repeated_categories_match_holdout_without_erasing_overlap(capsys):
    train = pd.DataFrame({"cat": ["b", "b", "c", "c"]})
    # Unseen categories sort before / after training categories. Independently
    # fitted encoders must use their corresponding training reference.
    synth = pd.DataFrame({"cat": ["b", "c", "b", "z"]})
    holdout = pd.DataFrame({"cat": ["b", "c", "c", "a"]})
    result = PrivacyEvaluation(train, synth, test_data=holdout).evaluate()
    assert result["exact_duplicate_rate"] == 0.75
    assert result["heldout_exact_duplicate_rate"] == 0.75
    assert result["mean_nndr"] == result["heldout_mean_nndr"] == 0.25
    assert result["privacy_score"] == 1.0
    assert "possible memorisation" not in capsys.readouterr().out


def test_excess_categorical_overlap_is_penalised():
    train = pd.DataFrame({"cat": ["b", "b", "c", "c"]})
    holdout = pd.DataFrame({"cat": ["b", "c", "c", "a"]})
    copied = PrivacyEvaluation(train, train.copy(), test_data=holdout).evaluate()
    assert copied["exact_duplicate_rate"] == 1.0
    assert copied["heldout_exact_duplicate_rate"] == 0.75
    assert copied["privacy_score"] == 0.0


def test_saturated_baseline_returns_no_score_and_is_excluded_from_report(tmp_path):
    train = pd.DataFrame({"cat": ["a", "a", "b", "b"]})
    result = PrivacyEvaluation(train, train.copy(), test_data=train.copy()).evaluate()
    assert result["privacy_score"] is None
    assert result["calibration_status"] == "uninformative"
    assert len(result["uninformative_components"]) == 3
    report = EvaluationReport({"privacy": result, "fidelity": {"fidelity_score": 0.7}})
    assert report.dimension_scores == {"fidelity": 0.7}
    assert report.composite_score == 0.7
    report.save(str(tmp_path))
    saved = json.loads((tmp_path / "evaluation_report.json").read_text())
    assert saved["full_results"]["privacy"]["privacy_score"] is None
    assert "privacy" in saved["skipped_dimensions"]
    only_privacy = EvaluationReport({"privacy": result})
    assert np.isnan(only_privacy.composite_score)
    only_privacy.print_summary()


def test_saturated_near_copy_baseline_excludes_only_uninformative_component():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    # One heldout row matches exactly and one is near a training row.
    # Partial calibration: exact baseline <1, near-or-exact baseline=1.
    holdout = pd.DataFrame({"x": [0.0, 0.001]})
    result = PrivacyEvaluation(train, train.copy(), test_data=holdout).evaluate()
    assert result["calibration_status"] == "partially_informative"
    assert result["near_dup_score"] is None
    assert result["exact_dup_score"] == 0.0
    assert result["privacy_score"] == 0.0


def test_holdout_extremes_do_not_change_synthetic_scaling_or_raw_metrics():
    train = pd.DataFrame({"x": [0.0, 10.0, 20.0]})
    synth = pd.DataFrame({"x": [5.0, 10.0, 10.05]})
    near = PrivacyEvaluation(train, synth, test_data=pd.DataFrame({"x": [1.0]}))
    far = PrivacyEvaluation(train, synth, test_data=pd.DataFrame({"x": [1e6]}))
    a, b = near.evaluate(), far.evaluate()
    for key in ["mean_nndr", "exact_duplicate_rate", "near_duplicate_rate"]:
        assert a[key] == b[key]
    np.testing.assert_array_equal(near._normalise()[1], far._normalise()[1])


def test_sampling_is_reproducible_and_records_counts():
    train = pd.DataFrame({"x": np.arange(60, dtype=float)})
    synth = pd.DataFrame({"x": np.arange(150, dtype=float) / 3})
    holdout = pd.DataFrame({"x": np.arange(100, dtype=float) / 2 + 0.1})
    evaluator = PrivacyEvaluation(train, synth, test_data=holdout, sample_size=17)
    a, b = evaluator.evaluate(), evaluator.evaluate()
    assert a == b
    assert a["reference_rows"] == 60
    assert a["synthetic_rows_evaluated"] == a["heldout_rows_evaluated"] == 17


@pytest.mark.parametrize("holdout", [pd.DataFrame(), pd.DataFrame({"wrong": [1]})])
def test_bad_holdout_is_rejected(holdout):
    train = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="test_data"):
        PrivacyEvaluation(train, train.copy(), test_data=holdout).evaluate()


@pytest.mark.parametrize("value", [np.nan, np.inf, "invalid"])
def test_invalid_numeric_holdout_does_not_become_training_minimum(value):
    train = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="finite numeric"):
        PrivacyEvaluation(
            train, train.copy(), test_data=pd.DataFrame({"x": [value]})
        ).evaluate()


def test_missing_category_does_not_collide_with_literal_nan_string():
    train = pd.DataFrame({"cat": [None, "b", "b"]})
    synth = pd.DataFrame({"cat": ["nan", None]})
    result = PrivacyEvaluation(train, synth).evaluate()
    assert result["exact_duplicate_rate"] == 0.5


def test_numeric_pandas_categories_match_float_values_in_holdout_and_synthetic():
    train = pd.DataFrame({"cat": pd.Categorical([10, 10, 13, 14])})
    synth = pd.DataFrame({"cat": [13.0, 14.0, 15.0]})
    holdout = pd.DataFrame({"cat": [13.0, 16.0, 17.0]})
    result = PrivacyEvaluation(train, synth, test_data=holdout).evaluate()
    assert result["exact_duplicate_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["heldout_exact_duplicate_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert result["exact_dup_score"] == 0.5


def test_privacy_pipeline_passes_holdout_features_and_saves_score(tmp_path):
    train = pd.DataFrame({"x": [0.0, 10.0, 20.0], "label": [0, 0, 0]})
    holdout = pd.DataFrame({"x": [5.0, 15.0], "label": [1, 1]})
    pipeline = SyntheticEvaluationPipeline(
        dimensions=["privacy"], continuous_cols=["x"], categorical_cols=[]
    )
    # Equal features but conflicting target values must not affect privacy.
    synth = holdout.copy().assign(label=9)
    report = pipeline.run(
        train, synth, target_col="label", test_data=holdout, output_dir=str(tmp_path)
    )
    assert report.errors == {}
    result = report.dimension_results["privacy"]
    assert result["scoring_mode"] == "heldout_calibrated"
    assert result["privacy_score"] == 1.0
    assert result["heldout_rows_evaluated"] == 2
    assert (tmp_path / "evaluation_report.json").exists()


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1, np.nan, np.inf])
def test_invalid_threshold_fails(threshold):
    train = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="near_dup_threshold"):
        PrivacyEvaluation(train, train, near_dup_threshold=threshold)


@pytest.mark.parametrize("sample_size", [-1, 1.5, True])
def test_invalid_sample_size_fails(sample_size):
    train = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="sample_size"):
        PrivacyEvaluation(train, train, sample_size=sample_size)
