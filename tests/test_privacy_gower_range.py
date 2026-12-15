"""Regression tests for D2: bounded Gower contributions and valid distances."""

import numpy as np
import pandas as pd
import pytest

from katabatic.evaluate.privacy.evaluation import PrivacyEvaluation


def _distance(real, synth, categorical_cols=None):
    ev = PrivacyEvaluation(real, synth, categorical_cols=categorical_cols or [])
    r, s, mask = ev._normalise()
    return ev, ev._gower_matrix(s, r, mask)


def test_out_of_range_values_stay_bounded_without_creating_duplicates():
    real = pd.DataFrame({"value": [0.0, 10.0]})
    synth = pd.DataFrame({"value": [-100.0, 0.0, 5.0, 10.0, 100.0]})
    ev, dist = _distance(real, synth)
    np.testing.assert_allclose(dist, [[1, 1], [0, 1], [0.5, 0.5], [1, 0], [1, 1]])
    assert ev.evaluate()["exact_duplicate_rate"] == 0.4


def test_contributions_are_capped_before_averaging_mixed_columns():
    real = pd.DataFrame({"value": [0.0, 10.0], "kind": ["a", "b"]})
    synth = pd.DataFrame({"value": [100.0], "kind": ["a"]})
    _, dist = _distance(real, synth, ["kind"])
    np.testing.assert_allclose(dist, [[0.5, 1.0]])


def test_constant_training_column_distinguishes_changed_synthetic_values():
    real = pd.DataFrame({"value": [5.0, 5.0]})
    synth = pd.DataFrame({"value": [5.0, 6.0, -100.0]})
    ev, dist = _distance(real, synth)
    np.testing.assert_allclose(dist, [[0, 0], [1, 1], [1, 1]])
    assert ev.evaluate()["exact_duplicate_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_in_range_numeric_and_categorical_distances_are_unchanged():
    real = pd.DataFrame({"value": [0.0, 10.0], "kind": ["a", "b"]})
    synth = pd.DataFrame({"value": [2.0, 10.0], "kind": ["a", "b"]})
    _, dist = _distance(real, synth, ["kind"])
    np.testing.assert_allclose(dist, [[0.1, 0.9], [1.0, 0.0]])


def test_extreme_finite_differences_are_bounded_even_when_subtraction_overflows():
    dist = PrivacyEvaluation._gower_matrix(
        np.array([[1e308]]), np.array([[-1e308], [1e308]]), [False]
    )
    np.testing.assert_array_equal(dist, [[1, 0]])


def test_batch_size_does_not_change_distances():
    rng = np.random.default_rng(42)
    a = rng.uniform(-100, 100, (17, 4))
    b = rng.uniform(-100, 100, (13, 4))
    a[:, 2:] = rng.integers(0, 3, (17, 2))
    b[:, 2:] = rng.integers(0, 3, (13, 2))
    d1 = PrivacyEvaluation._gower_matrix(a, b, [False, False, True, True], 1)
    d2 = PrivacyEvaluation._gower_matrix(a, b, [False, False, True, True], 500)
    np.testing.assert_array_equal(d1, d2)
    assert np.isfinite(d1).all() and ((d1 >= 0) & (d1 <= 1)).all()


@pytest.mark.parametrize(
    "side,value",
    [
        (side, value)
        for side in ["real", "synthetic"]
        for value in [np.nan, np.inf, -np.inf]
    ]
    + [("synthetic", "invalid")],
)
def test_invalid_continuous_data_fails_clearly(value, side):
    real = pd.DataFrame({"value": [0.0, 10.0]})
    synth = pd.DataFrame({"value": [2.0]})
    changed = real if side == "real" else synth
    if isinstance(value, str):
        changed["value"] = changed["value"].astype(object)
    changed.loc[0, "value"] = value
    ev = PrivacyEvaluation(real, synth, continuous_cols=["value"])
    with pytest.raises(ValueError, match="finite numeric values"):
        ev.evaluate()


@pytest.mark.parametrize(
    "a,b,mask,batch,error",
    [
        (np.zeros((2, 0)), np.zeros((3, 0)), [], 2, "shared column"),
        (np.zeros((0, 1)), np.zeros((3, 1)), [False], 2, "non-empty"),
        (np.zeros((2, 1)), np.zeros((0, 1)), [False], 2, "non-empty"),
        (np.zeros(2), np.zeros((3, 1)), [False], 2, "2D"),
        (np.zeros((2, 2)), np.zeros((3, 1)), [False], 2, "column count"),
        (np.zeros((2, 1)), np.zeros((3, 1)), [], 2, "cat_mask"),
        (np.zeros((2, 1)), np.zeros((3, 1)), [False], 0, "positive integer"),
        (np.zeros((2, 1)), np.zeros((3, 1)), [False], 1.5, "positive integer"),
        (np.array([[np.nan]]), np.zeros((3, 1)), [False], 2, "finite"),
        (np.zeros((2, 1)), np.array([[np.inf]]), [False], 2, "finite"),
    ],
)
def test_invalid_distance_inputs_fail_clearly(a, b, mask, batch, error):
    with pytest.raises(ValueError, match=error):
        PrivacyEvaluation._gower_matrix(a, b, mask, batch)
