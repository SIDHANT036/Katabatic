"""Tests for the run comparison tool (benchmarks/compare_results.py)."""

import json

import pytest

from benchmarks.compare_results import (
    COMPOSITE,
    STATUS_CHANGED,
    STATUS_NO_A,
    STATUS_NO_B,
    STATUS_SAME,
    compare_all,
    compare_reports,
    find_runs,
    main,
    metric_names,
    weights_differ,
)

SCORES = {
    "fidelity": 0.80,
    "utility": 0.70,
    "diversity": 0.60,
    "privacy": 0.90,
    "consistency": 0.50,
    "stability": 0.95,
}
WEIGHTS = {
    "fidelity": 0.25,
    "utility": 0.35,
    "diversity": 0.10,
    "privacy": 0.15,
    "consistency": 0.10,
    "stability": 0.05,
}


def make_report(scores=None, composite=0.75, errors=None, weights=None):
    """Build a small evaluation report in the same shape the pipeline saves."""
    return {
        "composite_score": composite,
        "dimension_scores": dict(SCORES if scores is None else scores),
        "weights_used": dict(WEIGHTS if weights is None else weights),
        "errors": errors or {},
        "full_results": {},
    }


def write_results(folder, runs):
    """Write {(dataset, model): report} into a results folder and return it."""
    folder.mkdir(parents=True, exist_ok=True)

    for (dataset, model), report in runs.items():
        run_dir = folder / dataset / model
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / f"{model}_{dataset}_evaluation_report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )

    return folder


def two_folders(tmp_path, runs_a, runs_b):
    """Write two results folders and return their paths."""
    return (
        write_results(tmp_path / "a", runs_a),
        write_results(tmp_path / "b", runs_b),
    )


def rows_by_metric(rows):
    """Index the rows of one comparison by metric name."""
    return {row["metric"]: row for row in rows}


# Comparing two reports


def test_identical_reports_have_no_changes():
    rows = compare_reports(make_report(), make_report())
    assert {row["status"] for row in rows} == {STATUS_SAME}


def test_all_six_dimensions_and_the_composite_are_compared():
    rows = compare_reports(make_report(), make_report())
    assert [row["metric"] for row in rows] == [*SCORES, COMPOSITE]


def test_changed_metric_gets_the_difference_b_minus_a():
    report_b = make_report(scores={**SCORES, "utility": 0.80})
    row = rows_by_metric(compare_reports(make_report(), report_b))["utility"]
    assert row["status"] == STATUS_CHANGED
    assert row["a"] == 0.70
    assert row["b"] == 0.80
    assert row["delta"] == 0.1


def test_lower_score_in_b_gives_a_negative_delta():
    report_b = make_report(scores={**SCORES, "privacy": 0.60})
    row = rows_by_metric(compare_reports(make_report(), report_b))["privacy"]
    assert row["delta"] == -0.3


def test_only_the_changed_metric_is_marked_changed():
    report_b = make_report(scores={**SCORES, "utility": 0.80})
    rows = compare_reports(make_report(), report_b)
    changed = [row["metric"] for row in rows if row["status"] == STATUS_CHANGED]
    assert changed == ["utility"]


def test_difference_within_the_tolerance_counts_as_same():
    report_b = make_report(scores={**SCORES, "utility": 0.705})
    row = rows_by_metric(compare_reports(make_report(), report_b))["utility"]
    assert row["status"] == STATUS_SAME


def test_difference_equal_to_the_tolerance_counts_as_same():
    report_b = make_report(scores={**SCORES, "utility": 0.71})
    row = rows_by_metric(compare_reports(make_report(), report_b))["utility"]
    assert row["status"] == STATUS_SAME


def test_custom_tolerance_changes_what_counts_as_a_difference():
    report_b = make_report(scores={**SCORES, "utility": 0.73})
    strict = rows_by_metric(compare_reports(make_report(), report_b, tolerance=0.01))
    loose = rows_by_metric(compare_reports(make_report(), report_b, tolerance=0.05))
    assert strict["utility"]["status"] == STATUS_CHANGED
    assert loose["utility"]["status"] == STATUS_SAME


def test_composite_is_compared_too():
    row = rows_by_metric(
        compare_reports(make_report(composite=0.70), make_report(composite=0.80))
    )[COMPOSITE]
    assert row["status"] == STATUS_CHANGED
    assert row["delta"] == 0.1


# Failed or missing dimensions


def test_dimension_that_failed_in_b_is_reported_not_subtracted():
    scores = {k: v for k, v in SCORES.items() if k != "stability"}
    report_b = make_report(scores=scores, errors={"stability": "ran out of memory"})
    row = rows_by_metric(compare_reports(make_report(), report_b))["stability"]
    assert row["status"] == STATUS_NO_B
    assert row["delta"] is None
    assert row["note"] == "failed in B"


def test_dimension_that_failed_in_a_is_reported_not_subtracted():
    scores = {k: v for k, v in SCORES.items() if k != "stability"}
    report_a = make_report(scores=scores, errors={"stability": "ran out of memory"})
    row = rows_by_metric(compare_reports(report_a, make_report()))["stability"]
    assert row["status"] == STATUS_NO_A
    assert row["note"] == "failed in A"


def test_dimension_missing_without_an_error_says_not_in_the_report():
    scores = {k: v for k, v in SCORES.items() if k != "diversity"}
    row = rows_by_metric(compare_reports(make_report(), make_report(scores=scores)))[
        "diversity"
    ]
    assert row["status"] == STATUS_NO_B
    assert row["note"] == "not in B"


def test_dimension_missing_from_both_reports_is_left_out():
    scores = {k: v for k, v in SCORES.items() if k != "diversity"}
    rows = compare_reports(make_report(scores=scores), make_report(scores=scores))
    assert "diversity" not in [row["metric"] for row in rows]


def test_nan_composite_counts_as_no_score():
    row = rows_by_metric(
        compare_reports(make_report(), make_report(composite=float("nan")))
    )[COMPOSITE]
    assert row["status"] == STATUS_NO_B
    assert row["delta"] is None


def test_scores_that_are_not_numbers_are_treated_as_missing():
    report_b = make_report(scores={**SCORES, "utility": "failed"})
    row = rows_by_metric(compare_reports(make_report(), report_b))["utility"]
    assert row["status"] == STATUS_NO_B


def test_empty_reports_have_nothing_to_compare():
    assert compare_reports({}, {}) == []


def test_metric_names_put_the_composite_last():
    names = metric_names({"utility": 0.5, COMPOSITE: 0.5}, {"fidelity": 0.5})
    assert names == ["fidelity", "utility", COMPOSITE]


# Weights


def test_different_weights_are_detected():
    other = {**WEIGHTS, "utility": 0.5, "fidelity": 0.1}
    assert weights_differ(make_report(), make_report(weights=other))


def test_same_weights_are_not_flagged():
    assert not weights_differ(make_report(), make_report())


def test_reports_without_weights_are_not_flagged():
    assert not weights_differ({}, make_report())


# Whole result sets


def test_identical_result_sets_have_no_differences(tmp_path):
    runs = {("adult", "ctgan"): make_report(), ("car", "kde"): make_report()}
    a, b = two_folders(tmp_path, runs, runs)
    summary = compare_all(a, b)
    assert summary["runs_compared"] == 2
    assert summary["runs_changed"] == 0
    assert summary["only_a"] == []
    assert summary["only_b"] == []


def test_changed_run_is_counted_and_listed(tmp_path):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report(), ("car", "kde"): make_report()},
        {
            ("adult", "ctgan"): make_report(scores={**SCORES, "utility": 0.9}),
            ("car", "kde"): make_report(),
        },
    )
    summary = compare_all(a, b)
    assert summary["runs_compared"] == 2
    assert summary["runs_changed"] == 1

    changed = [r for r in summary["rows"] if r["status"] == STATUS_CHANGED]
    assert [(r["dataset"], r["model"], r["metric"]) for r in changed] == [
        ("adult", "ctgan", "utility")
    ]


def test_run_only_in_a_is_listed(tmp_path):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report(), ("car", "kde"): make_report()},
        {("adult", "ctgan"): make_report()},
    )
    summary = compare_all(a, b)
    assert summary["only_a"] == [("car", "kde")]
    assert summary["only_b"] == []
    assert summary["runs_compared"] == 1


def test_run_only_in_b_is_listed(tmp_path):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report(), ("car", "kde"): make_report()},
    )
    summary = compare_all(a, b)
    assert summary["only_a"] == []
    assert summary["only_b"] == [("car", "kde")]


def test_unreadable_report_is_skipped_not_listed_as_only_in_one_folder(tmp_path):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report()},
    )
    (b / "adult" / "ctgan" / "ctgan_adult_evaluation_report.json").write_text(
        "not json", encoding="utf-8"
    )
    summary = compare_all(a, b)
    assert summary["runs_compared"] == 0
    assert summary["only_a"] == []
    assert summary["skipped"] == [
        {"dataset": "adult", "model": "ctgan", "reason": "no readable report in B"}
    ]


def test_run_folder_without_a_report_is_skipped(tmp_path):
    a, b = two_folders(tmp_path, {("adult", "ctgan"): make_report()}, {})
    (b / "adult" / "ctgan").mkdir(parents=True)
    summary = compare_all(a, b)
    assert summary["skipped"][0]["reason"] == "no readable report in B"
    assert summary["only_a"] == []


def test_different_weights_add_a_note_for_that_run(tmp_path):
    other = {**WEIGHTS, "utility": 0.5, "fidelity": 0.1}
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report(weights=other)},
    )
    notes = compare_all(a, b)["notes"]
    assert [(n["dataset"], n["model"]) for n in notes] == [("adult", "ctgan")]


def test_empty_result_folders_compare_cleanly(tmp_path):
    a, b = two_folders(tmp_path, {}, {})
    summary = compare_all(a, b)
    assert summary["runs_compared"] == 0
    assert summary["rows"] == []


def test_find_runs_lists_dataset_and_model_folders(tmp_path):
    (tmp_path / "adult" / "ctgan").mkdir(parents=True)
    (tmp_path / "car" / "kde").mkdir(parents=True)
    assert find_runs(tmp_path) == [("adult", "ctgan"), ("car", "kde")]


def test_find_runs_returns_empty_for_a_missing_folder(tmp_path):
    assert find_runs(tmp_path / "nope") == []


# Command line


def cli_args(a, b, *extra):
    return [str(a), str(b), *extra]


def test_output_lists_the_change_and_hides_unchanged_metrics(tmp_path, capsys):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report(scores={**SCORES, "utility": 0.80})},
    )
    assert main(cli_args(a, b)) == 0
    out = capsys.readouterr().out
    assert "adult / ctgan" in out
    assert "utility" in out
    assert "+0.1000" in out
    assert "fidelity" not in out


def test_all_flag_also_lists_unchanged_metrics(tmp_path, capsys):
    runs = {("adult", "ctgan"): make_report()}
    a, b = two_folders(tmp_path, runs, runs)
    assert main(cli_args(a, b, "--all")) == 0
    assert "fidelity" in capsys.readouterr().out


def test_failed_dimension_is_shown_with_its_reason(tmp_path, capsys):
    scores = {k: v for k, v in SCORES.items() if k != "stability"}
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report(scores=scores, errors={"stability": "oom"})},
    )
    main(cli_args(a, b))
    assert "failed in B" in capsys.readouterr().out


def test_runs_only_in_one_folder_are_printed(tmp_path, capsys):
    a, b = two_folders(tmp_path, {("car", "kde"): make_report()}, {})
    main(cli_args(a, b))
    out = capsys.readouterr().out
    assert "ONLY IN A" in out
    assert "car / kde" in out


def test_verbose_shows_skipped_runs(tmp_path, capsys):
    a, b = two_folders(tmp_path, {("adult", "ctgan"): make_report()}, {})
    (b / "adult" / "ctgan").mkdir(parents=True)
    main(cli_args(a, b))
    assert "Use --verbose" in capsys.readouterr().out
    main(cli_args(a, b, "--verbose"))
    assert "no readable report in B" in capsys.readouterr().out


def test_markdown_prints_a_table(tmp_path, capsys):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report(scores={**SCORES, "utility": 0.80})},
    )
    assert main(cli_args(a, b, "--markdown")) == 0
    out = capsys.readouterr().out
    assert out.startswith("| Dataset | Model | Metric | A | B | Change |")
    assert "| adult | ctgan | utility | 0.7000 | 0.8000 | +0.1000 |" in out


def test_tolerance_option_is_used(tmp_path, capsys):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report(scores={**SCORES, "utility": 0.73})},
    )
    main(cli_args(a, b, "--tolerance", "0.05", "--strict"))
    assert "utility" not in capsys.readouterr().out
    assert main(cli_args(a, b, "--tolerance", "0.05", "--strict")) == 0
    assert main(cli_args(a, b, "--tolerance", "0.01", "--strict")) == 1


def test_negative_tolerance_is_rejected(tmp_path):
    a, b = two_folders(tmp_path, {}, {})
    with pytest.raises(SystemExit):
        main(cli_args(a, b, "--tolerance", "-1"))


def test_strict_exits_1_when_results_differ(tmp_path):
    a, b = two_folders(
        tmp_path,
        {("adult", "ctgan"): make_report()},
        {("adult", "ctgan"): make_report(scores={**SCORES, "utility": 0.80})},
    )
    assert main(cli_args(a, b)) == 0
    assert main(cli_args(a, b, "--strict")) == 1


def test_strict_exits_1_when_a_run_is_only_in_one_folder(tmp_path):
    a, b = two_folders(tmp_path, {("car", "kde"): make_report()}, {})
    assert main(cli_args(a, b, "--strict")) == 1


def test_strict_exits_0_when_results_match(tmp_path):
    runs = {("adult", "ctgan"): make_report()}
    a, b = two_folders(tmp_path, runs, runs)
    assert main(cli_args(a, b, "--strict")) == 0


def test_missing_results_folder_prints_a_message_and_exits_2(tmp_path, capsys):
    a = write_results(tmp_path / "a", {})
    assert main(cli_args(a, tmp_path / "nope")) == 2
    assert "No results folder" in capsys.readouterr().out
