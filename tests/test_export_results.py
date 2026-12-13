import json

from benchmarks.export_results import FIELDS, collect_rows

SCORES = {
    "fidelity": 0.9,
    "utility": 0.7,
    "diversity": 0.8,
    "privacy": 0.6,
    "consistency": 0.5,
    "stability": 0.99,
}


def _dirs(tmp_path):
    return {
        "results_dir": tmp_path / "results",
        "examples_dir": tmp_path / "examples",
        "baselines_dir": tmp_path / "baselines",
    }


def _write_run(results, dataset, model, **runtime):
    run = results / dataset / model
    run.mkdir(parents=True)
    runtime = {"status": "completed", "total_seconds": 12.5, **runtime}
    (run / f"{model}_{dataset}_runtime.json").write_text(json.dumps(runtime))
    return run


def test_success_row_has_scores_and_metadata(tmp_path):
    dirs = _dirs(tmp_path)
    run = _write_run(
        dirs["results_dir"],
        "car",
        "histogram",
        git={"commit": "abc1234", "dirty": False},
    )
    report = {"composite_score": 0.8, "dimension_scores": SCORES}
    (run / "histogram_car_evaluation_report.json").write_text(json.dumps(report))
    meta = {"seed": 42, "dataset": {"sha256": "x"}, "configuration": {"test_size": 0.2}}
    (run / "experiment_metadata.json").write_text(json.dumps(meta))

    (row,) = collect_rows(models=["histogram"], datasets=["car"], **dirs)

    assert row["status"] == "success"
    assert row["composite_score"] == 0.8
    assert row["fidelity"] == 0.9
    assert row["seed"] == 42
    assert row["git_commit"] == "abc1234"
    assert row["total_seconds"] == 12.5


def test_failed_run_keeps_status_and_has_no_scores(tmp_path):
    dirs = _dirs(tmp_path)
    _write_run(dirs["results_dir"], "car", "ctgan", status="failed", error="boom")

    (row,) = collect_rows(models=["ctgan"], datasets=["car"], **dirs)

    assert row["status"] == "failed"
    assert row["error"] == "boom"
    assert row["composite_score"] is None
    assert row["fidelity"] is None


def test_untested_and_unsupported(tmp_path):
    dirs = _dirs(tmp_path)
    script_dir = dirs["examples_dir"] / "histogram"
    script_dir.mkdir(parents=True)
    (script_dir / "run_histogram_car.py").write_text("")

    rows = collect_rows(models=["histogram"], datasets=["car", "adult"], **dirs)
    status = {r["dataset"]: r["status"] for r in rows}

    assert status == {"adult": "unsupported", "car": "untested"}


def test_every_row_has_every_field(tmp_path):
    dirs = _dirs(tmp_path)
    _write_run(dirs["results_dir"], "car", "histogram")

    rows = collect_rows(datasets=["car"], **dirs)

    assert rows
    assert all(set(FIELDS) <= set(row) for row in rows)
