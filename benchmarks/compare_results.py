"""Compare two sets of benchmark results (deliverable C2).

Usage (from the repository root):

    python benchmarks/compare_results.py RESULTS_A RESULTS_B
    python benchmarks/compare_results.py RESULTS_A RESULTS_B --all
    python benchmarks/compare_results.py RESULTS_A RESULTS_B --tolerance 0.02
    python benchmarks/compare_results.py RESULTS_A RESULTS_B --markdown
    python benchmarks/compare_results.py RESULTS_A RESULTS_B --verbose
    python benchmarks/compare_results.py RESULTS_A RESULTS_B --strict

RESULTS_A and RESULTS_B are two folders laid out like benchmarks/results/, that
is results/<dataset>/<model>/<model>_<dataset>_evaluation_report.json. A is the
baseline (for example a copy of the results saved before a change) and B is the
new set (the results after it).

The tool only reads files that earlier runs already wrote. It never trains a
model. For every dataset/model that is in both folders it compares the six
dimension scores and the composite score, and reports B minus A: a plus sign
means B scored higher, a minus sign means B scored lower.

Things it reports instead of comparing:

* A dimension that failed, or is missing, in one of the two reports. There is
  no number to subtract, so the row says "failed in B" or "not in A".
* A dataset/model that is only in one of the two folders.
* A run whose report is missing or unreadable (see --verbose).
* A run whose dimension weights differ, because its composite scores are then
  not directly comparable.

A difference means "have a look at this run", not "this run is wrong". The
tolerance is a proposal and is marked "to confirm" until the stream lead
approves it.
"""

import argparse
import json
import math
import sys
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARKS_DIR / "results"

# The six dimensions in the order the evaluation pipeline lists them.
DIMENSIONS = (
    "fidelity",
    "utility",
    "diversity",
    "privacy",
    "consistency",
    "stability",
)
COMPOSITE = "composite"

TOLERANCE = 0.01  # to confirm: differences up to this size count as "same"

STATUS_SAME = "same"
STATUS_CHANGED = "changed"
STATUS_NO_A = "no score in A"
STATUS_NO_B = "no score in B"

WEIGHTS_NOTE = (
    "weights differ between A and B, so the composite scores are not comparable"
)


def read_json(path: Path) -> dict | None:
    """Read a JSON file, returning None if it is missing or invalid."""
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return None

    return data if isinstance(data, dict) else None


def report_path(results_dir: Path, dataset: str, model: str) -> Path:
    """Return where the evaluation report of one run is saved."""
    return results_dir / dataset / model / f"{model}_{dataset}_evaluation_report.json"


def find_runs(results_dir: Path) -> list[tuple[str, str]]:
    """Return (dataset, model) for every folder results/<dataset>/<model>/."""
    if not results_dir.exists():
        return []

    runs = []
    for dataset_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            runs.append((dataset_dir.name, model_dir.name))

    return runs


def _number(value) -> float | None:
    """Return value as a float, or None if it is missing, not a number or NaN."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None

    return float(value)


def get_scores(report: dict) -> dict[str, float]:
    """Return {metric: score} for the dimensions and the composite of a report.

    Only metrics with a usable number are included. A dimension that failed is
    left out by the evaluation pipeline, and a composite of NaN is left out here.
    """
    scores = {}

    dimension_scores = report.get("dimension_scores")
    if isinstance(dimension_scores, dict):
        for name, value in dimension_scores.items():
            number = _number(value)
            if number is not None:
                scores[name] = number

    composite = _number(report.get("composite_score"))
    if composite is not None:
        scores[COMPOSITE] = composite

    return scores


def get_errors(report: dict) -> dict:
    """Return {dimension: error message} for the dimensions that failed."""
    errors = report.get("errors")
    return errors if isinstance(errors, dict) else {}


def metric_names(scores_a: dict, scores_b: dict) -> list[str]:
    """List the metrics to compare: dimensions first, then the composite."""
    names = (set(scores_a) | set(scores_b)) - {COMPOSITE}

    ordered = [name for name in DIMENSIONS if name in names]
    ordered += sorted(names - set(DIMENSIONS))  # any dimension we do not know
    if COMPOSITE in scores_a or COMPOSITE in scores_b:
        ordered.append(COMPOSITE)

    return ordered


def _missing_note(report: dict, metric: str, side: str) -> str:
    """Explain why a report has no score for a metric."""
    if metric in get_errors(report):
        return f"failed in {side}"

    return f"not in {side}"


def compare_reports(
    report_a: dict, report_b: dict, tolerance: float = TOLERANCE
) -> list[dict]:
    """Compare two evaluation reports metric by metric.

    Every row is {"metric", "a", "b", "delta", "status", "note"}. The delta is
    B minus A and is None when one side has no score.
    """
    scores_a = get_scores(report_a)
    scores_b = get_scores(report_b)

    rows = []
    for metric in metric_names(scores_a, scores_b):
        a = scores_a.get(metric)
        b = scores_b.get(metric)
        row = {"metric": metric, "a": a, "b": b, "delta": None, "note": ""}

        if a is None:
            row["status"] = STATUS_NO_A
            row["note"] = _missing_note(report_a, metric, "A")
        elif b is None:
            row["status"] = STATUS_NO_B
            row["note"] = _missing_note(report_b, metric, "B")
        else:
            # Rounding stops 0.71 - 0.70 from coming out as 0.010000000000000009.
            row["delta"] = round(b - a, 6)
            row["status"] = (
                STATUS_CHANGED if abs(row["delta"]) > tolerance else STATUS_SAME
            )

        rows.append(row)

    return rows


def weights_differ(report_a: dict, report_b: dict) -> bool:
    """True if both reports list the weights they used and the weights differ."""
    weights_a = report_a.get("weights_used")
    weights_b = report_b.get("weights_used")

    return (
        isinstance(weights_a, dict)
        and isinstance(weights_b, dict)
        and (weights_a != weights_b)
    )


def load_results(results_dir: Path) -> tuple[dict, list]:
    """Read every evaluation report in a results folder.

    Returns ({(dataset, model): report}, [(dataset, model) with no readable
    report]).
    """
    reports = {}
    unreadable = []

    for dataset, model in find_runs(results_dir):
        report = read_json(report_path(results_dir, dataset, model))
        if report is None:
            unreadable.append((dataset, model))
        else:
            reports[(dataset, model)] = report

    return reports, unreadable


def compare_all(results_a: Path, results_b: Path, tolerance: float = TOLERANCE) -> dict:
    """Compare every run in two results folders."""
    reports_a, unreadable_a = load_results(results_a)
    reports_b, unreadable_b = load_results(results_b)

    summary = {
        "runs_compared": 0,
        "runs_changed": 0,
        "rows": [],
        "notes": [],
        "only_a": [],
        "only_b": [],
        "skipped": [],
    }

    for side, unreadable in (("A", unreadable_a), ("B", unreadable_b)):
        for dataset, model in unreadable:
            summary["skipped"].append(
                {
                    "dataset": dataset,
                    "model": model,
                    "reason": f"no readable report in {side}",
                }
            )

    for dataset, model in sorted(set(reports_a) & set(reports_b)):
        report_a = reports_a[(dataset, model)]
        report_b = reports_b[(dataset, model)]
        rows = compare_reports(report_a, report_b, tolerance)

        summary["runs_compared"] += 1
        if any(row["status"] != STATUS_SAME for row in rows):
            summary["runs_changed"] += 1

        for row in rows:
            summary["rows"].append({"dataset": dataset, "model": model, **row})

        if weights_differ(report_a, report_b):
            summary["notes"].append(
                {"dataset": dataset, "model": model, "message": WEIGHTS_NOTE}
            )

    # A run with an unreadable report on one side is "skipped", not "only in".
    summary["only_a"] = sorted(set(reports_a) - set(reports_b) - set(unreadable_b))
    summary["only_b"] = sorted(set(reports_b) - set(reports_a) - set(unreadable_a))

    return summary


def visible_rows(summary: dict, show_all: bool = False) -> list[dict]:
    """Return the rows worth showing: the ones that differ, or all of them."""
    return [row for row in summary["rows"] if show_all or row["status"] != STATUS_SAME]


def has_differences(summary: dict) -> bool:
    """True if any run differs or is only in one of the two folders."""
    return bool(summary["runs_changed"] or summary["only_a"] or summary["only_b"])


def _score(value: float | None) -> str:
    """Format a score for display."""
    return "n/a" if value is None else f"{value:.4f}"


def _change(row: dict) -> str:
    """Format the change of one row: the signed delta, or why there is none."""
    if row["delta"] is None:
        return row["note"]

    return f"{row['delta']:+.4f}"


def to_markdown(rows: list[dict]) -> str:
    """Return the rows as a markdown table."""
    lines = [
        "| Dataset | Model | Metric | A | B | Change |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['metric']} | "
            f"{_score(row['a'])} | {_score(row['b'])} | {_change(row)} |"
        )

    return "\n".join(lines)


def print_summary(
    summary: dict,
    results_a: Path,
    results_b: Path,
    tolerance: float = TOLERANCE,
    show_all: bool = False,
    verbose: bool = False,
) -> None:
    """Print the differences, grouped by dataset and model."""
    compared = summary["runs_compared"]
    changed = summary["runs_changed"]

    print("RUN COMPARISON")
    print(f"A (baseline): {results_a}")
    print(f"B (new):      {results_b}")
    print(
        f"Compared {compared} runs: {changed} differ, {compared - changed} match "
        f"(tolerance {tolerance}). {len(summary['only_a'])} only in A, "
        f"{len(summary['only_b'])} only in B, {len(summary['skipped'])} skipped."
    )
    print("Change is B minus A: + means B scored higher.")

    notes = {
        (note["dataset"], note["model"]): note["message"] for note in summary["notes"]
    }

    current = None
    for row in visible_rows(summary, show_all):
        run = (row["dataset"], row["model"])
        if run != current:
            print(f"\n{row['dataset']} / {row['model']}")
            if run in notes:
                print(f"  note: {notes[run]}")
            current = run
        print(
            f"  {row['metric']:<12} {_score(row['a']):>6} -> {_score(row['b']):>6}"
            f"  ({_change(row)})"
        )

    for label, runs in (
        ("ONLY IN A", summary["only_a"]),
        ("ONLY IN B", summary["only_b"]),
    ):
        if runs:
            print(f"\n{label}")
            for dataset, model in runs:
                print(f"  {dataset} / {model}")

    if verbose and summary["skipped"]:
        print("\nSKIPPED RUNS")
        for item in summary["skipped"]:
            print(f"  {item['dataset']} / {item['model']}: {item['reason']}")
    elif summary["skipped"]:
        print("\nUse --verbose to see which runs were skipped.")


def main(argv: list[str] | None = None) -> int:
    """Run the comparison from the command line and return the exit code."""
    parser = argparse.ArgumentParser(
        description="Compare two sets of benchmark results."
    )
    parser.add_argument("results_a", type=Path, help="baseline results folder")
    parser.add_argument("results_b", type=Path, help="new results folder")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE,
        help=f"differences up to this size count as the same (default {TOLERANCE})",
    )
    parser.add_argument(
        "--all", action="store_true", help="also list unchanged metrics"
    )
    parser.add_argument("--verbose", action="store_true", help="show skipped runs")
    parser.add_argument("--markdown", action="store_true", help="print a table")
    parser.add_argument("--strict", action="store_true", help="exit 1 if they differ")
    args = parser.parse_args(argv)

    if args.tolerance < 0:
        parser.error("--tolerance must be 0 or more")

    for folder in (args.results_a, args.results_b):
        if not folder.exists():
            print(f"No results folder at {folder}.")
            return 2

    summary = compare_all(args.results_a, args.results_b, args.tolerance)

    if args.markdown:
        print(to_markdown(visible_rows(summary, args.all)))
    else:
        print_summary(
            summary,
            args.results_a,
            args.results_b,
            tolerance=args.tolerance,
            show_all=args.all,
            verbose=args.verbose,
        )

    if args.strict and has_differences(summary):
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
