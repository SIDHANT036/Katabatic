"""Export benchmark results as one CSV row per model and dataset.

Examples (from the repository root)::

    python benchmarks/export_results.py
    python benchmarks/export_results.py --models histogram,copyfloor --out table.csv

Every model and dataset pair gets a row, so failed, timed-out and untested runs
appear with a status and empty scores instead of disappearing.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.coverage import (  # noqa: E402
    DATASETS,
    EXAMPLES_DIR,
    RESULTS_DIR,
    get_composite_score,
    get_models,
    has_benchmark_script,
    read_json,
)

BASELINES_DIR = BENCHMARKS_DIR / "baselines"
DIMENSIONS = ["fidelity", "utility", "diversity", "privacy", "consistency", "stability"]

FIELDS = [
    "dataset",
    "model",
    "kind",
    "status",
    "error",
    "composite_score",
    *DIMENSIONS,
    "seed",
    "test_size",
    "dataset_sha256",
    "total_seconds",
    "model_seconds",
    "evaluate_seconds",
    "peak_ram_gb",
    "gpu_memory_gb",
    "git_commit",
    "git_dirty",
    "python",
    "accelerator",
    "ram_total_gb",
    "report_path",
]


def _number(value):
    """Return value when it is a real number, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def list_models(examples_dir: Path, baselines_dir: Path, results_dir: Path) -> dict:
    """Map every known model name to 'model' or 'baseline'."""
    kinds = {name: "model" for name in get_models(examples_dir)}
    kinds.update({name: "baseline" for name in get_models(baselines_dir)})
    if results_dir.exists():
        for dataset_dir in results_dir.iterdir():
            if dataset_dir.is_dir() and dataset_dir.name in DATASETS:
                for model_dir in dataset_dir.iterdir():
                    if model_dir.is_dir():
                        kinds.setdefault(model_dir.name, "model")
    return kinds


def read_dimension_scores(run_dir: Path, model: str, dataset: str) -> dict:
    """Six dimension scores from the report JSON, falling back to the summary CSV."""
    report = read_json(run_dir / f"{model}_{dataset}_evaluation_report.json") or {}
    scores = report.get("dimension_scores")
    if isinstance(scores, dict):
        return {d: _number(scores.get(d)) for d in DIMENSIONS}

    found = {}
    csv_path = run_dir / f"{model}_{dataset}_evaluation_summary.csv"
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                name = (row.get("Dimension") or "").strip()
                if name in DIMENSIONS:
                    try:
                        found[name] = float(row["Score"])
                    except (KeyError, TypeError, ValueError):
                        pass
    return {d: found.get(d) for d in DIMENSIONS}


def build_row(
    model: str,
    dataset: str,
    kind: str,
    results_dir: Path,
    has_script: bool,
) -> dict:
    run_dir = results_dir / dataset / model
    report_path = run_dir / f"{model}_{dataset}_evaluation_report.json"
    runtime = read_json(run_dir / f"{model}_{dataset}_runtime.json") or {}
    meta = read_json(run_dir / "experiment_metadata.json") or {}
    composite = get_composite_score(report_path)

    if composite is not None:
        status = "success"
    elif runtime.get("status") == "completed":
        status = "no_valid_report"
    elif runtime.get("status"):
        status = str(runtime["status"])
    elif has_script:
        status = "untested"
    else:
        status = "unsupported"

    git = runtime.get("git") or {}
    hardware = runtime.get("hardware") or {}
    config = meta.get("configuration") or {}

    row = {
        "dataset": dataset,
        "model": model,
        "kind": kind,
        "status": status,
        "error": runtime.get("error"),
        "composite_score": composite,
        **dict.fromkeys(DIMENSIONS),
        "seed": meta.get("seed"),
        "test_size": config.get("test_size"),
        "dataset_sha256": (meta.get("dataset") or {}).get("sha256"),
        "total_seconds": runtime.get("total_seconds"),
        "model_seconds": runtime.get("model_seconds"),
        "evaluate_seconds": runtime.get("evaluate_seconds"),
        "peak_ram_gb": runtime.get("peak_ram_gb"),
        "gpu_memory_gb": runtime.get("gpu_memory_gb"),
        "git_commit": git.get("commit"),
        "git_dirty": git.get("dirty"),
        "python": hardware.get("python"),
        "accelerator": hardware.get("accelerator"),
        "ram_total_gb": hardware.get("ram_total_gb"),
        "report_path": str(report_path.relative_to(results_dir.parent))
        if report_path.exists()
        else None,
    }
    if composite is not None:
        row.update(read_dimension_scores(run_dir, model, dataset))
    return row


def collect_rows(
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    results_dir: Path = RESULTS_DIR,
    examples_dir: Path = EXAMPLES_DIR,
    baselines_dir: Path = BASELINES_DIR,
) -> list[dict]:
    """One row per model and dataset, datasets in the standard order."""
    kinds = list_models(examples_dir, baselines_dir, results_dir)
    names = sorted(m for m in kinds if not models or m in models)
    wanted = [d for d in DATASETS if not datasets or d in datasets]

    rows = []
    for dataset in wanted:
        for model in names:
            has_script = has_benchmark_script(
                model, dataset, examples_dir
            ) or has_benchmark_script(model, dataset, baselines_dir)
            rows.append(
                build_row(model, dataset, kinds[model], results_dir, has_script)
            )
    return rows


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", help="comma-separated model names")
    parser.add_argument("--datasets", help="comma-separated dataset names")
    parser.add_argument("--out", default=str(RESULTS_DIR / "results_export.csv"))
    args = parser.parse_args()

    split = lambda text: [p.strip().lower() for p in text.split(",") if p.strip()]  # noqa: E731
    rows = collect_rows(
        models=split(args.models) if args.models else None,
        datasets=split(args.datasets) if args.datasets else None,
    )
    write_csv(rows, Path(args.out))
    ok = sum(r["status"] == "success" for r in rows)
    print(f"Wrote {len(rows)} rows ({ok} success) to {args.out}")


if __name__ == "__main__":
    main()
