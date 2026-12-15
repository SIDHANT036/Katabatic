"""Reproduce task 7 privacy examples and export a mentor-ready local report.

Run from the repository root: python -m scripts.demo_privacy_scoring
The examples compare measured legacy scores with held-out calibrated scores.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import html
import io
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from katabatic.evaluate.privacy import PrivacyEvaluation

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "scenario",
    "kind",
    "before_privacy_score",
    "privacy_score",
    "scoring_mode",
    "calibration_status",
    "mean_nndr",
    "heldout_mean_nndr",
    "exact_duplicate_rate",
    "heldout_exact_duplicate_rate",
    "near_duplicate_rate",
    "heldout_near_duplicate_rate",
    "nndr_score",
    "exact_dup_score",
    "near_dup_score",
    "reference_rows",
    "synthetic_rows_evaluated",
    "heldout_rows_evaluated",
]


def legacy_metrics(real, synthetic, categorical_cols, threshold=0.01):
    """Reproduce the pre-task-7 evaluator for these finite, complete examples.

    The old NNDR maps zero/zero ties to zero, exact matches are excluded from
    the near-copy component, and the three component scores are averaged.
    No held-out data enters this reference calculation.
    """
    dist = np.zeros((len(synthetic), len(real)), dtype=np.float32)
    for col in real.columns:
        left = synthetic[col].to_numpy()
        right = real[col].to_numpy()
        if col in categorical_cols:
            contribution = (left[:, None] != right[None, :]).astype(np.float32)
        else:
            span = float(real[col].max() - real[col].min())
            if span == 0:
                contribution = np.zeros_like(dist)
            else:
                contribution = np.abs(left[:, None] - right[None, :]) / span
        dist += contribution
    dist /= len(real.columns)
    nearest = np.partition(dist, kth=1, axis=1)[:, :2]
    ratios = np.divide(
        nearest[:, 0],
        nearest[:, 1],
        out=np.zeros(len(synthetic), dtype=float),
        where=nearest[:, 1] > 0,
    )
    nndr = round(float(ratios.mean()), 4)
    exact = float((nearest[:, 0] == 0).mean())
    near = float(((nearest[:, 0] > 0) & (nearest[:, 0] < threshold)).mean())
    return {
        "mean_nndr": nndr,
        "exact_duplicate_rate": round(exact, 4),
        "near_duplicate_rate": round(near, 4),
        "privacy_score": round(
            float(np.mean([nndr, round(1 - exact, 4), round(1 - near, 4)])), 4
        ),
    }


def scenarios():
    numeric = pd.DataFrame({"value": [0.0, 10.0, 20.0, 30.0]})
    yield {
        "scenario": "Copied unique numeric rows",
        "kind": "crafted",
        "description": "Synthetic rows copy the training rows exactly; held-out rows sit between them. The old near-copy component awarded full credit to exact copies.",
        "method": "Exact training copy; separate crafted numeric held-out rows.",
        "real": numeric,
        "synthetic": numeric.copy(),
        "test": pd.DataFrame({"value": [5.0, 15.0, 25.0]}),
        "categorical": [],
    }
    categories = pd.DataFrame({"category": ["a", "a", "b", "b", "c", "c"]})
    repeated_test = pd.DataFrame({"category": ["a", "a", "b", "unseen"]})
    yield {
        "scenario": "Natural categorical repetition",
        "kind": "crafted",
        "description": "Both synthetic and held-out rows match training categories 75% of the time. Background repetition explains the overlap; this example has no measured excess copying.",
        "method": "Crafted samples with matched overlap rates and repeated training categories.",
        "real": categories,
        "synthetic": pd.DataFrame({"category": ["a", "b", "b", "unseen"]}),
        "test": repeated_test,
        "categorical": ["category"],
    }
    yield {
        "scenario": "Excess categorical copying",
        "kind": "crafted",
        "description": "Synthetic rows match training 100% of the time versus 75% for held-out rows. Calibration still flags copying above the natural repetition baseline.",
        "method": "Repeat one training category in every synthetic row.",
        "real": categories,
        "synthetic": pd.DataFrame({"category": ["a"] * 4}),
        "test": repeated_test,
        "categorical": ["category"],
    }
    yield {
        "scenario": "Saturated categorical support",
        "kind": "crafted",
        "description": "Every held-out combination already appears in training. These distance metrics cannot distinguish common combinations from memorisation; the uninformative status is the finding.",
        "method": "Synthetic and held-out rows use only fully repeated training support.",
        "real": categories,
        "synthetic": pd.DataFrame({"category": ["a", "a", "b", "c"]}),
        "test": pd.DataFrame({"category": ["a", "b", "c", "c"]}),
        "categorical": ["category"],
    }

    car_path = ROOT / "katabatic" / "datasets" / "car.csv"
    car = pd.read_csv(car_path).iloc[:, :-1]  # Feature-only view: exclude class.
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(car))
    train_indices, test_indices = indices[:400], indices[400:600]
    assert not set(train_indices) & set(test_indices)
    train = car.iloc[train_indices].reset_index(drop=True)
    heldout = car.iloc[test_indices].reset_index(drop=True)
    copied = train.iloc[rng.integers(0, len(train), size=200)].reset_index(drop=True)
    independent = pd.DataFrame(
        {col: rng.choice(train[col].unique(), size=200) for col in train.columns}
    )
    common = {
        "kind": "bundled Car data",
        "real": train,
        "test": heldout,
        "categorical": list(train.columns),
        "dataset_sha256": hashlib.sha256(car_path.read_bytes()).hexdigest(),
        "training_indices": train_indices.tolist(),
        "heldout_indices": test_indices.tolist(),
    }
    yield common | {
        "scenario": "Car: training bootstrap",
        "description": "A seeded bootstrap copies real training combinations. The held-out split contains distinct source rows. This is a deliberate copying baseline, with no generative model training.",
        "method": "400 training / 200 held-out rows; sample 200 training rows with replacement.",
        "synthetic": copied,
    }
    yield common | {
        "scenario": "Car: independent support sampler",
        "description": "Each feature is drawn independently from its observed training categories. Some full combinations can match by chance in this finite support. This is an illustrative sampler, not a trained model or a utility benchmark.",
        "method": "Same disjoint source split; draw 200 rows independently by column from training support.",
        "synthetic": independent,
    }


def write_html(path, examples):
    cards = []
    for example in examples:
        result = example["after"]
        before = example["before"]["privacy_score"]
        after = result["privacy_score"]
        status = result["calibration_status"]
        warning = status == "uninformative"
        after_text = "N/A" if after is None else f"{after:.4f}"
        after_width = 0 if after is None else after * 100
        score_label = "No informative components" if warning else "Calibrated score"
        table = "".join(
            f"<tr><td>{label}</td><td>{result[key]:.4f}</td><td>{result[heldout]:.4f}</td></tr>"
            for label, key, heldout in [
                ("Mean NNDR", "mean_nndr", "heldout_mean_nndr"),
                (
                    "Exact duplicate rate",
                    "exact_duplicate_rate",
                    "heldout_exact_duplicate_rate",
                ),
                (
                    "Near duplicate rate (exclusive)",
                    "near_duplicate_rate",
                    "heldout_near_duplicate_rate",
                ),
            ]
        )
        cards.append(f"""<article class="card">
<div class="eyebrow">{html.escape(example["kind"])}</div>
<h2>{html.escape(example["scenario"])}</h2>
<p>{html.escape(example["description"])}</p>
<div class="scores"><div><span>Before</span><strong>{before:.4f}</strong><div class="track"><i style="width:{before * 100:.2f}%"></i></div><small>Legacy score</small></div>
<div><span>After</span><strong>{after_text}</strong><div class="track after"><i style="width:{after_width:.2f}%"></i></div><small>{score_label}</small></div></div>
<div class="status {"warning" if warning else ""}">Calibration: {html.escape(status.replace("_", " "))}</div>
<table><thead><tr><th>Raw metric</th><th>Synthetic → train</th><th>Held-out → train</th></tr></thead><tbody>{table}</tbody></table>
<p class="method">{html.escape(example["method"])}<br>Rows: train {result["reference_rows"]}, synthetic {result["synthetic_rows_evaluated"]}, held-out {result["heldout_rows_evaluated"]}.</p>
</article>""")
    path.write_text(
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Task 7 · Privacy scoring | Siddhardha</title>
<style>
:root{font-family:Segoe UI,Arial,sans-serif;color:#17263e;background:#f2f5fa}body{margin:0}main{max-width:1160px;padding:44px 28px;margin:auto}header{margin-bottom:28px}h1{font-size:38px;letter-spacing:-1px;margin:12px 0}h2{font-size:23px;margin:10px 0}.eyebrow{text-transform:uppercase;letter-spacing:1.5px;font-size:12px;font-weight:700;color:#5461a4}p{line-height:1.55}.lead{font-size:18px;max-width:840px;color:#42516b}.note{background:#e8edff;border-left:4px solid #6376d5;padding:14px 18px;border-radius:7px;line-height:1.5}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.card{background:white;border:1px solid #dde3ed;border-radius:16px;padding:24px;box-shadow:0 5px 18px #182c4506}.scores{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin:22px 0}.scores span,.scores small{display:block;font-size:13px;color:#52617b}.scores strong{display:block;font-size:34px;font-weight:650;margin:5px 0}.track{height:8px;background:#edf0f5;border-radius:8px;overflow:hidden;margin:9px 0}.track i{display:block;height:100%;background:#c38a44}.track.after i{background:#6376d5}.status{font-size:12px;font-weight:650;display:inline-block;border-radius:20px;background:#eef1ff;color:#4055a0;padding:7px 11px;margin-bottom:12px}.status.warning{background:#fff2d8;color:#8b5c06}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:right;padding:9px 3px;border-bottom:1px solid #edf0f5}th:first-child,td:first-child{text-align:left}th{color:#66748b;font-weight:550}.method{font-size:12px;color:#66748b;margin-bottom:0}footer{font-size:13px;color:#66748b;margin-top:28px}@media(max-width:800px){.grid{grid-template-columns:1fr}h1{font-size:30px}main{padding:28px 16px}}@media print{body{background:white}main{padding:0}.card{break-inside:avoid;box-shadow:none}.grid{display:block}.card{margin-bottom:15px}h1{font-size:26px}}
</style></head><body><main><header><div class="eyebrow">Siddhardha · Sprint deliverable 7</div><h1>Privacy scoring with a real baseline</h1><p class="lead">Compare synthetic overlap with held-out real rows before interpreting copying signals. Preserve the raw evidence and expose cases where the metrics cannot decide.</p><div class="note">Every number below is computed by the accompanying script. Higher scores mean less measured excess copying under this heuristic; they are not formal privacy guarantees. Uninformative components are excluded; when none remain, the score is <b>N/A</b>.</div></header><section class="grid">"""
        + "".join(cards)
        + """</section><footer>Reproduce: <code>python -m scripts.demo_privacy_scoring</code> · Fixed seed: 42 · Full results and provenance: <a href="privacy_results.json">JSON</a> · <a href="privacy_summary.csv">CSV</a>. This report uses crafted examples and simple Car samplers; it does not claim to train a generative model.</footer></main></body></html>""",
        encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/mentor/item7")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    console = io.StringIO()
    for example in scenarios():
        real, synthetic, test = (
            example.pop("real"),
            example.pop("synthetic"),
            example.pop("test"),
        )
        categorical = example.pop("categorical")
        before = legacy_metrics(real, synthetic, categorical)
        with contextlib.redirect_stdout(console):
            after = PrivacyEvaluation(
                real,
                synthetic,
                categorical_cols=categorical,
                continuous_cols=[c for c in real.columns if c not in categorical],
                sample_size=None,
                test_data=test,
            ).evaluate()
        examples.append(example | {"before": before, "after": after})

    payload = {
        "task": "7: improve privacy scoring",
        "seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "evaluator_sha256": hashlib.sha256(
            (ROOT / "katabatic/evaluate/privacy/evaluation.py").read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "interpretation": "Empirical copying diagnostics, not a formal privacy guarantee. Saturated baselines produce uninformative metrics.",
        "examples": examples,
    }
    (args.output_dir / "privacy_results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rows = [
        {
            "scenario": e["scenario"],
            "kind": e["kind"],
            "before_privacy_score": e["before"]["privacy_score"],
        }
        | {k: e["after"].get(k) for k in FIELDS[3:]}
        for e in examples
    ]
    pd.DataFrame(rows, columns=FIELDS).to_csv(
        args.output_dir / "privacy_summary.csv", index=False
    )
    (args.output_dir / "evaluator_console.txt").write_text(
        console.getvalue(), encoding="utf-8"
    )
    write_html(args.output_dir / "privacy_report.html", examples)
    print(
        pd.DataFrame(rows)[
            ["scenario", "before_privacy_score", "privacy_score", "calibration_status"]
        ].to_string(index=False, na_rep="N/A")
    )
    print(f"\nOpen: {(args.output_dir / 'privacy_report.html').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
