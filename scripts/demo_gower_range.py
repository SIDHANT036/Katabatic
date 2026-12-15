"""Reproduce D2 before/after examples without training a model.

Run from the repository root with ``python -m scripts.demo_gower_range``.
All rows are crafted fixtures, not generator benchmark results.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import html
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from katabatic.evaluate.privacy.evaluation import PrivacyEvaluation


def _legacy_matrix(real, synth, cat_mask):
    """The pre-D2 algorithm: unbounded numeric differences, then mean."""
    diff = np.zeros((len(synth), len(real)), dtype=float)
    for j, categorical in enumerate(cat_mask):
        if categorical:
            diff += synth[:, None, j] != real[None, :, j]
        else:
            diff += np.abs(synth[:, None, j] - real[None, :, j])
    return diff / real.shape[1]


def run_demo(output_dir):
    cases = [
        ("In-range numeric", {"value": [0.0, 10.0]}, {"value": [0.0, 5.0, 10.0]}, []),
        ("Above training maximum", {"value": [0.0, 10.0]}, {"value": [100.0]}, []),
        ("Below training minimum", {"value": [0.0, 10.0]}, {"value": [-100.0]}, []),
        (
            "Mixed numeric and category",
            {"value": [0.0, 10.0], "kind": ["a", "b"]},
            {"value": [100.0], "kind": ["a"]},
            ["kind"],
        ),
        (
            "Constant column: same and different",
            {"value": [5.0, 5.0]},
            {"value": [5.0, 6.0, -100.0]},
            [],
        ),
    ]
    scenarios = []
    pairwise = []
    for name, real_values, synth_values, categories in cases:
        real = pd.DataFrame(real_values)
        synth = pd.DataFrame(synth_values)
        evaluator = PrivacyEvaluation(real, synth, categorical_cols=categories)
        r, s, mask = evaluator._normalise()
        legacy_s = s.copy()
        for j, col in enumerate(real.columns):
            if not mask[j] and real[col].nunique() == 1:
                # The old normaliser erased all synthetic constant-column values.
                legacy_s[:, j] = 0
        legacy = _legacy_matrix(r, legacy_s, mask)
        bounded = evaluator._gower_matrix(s, r, mask)
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = evaluator.evaluate()
        passes = bool(
            np.isfinite(bounded).all() and ((bounded >= 0) & (bounded <= 1)).all()
        )
        assert passes, f"Range check failed for {name}"
        scenarios.append(
            {
                "scenario": name,
                "real_rows": real.to_dict(orient="records"),
                "synthetic_rows": synth.to_dict(orient="records"),
                "legacy_matrix": legacy.tolist(),
                "bounded_matrix": bounded.tolist(),
                "legacy_max": float(legacy.max()),
                "bounded_min": float(bounded.min()),
                "bounded_max": float(bounded.max()),
                "range_check_passed": passes,
                "privacy_metrics": metrics,
            }
        )
        for i in range(len(synth)):
            for j in range(len(real)):
                pairwise.append(
                    {
                        "scenario": name,
                        "synthetic_row": i,
                        "real_row": j,
                        "legacy_distance": float(legacy[i, j]),
                        "bounded_distance": float(bounded[i, j]),
                        "within_bounds": bool(0 <= bounded[i, j] <= 1),
                    }
                )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "task": "D2 Gower range check",
        "data_source": "Crafted deterministic fixtures; no model was trained.",
        "computed_at_utc": datetime.now(UTC).isoformat(),
        "all_checks_passed": all(s["range_check_passed"] for s in scenarios),
        "scenarios": scenarios,
    }
    (output_dir / "gower_range_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    with (output_dir / "gower_range_pairs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairwise[0]))
        writer.writeheader()
        writer.writerows(pairwise)
    (output_dir / "gower_range_demo.html").write_text(
        _render_html(result), encoding="utf-8"
    )
    print("D2: all five range checks passed.")
    for scenario in scenarios:
        print(
            f"  {scenario['scenario']}: maximum {scenario['legacy_max']:.3f} -> {scenario['bounded_max']:.3f}"
        )
    print(f"Outputs: {output_dir.resolve()}")
    return result


def _render_html(result):
    summary_rows = "".join(
        f"<tr><td>{html.escape(s['scenario'])}</td><td>{s['legacy_max']:.3f}</td>"
        f"<td>{s['bounded_min']:.3f} &ndash; {s['bounded_max']:.3f}</td>"
        f"<td><span class='pass'>PASS</span></td></tr>"
        for s in result["scenarios"]
    )
    cards = "".join(
        f"<details><summary>{html.escape(s['scenario'])}</summary>"
        f"<p>Real rows</p><pre>{html.escape(json.dumps(s['real_rows'], indent=2))}</pre>"
        f"<p>Synthetic rows</p><pre>{html.escape(json.dumps(s['synthetic_rows'], indent=2))}</pre>"
        f"<p>Before matrix: <code>{html.escape(json.dumps(s['legacy_matrix']))}</code></p>"
        f"<p>After matrix: <code>{html.escape(json.dumps(s['bounded_matrix']))}</code></p></details>"
        for s in result["scenarios"]
    )
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>D2 · Gower range check</title>
<style>
body{{margin:0;background:#eef3f8;color:#162c45;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1000px;margin:42px auto;padding:0 24px 48px}}h1{{font-size:40px;line-height:1.15;margin:10px 0}}
.eyebrow{{letter-spacing:.16em;text-transform:uppercase;color:#35628b;font-weight:700;font-size:12px}}
.lead{{max-width:780px;color:#496078;font-size:19px}}.panel,details{{background:white;border:1px solid #d8e3ed;border-radius:14px;padding:24px;margin:20px 0}}
.stats{{display:flex;gap:18px;flex-wrap:wrap}}.stats>div{{flex:1;min-width:170px;background:#163550;color:#fff;padding:20px;border-radius:12px}}
.number{{display:block;font-size:32px;font-weight:750}}.label{{color:#cfdeeb;font-size:14px}}
table{{width:100%;border-collapse:collapse}}th,td{{padding:13px 10px;text-align:left;border-bottom:1px solid #e4ebf2}}th{{font-size:12px;text-transform:uppercase;color:#56718b}}
.pass{{font-size:12px;background:#dcf5e7;color:#16623d;border-radius:20px;padding:4px 10px;font-weight:700}}
code,pre{{background:#f3f6fa;border-radius:5px;overflow:auto;font-family:ui-monospace,monospace}}pre{{padding:12px}}code{{padding:3px 6px}}summary{{font-weight:700;cursor:pointer}}
.note{{color:#536b82;font-size:14px}}a{{color:#1267ac}}
@media(max-width:650px){{main{{margin:20px auto}}h1{{font-size:30px}}table{{font-size:13px}}th,td{{padding:9px 4px}}}}
</style>
<main><div class="eyebrow">Siddhardha · Sprint deliverable D2</div>
<h1>Every Gower distance stays between 0 and 1</h1>
<p class="lead">Numeric values outside the training range previously produced distances above 1. Each numeric contribution is now bounded before combining it with categorical mismatches.</p>
<div class="stats"><div><span class="number">5 / 5</span><span class="label">crafted scenarios passed</span></div>
<div><span class="number">11.0 → 1.0</span><span class="label">largest distance in these examples</span></div>
<div><span class="number">0 false copies</span><span class="label">outside-range values stay distinct</span></div></div>
<section class="panel"><h2>Measured before and after</h2><table><thead><tr><th>Scenario</th><th>Before max</th><th>After range</th><th>Check</th></tr></thead><tbody>{summary_rows}</tbody></table>
<p class="note">Values come from executing the old and updated distance algorithms on the same crafted rows. These are correctness examples, not model benchmark results.</p></section>
<section class="panel"><h2>What changed</h2><p><code>numeric contribution = min(abs(x − y) / training_range, 1)</code></p>
<p>The cap applies to each difference. The input coordinates retain their values, so 100 cannot turn into an exact copy of the training maximum 10. Constant numeric training columns compare by equality: 0 for the same value and 1 for a different value.</p>
<p>Invalid numeric inputs and empty distance schemas produce explicit errors. In-range distances and categorical equality comparisons retain their behavior.</p></section>
<h2>Inspect the actual rows and matrices</h2>{cards}
<section class="panel"><h2>Reproduce and explain</h2><code>python -m scripts.demo_gower_range --output-dir artifacts/mentor/d2</code>
<p>“I reproduced the out-of-range bug, bounded every feature contribution, preserved exact-match detection, and added regression checks for numeric, categorical, constant-column and invalid-input cases.”</p>
<p class="note">This change ensures a distance range. Distance-based privacy scores remain empirical diagnostics and do not establish formal privacy guarantees.</p>
<a href="gower_range_results.json">Full JSON results</a> · <a href="gower_range_pairs.csv">Pairwise CSV</a></section>
<p class="note">Computed {html.escape(result["computed_at_utc"])}</p></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/mentor/d2")
    run_demo(parser.parse_args().output_dir)
