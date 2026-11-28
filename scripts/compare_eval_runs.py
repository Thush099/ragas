#!/usr/bin/env python3
"""Compare two Ragas evaluation runs and flag per-metric regressions.

Point this at a trusted baseline results file and a candidate run to see
which metrics moved and gate CI on the answer. A metric is flagged when the
candidate's mean or low decile (p10) drops below the baseline by more than
the configured tolerance, so a tail collapse cannot hide behind a steady
mean. Metrics present in only one file are reported but never flagged.

Inputs are the same shapes ``ragas_result_report.py`` reads:
``EvaluationResult.scores`` JSON or a ``to_pandas()`` CSV.

    python scripts/compare_eval_runs.py baseline.json candidate.json
    python scripts/compare_eval_runs.py baseline.csv candidate.csv \\
        --mean-tolerance 0.02 --json

Exit codes: 0 no regressions, 1 regressions flagged, 2 invalid input.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import typing as t
from pathlib import Path


class CompareError(ValueError):
    """Raised when an input file cannot be used for comparison."""


def _load_report_module() -> t.Any:
    """Import the sibling ragas_result_report module for its loaders."""
    path = Path(__file__).resolve().with_name("ragas_result_report.py")
    spec = importlib.util.spec_from_file_location("ragas_result_report", path)
    if spec is None or spec.loader is None:  # pragma: no cover - import machinery
        raise CompareError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = _load_report_module()


def load_metric_columns(path: Path) -> t.Dict[str, t.List[t.Optional[float]]]:
    """Load metric columns from a JSON or CSV results file."""
    try:
        return report._numeric_columns(report.load_scores(path))
    except report.ReportError as exc:
        raise CompareError(str(exc)) from exc


def compare_metric(
    baseline: t.Sequence[t.Optional[float]],
    candidate: t.Sequence[t.Optional[float]],
    mean_tolerance: float,
    p10_tolerance: float,
) -> t.Dict[str, t.Any]:
    """Compare one metric's distributions; flag mean or p10 regressions."""
    base = report.metric_summary(baseline)
    cand = report.metric_summary(candidate)
    entry: t.Dict[str, t.Any] = {
        "baseline": base,
        "candidate": cand,
        "flags": [],
    }
    if not base["count"] or not cand["count"]:
        entry["flags"].append("unscored")
        return entry
    entry["mean_delta"] = round(cand["mean"] - base["mean"], 6)
    entry["p10_delta"] = round(cand["p10"] - base["p10"], 6)
    if entry["mean_delta"] < -mean_tolerance:
        entry["flags"].append("mean_regression")
    if entry["p10_delta"] < -p10_tolerance:
        entry["flags"].append("p10_regression")
    return entry


def compare_runs(
    baseline: t.Dict[str, t.List[t.Optional[float]]],
    candidate: t.Dict[str, t.List[t.Optional[float]]],
    mean_tolerance: float,
    p10_tolerance: float,
) -> t.Dict[str, t.Any]:
    """Compare aligned metrics and note one-sided ones."""
    if mean_tolerance < 0 or p10_tolerance < 0:
        raise CompareError("tolerances must be >= 0")
    shared = sorted(set(baseline) & set(candidate))
    if not shared:
        raise CompareError("the two runs share no metric columns")
    metrics: t.Dict[str, t.Any] = {}
    for name in shared:
        metrics[name] = compare_metric(
            baseline[name], candidate[name], mean_tolerance, p10_tolerance
        )
    return {
        "metrics": metrics,
        "only_in_baseline": sorted(set(baseline) - set(candidate)),
        "only_in_candidate": sorted(set(candidate) - set(baseline)),
        "regressions": sorted(
            name for name, entry in metrics.items() if entry["flags"]
        ),
    }


def format_text_comparison(report_data: t.Dict[str, t.Any]) -> str:
    """Render the comparison as fixed-width text for terminal use."""
    lines = ["Ragas run comparison (baseline -> candidate)"]
    for name, entry in report_data["metrics"].items():
        flags = ",".join(entry["flags"]) if entry["flags"] else "ok"
        if "unscored" in entry["flags"]:
            lines.append(f"metric: {name}  [{flags}]")
            continue
        lines.append(
            f"metric: {name}  [{flags}]  mean {entry['baseline']['mean']} -> "
            f"{entry['candidate']['mean']} ({entry['mean_delta']:+})  "
            f"p10 {entry['baseline']['p10']} -> {entry['candidate']['p10']} "
            f"({entry['p10_delta']:+})"
        )
    if report_data["only_in_baseline"]:
        lines.append(f"only in baseline: {', '.join(report_data['only_in_baseline'])}")
    if report_data["only_in_candidate"]:
        lines.append(
            f"only in candidate: {', '.join(report_data['only_in_candidate'])}"
        )
    if report_data["regressions"]:
        lines.append(f"regressions: {', '.join(report_data['regressions'])}")
    else:
        lines.append("regressions: none")
    return "\n".join(lines)


def main(argv: t.Optional[t.Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two Ragas evaluation runs and flag regressions.",
    )
    parser.add_argument("baseline", type=Path, help="trusted results file (.json/.csv)")
    parser.add_argument("candidate", type=Path, help="new results file (.json/.csv)")
    parser.add_argument(
        "--mean-tolerance",
        type=float,
        default=0.0,
        help="allowed mean drop before flagging (default: 0.0)",
    )
    parser.add_argument(
        "--p10-tolerance",
        type=float,
        default=0.0,
        help="allowed p10 drop before flagging (default: 0.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit the comparison as JSON instead of text",
    )
    args = parser.parse_args(argv)
    try:
        comparison = compare_runs(
            load_metric_columns(args.baseline),
            load_metric_columns(args.candidate),
            args.mean_tolerance,
            args.p10_tolerance,
        )
    except CompareError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(comparison, indent=2, sort_keys=True))
    else:
        print(format_text_comparison(comparison))
    return 1 if comparison["regressions"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
