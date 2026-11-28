#!/usr/bin/env python3
"""Standalone distribution report for Ragas evaluation results.

Ragas' ``EvaluationResult.scores`` is a list of per-sample metric dicts
(``[{"faithfulness": 0.8, ...}, ...]``) and ``EvaluationResult.to_pandas()``
yields the same table as CSV-friendly columns. This script turns either
format into a distribution report: per-metric mean, median, spread and the
lowest-scoring samples, so a regression hides nowhere in an average.

No LLM calls, no Ragas import, and only the standard library are required,
so it runs anywhere a results file exists::

    python scripts/ragas_result_report.py results.json
    python scripts/ragas_result_report.py results.csv --top-k 3 --json

Exit codes: 0 on success, 1 on invalid or unreadable input.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import typing as t
from pathlib import Path


class ReportError(ValueError):
    """Raised when a results file cannot be parsed or holds no usable scores."""


def _percentile(values: t.Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile for a non-empty sequence (deterministic)."""
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"percentile out of range: {pct}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def load_scores_json(path: Path) -> t.List[t.Dict[str, t.Any]]:
    """Load ``EvaluationResult.scores`` JSON: a bare list of dicts or a
    ``{"scores": [...]}`` envelope."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReportError(f"{path}: malformed JSON ({exc.msg})") from exc
    if isinstance(payload, dict):
        payload = payload.get("scores")
    if not isinstance(payload, list):
        raise ReportError(
            f"{path}: expected a list of per-sample score dicts, got {type(payload).__name__}"
        )
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise ReportError(f"{path}: row {index} is not a score dict")
        if not row:
            raise ReportError(f"{path}: row {index} has no metric columns")
    return payload


def load_scores_csv(path: Path) -> t.Dict[str, t.List[t.Optional[float]]]:
    """Load a CSV with one metric column (as produced by ``to_pandas()``),
    keeping missing cells as ``None``."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ReportError(f"{path}: empty CSV (no header row)")
        columns: t.Dict[str, t.List[t.Optional[float]]] = {
            name: [] for name in reader.fieldnames
        }
        for line_no, row in enumerate(reader, start=2):
            for name in reader.fieldnames:
                raw = (row.get(name) or "").strip()
                if raw == "":
                    columns[name].append(None)
                    continue
                try:
                    columns[name].append(float(raw))
                except ValueError as exc:
                    raise ReportError(
                        f"{path}: line {line_no} column {name!r} is not numeric: {raw!r}"
                    ) from exc
    if not any(columns.values()):
        raise ReportError(f"{path}: CSV has a header but no data rows")
    return columns


def _numeric_columns(
    scores: t.Union[
        t.List[t.Dict[str, t.Any]], t.Dict[str, t.List[t.Optional[float]]]
    ],
) -> t.Dict[str, t.List[t.Optional[float]]]:
    """Normalize both input shapes to columnar metric -> optional floats."""
    if isinstance(scores, dict):
        return scores
    columns: t.Dict[str, t.List[t.Optional[float]]] = {}
    for row in scores:
        for key, value in row.items():
            columns.setdefault(key, []).append(value)
    for key, values in columns.items():
        for index, value in enumerate(values):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ReportError(f"metric {key!r} row {index} is not numeric: {value!r}")
            values[index] = float(value)
    return columns


def metric_summary(values: t.Sequence[t.Optional[float]]) -> t.Dict[str, t.Any]:
    """Summary statistics for one metric; missing values are excluded and counted."""
    present = [v for v in values if v is not None]
    summary: t.Dict[str, t.Any] = {
        "count": len(present),
        "missing": len(values) - len(present),
    }
    if not present:
        return summary
    summary.update(
        {
            "mean": round(statistics.fmean(present), 6),
            "median": round(statistics.median(present), 6),
            "stdev": round(statistics.stdev(present), 6) if len(present) > 1 else 0.0,
            "min": min(present),
            "max": max(present),
            "p10": round(_percentile(present, 10.0), 6),
            "p90": round(_percentile(present, 90.0), 6),
        }
    )
    summary["spread"] = round(summary["p90"] - summary["p10"], 6)
    return summary


def worst_samples(
    values: t.Sequence[t.Optional[float]], top_k: int
) -> t.List[t.Tuple[int, float]]:
    """The ``top_k`` lowest-scoring samples as ``(row_index, value)``, ties by index."""
    present = [
        (index, float(value))
        for index, value in enumerate(values)
        if value is not None
    ]
    present.sort(key=lambda pair: (pair[1], pair[0]))
    return present[:top_k]


def build_report(
    scores: t.Union[
        t.List[t.Dict[str, t.Any]], t.Dict[str, t.List[t.Optional[float]]]
    ],
    top_k: int,
) -> t.Dict[str, t.Any]:
    """Build the full report as a JSON-serializable dict."""
    if top_k < 1:
        raise ReportError(f"--top-k must be >= 1, got {top_k}")
    columns = _numeric_columns(scores)
    if not columns:
        raise ReportError("no metric columns found")
    metrics: t.Dict[str, t.Any] = {}
    for name in sorted(columns):
        values = columns[name]
        entry = metric_summary(values)
        if entry["count"]:
            entry["worst_samples"] = [
                {"row": index, "value": value}
                for index, value in worst_samples(values, top_k)
            ]
        metrics[name] = entry
    return {"metrics": metrics, "rows": len(next(iter(columns.values())))}


def format_text_report(report: t.Dict[str, t.Any]) -> str:
    """Render the report as fixed-width text for terminal use."""
    lines = [f"Ragas result distribution report ({report['rows']} samples)"]
    for name, entry in report["metrics"].items():
        lines.append("")
        lines.append(f"metric: {name}")
        if not entry["count"]:
            lines.append("  no scored samples")
            continue
        lines.append(
            "  n={count} missing={missing} mean={mean} median={median} stdev={stdev}".format(
                **entry
            )
        )
        lines.append(
            "  min={min} p10={p10} p90={p90} max={max} spread={spread}".format(**entry)
        )
        for sample in entry.get("worst_samples", []):
            lines.append(f"  worst row {sample['row']}: {sample['value']}")
    return "\n".join(lines)


def load_scores(path: Path) -> t.Union[
    t.List[t.Dict[str, t.Any]], t.Dict[str, t.List[t.Optional[float]]]
]:
    """Load scores from a JSON or CSV file chosen by suffix."""
    if not path.is_file():
        raise ReportError(f"{path}: file not found")
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_scores_json(path)
    if suffix == ".csv":
        return load_scores_csv(path)
    raise ReportError(f"{path}: unsupported format {suffix!r} (expected .json or .csv)")


def main(argv: t.Optional[t.Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distribution report for Ragas evaluation results.",
    )
    parser.add_argument("path", type=Path, help="results file (.json or .csv)")
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="lowest-scoring samples to list per metric (default: 3)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit the report as JSON instead of text",
    )
    args = parser.parse_args(argv)
    try:
        report = build_report(load_scores(args.path), args.top_k)
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_text_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
