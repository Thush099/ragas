"""Tests for scripts/ragas_result_report.py, a standalone distribution
report for EvaluationResult scores (no Ragas or LLM required)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import typing as t
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "ragas_result_report.py"
_spec = importlib.util.spec_from_file_location("ragas_result_report", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)


def write_json(tmp_path: Path, payload: t.Any, name: str = "results.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_csv(tmp_path: Path, text: str, name: str = "results.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


class TestLoading:
    def test_loads_bare_scores_list(self, tmp_path: Path) -> None:
        path = write_json(tmp_path, [{"faithfulness": 0.5}, {"faithfulness": 1.0}])
        assert report.load_scores_json(path) == [
            {"faithfulness": 0.5},
            {"faithfulness": 1.0},
        ]

    def test_loads_scores_envelope(self, tmp_path: Path) -> None:
        path = write_json(tmp_path, {"scores": [{"a": 0.1}], "name": "run-1"})
        assert report.load_scores_json(path) == [{"a": 0.1}]

    def test_loads_csv_with_missing_cells(self, tmp_path: Path) -> None:
        path = write_csv(tmp_path, "faithfulness,answer_relevancy\n0.5,0.9\n,\n0.7,0.1\n")
        columns = report.load_scores_csv(path)
        assert columns["faithfulness"] == [0.5, None, 0.7]
        assert columns["answer_relevancy"] == [0.9, None, 0.1]

    @pytest.mark.parametrize(
        "payload, message",
        [
            ("not json {", "malformed JSON"),
            ("42", "expected a list"),
            ('{"scores": 3}', "expected a list"),
            ('[42]', "not a score dict"),
            ("[{}]", "no metric columns"),
        ],
    )
    def test_rejects_invalid_json(self, tmp_path: Path, payload: str, message: str) -> None:
        path = tmp_path / "bad.json"
        path.write_text(payload, encoding="utf-8")
        with pytest.raises(report.ReportError, match=message):
            report.load_scores_json(path)

    def test_rejects_invalid_csv(self, tmp_path: Path) -> None:
        empty = write_csv(tmp_path, "")
        with pytest.raises(report.ReportError, match="empty CSV"):
            report.load_scores_csv(empty)

        non_numeric = write_csv(tmp_path, "a\nnot-a-number\n", "nan.csv")
        with pytest.raises(report.ReportError, match="not numeric"):
            report.load_scores_csv(non_numeric)

        header_only = write_csv(tmp_path, "a\n", "header.csv")
        with pytest.raises(report.ReportError, match="no data rows"):
            report.load_scores_csv(header_only)

    def test_rejects_missing_and_unknown_files(self, tmp_path: Path) -> None:
        with pytest.raises(report.ReportError, match="file not found"):
            report.load_scores(tmp_path / "missing.json")

        other = tmp_path / "results.xlsx"
        other.write_text("x", encoding="utf-8")
        with pytest.raises(report.ReportError, match="unsupported format"):
            report.load_scores(other)


class TestStatistics:
    def test_summary_matches_statistics_module(self) -> None:
        values = [0.1, 0.4, 0.4, 0.6, 0.9]
        summary = report.metric_summary(values)
        assert summary["count"] == 5
        assert summary["missing"] == 0
        assert summary["mean"] == pytest.approx(0.48)
        assert summary["median"] == pytest.approx(0.4)
        assert summary["min"] == pytest.approx(0.1)
        assert summary["max"] == pytest.approx(0.9)
        assert summary["spread"] == pytest.approx(
            report._percentile(values, 90.0) - report._percentile(values, 10.0)
        )

    def test_summary_excludes_and_counts_missing(self) -> None:
        summary = report.metric_summary([0.2, None, 0.6])
        assert summary["count"] == 2
        assert summary["missing"] == 1
        assert summary["mean"] == pytest.approx(0.4)

    def test_single_sample_has_zero_stdev(self) -> None:
        summary = report.metric_summary([0.5])
        assert summary["count"] == 1
        assert summary["stdev"] == 0.0

    def test_all_missing_metric_reports_no_scores(self) -> None:
        assert report.metric_summary([None, None]) == {"count": 0, "missing": 2}

    def test_worst_samples_orders_by_value_then_index(self) -> None:
        values = [0.9, 0.2, 0.2, 0.7, None]
        assert report.worst_samples(values, top_k=3) == [(1, 0.2), (2, 0.2), (3, 0.7)]
        assert report.worst_samples(values, top_k=99) == [
            (1, 0.2),
            (2, 0.2),
            (3, 0.7),
            (0, 0.9),
        ]

    def test_percentile_bounds(self) -> None:
        assert report._percentile([1.0, 2.0, 3.0], 0.0) == pytest.approx(1.0)
        assert report._percentile([1.0, 2.0, 3.0], 100.0) == pytest.approx(3.0)
        assert report._percentile([5.0], 50.0) == pytest.approx(5.0)


class TestBuildReport:
    def test_report_shape_and_json_serializable(self) -> None:
        scores = [
            {"faithfulness": 0.1, "answer_relevancy": 0.9},
            {"faithfulness": 0.8, "answer_relevancy": 0.7},
        ]
        built = report.build_report(scores, top_k=1)
        assert built["rows"] == 2
        assert set(built["metrics"]) == {"faithfulness", "answer_relevancy"}
        assert built["metrics"]["faithfulness"]["worst_samples"] == [
            {"row": 0, "value": 0.1}
        ]
        json.dumps(built)  # must be serializable

    def test_rejects_bad_top_k_and_empty_columns(self) -> None:
        with pytest.raises(report.ReportError, match="--top-k"):
            report.build_report([{"a": 1.0}], top_k=0)
        with pytest.raises(report.ReportError, match="not numeric"):
            report.build_report([{"a": "high"}], top_k=1)

    def test_non_numeric_value_is_rejected_with_metric_and_row(self) -> None:
        with pytest.raises(report.ReportError, match="metric 'a' row 1"):
            report.build_report([{"a": 1.0}, {"a": "oops"}], top_k=1)


class TestCli:
    def test_main_text_and_json_outputs(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        path = write_json(tmp_path, [{"faithfulness": 0.3}, {"faithfulness": 0.6}])

        assert report.main([str(path)]) == 0
        text = capsys.readouterr().out
        assert "2 samples" in text
        assert "metric: faithfulness" in text
        assert "worst row 0: 0.3" in text

        assert report.main([str(path), "--json", "--top-k", "1"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["metrics"]["faithfulness"]["count"] == 2

    def test_main_reports_errors_and_exits_1(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{", encoding="utf-8")
        assert report.main([str(path)]) == 1
        assert "error:" in capsys.readouterr().err

    def test_script_runs_as_a_process(self, tmp_path: Path) -> None:
        path = write_csv(tmp_path, "faithfulness\n0.4\n0.8\n")
        proc = subprocess.run(
            [sys.executable, str(_SCRIPT_PATH), str(path), "--top-k", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "metric: faithfulness" in proc.stdout
