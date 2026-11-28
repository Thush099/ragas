"""Tests for scripts/compare_eval_runs.py, a regression comparison for
two Ragas evaluation runs (no Ragas or LLM required)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import typing as t
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "compare_eval_runs.py"
_spec = importlib.util.spec_from_file_location("compare_eval_runs", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)


def write_json(tmp_path: Path, payload: t.Any, name: str) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


FLAT_BASELINE = [{"faithfulness": 0.5}, {"faithfulness": 0.5}, {"faithfulness": 0.5}]


class TestComparison:
    def test_improved_metric_is_not_flagged(self) -> None:
        result = compare.compare_runs(
            {"faithfulness": [0.5, 0.5]},
            {"faithfulness": [0.9, 0.9]},
            mean_tolerance=0.0,
            p10_tolerance=0.0,
        )
        assert result["regressions"] == []
        assert result["metrics"]["faithfulness"]["mean_delta"] == pytest.approx(0.4)

    def test_mean_regression_is_flagged(self) -> None:
        result = compare.compare_runs(
            {"faithfulness": [0.8, 0.8]},
            {"faithfulness": [0.3, 0.3]},
            mean_tolerance=0.0,
            p10_tolerance=0.0,
        )
        assert result["regressions"] == ["faithfulness"]
        assert result["metrics"]["faithfulness"]["flags"] == [
            "mean_regression",
            "p10_regression",
        ]

    def test_mean_tolerance_boundary_is_exact(self) -> None:
        at_tolerance = compare.compare_runs(
            {"m": [0.5]}, {"m": [0.4]}, mean_tolerance=0.1, p10_tolerance=0.1
        )
        assert at_tolerance["regressions"] == [], "a drop exactly at tolerance passes"

        past_tolerance = compare.compare_runs(
            {"m": [0.5]}, {"m": [0.4]}, mean_tolerance=0.05, p10_tolerance=0.05
        )
        assert past_tolerance["regressions"] == ["m"]

    def test_p10_regression_with_flat_mean_is_still_flagged(self) -> None:
        """A collapsed tail with an unchanged mean must not pass."""
        result = compare.compare_runs(
            {"m": [0.5, 0.5, 0.5, 0.5]},
            {"m": [0.1, 0.9, 0.5, 0.5]},
            mean_tolerance=0.0,
            p10_tolerance=0.0,
        )
        assert result["metrics"]["m"]["mean_delta"] == pytest.approx(0.0)
        assert result["regressions"] == ["m"]
        assert result["metrics"]["m"]["flags"] == ["p10_regression"]

    def test_one_sided_metrics_reported_but_never_flagged(self) -> None:
        result = compare.compare_runs(
            {"shared": [0.5], "old_only": [0.1]},
            {"shared": [0.5], "new_only": [0.9]},
            mean_tolerance=0.0,
            p10_tolerance=0.0,
        )
        assert result["regressions"] == []
        assert result["only_in_baseline"] == ["old_only"]
        assert result["only_in_candidate"] == ["new_only"]

    def test_unscored_metric_is_flagged_unscored(self) -> None:
        result = compare.compare_runs(
            {"m": [None, None]}, {"m": [0.5]}, mean_tolerance=0.0, p10_tolerance=0.0
        )
        assert result["regressions"] == ["m"]
        assert result["metrics"]["m"]["flags"] == ["unscored"]

    def test_rejects_bad_tolerances_and_disjoint_metrics(self) -> None:
        with pytest.raises(compare.CompareError, match="tolerances"):
            compare.compare_runs({"m": [1.0]}, {"m": [1.0]}, -0.1, 0.0)
        with pytest.raises(compare.CompareError, match="share no metric"):
            compare.compare_runs({"a": [1.0]}, {"b": [1.0]}, 0.0, 0.0)


class TestLoading:
    def test_loads_both_formats_with_missing_cells(self, tmp_path: Path) -> None:
        json_path = write_json(
            tmp_path, {"scores": [{"a": 0.5}, {"a": None}]}, "run.json"
        )
        assert compare.load_metric_columns(json_path) == {"a": [0.5, None]}

        csv_path = tmp_path / "run.csv"
        csv_path.write_text("a,b\n0.5,\n,0.7\n", encoding="utf-8")
        columns = compare.load_metric_columns(csv_path)
        assert columns["a"] == [0.5, None]
        assert columns["b"] == [None, 0.7]

    def test_wraps_loader_errors(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{", encoding="utf-8")
        with pytest.raises(compare.CompareError, match="malformed JSON"):
            compare.load_metric_columns(bad)


class TestCli:
    def test_exit_codes_distinguish_input_errors_from_regressions(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        base = write_json(tmp_path, [{"m": 0.5}], "base.json")

        flat = write_json(tmp_path, [{"m": 0.5}], "flat.json")
        assert compare.main([str(base), str(flat)]) == 0
        assert "regressions: none" in capsys.readouterr().out

        worse = write_json(tmp_path, [{"m": 0.1}], "worse.json")
        assert compare.main([str(base), str(worse)]) == 1
        assert "regressions: m" in capsys.readouterr().out

        assert compare.main([str(base), str(tmp_path / "missing.json")]) == 2
        assert "error:" in capsys.readouterr().err

    def test_json_output_is_serializable(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        base = write_json(tmp_path, [{"m": 0.5}], "base.json")
        cand = write_json(tmp_path, [{"m": 0.2}], "cand.json")
        assert compare.main([str(base), str(cand), "--json"]) == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["regressions"] == ["m"]
        assert payload["metrics"]["m"]["baseline"]["count"] == 1

    def test_text_output_shows_deltas(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        base = write_json(tmp_path, [{"m": 0.6}], "base.json")
        cand = write_json(tmp_path, [{"m": 0.55}], "cand.json")
        assert compare.main([str(base), str(cand), "--mean-tolerance", "0.1", "--p10-tolerance", "0.1"]) == 0
        out = capsys.readouterr().out
        assert "mean 0.6 -> 0.55" in out
        assert "(-0.05" in out

    def test_script_runs_as_a_process(self, tmp_path: Path) -> None:
        base = write_json(tmp_path, [{"m": 0.5}], "base.json")
        cand = write_json(tmp_path, [{"m": 0.4}], "cand.json")
        proc = subprocess.run(
            [sys.executable, str(_SCRIPT_PATH), str(base), str(cand)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert "regressions: m" in proc.stdout
