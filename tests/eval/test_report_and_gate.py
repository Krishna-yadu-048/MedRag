from __future__ import annotations

import json

from eval.gate import run_gate, update_baseline
from eval.records import save_record
from eval.report import build_report


def _record(kind, metrics, **extra):
    return {
        "kind": kind,
        "label": "latest",
        "created_at": "2026-12-13T00:00:00+00:00",
        "git_sha": "abc1234",
        "settings": {"similarity_top_k": 8},
        "dataset": {"fingerprint": "f00", "split": "all"},
        "metrics": {
            name: {"mean": mean, "ci_low": low, "ci_high": high, "n": 30}
            for name, (mean, low, high) in metrics.items()
        },
        "cases": [],
        **extra,
    }


def _retrieval(hit5=(0.9, 0.8, 0.97)):
    return _record(
        "retrieval",
        {"hit@5": hit5, "mrr": (0.7, 0.6, 0.8), "keyword_coverage@5": (0.8, 0.7, 0.9)},
        by_source={"guideline": {"hit@5": {"mean": 0.88, "ci_low": 0.8, "ci_high": 0.95}}},
        latency={"p50_ms": 20.0, "p95_ms": 45.0},
    )


def test_report_renders_present_and_missing_sections(tmp_path):
    save_record(_retrieval(), results_dir=tmp_path)
    (tmp_path / "compare-hybrid-vs-dense.json").write_text(json.dumps([
        {"metric": "mrr", "mean_a": 0.6, "mean_b": 0.7, "diff": 0.1, "ci_low": 0.02,
         "ci_high": 0.18, "p_value": 0.01, "n": 30, "significant": True}
    ]))

    report = build_report(tmp_path)

    assert "| Hit@5 | 0.900 [0.800, 0.970] | 30 |" in report
    assert "commit `abc1234`" in report
    assert "Not run yet: `uv run python -m eval answers`" in report
    assert "hybrid-vs-dense" in report and "+0.100 [+0.020, +0.180] *" in report


def test_gate_passes_then_flags_floor_and_baseline_regressions(tmp_path):
    config = tmp_path / "gate.json"
    baseline = tmp_path / "baseline.json"
    config.write_text(json.dumps({"retrieval": {"hit@5": 0.75, "mrr": 0.5}}))
    save_record(_retrieval(), results_dir=tmp_path)

    assert run_gate(["retrieval"], tmp_path, config, baseline) == []
    update_baseline(["retrieval"], tmp_path, config, baseline)
    assert json.loads(baseline.read_text())["retrieval"] == {"hit@5": 0.9, "mrr": 0.7}

    # Whole CI below the baseline mean -> regression, and below the floor too.
    save_record(_retrieval(hit5=(0.7, 0.6, 0.85)), results_dir=tmp_path)
    failures = run_gate(["retrieval"], tmp_path, config, baseline)
    assert any("below the floor" in f for f in failures)
    assert any("below baseline" in f for f in failures)


def test_gate_tolerates_noise_inside_the_ci(tmp_path):
    config = tmp_path / "gate.json"
    baseline = tmp_path / "baseline.json"
    config.write_text(json.dumps({"retrieval": {"hit@5": 0.5}}))
    baseline.write_text(json.dumps({"retrieval": {"hit@5": 0.9}}))
    save_record(_retrieval(hit5=(0.86, 0.75, 0.95)), results_dir=tmp_path)

    assert run_gate(["retrieval"], tmp_path, config, baseline) == []


def test_gate_reports_missing_results(tmp_path):
    failures = run_gate(["answers"], tmp_path, tmp_path / "none.json", tmp_path / "none2.json")
    assert failures and "no results" in failures[0]
