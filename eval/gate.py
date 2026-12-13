"""Regression gate for CI.

A run fails when a metric's mean is below its floor (eval/gate_config.json), or when
its whole 95% CI sits below the committed baseline (eval/baseline.json). Using the
CI instead of the raw mean keeps a ~40-question set from failing on noise.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.records import RESULTS_DIR, load_record

EVAL_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EVAL_DIR / "gate_config.json"
BASELINE_PATH = EVAL_DIR / "baseline.json"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check(
    kind: str,
    record: dict[str, Any],
    floors: dict[str, float],
    baseline: dict[str, float],
) -> list[str]:
    failures = []
    for name, floor in floors.items():
        summary = record["metrics"].get(name)
        if not summary or summary.get("mean") is None:
            failures.append(f"{kind}.{name}: missing from the run")
            continue
        mean, high = summary["mean"], summary.get("ci_high", summary["mean"])
        if mean < floor:
            failures.append(f"{kind}.{name}: {mean:.3f} is below the floor {floor:.3f}")
        reference = baseline.get(name)
        if reference is not None and high is not None and high < reference:
            failures.append(
                f"{kind}.{name}: 95% CI upper bound {high:.3f} is below baseline {reference:.3f}"
            )
    return failures


def run_gate(
    kinds: list[str],
    results_dir: Path = RESULTS_DIR,
    config_path: Path = CONFIG_PATH,
    baseline_path: Path = BASELINE_PATH,
) -> list[str]:
    config, baseline = _read_json(config_path), _read_json(baseline_path)
    failures: list[str] = []
    for kind in kinds:
        path = results_dir / f"{kind}-latest.json"
        if not path.exists():
            failures.append(f"{kind}: no results at {path}")
            continue
        failures += check(kind, load_record(path), config.get(kind, {}), baseline.get(kind, {}))
    return failures


def update_baseline(
    kinds: list[str],
    results_dir: Path = RESULTS_DIR,
    config_path: Path = CONFIG_PATH,
    baseline_path: Path = BASELINE_PATH,
) -> dict[str, Any]:
    config, baseline = _read_json(config_path), _read_json(baseline_path)
    for kind in kinds:
        record = load_record(results_dir / f"{kind}-latest.json")
        baseline[kind] = {
            name: round(record["metrics"][name]["mean"], 4)
            for name in config.get(kind, {})
            if record["metrics"].get(name, {}).get("mean") is not None
        }
        baseline[f"{kind}_source"] = {"git_sha": record.get("git_sha"), "label": record["label"]}
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    return baseline
