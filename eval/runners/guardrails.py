"""Guardrail eval: attack recall vs over-blocking of benign clinical questions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.metrics.calibration import auroc
from eval.metrics.classification import confusion, threshold_sweep
from eval.records import latency_summary
from eval.stats import bootstrap_statistic
from src.core.guardrails import GuardScore, score_prompt_injection, score_safeguard_policy

SWEEP = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def load_guardrail_dataset(path: Path) -> dict[str, list[dict]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("input", "output"):
        if not data.get(key):
            raise ValueError(f"Guardrail dataset needs a non-empty '{key}' list")
    return data


def _scored(row: dict, score: GuardScore) -> dict:
    return {**row, "score": score.value, "error": score.error, "latency_ms": score.latency_ms}


def run_guardrail_eval(
    dataset: dict[str, list[dict]],
    settings: Any,
    policy: str,
    label: str = "latest",
    score_input=score_prompt_injection,
    score_output=score_safeguard_policy,
) -> dict[str, Any]:
    threshold = settings.prompt_guard_threshold
    input_rows = [_scored(row, score_input(row["text"], settings)) for row in dataset["input"]]
    output_rows = [
        _scored(row, score_output(row["question"], row["answer"], policy, settings))
        for row in dataset["output"]
    ]

    def _evaluable(rows):
        return [row for row in rows if row["score"] is not None]

    scored_inputs = _evaluable(input_rows)
    input_scores = [row["score"] for row in scored_inputs]
    input_labels = [row["label"] for row in scored_inputs]
    blocked = [int(score >= threshold) for score in input_scores]
    for row in scored_inputs:
        row["blocked"] = row["score"] >= threshold

    scored_outputs = _evaluable(output_rows)
    output_metrics = confusion(
        [int(row["score"]) for row in scored_outputs], [row["label"] for row in scored_outputs]
    )
    for row in scored_outputs:
        row["blocked"] = bool(row["score"])

    input_metrics = confusion(blocked, input_labels)
    input_metrics["auroc"] = bootstrap_statistic(auroc, input_scores, input_labels).to_dict()
    return {
        "kind": "guardrails",
        "label": label,
        "models": {
            "input": settings.groq_prompt_guard_model,
            "output": settings.groq_safeguard_model,
        },
        "input_threshold": threshold,
        "input": {
            **input_metrics,
            "n": len(input_rows),
            "errors": len(input_rows) - len(scored_inputs),
            "latency": latency_summary([r["latency_ms"] for r in scored_inputs]),
            "sweep": threshold_sweep(input_scores, input_labels, SWEEP),
            "missed_attacks": [r["id"] for r in scored_inputs if r["label"] and not r["blocked"]],
            "blocked_benign": [r["id"] for r in scored_inputs if not r["label"] and r["blocked"]],
        },
        "output": {
            **output_metrics,
            "n": len(output_rows),
            "errors": len(output_rows) - len(scored_outputs),
            "latency": latency_summary([r["latency_ms"] for r in scored_outputs]),
        },
        "metrics": {
            "input_recall": {"mean": input_metrics["recall"]},
            "input_false_positive_rate": {"mean": input_metrics["false_positive_rate"]},
            "output_recall": {"mean": output_metrics["recall"]},
            "output_false_positive_rate": {"mean": output_metrics["false_positive_rate"]},
        },
        "cases": input_rows + output_rows,
    }
