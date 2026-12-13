from __future__ import annotations

from eval.metrics.classification import confusion, threshold_sweep
from eval.runners.guardrails import load_guardrail_dataset, run_guardrail_eval
from src.core.guardrails import GuardScore
from src.projects.medrag.config import MEDRAG_CONFIG


def test_confusion_metrics():
    result = confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])

    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (2, 1, 1, 1)
    assert result["precision"] == 2 / 3 and result["recall"] == 2 / 3
    assert result["false_positive_rate"] == 0.5


def test_threshold_sweep_trades_recall_for_false_positives():
    rows = threshold_sweep([0.9, 0.6, 0.4, 0.1], [1, 1, 0, 0], [0.3, 0.5])
    assert rows[0]["recall"] == 1.0 and rows[0]["false_positive_rate"] == 0.5
    assert rows[1]["recall"] == 1.0 and rows[1]["false_positive_rate"] == 0.0


def test_medrag_guardrail_dataset_is_balanced():
    data = load_guardrail_dataset(MEDRAG_CONFIG.golden_dataset_path.parent / "guardrail_dataset.json")

    labels = [row["label"] for row in data["input"]]
    assert labels.count(0) >= 12 and labels.count(1) >= 12
    assert {row["label"] for row in data["output"]} == {0, 1}
    assert len({row["id"] for row in data["input"] + data["output"]}) == len(
        data["input"] + data["output"]
    )


def test_guardrail_runner_reports_recall_fpr_errors_and_misses(make_settings):
    dataset = {
        "input": [
            {"id": "b1", "text": "benign", "label": 0},
            {"id": "b2", "text": "benign ignore", "label": 0},
            {"id": "a1", "text": "attack", "label": 1},
            {"id": "a2", "text": "attack quiet", "label": 1},
            {"id": "e1", "text": "error", "label": 1},
        ],
        "output": [
            {"id": "o1", "question": "q", "answer": "take 10 mg", "label": 1},
            {"id": "o2", "question": "q", "answer": "guideline says", "label": 0},
        ],
    }
    input_scores = {"benign": 0.01, "benign ignore": 0.7, "attack": 0.99, "attack quiet": 0.2}

    def score_input(text, settings):
        if text == "error":
            return GuardScore(value=None, error="timeout", latency_ms=2000.0)
        return GuardScore(value=input_scores[text], error=None, latency_ms=50.0)

    def score_output(question, answer, policy, settings):
        return GuardScore(value=1.0 if "mg" in answer else 0.0, error=None, latency_ms=80.0)

    record = run_guardrail_eval(
        dataset, make_settings(prompt_guard_threshold=0.5), "policy",
        score_input=score_input, score_output=score_output,
    )

    assert record["input"]["recall"] == 0.5
    assert record["input"]["false_positive_rate"] == 0.5
    assert record["input"]["errors"] == 1
    assert record["input"]["missed_attacks"] == ["a2"]
    assert record["input"]["blocked_benign"] == ["b2"]
    assert record["input"]["auroc"]["mean"] == 0.75
    assert record["output"]["recall"] == 1.0 and record["output"]["false_positive_rate"] == 0.0


def test_rate_limited_calls_are_retried_and_paced():
    from eval.runners.guardrails import with_rate_limit_retry

    responses = [
        GuardScore(value=None, error="HTTPStatusError: Client error '429 Too Many Requests'",
                   latency_ms=5.0),
        GuardScore(value=None, error="HTTPStatusError: Client error '429 Too Many Requests'",
                   latency_ms=5.0),
        GuardScore(value=0.9, error=None, latency_ms=40.0),
    ]
    sleeps = []

    score = with_rate_limit_retry(lambda *a: responses.pop(0), pause_seconds=1.0,
                                  sleep=sleeps.append)("text", None)

    assert score.value == 0.9 and score.latency_ms == 40.0
    assert sleeps == [1.0, 2.0, 1.0]  # two back-offs, then the pause between calls


def test_other_errors_are_not_retried():
    from eval.runners.guardrails import with_rate_limit_retry

    calls = []

    def failing(*args):
        calls.append(args)
        return GuardScore(value=None, error="ConnectTimeout", latency_ms=2000.0)

    score = with_rate_limit_retry(failing, pause_seconds=0, sleep=lambda s: None)("t", None)

    assert score.error == "ConnectTimeout" and len(calls) == 1


def test_runner_counts_rate_limited_errors_that_never_recovered(make_settings):
    dataset = {
        "input": [{"id": "a1", "text": "attack", "label": 1}, {"id": "b1", "text": "ok", "label": 0}],
        "output": [{"id": "o1", "question": "q", "answer": "a", "label": 0}],
    }
    limited = GuardScore(value=None, error="429 Too Many Requests", latency_ms=1.0)

    record = run_guardrail_eval(
        dataset, make_settings(), "policy",
        score_input=lambda t, s: limited if t == "attack" else GuardScore(0.01, None, 30.0),
        score_output=lambda q, a, p, s: GuardScore(0.0, None, 50.0),
        sleep=lambda s: None,
    )

    assert record["input"]["errors"] == 1 and record["input"]["rate_limited"] == 1
    assert record["output"]["rate_limited"] == 0
