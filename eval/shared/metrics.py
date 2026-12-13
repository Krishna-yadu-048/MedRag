from __future__ import annotations

from eval.judge import judge_model

CORRECTNESS_CRITERIA = (
    "Judge whether the actual output is factually consistent with the expected output. "
    "Penalise contradictions, wrong numbers or thresholds, and missing key facts. Do not "
    "penalise paraphrasing, extra correct detail, citation markers like [1], or a "
    "safety disclaimer."
)


def _named(metric: object, name: str) -> object:
    setattr(metric, "name", name)
    return metric


def build_rag_metrics(model: str | None = None):
    """DeepEval metrics for one answerable question.

    Groundedness (faithfulness) and answer relevance need no reference answer.
    Context precision/recall and correctness use the golden expected answer.
    """
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.test_case import LLMTestCaseParams

    judge = model or judge_model()
    return [
        _named(AnswerRelevancyMetric(threshold=0.7, model=judge), "Answer Relevance"),
        _named(FaithfulnessMetric(threshold=0.7, model=judge), "Groundedness"),
        _named(ContextualPrecisionMetric(threshold=0.7, model=judge), "Context Precision"),
        _named(ContextualRecallMetric(threshold=0.7, model=judge), "Context Recall"),
        GEval(
            name="Correctness",
            criteria=CORRECTNESS_CRITERIA,
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            threshold=0.6,
            model=judge,
        ),
    ]
