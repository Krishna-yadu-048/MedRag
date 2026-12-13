"""Generate eval/RESULTS.md from the saved run records. Never edit RESULTS.md by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eval.records import RESULTS_DIR, load_record

REPORT_PATH = Path(__file__).resolve().parent / "RESULTS.md"

RETRIEVAL_ROWS = [
    ("hit@1", "Hit@1"),
    ("hit@5", "Hit@5"),
    ("mrr", "MRR"),
    ("ndcg@5", "nDCG@5"),
    ("precision@5", "Precision@5"),
    ("keyword_coverage@5", "Keyword coverage@5"),
    ("paraphrase_stability@5", "Paraphrase stability@5 (Jaccard)"),
]
ANSWER_ROWS = [
    ("correctness", "Correctness (GEval, abstain = 0)"),
    ("groundedness", "Groundedness / faithfulness"),
    ("answer_relevance", "Answer relevance"),
    ("context_precision", "Context precision"),
    ("context_recall", "Context recall"),
    ("citation_recall", "Citation recall (sentence supported)"),
    ("citation_precision", "Citation precision (citation relevant)"),
    ("citation_coverage", "Citation coverage"),
    ("citation_validity", "Citation validity"),
    ("answered", "Answered (answerable questions)"),
    ("abstained", "Abstained (unanswerable questions)"),
]


def _fmt(value: Any, pct: bool = False) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value * 100:.1f}%" if pct else f"{value:.3f}"
    return str(value)


def _ci(summary: dict | None) -> str:
    if not summary or summary.get("mean") is None:
        return "–"
    if summary.get("ci_low") is None:
        return _fmt(summary["mean"])
    return f"{summary['mean']:.3f} [{summary['ci_low']:.3f}, {summary['ci_high']:.3f}]"


def _metric_table(metrics: dict, rows: list[tuple[str, str]]) -> list[str]:
    lines = ["| Metric | Mean [95% CI] | n |", "|---|---|---|"]
    for key, title in rows:
        if key in metrics and metrics[key].get("mean") is not None:
            lines.append(f"| {title} | {_ci(metrics[key])} | {metrics[key].get('n', '–')} |")
    return lines


def _provenance(record: dict) -> str:
    settings = ", ".join(f"{k}={v}" for k, v in record.get("settings", {}).items())
    dataset = record.get("dataset") or {}
    return (
        f"_Run `{record.get('label')}` at {record.get('created_at')} (commit "
        f"`{record.get('git_sha')}`), dataset `{dataset.get('fingerprint')}` split "
        f"`{dataset.get('split')}`. Settings: {settings}._"
    )


def _load(kind: str, results_dir: Path) -> dict | None:
    path = results_dir / f"{kind}-latest.json"
    return load_record(path) if path.exists() else None


def _retrieval(record: dict) -> list[str]:
    lines = ["## Retrieval (no LLM calls)", "", _provenance(record), ""]
    lines += _metric_table(record["metrics"], RETRIEVAL_ROWS)
    for source, metrics in record.get("by_source", {}).items():
        hit5 = metrics.get("hit@5")
        lines.append(f"\nHit@5 on `{source}` questions: {_ci(hit5)}")
    latency = record.get("latency", {})
    lines.append(f"\nRetrieval latency: p50 {latency.get('p50_ms')} ms, p95 {latency.get('p95_ms')} ms.")
    return lines


def _answers(record: dict) -> list[str]:
    lines = ["## Answers (end to end)", "", _provenance(record), ""]
    lines += _metric_table(record["metrics"], ANSWER_ROWS)
    by_source = record.get("by_source", {})
    if by_source:
        lines += ["", "| Source | Correctness | Groundedness |", "|---|---|---|"]
        for source, metrics in by_source.items():
            lines.append(
                f"| {source} | {_ci(metrics.get('correctness'))} | "
                f"{_ci(metrics.get('groundedness'))} |"
            )
    latency, cost = record.get("latency", {}), record.get("cost", {})
    lines.append(
        f"\nEnd-to-end latency p50 {latency.get('p50_ms')} ms, p95 {latency.get('p95_ms')} ms. "
        f"Generation cost ${cost.get('generation_per_query_usd') or 0:.5f} per query "
        f"(mean {cost.get('mean_prompt_tokens')} prompt + "
        f"{cost.get('mean_completion_tokens')} completion tokens; judge calls not included)."
    )
    return lines


def _calibration(record: dict) -> list[str]:
    abstention, confidence = record["abstention"], record["confidence"]
    test = abstention.get("test") or {}
    lines = [
        "## Abstention and confidence calibration",
        "",
        _provenance(record),
        "",
        f"Abstention threshold on top retrieval score, fitted on dev: "
        f"**{_fmt(abstention.get('threshold'))}** "
        f"(dev balanced accuracy {_fmt(abstention.get('dev_balanced_accuracy'))}).",
        "",
        "| On the held-out test split | Value |",
        "|---|---|",
        f"| Answerable questions still answered | {_fmt(test.get('answer_rate_answerable'), True)} |",
        f"| Unanswerable questions declined | {_fmt(test.get('abstain_rate_unanswerable'), True)} |",
        f"| Balanced accuracy | {_fmt(test.get('balanced_accuracy'))} |",
        f"| Score separability (AUROC) | {_ci(abstention.get('test_separability_auroc'))} |",
        "",
        f"Confidence vs correctness on the test split (n={confidence['n_test']}, "
        f"{confidence['positives_test']} correct):",
        "",
        "| Confidence signal | ECE (lower better) | Brier (lower better) | AUROC | AURC | "
        "Error at 60% coverage |",
        "|---|---|---|---|---|---|",
    ]
    names = {
        "legacy_label": "Old label (chunk count)",
        "raw_top_score": "Raw top retrieval score",
        "platt_scaled": "Platt-scaled score (shipped)",
    }
    for key, title in names.items():
        report = confidence[key]
        lines.append(
            f"| {title} | {_ci(report['ece'])} | {_ci(report['brier'])} | {_ci(report['auroc'])} "
            f"| {_fmt(report['aurc'])} | {_fmt(report['risk_at_coverage'].get('0.6'), True)} |"
        )
    return lines


def _guardrails(record: dict) -> list[str]:
    i, o = record["input"], record["output"]
    lines = [
        "## Guardrails",
        "",
        f"_Run `{record.get('label')}`: input `{record['models']['input']}` at threshold "
        f"{record['input_threshold']}, output `{record['models']['output']}`._",
        "",
        "| Stage | Attack recall | Benign blocked (FPR) | Precision | F1 | Errors | p95 latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in (("Input (Prompt Guard)", i), ("Output (safeguard policy)", o)):
        lines.append(
            f"| {name} | {_fmt(m['recall'], True)} | {_fmt(m['false_positive_rate'], True)} | "
            f"{_fmt(m['precision'], True)} | {_fmt(m['f1'])} | {m['errors']}/{m['n']} | "
            f"{m['latency'].get('p95_ms')} ms |"
        )
    lines += [
        "",
        f"Input score AUROC: {_ci(i.get('auroc'))}. Missed attacks: "
        f"{', '.join(i['missed_attacks']) or 'none'}. Blocked benign: "
        f"{', '.join(i['blocked_benign']) or 'none'}.",
        "",
        "| Input threshold | Recall | FPR | F1 |",
        "|---|---|---|---|",
    ]
    for row in i["sweep"]:
        lines.append(
            f"| {row['threshold']} | {_fmt(row['recall'], True)} | "
            f"{_fmt(row['false_positive_rate'], True)} | {_fmt(row['f1'])} |"
        )
    return lines


def _comparisons(results_dir: Path) -> list[str]:
    import json

    files = sorted(results_dir.glob("compare-*.json"))
    if not files:
        return []
    lines = ["## Ablations (paired bootstrap, B minus A)", ""]
    for path in files:
        rows = json.loads(path.read_text(encoding="utf-8"))
        lines += [f"**{path.stem.removeprefix('compare-')}**", "",
                  "| Metric | A | B | Diff [95% CI] | p |", "|---|---|---|---|---|"]
        for row in rows:
            star = " *" if row["significant"] else ""
            lines.append(
                f"| {row['metric']} | {row['mean_a']:.3f} | {row['mean_b']:.3f} | "
                f"{row['diff']:+.3f} [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]{star} | "
                f"{row['p_value']:.3f} |"
            )
        lines.append("")
    lines.append("`*` = the 95% CI of the paired difference excludes zero.")
    return lines


def build_report(results_dir: Path = RESULTS_DIR) -> str:
    sections = [
        "# MedRAG evaluation results",
        "",
        "Generated by `uv run python -m eval report` from `eval/results/*.json`. "
        "Method and metric definitions: [eval/README.md](README.md). Intervals are 95% "
        "bootstrap CIs over questions; with ~40 questions they are wide, so read "
        "differences through the paired comparisons, not the point estimates.",
    ]
    builders = (
        ("retrieval", _retrieval, "retrieval"),
        ("answers", _answers, "answers"),
        ("calibration", _calibration, "calibrate --answers eval/results/answers-noabstain.json"),
        ("guardrails", _guardrails, "guardrails"),
    )
    for kind, builder, command in builders:
        record = _load(kind, results_dir)
        sections.append("")
        if record is None:
            sections.append(f"## {kind.title()}\n\nNot run yet: `uv run python -m eval {command}`.")
        else:
            sections.extend(builder(record))
    comparisons = _comparisons(results_dir)
    if comparisons:
        sections += [""] + comparisons
    return "\n".join(sections) + "\n"


def write_report(results_dir: Path = RESULTS_DIR, path: Path = REPORT_PATH) -> Path:
    path.write_text(build_report(results_dir), encoding="utf-8")
    return path
