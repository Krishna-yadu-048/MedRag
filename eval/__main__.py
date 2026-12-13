"""MedRAG eval CLI.

    uv run python -m eval retrieval [--split all|dev|test] [--label NAME]
    uv run python -m eval answers [--split ...] [--label NAME] [--limit N] [--no-deepeval]
    uv run python -m eval calibrate --answers eval/results/answers-noabstain.json [--write]
    uv run python -m eval guardrails            (needs GROQ_API_KEY)
    uv run python -m eval report
    uv run python -m eval gate [--kinds retrieval answers] [--update-baseline]
    uv run python -m eval compare eval/results/retrieval-a.json eval/results/retrieval-b.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.dataset import load_golden, select
from eval.records import load_record, save_record
from eval.stats import paired_bootstrap


def _service():
    from src.core.service import RAGService

    service = RAGService.from_project_name()
    if not service.collection_ready():
        raise SystemExit(
            f"Collection '{service.config.collection_name}' is missing. "
            "Run: uv run python -m src.cli index --project medrag"
        )
    return service


def _print_metrics(record: dict, names: list[str] | None = None) -> None:
    for name, summary in record["metrics"].items():
        if names and name not in names:
            continue
        if summary["mean"] is None:
            continue
        print(
            f"  {name:<28} {summary['mean']:.3f}  "
            f"[{summary['ci_low']:.3f}, {summary['ci_high']:.3f}]  n={summary['n']}"
        )


def cmd_retrieval(args: argparse.Namespace) -> None:
    from eval.runners.retrieval import run_retrieval_eval

    service = _service()
    path = service.config.golden_dataset_path
    items = select(load_golden(path), split=args.split)
    record = run_retrieval_eval(service, items, label=args.label, split=args.split, dataset_path=path)
    saved = save_record(record)
    print(f"Retrieval eval on {len(items)} questions -> {saved}")
    _print_metrics(record, ["hit@1", "hit@5", "mrr", "ndcg@5", "keyword_coverage@5",
                            "paraphrase_stability@5"])
    print(f"  latency: {record['latency']}")


def cmd_answers(args: argparse.Namespace) -> None:
    from eval.judge import openai_judge
    from eval.runners.answers import run_answer_eval
    from eval.shared.metrics import build_rag_metrics

    service = _service()
    path = service.config.golden_dataset_path
    items = select(load_golden(path), split=args.split)
    if args.limit:
        items = items[: args.limit]
    record = run_answer_eval(
        service,
        items,
        label=args.label,
        split=args.split,
        dataset_path=path,
        metrics_factory=None if args.no_deepeval else build_rag_metrics,
        judge=None if args.no_judge else openai_judge(),
    )
    saved = save_record(record)
    print(f"Answer eval on {len(items)} questions -> {saved}")
    _print_metrics(record)
    print(f"  latency: {record['latency']}\n  cost: {record['cost']}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    from eval.runners.calibration import run_calibration
    from src.core.confidence import calibration_path
    from src.core.service import RAGService

    service = RAGService.from_project_name()
    answers = load_record(Path(args.answers))
    record, calibration = run_calibration(answers, query_mode=service.settings.query_mode)
    record["label"] = args.label
    saved = save_record(record)
    abstention, confidence = record["abstention"], record["confidence"]
    print(f"Calibration -> {saved}")
    print(f"  abstain threshold (fit on dev): {abstention['threshold']}")
    print(f"  test behaviour: {abstention['test']}")
    for name in ("legacy_label", "raw_top_score", "platt_scaled"):
        report = confidence[name]
        print(f"  {name:<14} ECE={report['ece']['mean']:.3f} Brier={report['brier']['mean']:.3f} "
              f"AUROC={report['auroc']['mean']}")
    if args.write:
        path = calibration_path(service.config.data_dir)
        path.write_text(calibration.to_json(), encoding="utf-8")
        print(f"  wrote {path} (restart the API to load it)")


def cmd_guardrails(args: argparse.Namespace) -> None:
    from eval.runners.guardrails import load_guardrail_dataset, run_guardrail_eval
    from src.core.service import RAGService

    service = RAGService.from_project_name()
    if not service.settings.groq_api_key:
        raise SystemExit("GROQ_API_KEY is not set; the guardrails are disabled.")
    dataset_path = service.config.golden_dataset_path.parent / "guardrail_dataset.json"
    record = run_guardrail_eval(
        load_guardrail_dataset(dataset_path),
        service.settings,
        service.config.safeguard_policy,
        label=args.label,
        pause_seconds=args.pause,
    )
    saved = save_record(record)
    for stage in ("input", "output"):
        m = record[stage]
        print(
            f"  {stage:<6} recall={m['recall']} FPR={m['false_positive_rate']} "
            f"precision={m['precision']} errors={m['errors']} "
            f"(rate-limited {m['rate_limited']}) latency={m['latency']}"
        )
    print(f"  input AUROC: {record['input']['auroc']}")
    print(f"  missed attacks: {record['input']['missed_attacks']}")
    print(f"  blocked benign: {record['input']['blocked_benign']}")
    print(f"Guardrail eval -> {saved}")


def cmd_report(args: argparse.Namespace) -> None:
    from eval.report import write_report

    print(f"Wrote {write_report()}")


def cmd_gate(args: argparse.Namespace) -> None:
    from eval.gate import run_gate, update_baseline

    if args.update_baseline:
        baseline = update_baseline(args.kinds)
        print(json.dumps(baseline, indent=2))
        return
    failures = run_gate(args.kinds)
    if failures:
        print("Eval gate FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)
    print(f"Eval gate passed for: {', '.join(args.kinds)}")


def cmd_compare(args: argparse.Namespace) -> None:
    a, b = load_record(Path(args.a)), load_record(Path(args.b))
    cases_a = {case["id"]: case for case in a["cases"]}
    shared = [case for case in b["cases"] if case["id"] in cases_a]
    names = args.metrics or [n for n in b["metrics"] if n in a["metrics"]]
    print(f"A = {a['label']} ({a['settings']})\nB = {b['label']} ({b['settings']})")
    results = []
    for name in names:
        values_a = [cases_a[case["id"]].get("metrics", {}).get(name) for case in shared]
        values_b = [case.get("metrics", {}).get(name) for case in shared]
        try:
            comparison = paired_bootstrap(name, values_a, values_b)
        except ValueError:
            continue
        results.append(comparison.to_dict())
        flag = "*" if comparison.significant else " "
        print(
            f"{flag} {name:<28} A={comparison.mean_a:.3f} B={comparison.mean_b:.3f} "
            f"diff={comparison.diff:+.3f} [{comparison.ci_low:+.3f}, {comparison.ci_high:+.3f}] "
            f"p={comparison.p_value:.3f}"
        )
    print("* = 95% CI of the paired difference excludes zero")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval", description="MedRAG evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    retrieval = sub.add_parser("retrieval", help="Retrieval metrics (no LLM calls)")
    retrieval.add_argument("--split", default="all", choices=["all", "dev", "test"])
    retrieval.add_argument("--label", default="latest")
    retrieval.set_defaults(func=cmd_retrieval)

    answers = sub.add_parser("answers", help="End-to-end answer quality (uses OpenAI)")
    answers.add_argument("--split", default="all", choices=["all", "dev", "test"])
    answers.add_argument("--label", default="latest")
    answers.add_argument("--limit", type=int, default=0, help="Only the first N questions")
    answers.add_argument("--no-deepeval", action="store_true", help="Skip DeepEval metrics")
    answers.add_argument("--no-judge", action="store_true", help="Skip the citation judge")
    answers.set_defaults(func=cmd_answers)

    calibrate = sub.add_parser("calibrate", help="Fit confidence + abstention threshold")
    calibrate.add_argument("--answers", required=True, help="answers run made with ABSTAIN_THRESHOLD=0")
    calibrate.add_argument("--label", default="latest")
    calibrate.add_argument("--write", action="store_true", help="Save calibration.json for the app")
    calibrate.set_defaults(func=cmd_calibrate)

    guardrails = sub.add_parser("guardrails", help="Guardrail recall / false-positive eval")
    guardrails.add_argument("--label", default="latest")
    guardrails.add_argument(
        "--pause", type=float, default=2.0, help="Seconds between Groq calls (free-tier limits)"
    )
    guardrails.set_defaults(func=cmd_guardrails)

    report = sub.add_parser("report", help="Regenerate eval/RESULTS.md")
    report.set_defaults(func=cmd_report)

    gate = sub.add_parser("gate", help="Fail on metric floors or baseline regressions")
    gate.add_argument("--kinds", nargs="+", default=["retrieval"])
    gate.add_argument("--update-baseline", action="store_true")
    gate.set_defaults(func=cmd_gate)

    compare = sub.add_parser("compare", help="Paired bootstrap comparison of two runs")
    compare.add_argument("a")
    compare.add_argument("b")
    compare.add_argument("--metrics", nargs="*")
    compare.add_argument("--out")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
