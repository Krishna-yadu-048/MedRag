"""Run records: every eval run is saved as JSON with the settings that produced it."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from eval.dataset import dataset_fingerprint
from eval.stats import bootstrap_ci

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Settings that change eval numbers. Secrets are never written to results.
_SNAPSHOT_FIELDS = (
    "openai_model",
    "embedding_model",
    "embedding_model_path",
    "chunk_size",
    "chunk_overlap",
    "query_mode",
    "similarity_top_k",
    "sparse_top_k",
    "hybrid_alpha",
    "hybrid_index",
    "abstain_threshold",
)


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        return "unknown"


def settings_snapshot(settings: Any) -> dict[str, Any]:
    values = dataclasses.asdict(settings) if dataclasses.is_dataclass(settings) else {}
    return {name: values[name] for name in _SNAPSHOT_FIELDS if name in values}


def summarize(cases: list[dict], metric_names: list[str] | None = None) -> dict[str, dict]:
    """Mean and 95% bootstrap CI for every metric found under case['metrics']."""
    names = metric_names or sorted({name for case in cases for name in case.get("metrics", {})})
    return {
        name: bootstrap_ci([case.get("metrics", {}).get(name) for case in cases]).to_dict()
        for name in names
    }


def latency_summary(values_ms: list[float]) -> dict[str, float | None]:
    data = np.asarray([v for v in values_ms if v is not None], dtype=float)
    if data.size == 0:
        return {"p50_ms": None, "p95_ms": None, "mean_ms": None}
    return {
        "p50_ms": round(float(np.percentile(data, 50)), 1),
        "p95_ms": round(float(np.percentile(data, 95)), 1),
        "mean_ms": round(float(data.mean()), 1),
    }


def build_record(
    kind: str,
    label: str,
    settings: Any,
    dataset_path: Path | None,
    split: str,
    cases: list[dict],
    metrics: dict[str, dict],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "label": label,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "settings": settings_snapshot(settings),
        "dataset": {
            "path": str(dataset_path) if dataset_path else None,
            "fingerprint": dataset_fingerprint(dataset_path) if dataset_path else None,
            "split": split,
            "n_cases": len(cases),
        },
        "metrics": metrics,
        **(extra or {}),
        "cases": cases,
    }


def record_path(kind: str, label: str, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / f"{kind}-{label}.json"


def save_record(record: dict[str, Any], results_dir: Path = RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = record_path(record["kind"], record["label"], results_dir)
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def load_record(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
