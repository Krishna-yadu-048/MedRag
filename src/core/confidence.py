"""Calibrated answer confidence and the retrieval-score abstention gate.

`python -m eval calibrate` fits these values on the golden dev split and writes
them to <project data dir>/calibration.json. Without that file the app falls back
to the old chunk-count heuristic and never abstains.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

HIGH_CONFIDENCE = 0.75
MODERATE_CONFIDENCE = 0.5


@dataclass(frozen=True)
class Calibration:
    slope: float
    intercept: float
    abstain_threshold: float | None
    score_kind: str  # retrieval mode the scores came from, e.g. "default" or "hybrid"
    fitted_on: str
    n_examples: int
    # Scores depend on the embedding model; None = fitted before this was recorded.
    embedding_model: str | None = None

    def probability(self, top_score: float) -> float:
        return 1 / (1 + math.exp(-(self.slope * top_score + self.intercept)))

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def calibration_path(data_dir: Path) -> Path:
    return Path(data_dir) / "calibration.json"


def load_calibration(data_dir: Path) -> Calibration | None:
    path = calibration_path(data_dir)
    if not path.exists():
        return None
    return Calibration(**json.loads(path.read_text(encoding="utf-8")))


def calibration_applies(
    calibration: Calibration | None, query_mode: str, embedding_model: str | None = None
) -> bool:
    """A calibration only holds for the retrieval mode and embedding model it was fitted on."""
    if calibration is None or calibration.score_kind != query_mode:
        return False
    return calibration.embedding_model in (None, embedding_model) or embedding_model is None


def resolve_abstain_threshold(
    setting: float | None,
    calibration: Calibration | None,
    query_mode: str,
    embedding_model: str | None = None,
) -> float | None:
    """Explicit ABSTAIN_THRESHOLD wins (0 turns the gate off); otherwise use the
    calibrated value, but only if it was fitted on comparable scores."""
    if setting is not None:
        return setting if setting > 0 else None
    if calibration_applies(calibration, query_mode, embedding_model):
        return calibration.abstain_threshold
    return None


def confidence_label(probability: float | None, n_chunks: int) -> str:
    if probability is None:
        # Legacy heuristic, used only until a calibration file exists.
        if n_chunks >= 4:
            return "high"
        return "moderate" if n_chunks >= 2 else "low"
    if probability >= HIGH_CONFIDENCE:
        return "high"
    return "moderate" if probability >= MODERATE_CONFIDENCE else "low"
