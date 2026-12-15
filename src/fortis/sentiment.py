"""Separate the source of article scores from the session-level calculation."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isclose, isfinite
from statistics import fmean, stdev

MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
HEADLINES = {
    "LQ": {
        "Lumen Quay expands its battery workshop": 0.62,
        "Lumen Quay schedules its annual meeting": 0.0,
        "Lumen Quay reports a supply delay": -0.45,
    },
    "RF": {
        "Redwood Ferry delays two crossings": -0.54,
        "Redwood Ferry wins a new route": 0.73,
        "Redwood Ferry updates its timetable": 0.03,
    },
}
FIXTURES = {text: score for group in HEADLINES.values() for text, score in group.items()}


@dataclass(frozen=True)
class Article:
    ticker: str
    available: datetime
    headline: str
    score: float

    def __post_init__(self):
        if self.available.utcoffset() is None or not self.headline.strip():
            raise ValueError("News needs an aware availability time and a headline")
        if not -1 <= self.score <= 1:
            raise ValueError("Score must lie in [-1, 1]")


def aggregate(scores: Sequence[float]) -> tuple[float, float, int]:
    """Return mean polarity, a disagreement heuristic and count."""
    if not scores:
        return 0.0, 0.0, 0
    spread = stdev(scores) if len(scores) > 1 else 0.0
    return fmean(scores), max(0.0, 1.0 - spread), len(scores)


def polarity(labels: list[dict]) -> float:
    probabilities = {row["label"].lower(): float(row["score"]) for row in labels}
    if (
        len(labels) != 3
        or set(probabilities) != {"positive", "negative", "neutral"}
        or not all(isfinite(x) and 0 <= x <= 1 for x in probabilities.values())
        or not isclose(sum(probabilities.values()), 1.0, abs_tol=1e-5)
    ):
        raise ValueError("Expected three FinBERT label probabilities")
    return probabilities["positive"] - probabilities["negative"]


def finbert_scores(*, allow_download: bool = False) -> dict[str, float]:
    """Score only the invented headlines. Never load remote code or pickle weights."""
    if not allow_download:
        raise ValueError("FinBERT requires explicit download consent")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    options = dict(revision=REVISION, token=False, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, use_safetensors=True, **options
    )
    classify = pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1)
    rows = classify(list(FIXTURES), top_k=None, truncation=True, max_length=512)
    return {text: polarity(row) for text, row in zip(FIXTURES, rows, strict=True)}
