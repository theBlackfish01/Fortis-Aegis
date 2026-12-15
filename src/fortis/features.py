"""Build a balanced panel with an explicit information cutoff at each close."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import timedelta

import numpy as np
import pandas as pd

from .sentiment import HEADLINES, Article, aggregate

BARS = ["open", "high", "low", "close", "volume"]
OBSERVED = BARS + ["polarity", "agreement", "count", "momentum", "log_return"]


def synthetic(
    seed: int, scores: dict[str, float], sessions: int = 72
) -> tuple[pd.DataFrame, list[Article]]:
    """Two independent price walks. News does not drive the price generator."""
    prices, timing = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    calendar = pd.bdate_range("2024-01-02", periods=sessions, tz="UTC") + pd.Timedelta(hours=16)
    rows, news = [], []
    for i, ticker in enumerate(HEADLINES):
        previous = 80.0 + 40 * i
        headlines = list(HEADLINES[ticker])
        for when in calendar:
            opening, close = previous * np.exp(prices.normal(0, [0.003, 0.012]))
            high = max(opening, close) * 1.004
            low = min(opening, close) * 0.996
            rows.append((ticker, when, opening, high, low, close, prices.integers(1000, 9000)))
            previous = close
            for _ in range(timing.integers(0, 3)):
                title = str(timing.choice(headlines))
                available = when.to_pydatetime() + timedelta(hours=int(timing.integers(-6, 4)))
                news.append(Article(ticker, available, title, scores[title]))
    return pd.DataFrame(rows, columns=["ticker", "session", *BARS]), news


def panel(bars: pd.DataFrame) -> pd.DataFrame:
    """Require the same unique closing instants for every series."""
    frame = bars[["ticker", "session", *BARS]].copy()
    if (
        frame.empty
        or frame.isna().any().any()
        or not isinstance(frame.session.dtype, pd.DatetimeTZDtype)
    ):
        raise ValueError("Expected complete bars with timezone-aware sessions")
    frame["session"] = frame.session.dt.tz_convert("UTC")
    if frame.duplicated(["ticker", "session"]).any():
        raise ValueError("Duplicate ticker and session")
    if len(frame) != frame.ticker.nunique() * frame.session.nunique():
        raise ValueError("Missing ticker sessions")
    if (
        not np.isfinite(frame[BARS]).all().all()
        or (frame.low <= 0).any()
        or (frame.volume < 0).any()
        or (frame.low > frame[["open", "close"]].min(axis=1)).any()
        or (frame.high < frame[["open", "close"]].max(axis=1)).any()
    ):
        raise ValueError("Invalid price or volume")
    return frame.sort_values(["ticker", "session"], ignore_index=True)


def features(history: pd.DataFrame, news: Sequence[Article]) -> pd.DataFrame:
    frame = panel(history)
    sessions = pd.DatetimeIndex(frame.session.unique()).sort_values()
    buckets = defaultdict(list)
    for article in news:
        # Assign after-close articles to the next observed session, including across weekends.
        index = sessions.searchsorted(article.available)
        if index < len(sessions):
            buckets[article.ticker, sessions[index]].append(article.score)
    summaries = [
        aggregate(buckets[ticker, session])
        for ticker, session in zip(frame.ticker, frame.session, strict=True)
    ]
    frame[["polarity", "agreement", "count"]] = summaries
    grouped = frame.groupby("ticker", sort=False)
    frame["momentum"] = grouped.polarity.diff().fillna(0.0)
    frame["log_return"] = np.log(frame.close / grouped.close.shift())
    frame["step"] = grouped.cumcount()
    # Each series needs a previous close for its first target.
    return frame.loc[frame.step > 0].reset_index(drop=True)
