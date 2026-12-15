"""Expanding windows. Each forecast and its persistence comparator share one outcome."""

from collections.abc import Iterator, Sequence
from statistics import fmean

import numpy as np
import pandas as pd

from .artifacts import ENCODER, HORIZON, Forecast, Report, Settings
from .features import features, panel
from .model import forecast
from .sentiment import Article


def splits(bars: pd.DataFrame, windows: int) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    ordered = panel(bars)
    sessions = ordered.session.drop_duplicates().sort_values().tolist()
    start = len(sessions) - windows * HORIZON
    if windows < 1 or start < 1 + ENCODER + HORIZON:
        raise ValueError("Insufficient sessions for training and holdouts")
    for cut in range(start, len(sessions), HORIZON):
        train = ordered.loc[ordered.session < sessions[cut]].copy()
        test = ordered.loc[ordered.session.isin(sessions[cut : cut + HORIZON])].copy()
        yield train, test


def prices(anchor: float, returns: np.ndarray) -> np.ndarray:
    """Rearrange crossed daily quantiles, then accumulate each rank as a scenario."""
    if returns.shape != (HORIZON, 3) or not np.isfinite(returns).all():
        raise ValueError("Expected three finite quantiles per step")
    ordered = np.sort(returns.astype(float), axis=1)
    with np.errstate(over="raise", under="raise"):
        return anchor * np.exp(ordered.cumsum(axis=0))


def backtest(bars: pd.DataFrame, news: Sequence[Article], settings: Settings) -> Report:
    rows = []
    for train, test in splits(bars, settings.windows):
        origin = train.session.max()
        history = features(train, [item for item in news if item.available <= origin])
        predictions = forecast(history, settings)
        anchors = train.groupby("ticker").close.last()
        if set(predictions) != set(anchors.index):
            raise ValueError("Forecast ticker mismatch")
        for ticker, group in test.groupby("ticker"):
            anchor = float(anchors[ticker])
            paths = prices(anchor, predictions[ticker])
            for h, (day, path) in enumerate(zip(group.itertuples(), paths, strict=True), 1):
                rows.append(
                    Forecast(
                        ticker=ticker,
                        origin=origin.date(),
                        target=day.session.date(),
                        horizon=h,
                        raw_return_quantiles=tuple(map(float, predictions[ticker][h - 1])),
                        last_close=anchor,
                        lower=float(path[0]),
                        central=float(path[1]),
                        upper=float(path[2]),
                        actual=float(day.close),
                    )
                )
    return Report(settings=settings, rows=tuple(rows))


def mae(rows: Sequence[Forecast]) -> tuple[float, float]:
    return (
        fmean(abs(row.central - row.actual) for row in rows),
        fmean(abs(row.last_close - row.actual) for row in rows),
    )
