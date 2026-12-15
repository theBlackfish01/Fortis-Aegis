import os
import socket
from datetime import timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from fortis import evaluation
from fortis.artifacts import Forecast, Report, Settings
from fortis.evaluation import backtest, mae, prices, splits
from fortis.features import synthetic
from fortis.sentiment import FIXTURES, Article


def test_network_guard():
    assert os.environ["AWS_EC2_METADATA_DISABLED"] == "true"
    with pytest.raises(RuntimeError, match="offline"):
        socket.getaddrinfo("offline.invalid", 443)
    with socket.socket() as sock, pytest.raises(RuntimeError, match="offline"):
        sock.connect(("192.0.2.1", 443))


def test_expanding_non_overlapping_splits():
    bars, _ = synthetic(1, FIXTURES)
    (a, b), (c, d) = splits(bars, 2)
    assert len(a) == 132
    assert len(c) == 138
    assert a.session.max() < b.session.min()
    assert b.session.max() == c.session.max() < d.session.min()
    assert set(a.session) | set(b.session) == set(c.session)
    assert b.groupby("ticker").size().tolist() == [3, 3]
    assert d.groupby("ticker").size().tolist() == [3, 3]
    with pytest.raises(ValueError, match="Insufficient"):
        list(splits(bars, 18))


def test_paths_compound_from_anchor_and_rearrange_crossings():
    returns = np.log([[1.1, 0.9, 1.0], [1.1, 1.2, 1.3], [0.8, 1.0, 1.2]])
    np.testing.assert_allclose(
        prices(100, returns), [[90, 100, 110], [99, 120, 143], [79.2, 120, 171.6]]
    )
    for arr in (returns[:2], np.full((3, 3), np.inf), np.full((3, 3), np.nan)):
        with pytest.raises(ValueError):
            prices(100, arr)


@pytest.fixture
def report(monkeypatch):
    bars, news = synthetic(3, FIXTURES)
    monkeypatch.setattr(
        evaluation,
        "forecast",
        lambda *_: {"RF": np.full((3, 3), np.log(1.01)), "LQ": np.zeros((3, 3))},
    )
    return backtest(bars, news, Settings())


def test_comparison_uses_exact_same_outcomes_and_anchor(report):
    bars, _ = synthetic(3, FIXTURES)
    closes = {(r.ticker, r.session.date()): r.close for r in bars.itertuples()}
    assert len(report.rows) == 12
    for row in report.rows:
        assert row.last_close == closes[row.ticker, row.origin]
        assert row.actual == closes[row.ticker, row.target]
        factor = 1.01 if row.ticker == "RF" else 1
        assert row.central == pytest.approx(row.last_close * factor**row.horizon)
    friday = next(row for row in report.rows if row.origin.weekday() == 4)
    assert friday.target.weekday() == 0 and friday.horizon == 1
    assert mae(report.rows) == pytest.approx(
        (
            sum(abs(r.central - r.actual) for r in report.rows) / 12,
            sum(abs(r.last_close - r.actual) for r in report.rows) / 12,
        )
    )


def test_crossed_returns_are_preserved_for_inspection(monkeypatch):
    crossed = np.tile([0.05, 0.01, -0.03], (3, 1))
    monkeypatch.setattr(evaluation, "forecast", lambda *_: {"LQ": crossed, "RF": crossed})
    report = backtest(*synthetic(4, FIXTURES), Settings())
    for row in report.rows:
        assert row.crossed
        assert row.raw_return_quantiles == (0.05, 0.01, -0.03)
        assert row.central == pytest.approx(row.last_close * np.exp(row.horizon * 0.01))


def test_missing_forecast_is_fatal(monkeypatch):
    monkeypatch.setattr(evaluation, "forecast", lambda *_: {"LQ": np.zeros((3, 3))})
    with pytest.raises(ValueError, match="ticker mismatch"):
        backtest(*synthetic(3, FIXTURES), Settings())


def test_roundtrip_and_no_clobber(report, tmp_path):
    path = tmp_path / "report.json"
    report.save(path)
    assert Report.read(path) == report
    with pytest.raises(FileExistsError):
        report.save(path)
    with pytest.raises(ValidationError):
        Report(settings=report.settings, rows=report.rows[:-1])
    with pytest.raises(ValidationError):
        Report(settings=report.settings, rows=(*report.rows, report.rows[0]))


def test_invalid_prices_and_dates(report):
    row = report.rows[0]
    for changes in [
        {"lower": row.upper + 1},
        {"central": np.nan},
        {"actual": -1},
        {"target": row.origin},
        {"last_close": np.inf},
        {"horizon": 4},
    ]:
        with pytest.raises(ValidationError):
            Forecast(**(row.model_dump() | changes))


def test_real_cpu_inference_is_blind_to_holdout_prices_and_news():
    settings = Settings(seed=12, epochs=1, windows=1)
    bars, news = synthetic(settings.seed, FIXTURES, sessions=32)
    before = backtest(bars, news, settings)
    train, test = next(splits(bars, 1))
    future = bars.session > train.session.max()
    bars.loc[future, ["open", "high", "low", "close", "volume"]] *= 2
    late = train.session.max().to_pydatetime() + timedelta(seconds=1)
    news.append(Article("RF", late, "Future revision", -1))
    after = backtest(bars, news, settings)
    assert len(before.rows) == len(after.rows) == len(test)
    for a, b in zip(before.rows, after.rows, strict=True):
        assert a.actual * 2 == b.actual
        assert a.model_dump(exclude={"actual"}) == b.model_dump(exclude={"actual"})
    assert any(row.central != row.last_close for row in before.rows)
