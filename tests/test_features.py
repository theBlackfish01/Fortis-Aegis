import sys
from datetime import UTC, datetime, timedelta
from math import log
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from fortis.features import OBSERVED, features, panel, synthetic
from fortis.model import decoder_frame
from fortis.sentiment import FIXTURES, MODEL, REVISION, Article, aggregate, finbert_scores, polarity


def test_join_respects_availability_and_weekend():
    bars, _ = synthetic(2, FIXTURES, sessions=6)
    friday = datetime(2024, 1, 5, 16, tzinfo=UTC)
    news = [
        Article("LQ", friday, "At close", 0.4),
        Article("LQ", friday + timedelta(seconds=1), "Late filing", -0.8),
        Article("LQ", friday + timedelta(days=1), "Saturday release", 0.2),
        Article("LQ", friday + timedelta(days=10), "Beyond input", 1.0),
    ]
    frame = features(bars.sample(frac=1, random_state=3), news)
    lq = frame.loc[frame.ticker == "LQ"].set_index("session")
    assert lq.loc[friday, "polarity"] == 0.4
    monday = lq.loc[friday + timedelta(days=3)]
    assert monday["count"] == 2
    assert monday.polarity == pytest.approx(-0.3)
    assert monday.momentum == pytest.approx(-0.7)
    assert frame.loc[frame.ticker == "RF", "count"].sum() == 0
    assert frame["count"].sum() == 3


def test_returns_are_sorted_within_ticker_and_missing_news_is_explicit():
    bars, _ = synthetic(11, FIXTURES, sessions=4)
    frame = features(bars.iloc[::-1], [])
    assert not frame[["count", "polarity", "agreement"]].any().any()
    for ticker, group in bars.groupby("ticker"):
        rows = frame[frame.ticker == ticker]
        assert list(rows.step) == [1, 2, 3]
        assert rows.log_return.iloc[0] == pytest.approx(
            log(group.close.iloc[1] / group.close.iloc[0])
        )


@pytest.mark.parametrize("bad", [0, -1, np.inf, np.nan])
def test_bad_close(bad):
    bars, _ = synthetic(7, FIXTURES)
    bars.loc[0, "close"] = bad
    with pytest.raises(ValueError):
        panel(bars)


def test_panel_must_be_balanced_and_unambiguous():
    bars, _ = synthetic(8, FIXTURES)
    with pytest.raises(ValueError, match="Duplicate"):
        panel(pd.concat([bars, bars]))
    with pytest.raises(ValueError, match="Missing"):
        panel(bars.iloc[1:])
    with pytest.raises(ValueError, match="timezone"):
        panel(bars.assign(session=bars.session.dt.tz_localize(None)))


def test_decoder_exposes_no_future_observations():
    bars, news = synthetic(19, FIXTURES)
    history = features(bars, news)
    decoder = decoder_frame(history)
    future = decoder.loc[decoder.step > history.step.max()]
    assert list(future.step) == [72, 73, 74] * 2
    assert (future[OBSERVED] == 0).all().all()


def test_agreement_is_clamped_sample_spread():
    assert aggregate([]) == (0, 0, 0)
    assert aggregate([0.25]) == (0.25, 1, 1)
    assert aggregate([-1, 1]) == (0, 0, 2)
    assert aggregate([0, 0.5]) == pytest.approx((0.25, 1 - 0.5 / np.sqrt(2), 2))


@pytest.mark.parametrize("score", [1.1, -2, np.nan])
def test_invalid_news_score(score):
    with pytest.raises(ValueError):
        Article("LQ", datetime.now(UTC), "Example", score)


def test_download_requires_consent(monkeypatch):
    fake = Mock()
    monkeypatch.setitem(sys.modules, "transformers", fake)
    with pytest.raises(ValueError, match="consent"):
        finbert_scores()
    assert not fake.mock_calls


def test_model_boundary_and_label_order(monkeypatch):
    labels = [
        {"label": "neutral", "score": 0.2},
        {"label": "negative", "score": 0.1},
        {"label": "positive", "score": 0.7},
    ]
    model, tokenizer, classify = Mock(), Mock(), Mock(return_value=[labels] * len(FIXTURES))
    fake = SimpleNamespace(
        AutoModelForSequenceClassification=model,
        AutoTokenizer=tokenizer,
        pipeline=Mock(return_value=classify),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    result = finbert_scores(allow_download=True)
    assert set(result) == set(FIXTURES)
    assert list(result.values()) == pytest.approx([0.6] * len(FIXTURES))
    model.from_pretrained.assert_called_once_with(
        MODEL, revision=REVISION, token=False, trust_remote_code=False, use_safetensors=True
    )
    tokenizer.from_pretrained.assert_called_once_with(
        MODEL, revision=REVISION, token=False, trust_remote_code=False
    )
    with pytest.raises(ValueError):
        polarity(labels[1:])
    with pytest.raises(ValueError):
        polarity([labels[0], labels[1], {"label": "positive", "score": 0.2}])
