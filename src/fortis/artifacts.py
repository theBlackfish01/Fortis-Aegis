"""Data shared by the trainer, evaluator and local JSON reader."""

from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

HORIZON = 3
ENCODER = 16
Price = Annotated[float, Field(gt=0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class Settings(Record):
    seed: int = Field(default=17, ge=0, lt=2**32)
    epochs: int = Field(default=10, ge=1)
    windows: int = Field(default=2, ge=1)
    sentiment: Literal["fixture", "finbert"] = "fixture"


class Forecast(Record):
    ticker: str = Field(pattern="^[A-Z]+$")
    origin: date
    target: date
    horizon: int = Field(ge=1, le=HORIZON)
    raw_return_quantiles: tuple[float, float, float]
    last_close: Price
    lower: Price
    central: Price
    upper: Price
    actual: Price

    @property
    def crossed(self) -> bool:
        q10, q50, q90 = self.raw_return_quantiles
        return not q10 <= q50 <= q90

    @model_validator(mode="after")
    def check_path(self) -> Self:
        if self.origin >= self.target or not self.lower <= self.central <= self.upper:
            raise ValueError("Invalid forecast date or scenario order")
        return self


class Report(Record):
    schema_version: Literal["fortis.backtest.v1"] = "fortis.backtest.v1"
    settings: Settings
    rows: tuple[Forecast, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        tickers = {r.ticker for r in self.rows}
        origins = {r.origin for r in self.rows}
        keys = {(r.ticker, r.origin, r.horizon) for r in self.rows}
        if (
            len(origins) != self.settings.windows
            or len(keys) != len(self.rows)
            or len(keys) != len(tickers) * len(origins) * HORIZON
        ):
            raise ValueError("Incomplete or duplicate forecast grid")
        dates, bases = {}, {}
        for row in self.rows:
            if row.target != dates.setdefault((row.origin, row.horizon), row.target):
                raise ValueError("Mismatched target dates")
            if row.last_close != bases.setdefault((row.ticker, row.origin), row.last_close):
                raise ValueError("Inconsistent persistence anchor")
        previous_end = None
        for origin in sorted(origins):
            if previous_end is not None and origin != previous_end:
                raise ValueError("Expected consecutive holdout windows")
            targets = [dates[origin, h] for h in range(1, HORIZON + 1)]
            previous_end = targets[-1]
            if sorted(set(targets)) != targets:
                raise ValueError("Expected increasing target dates")
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(self.model_dump_json(indent=2) + "\n")

    @classmethod
    def read(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_bytes())
