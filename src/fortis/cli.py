"""Run the experiment or inspect a previous report without fitting another model."""

import argparse
from pathlib import Path

from .artifacts import HORIZON, Report, Settings
from .evaluation import backtest, mae
from .features import synthetic
from .sentiment import FIXTURES, finbert_scores


def display(report: Report) -> None:
    cfg = report.settings
    print(
        f"Synthetic bars | sentiment={cfg.sentiment} | seed={cfg.seed} | "
        f"epochs={cfg.epochs} | windows={cfg.windows}"
    )
    print("Origin      Target      ID  Step    Last   Lower  Center   Upper  Actual")
    for row in report.rows:
        print(
            f"{row.origin}  {row.target}  {row.ticker:2}  +{row.horizon}   "
            f"{row.last_close:7.2f} {row.lower:7.2f} {row.central:7.2f} "
            f"{row.upper:7.2f} {row.actual:7.2f}"
        )
    crossed = sum(row.crossed for row in report.rows)
    print(f"Daily quantiles crossed in {crossed}/{len(report.rows)} forecasts before sorting")
    print("Price MAE      TFT   Last close")
    for h in range(1, HORIZON + 1):
        tft, baseline = mae([r for r in report.rows if r.horizon == h])
        print(f"Step {h}     {tft:7.4f}      {baseline:7.4f}")
    tft, baseline = mae(report.rows)
    print(f"Overall    {tft:7.4f}      {baseline:7.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo", help="Train and score on synthetic sessions")
    defaults = Settings()
    demo.add_argument("--seed", type=int, default=defaults.seed)
    demo.add_argument("--epochs", type=int, default=defaults.epochs, help="CPU epochs per window")
    demo.add_argument("--windows", type=int, default=defaults.windows, choices=range(1, 18))
    demo.add_argument("--output", type=Path, help="Write a new JSON report")
    demo.add_argument(
        "--download-finbert",
        action="store_true",
        help="Download the optional public model and score the invented headlines locally",
    )
    commands.add_parser("show", help="Read a saved report").add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "show":
            display(Report.read(args.path))
            return
        settings = Settings(
            seed=args.seed,
            epochs=args.epochs,
            windows=args.windows,
            sentiment="finbert" if args.download_finbert else "fixture",
        )
        scores = FIXTURES
        if args.download_finbert:
            try:
                scores = finbert_scores(allow_download=True)
            except ImportError as error:
                parser.error(f"Install the finbert extra first ({error})")
        bars, news = synthetic(settings.seed, scores)
        report = backtest(bars, news, settings)
        if args.output:
            report.save(args.output)
        display(report)
    except (OSError, ValueError) as error:
        parser.error(str(error))
