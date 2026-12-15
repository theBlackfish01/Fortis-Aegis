# Fortis Aegis

Fortis Aegis trains a Temporal Fusion Transformer (TFT) on synthetic prices and news sentiment, then compares its three-session price forecasts with a last-close baseline.

```mermaid
flowchart LR
  A[Invented headlines] --> B[Session sentiment]
  B --> C[Features at close]
  D[Synthetic bars] --> C
  C --> E[TFT return quantiles]
  E --> F[Price scenarios]
  F --> G[Rolling holdout]
  D -->|Last close| G
```

## Run the CPU demo

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the repository root. The first run installs the locked packages. No account, GPU, model download or market feed is required.

```sh
uv run --locked fortis demo
```

The demo uses **handwritten fixture scores** for six invented headlines. It fits a fresh TFT at each of two forecast dates. Here is an excerpt from a Windows x64 CPU run with seed 17 and ten epochs per window.

```text
Origin      Target      ID  Step    Last   Lower  Center   Upper  Actual
2024-04-05  2024-04-08  LQ  +1     83.59   82.53   83.49   84.84   84.61

Price MAE      TFT   Last close
Step 1      0.8788       0.8402
Step 2      1.1243       1.1422
Step 3      1.8798       1.9048
Overall     1.2943       1.2957
```

For the Monday close above, repeating Friday's 83.59 was closer to 84.61 than the model's 83.49. Across all 12 comparisons the errors were nearly identical. The synthetic price walks are independent of the news. This run demonstrates the pipeline and cannot establish a market edge.

## What the experiment measures

**Target.** Directly predicting a close can look accurate simply because successive prices are similar. Price levels also differ across instruments. That motivated revisiting the target. The model learns the daily log return `ln(close[t] / close[t-1])` with quantile loss at 0.10, 0.50 and 0.90.

**Forecast.** For each rank, the price at step *h* is `last_close × exp(sum of predicted returns through h)`. Separate quantile estimates can cross. The CLI reports crossings and sorts each day's estimates before compounding. The outer paths are scenarios. Daily marginal quantiles alone cannot establish the distribution of cumulative returns.

**Evaluation.** Of 72 weekday sessions, the first 66 precede the first holdout. The next fit uses 69 sessions. Each fit builds features and scalers from its own history. Only information available by the close enters the encoder. The decoder knows the series and time index. Both methods face the same ticker, target session and horizon. Mean absolute error (MAE) compares the center path and the unchanged last close with each realized price, in price units.

## Inspect and reproduce

The lock covers Windows x64, Linux x86-64 and Apple silicon. CPU kernels can vary by platform. After setup, rerun offline or save a longer experiment. Choose a new output path for each report.

```sh
uv run --offline --locked fortis demo
uv run --offline --locked fortis demo --epochs 30 --windows 4 --output artifacts/run.json
uv run --offline --locked fortis show artifacts/run.json
uv run --offline --locked pytest -q
uv run --offline --locked ruff check .
uv run --offline --locked ruff format --check .
```

The [report](src/fortis/artifacts.py) preserves the raw return quantiles, price paths, settings and matched outcomes. [Tests](tests/test_forecast.py) also perturb future data and verify that earlier forecasts stay fixed.

### Optional FinBERT scoring

Only the following command opts into downloading [ProsusAI's FinBERT](https://huggingface.co/ProsusAI/finbert) and its tokenizer. The model card lists the weights under CC BY-NC-SA 4.0 (copyright MIH AI B.V.). Review those terms first. The [scorer](src/fortis/sentiment.py) pins the model revision, requests safetensors and runs locally. It replaces the fixture scores with positive probability minus negative probability for the same invented headlines.

```sh
uv run --locked --extra finbert fortis demo --download-finbert
```

## Project background

Fortis Aegis began as a team final-year project at the National University of Sciences and Technology (NUST). The team developed the broader market and sentiment system. My work included the TFT training and forecasting pipeline and Terraform infrastructure on AWS and GCP.

The [architecture notes](docs/architecture.md) distinguish the later service refactor from this local edition. This edition reimplements the forecasting and sentiment methods in one CPU package with synthetic inputs, new tests and two private-by-default infrastructure examples. It excludes live services, trading, user data and trained weights. No open-source license is granted on behalf of the project team.
