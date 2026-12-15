# From articles to price scenarios

## The team system and its later refactor

The NUST project investigated market forecasting with sentiment. Later engineering work separated the forecasting engine, shared artifact contract, reader API and sentiment pipeline. This diagram describes that design. It makes no claim about deployment status.

```mermaid
flowchart TD
  subgraph AWS
    F[Fetcher Lambda] -->|Article batches| S[(S3)]
    F -->|Object reference| Q[SQS]
    Q --> W[FinBERT Lambda]
    S --> W
    W --> D[(DynamoDB)]
    D --> R[Sentiment reader]
  end
  subgraph GCP
    J[Cloud Run forecast job] --> B[(Cloud Storage)]
    B --> A[Cloud Run reader]
  end
  R -->|Timestamped sentiment| J
  M[Market bars] --> J
```

The worker scored article text, took the difference between positive and negative probabilities, and aggregated scores by ticker and time. The reader supplied these records to the engine. A forecast job joined observations with prices, ran inference and wrote a prediction artifact. A separate service read the artifact without fitting a model during a request.

## What survives locally

| Design concern | Implementation in this edition |
| --- | --- |
| Batch input and worker | [Invented headlines and two scoring paths](../src/fortis/sentiment.py) |
| Shared observation clock | [UTC close times, ticker joins and lagged prices](../src/fortis/features.py) |
| Forecast job | [TFT fit and inference](../src/fortis/model.py) followed by [rolling evaluation](../src/fortis/evaluation.py) |
| Reader contract | [Validated local report](../src/fortis/artifacts.py) with both forecasts and realized outcomes |

The example uses weekdays at 16:00 UTC and assumes all series share the same sessions. A Friday headline that arrives a second after the close can first enter Monday's features. Missing news produces zeros for score, agreement and count. With articles present, agreement equals one minus the sample standard deviation, floored at zero. A single article gets one by convention. This describes within-batch disagreement and gives no statistical confidence guarantee. Momentum is the change in mean polarity from the previous session.

In each window the model sees a 16-session encoder. It uses the ticker as a static input and the session index and relative position as known time inputs. Observed inputs include open, high, low, close, volume, log return and the four news features. The decoder receives no realized prices, returns or news. It predicts three daily returns at each of three quantile levels in one pass. The [isolation test](../tests/test_forecast.py) changes future prices and inserts a late headline, then fits a second model and compares the forecasts.

## Infrastructure examples

Both examples require explicit inputs, use Terraform's default local state and have no scheduling or deployment automation. They illustrate resource boundaries and omit credentials, live names, backend configuration, images and cross-cloud authentication. The CLI does not call Terraform.

- [AWS](../infra/aws/main.tf) connects an encrypted queue to an image-based Lambda with the event source **disabled**. The worker role can consume that queue, read objects under the designated news prefix and write one table. A private input bucket and a worker image in the same region must already exist. The worker would read `ARTICLE_BUCKET` and `SCORE_TABLE` and write records keyed by ticker and availability time. The fetcher, reader, failure handling and logging infrastructure are outside the example.
- [GCP](../infra/gcp/main.tf) separates a Cloud Run job from an internal Cloud Run service. Each receives `FORECAST_BUCKET`. The job can manage objects in that dedicated bucket. The service can read them. The bucket enforces public access prevention and the example grants no invoker access. Project setup, image builds, input adapters and model distribution are omitted.

For example, a fictional resource prefix could be `paper-harbor`, with an image reference represented in a design document as `registry.example.org/paper-harbor/reader`. Real runtime images would need provider-compatible registries and pinned digests. No cloud resources are required for the [local experiment](../README.md).
