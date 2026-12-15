"""Fit a new CPU Temporal Fusion Transformer for one forecast origin."""

import numpy as np
import pandas as pd

from .artifacts import ENCODER, HORIZON, Settings
from .features import OBSERVED

LEVELS = [0.1, 0.5, 0.9]


def decoder_frame(history: pd.DataFrame) -> pd.DataFrame:
    """Supply only step and series identity for the future. All observations are masked."""
    context = history.groupby("ticker", sort=False).tail(ENCODER)
    last = context.groupby("ticker", sort=False).tail(1)[["ticker", "step"]]
    future = [
        last.assign(step=last.step + ahead, **dict.fromkeys(OBSERVED, 0.0))
        for ahead in range(1, HORIZON + 1)
    ]
    return pd.concat([context, *future], ignore_index=True).sort_values(["ticker", "step"])


def forecast(history: pd.DataFrame, settings: Settings) -> dict[str, np.ndarray]:
    """Return three daily return estimates per horizon, indexed by decoded ticker."""
    import warnings

    import torch
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer
    from pytorch_forecasting.metrics import QuantileLoss

    torch.set_num_threads(1)
    torch.manual_seed(settings.seed)
    torch.use_deterministic_algorithms(True)
    columns = ["ticker", "step", *OBSERVED]
    data = TimeSeriesDataSet(
        history[columns].copy(),
        time_idx="step",
        target="log_return",
        group_ids=["ticker"],
        static_categoricals=["ticker"],
        time_varying_known_reals=["step"],
        time_varying_unknown_reals=OBSERVED,
        max_encoder_length=ENCODER,
        max_prediction_length=HORIZON,
        target_normalizer=GroupNormalizer(groups=["ticker"]),
        add_relative_time_idx=True,
    )
    # Lightning warns about duplicate checkpoint fields. We never serialize the model.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Attribute '(loss|logging_metrics)' is an instance.*"
        )
        model = TemporalFusionTransformer.from_dataset(
            data,
            hidden_size=8,
            attention_head_size=1,
            hidden_continuous_size=4,
            dropout=0.1,
            output_size=len(LEVELS),
            loss=QuantileLoss(quantiles=LEVELS),
        )
    # All windows have fixed length and equal weights, so reduce over all axes.
    loader = data.to_dataloader(train=True, batch_size=32, num_workers=0, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    model.train()
    for _ in range(settings.epochs):
        for batch, (target, _) in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss.loss(model(batch).prediction, target).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
            optimizer.step()

    # Inherit fitted scalers, group encoders and target normalization from this window only.
    future = TimeSeriesDataSet.from_dataset(
        data, decoder_frame(history[columns]), predict=True, stop_randomization=True
    )
    model.eval()
    predictions = {}
    with torch.inference_mode():
        for batch, _ in future.to_dataloader(train=False, batch_size=32, num_workers=0):
            values = model(batch).prediction.cpu().numpy()
            tickers = future.x_to_index(batch)["ticker"]
            predictions.update(zip(tickers, values, strict=True))
    return predictions
