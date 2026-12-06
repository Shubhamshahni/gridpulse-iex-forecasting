import argparse
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import yaml

from gridpulse.models.lear import compute_dev_metrics
from gridpulse.models.lgbm import pinball_loss


class BatchQuantileForecaster(Protocol):
    def predict_batch(
        self, windows: list[np.ndarray], horizon: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q10, q50, q90) arrays of shape (batch_size, horizon)."""
        ...


class ChronosBoltForecaster:
    """Wrapper around HuggingFace Chronos-Bolt for 96-block day-ahead forecasting."""

    def __init__(self, model_id: str, device: str = "cpu") -> None:
        import torch
        from chronos import BaseChronosPipeline

        self._torch = torch
        self.pipeline = BaseChronosPipeline.from_pretrained(
            model_id,
            device_map=device,
        )

    def predict_batch(
        self, windows: list[np.ndarray], horizon: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch_tensor = self._torch.tensor(np.stack(windows), dtype=self._torch.float32)
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs=batch_tensor,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        if isinstance(quantiles, list):
            q_np = np.stack([q.detach().cpu().numpy().squeeze() for q in quantiles], axis=0)
        else:
            q_np = quantiles.detach().cpu().numpy()
        if q_np.ndim == 4:
            q_np = q_np[:, 0, :, :]
        return q_np[:, :, 0], q_np[:, :, 1], q_np[:, :, 2]

def evaluate_tsfm(
    iex_parquet_path: Path,
    data_cfg_path: Path,
    models_cfg_path: Path,
    preds_out_path: Path,
    forecaster: BatchQuantileForecaster | None = None,
) -> dict[str, float]:
    """Run zero-shot rolling daily 96-block forecasts across the Dev split."""
    data_cfg = yaml.safe_load(data_cfg_path.read_text(encoding="utf-8"))
    models_cfg = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8"))

    tsfm_cfg = models_cfg["tsfm"]
    context_len = int(tsfm_cfg["context_length"])
    horizon = int(tsfm_cfg["horizon"])
    batch_size = int(tsfm_cfg["batch_size"])
    min_p = float(models_cfg["price_bounds"]["min_rs_mwh"])
    max_p = float(models_cfg["price_bounds"]["max_rs_mwh"])

    train_end = pd.Timestamp(str(data_cfg["splits"]["train_end"]))
    dev_start = pd.Timestamp(str(data_cfg["splits"]["dev_start"]))
    dev_end = pd.Timestamp(str(data_cfg["splits"]["dev_end"]))

    df = pd.read_parquet(iex_parquet_path).sort_values("timestamp_ist").reset_index(drop=True)
    df["delivery_date"] = pd.to_datetime(df["delivery_date"]).dt.tz_localize(None).dt.normalize()
    mcp = df["mcp_rs_mwh"].to_numpy(dtype=np.float32)

    # In-sample 1-day seasonal naive MAE on train split for MASE scaling
    train_mask = df["delivery_date"] <= train_end
    train_mcp = mcp[train_mask.to_numpy()]
    mase_denom = float(np.mean(np.abs(train_mcp[horizon:] - train_mcp[:-horizon])))

    # Collect one 672-block context window ending at Day D (23:45) for each Dev Day D+1
    dev_dates = sorted(
        df.loc[
            (df["delivery_date"] >= dev_start) & (df["delivery_date"] <= dev_end),
            "delivery_date",
        ].unique()
    )

    windows: list[np.ndarray] = []
    target_indices: list[np.ndarray] = []
    for d in dev_dates:
        day_idx = df.index[df["delivery_date"] == d].to_numpy()
        if len(day_idx) != horizon:
            raise ValueError(f"Expected {horizon} blocks on {d}, got {len(day_idx)}")
        start_idx = int(day_idx[0])
        if start_idx < context_len:
            raise ValueError(f"Insufficient history before {d}: {start_idx} < {context_len}")
        windows.append(mcp[start_idx - context_len : start_idx])
        target_indices.append(day_idx)

    if forecaster is None:
        print(f"Loading {tsfm_cfg['model_id']} on {tsfm_cfg['device']}...")
        forecaster = ChronosBoltForecaster(
            model_id=str(tsfm_cfg["model_id"]),
            device=str(tsfm_cfg["device"]),
        )

    q10_batches, q50_batches, q90_batches = [], [], []
    for i in range(0, len(windows), batch_size):
        batch = windows[i : i + batch_size]
        b10, b50, b90 = forecaster.predict_batch(batch, horizon=horizon)
        q10_batches.append(b10)
        q50_batches.append(b50)
        q90_batches.append(b90)

    q10_raw = np.clip(np.vstack(q10_batches).reshape(-1), min_p, max_p)
    q50_raw = np.clip(np.vstack(q50_batches).reshape(-1), min_p, max_p)
    q90_raw = np.clip(np.vstack(q90_batches).reshape(-1), min_p, max_p)

    sorted_q = np.sort(np.column_stack([q10_raw, q50_raw, q90_raw]), axis=1)
    q10_pred, q50_pred, q90_pred = sorted_q[:, 0], sorted_q[:, 1], sorted_q[:, 2]

    flat_idx = np.concatenate(target_indices)
    dev_slice = df.iloc[flat_idx].reset_index(drop=True)
    y_dev = dev_slice["mcp_rs_mwh"].to_numpy()
    y_ref = mcp[flat_idx - horizon]

    metrics = compute_dev_metrics(
        y_true=y_dev,
        y_pred=q50_pred,
        mase_denom=mase_denom,
        prev_day_true=y_ref,
    )
    metrics["coverage_80_pct"] = round(
        100.0 * float(np.mean((y_dev >= q10_pred) & (y_dev <= q90_pred))), 2
    )
    metrics["mean_width_rs"] = round(float(np.mean(q90_pred - q10_pred)), 2)
    metrics["mean_pinball"] = round(
        float(
            np.mean(
                [
                    pinball_loss(y_dev, q10_pred, 0.10),
                    pinball_loss(y_dev, q50_pred, 0.50),
                    pinball_loss(y_dev, q90_pred, 0.90),
                ]
            )
        ),
        2,
    )

    print(f"Chronos-Bolt Zero-Shot Dev Metrics (n={len(dev_slice):,}, days={len(dev_dates)}):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    preds_out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = dev_slice[["timestamp_ist", "delivery_date", "block_id", "mcp_rs_mwh"]].copy()
    out_df["tsfm_pred"] = q50_pred
    out_df["tsfm_q10"] = q10_pred
    out_df["tsfm_q50"] = q50_pred
    out_df["tsfm_q90"] = q90_pred
    out_df["interval_width"] = q90_pred - q10_pred
    out_df.to_parquet(preds_out_path, index=False)
    print(f"\nSaved Dev TSFM predictions to {preds_out_path}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark zero-shot Chronos-Bolt on Dev split.")
    parser.add_argument("--iex", type=Path, default=Path("data/processed/iex_dam.parquet"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/predictions/chronos_dev.parquet"))
    args = parser.parse_args()
    evaluate_tsfm(
        iex_parquet_path=args.iex,
        data_cfg_path=args.data_config,
        models_cfg_path=args.models_config,
        preds_out_path=args.out,
    )


if __name__ == "__main__":
    main()