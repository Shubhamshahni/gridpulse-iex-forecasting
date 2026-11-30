import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gridpulse.evaluation.metrics import compute_point_metrics

BLOCKS_PER_DAY = 96
BLOCKS_PER_WEEK = 672


def generate_naive_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free seasonal-naive baselines (all lags >= 96 blocks)."""
    out = df[["timestamp_ist", "delivery_date", "block_id", "mcp_rs_mwh"]].copy()
    mcp = out["mcp_rs_mwh"]

    out["naive_yesterday"] = mcp.shift(BLOCKS_PER_DAY)
    out["naive_last_week"] = mcp.shift(BLOCKS_PER_WEEK)

    weekly_lags = pd.concat(
        [mcp.shift(BLOCKS_PER_WEEK * w) for w in range(1, 5)],
        axis=1,
    )
    out["naive_4w_median"] = weekly_lags.median(axis=1)
    return out


def evaluate_naive_dev(parquet_path: Path, config_path: Path, out_csv: Path) -> pd.DataFrame:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dev_start = pd.Timestamp(cfg["splits"]["dev_start"])
    dev_end = pd.Timestamp(cfg["splits"]["dev_end"])

    df = pd.read_parquet(parquet_path).sort_values("timestamp_ist").reset_index(drop=True)
    preds = generate_naive_predictions(df)

    dev_mask = (preds["delivery_date"] >= dev_start) & (preds["delivery_date"] <= dev_end)
    dev_df = preds.loc[dev_mask].dropna().reset_index(drop=True)

    y_true = dev_df["mcp_rs_mwh"].to_numpy()
    y_ref = dev_df["naive_yesterday"].to_numpy()
    floor_mae = float(np.mean(np.abs(dev_df["naive_yesterday"] - y_true)))

    rows = []
    for model_name in ["naive_yesterday", "naive_last_week", "naive_4w_median"]:
        m = compute_point_metrics(
            y_true=y_true,
            y_pred=dev_df[model_name].to_numpy(),
            y_ref=y_ref,
            naive_mae=floor_mae,
        )
        rows.append({"model": model_name, **m})

    results = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_csv, index=False)
    print(f"Dev period: {dev_start.date()} -> {dev_end.date()} ({len(dev_df):,} blocks)")
    print(results.to_string(index=False))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Seasonal-Naive baselines on Dev split.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--parquet", type=Path, default=Path("data/processed/iex_dam.parquet"))
    parser.add_argument("--out", type=Path, default=Path("reports/naive_dev_metrics.csv"))
    args = parser.parse_args()
    evaluate_naive_dev(parquet_path=args.parquet, config_path=args.config, out_csv=args.out)


if __name__ == "__main__":
    main()