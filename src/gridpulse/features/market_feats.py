from pathlib import Path

import numpy as np
import pandas as pd

BLOCKS_PER_DAY = 96
BLOCKS_PER_WEEK = 672


def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free market lag & rolling features (strictly lag >= 96 blocks)."""
    work = df.sort_values("timestamp_ist").reset_index(drop=True).copy()
    out = work[["timestamp_ist", "delivery_date", "block_id"]].copy()

    # --- Part A: Same-block lags, momentum diffs, and rolling stats ---
    mcp = work["mcp_rs_mwh"]
    out["mcp_lag_96"] = mcp.shift(BLOCKS_PER_DAY)
    out["mcp_lag_192"] = mcp.shift(BLOCKS_PER_DAY * 2)
    out["mcp_lag_672"] = mcp.shift(BLOCKS_PER_WEEK)
    out["mcp_lag_1344"] = mcp.shift(BLOCKS_PER_WEEK * 2)

    out["mcp_diff_1d"] = out["mcp_lag_96"] - out["mcp_lag_192"]
    out["mcp_diff_7d"] = out["mcp_lag_96"] - out["mcp_lag_672"]

    prev_block = work.groupby("block_id")["mcp_rs_mwh"].shift(1)
    by_block = prev_block.groupby(work["block_id"])
    out["mcp_block_7d_mean"] = (
        by_block.rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    out["mcp_block_7d_std"] = (
        by_block.rolling(7, min_periods=2).std().fillna(0.0).reset_index(level=0, drop=True)
    )
    out["mcp_block_28d_median"] = (
        by_block.rolling(28, min_periods=1).median().reset_index(level=0, drop=True)
    )
    out["mcp_block_28d_p90"] = (
        by_block.rolling(28, min_periods=1).quantile(0.90).reset_index(level=0, drop=True)
    )

    # --- Part B: Prior-day (Day D) auction summary features  ---
    work["is_cap"] = (work["mcp_rs_mwh"] >= 9500.0).astype(float)
    work["bid_ratio"] = work["purchase_bid_mw"] / work["sell_bid_mw"].replace(0, np.nan)

    daily = (
        work.groupby("delivery_date", sort=True)
        .agg(
            prev_day_mcp_mean=("mcp_rs_mwh", "mean"),
            prev_day_mcp_max=("mcp_rs_mwh", "max"),
            prev_day_mcp_std=("mcp_rs_mwh", "std"),
            prev_day_cap_share=("is_cap", "mean"),
            prev_day_bid_ratio=("bid_ratio", "mean"),
            prev_day_mcv_mean=("mcv_mw", "mean"),
        )
        .shift(1)
    )
    daily["prev_day_mcp_std"] = daily["prev_day_mcp_std"].fillna(0.0)
    daily["prev_day_bid_ratio"] = daily["prev_day_bid_ratio"].ffill().fillna(1.0)

    out = out.merge(daily.reset_index(), on="delivery_date", how="left")
    return out


if __name__ == "__main__":
    df = pd.read_parquet(Path("data/processed/iex_dam.parquet"))
    mkt_df = build_market_features(df)
    print("Output shape:", mkt_df.shape)
    print(mkt_df.iloc[1344:1347])