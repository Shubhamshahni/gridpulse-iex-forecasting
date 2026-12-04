import argparse
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from gridpulse.features.calendar_feats import build_calendar_features
from gridpulse.features.market_feats import build_market_features


def assemble_feature_table(
    iex_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    splits_cfg: dict,
    tz: str = "Asia/Kolkata",
    duckdb_path: Path | None = None,
) -> pd.DataFrame:
    """Join IEX, calendar, weather, and market features with strict 10:00 AM IST cutoff checks."""
    cal_df = build_calendar_features(iex_df)
    mkt_df = build_market_features(iex_df)

    # Newest input in mkt_df for delivery day T=D+1 is Day D, which cleared at 15:00 IST on D-1
    mkt_df["available_at"] = (
        mkt_df["timestamp_ist"].dt.normalize() - pd.Timedelta(days=2) + pd.Timedelta(hours=15)
    )

    # Operational cutoff for delivery day T = D+1 is 10:00 AM IST on Day D (T - 1 day + 10h)
    iex_pit = iex_df[
        ["timestamp_ist", "delivery_date", "block_id", "mcp_rs_mwh", "available_at"]
    ].copy()
    iex_pit["decision_cutoff"] = (
        iex_pit["timestamp_ist"].dt.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=10)
    )

    db_target = str(duckdb_path) if duckdb_path is not None else ":memory:"
    if duckdb_path is not None:
        duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=db_target)
    try:
        con.register("iex_tbl", iex_pit)
        con.register("cal_tbl", cal_df)
        con.register("wth_tbl", weather_df)
        con.register("mkt_tbl", mkt_df)

        query = """
        CREATE OR REPLACE TABLE features AS
        SELECT
            iex.timestamp_ist,
            iex.delivery_date,
            iex.block_id,
            iex.mcp_rs_mwh,
            m.available_at AS mkt_available_at,
            w.available_at AS weather_available_at,
            -- Calendar features (18)
            c.day_of_week,
            c.is_weekend,
            c.month,
            c.is_solar_hour,
            c.block_sin,
            c.block_cos,
            c.dow_sin,
            c.dow_cos,
            c.doy_sin,
            c.doy_cos,
            c.is_holiday,
            c.days_to_next_holiday,
            c.is_festival_window,
            c.season_summer,
            c.season_monsoon,
            c.season_post_monsoon,
            c.season_winter,
            c.coupling_regime,
            -- Weather features (8)
            w.temp_national_c,
            w.humidity_national_pct,
            w.cloud_national_pct,
            w.wind_south_west_ms,
            w.solar_jodhpur_wm2,
            w.temp_delhi_c,
            w.cdh_24,
            w.hdh_18,
            -- Market lag & rolling features (16)
            m.mcp_lag_96,
            m.mcp_lag_192,
            m.mcp_lag_672,
            m.mcp_lag_1344,
            m.mcp_diff_1d,
            m.mcp_diff_7d,
            m.mcp_block_7d_mean,
            m.mcp_block_7d_std,
            m.mcp_block_28d_median,
            m.mcp_block_28d_p90,
            m.prev_day_mcp_mean,
            m.prev_day_mcp_max,
            m.prev_day_mcp_std,
            m.prev_day_cap_share,
            m.prev_day_bid_ratio,
            m.prev_day_mcv_mean
        FROM iex_tbl AS iex
        INNER JOIN cal_tbl AS c ON iex.timestamp_ist = c.timestamp_ist
        INNER JOIN wth_tbl AS w ON iex.timestamp_ist = w.timestamp_ist
        INNER JOIN mkt_tbl AS m ON iex.timestamp_ist = m.timestamp_ist
        WHERE m.available_at <= iex.decision_cutoff
          AND w.available_at <= iex.decision_cutoff
          AND iex.decision_cutoff < iex.available_at
        ORDER BY iex.timestamp_ist ASC
        """
        con.execute(query)
        df = con.execute("SELECT * FROM features").df()
    finally:
        con.close()

    for ts_col in ["timestamp_ist", "mkt_available_at", "weather_available_at"]:
        df[ts_col] = pd.to_datetime(df[ts_col]).dt.tz_convert(tz)
    df["delivery_date"] = pd.to_datetime(df["delivery_date"]).dt.tz_localize(None).dt.normalize()

    # Drop initial 14-day warmup rows so 0 NaNs remain
    df = df.dropna().reset_index(drop=True)

    # Tag chronological splits
    train_end = pd.Timestamp(str(splits_cfg["train_end"]))
    dev_start = pd.Timestamp(str(splits_cfg["dev_start"]))
    dev_end = pd.Timestamp(str(splits_cfg["dev_end"]))

    df["split"] = "test"
    df.loc[df["delivery_date"] <= train_end, "split"] = "train"
    df.loc[
        (df["delivery_date"] >= dev_start) & (df["delivery_date"] <= dev_end),
        "split",
    ] = "dev"
    return df


def run_feature_build(config_path: Path) -> pd.DataFrame:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    iex_df = pd.read_parquet(cfg["paths"]["processed_iex_parquet"])
    weather_df = pd.read_parquet(cfg["paths"]["processed_weather_parquet"])
    out_parquet = Path(cfg["paths"]["features_parquet"])
    duckdb_path = Path(cfg["paths"]["duckdb_path"])

    feat_df = assemble_feature_table(
        iex_df=iex_df,
        weather_df=weather_df,
        splits_cfg=cfg["splits"],
        tz=cfg["market"]["timezone"],
        duckdb_path=duckdb_path,
    )
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(out_parquet, index=False)

    print(f"Saved feature store: {feat_df.shape[0]:,} rows x {feat_df.shape[1]} cols")
    print("NaN count:", int(feat_df.isna().sum().sum()))
    print("Split breakdown:\n", feat_df["split"].value_counts().to_string())
    return feat_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DuckDB point-in-time feature store.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    args = parser.parse_args()
    run_feature_build(config_path=args.config)


if __name__ == "__main__":
    main()