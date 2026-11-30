import argparse
from pathlib import Path

import pandas as pd
import yaml

from gridpulse.store.schemas import IEX_DAM_SCHEMA

COLUMN_MAP = {
    "Purchase Bid (MW)": "purchase_bid_mw",
    "Sell Bid (MW)": "sell_bid_mw",
    "MCV (MW)": "mcv_mw",
    "Final Scheduled Volume (MW)": "final_scheduled_vol_mw",
    "MCP (Rs/MWh)": "mcp_rs_mwh",
}


def _parse_delivery_date(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    sample = cleaned.iloc[0]
    if len(sample.split("-")[0]) == 4:
        return pd.to_datetime(cleaned, format="%Y-%m-%d")
    return pd.to_datetime(cleaned, format="%d-%m-%Y")


def _parse_block_id(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    if cleaned.str.contains(":").any():
        start_time = cleaned.str.split("-").str[0].str.strip()
        parts = start_time.str.split(":")
        hours = parts.str[0].astype(int)
        mins = parts.str[1].astype(int)
        return hours * 4 + (mins // 15)
    return cleaned.astype(int) - 1


def load_raw_csvs(input_path: Path) -> pd.DataFrame:
    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(input_path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found at {input_path}")
    frames = [pd.read_csv(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def clean_iex_dam(raw_df: pd.DataFrame, tz: str = "Asia/Kolkata") -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]

    delivery_date = _parse_delivery_date(df["Date"])
    block_id = _parse_block_id(df["Time Block"])

    naive_ts = delivery_date + pd.to_timedelta(block_id * 15, unit="min")
    df["timestamp_ist"] = naive_ts.dt.tz_localize(tz)

    for raw_col, clean_col in COLUMN_MAP.items():
        series = df[raw_col].astype(str).str.replace(",", "", regex=False).str.strip()
        df[clean_col] = pd.to_numeric(series, errors="raise").astype(float)

    df = df.drop_duplicates(subset=["timestamp_ist"], keep="last").sort_values("timestamp_ist")

    start_ts = df["timestamp_ist"].min().normalize()
    end_ts = df["timestamp_ist"].max().normalize() + pd.Timedelta(hours=23, minutes=45)
    full_grid = pd.date_range(start=start_ts, end=end_ts, freq="15min", tz=tz)

    grid_df = df.set_index("timestamp_ist").reindex(full_grid)
    grid_df.index.name = "timestamp_ist"
    grid_df = grid_df.reset_index()

    grid_df["is_missing"] = grid_df["mcp_rs_mwh"].isna()
    for clean_col in COLUMN_MAP.values():
        grid_df[clean_col] = grid_df[clean_col].fillna(0.0)

    grid_df["delivery_date"] = grid_df["timestamp_ist"].dt.tz_localize(None).dt.normalize()
    grid_df["block_id"] = (
        grid_df["timestamp_ist"].dt.hour * 4 + grid_df["timestamp_ist"].dt.minute // 15
    )
    grid_df["available_at"] = (
        grid_df["timestamp_ist"].dt.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=15)
    )

    ordered_cols = list(IEX_DAM_SCHEMA.columns.keys())
    validated_df = IEX_DAM_SCHEMA.validate(grid_df[ordered_cols])
    return validated_df


def run_ingestion(config_path: Path, input_override: Path | None = None) -> pd.DataFrame:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    input_path = input_override or Path(cfg["paths"]["raw_iex_dir"])
    output_path = Path(cfg["paths"]["processed_iex_parquet"])
    tz = cfg["market"]["timezone"]

    raw_df = load_raw_csvs(input_path)
    clean_df = clean_iex_dam(raw_df, tz=tz)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(output_path, index=False)

    missing_count = int(clean_df["is_missing"].sum())
    cap_hits = int((clean_df["mcp_rs_mwh"] >= 9500.0).sum())
    print(f"Saved {len(clean_df):,} rows to {output_path}")
    start_d = clean_df["delivery_date"].min().date()
    end_d = clean_df["delivery_date"].max().date()
    print(f"Range: {start_d} -> {end_d}")
    print(f"Missing blocks: {missing_count} | Cap-hit blocks (>=9500): {cap_hits:,}")
    return clean_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and validate IEX DAM 15-min data.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--input", type=Path, default=None)
    args = parser.parse_args()
    run_ingestion(config_path=args.config, input_override=args.input)


if __name__ == "__main__":
    main()