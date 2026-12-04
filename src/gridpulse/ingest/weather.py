import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

HUBS: dict[str, dict[str, float]] = {
    "delhi": {"lat": 28.6139, "lon": 77.2090, "load_weight": 0.30},
    "mumbai": {"lat": 19.0760, "lon": 72.8777, "load_weight": 0.30},
    "chennai": {"lat": 13.0827, "lon": 80.2707, "load_weight": 0.22},
    "kolkata": {"lat": 22.5726, "lon": 88.3639, "load_weight": 0.18},
    "jodhpur": {"lat": 26.2389, "lon": 73.0243, "load_weight": 0.00},
}

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
]

ARCHIVE_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def fetch_hub_weather(
    hub: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    cache_dir: Path,
    tz: str = "Asia/Kolkata",
) -> pd.DataFrame:
    """Download hourly archived forecast weather for one hub in yearly chunks with CSV cache."""
    cache_file = cache_dir / f"{hub}_{start_date}_{end_date}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)

    cache_dir.mkdir(parents=True, exist_ok=True)
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    chunks: list[pd.DataFrame] = []
    for year in range(start_ts.year, end_ts.year + 1):
        chunk_start = max(start_ts, pd.Timestamp(f"{year}-01-01")).strftime("%Y-%m-%d")
        chunk_end = min(end_ts, pd.Timestamp(f"{year}-12-31")).strftime("%Y-%m-%d")
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": chunk_start,
            "end_date": chunk_end,
            "hourly": ",".join(HOURLY_VARS),
            "timezone": tz,
        }
        resp = requests.get(ARCHIVE_FORECAST_URL, params=params, timeout=60)
        resp.raise_for_status()
        hourly = resp.json()["hourly"]
        chunks.append(pd.DataFrame(hourly))
        time.sleep(0.4)

    hub_df = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["time"])
    hub_df.to_csv(cache_file, index=False)
    print(f"Downloaded & cached {hub}: {len(hub_df):,} hourly rows")
    return hub_df


def align_hourly_to_15min(hourly_df: pd.DataFrame, tz: str = "Asia/Kolkata") -> pd.DataFrame:
    """Convert hourly Open-Meteo timestamps to a 15-min IST grid without lookahead."""
    df = hourly_df.copy()
    df["timestamp_ist"] = pd.to_datetime(df["time"]).dt.tz_localize(tz)
    df = (
        df.drop(columns=["time"])
        .drop_duplicates(subset=["timestamp_ist"])
        .sort_values("timestamp_ist")
    )

    start_ts = df["timestamp_ist"].min().normalize()
    end_ts = df["timestamp_ist"].max().normalize() + pd.Timedelta(hours=23, minutes=45)
    full_grid = pd.date_range(start=start_ts, end=end_ts, freq="15min", tz=tz)

    aligned = df.set_index("timestamp_ist").reindex(full_grid)
    aligned.index.name = "timestamp_ist"
    aligned = aligned.ffill(limit=3).ffill().bfill().reset_index()
    return aligned


def build_grid_weather_features(
    hub_15min: dict[str, pd.DataFrame],
    tz: str = "Asia/Kolkata",
) -> pd.DataFrame:
    """Combine 5 regional 15-min weather frames into national & regional grid predictors."""
    base_ts = hub_15min["delhi"]["timestamp_ist"]
    out = pd.DataFrame({"timestamp_ist": base_ts})
    out["delivery_date"] = out["timestamp_ist"].dt.tz_localize(None).dt.normalize()
    out["block_id"] = out["timestamp_ist"].dt.hour * 4 + out["timestamp_ist"].dt.minute // 15

    temp_nat = pd.Series(0.0, index=out.index)
    hum_nat = pd.Series(0.0, index=out.index)
    cloud_nat = pd.Series(0.0, index=out.index)

    for hub, meta in HUBS.items():
        w = meta["load_weight"]
        if w > 0:
            hdf = hub_15min[hub]
            temp_nat = temp_nat + w * hdf["temperature_2m"].to_numpy()
            hum_nat = hum_nat + w * hdf["relative_humidity_2m"].to_numpy()
            cloud_nat = cloud_nat + w * hdf["cloud_cover"].to_numpy()

    out["temp_national_c"] = temp_nat
    out["humidity_national_pct"] = hum_nat
    out["cloud_national_pct"] = cloud_nat
    out["wind_south_west_ms"] = 0.5 * (
        hub_15min["chennai"]["wind_speed_10m"].to_numpy()
        + hub_15min["mumbai"]["wind_speed_10m"].to_numpy()
    )
    out["solar_jodhpur_wm2"] = hub_15min["jodhpur"]["shortwave_radiation"].to_numpy()
    out["temp_delhi_c"] = hub_15min["delhi"]["temperature_2m"].to_numpy()

    out["cdh_24"] = np.maximum(out["temp_national_c"] - 24.0, 0.0)
    out["hdh_18"] = np.maximum(18.0 - out["temp_delhi_c"], 0.0)
    out["available_at"] = (
        out["timestamp_ist"].dt.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=6)
    )
    return out


def run_weather_ingestion(config_path: Path) -> pd.DataFrame:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    iex_df = pd.read_parquet(cfg["paths"]["processed_iex_parquet"])
    start_date = str(iex_df["delivery_date"].min().date())
    end_date = str(iex_df["delivery_date"].max().date())
    tz = cfg["market"]["timezone"]
    cache_dir = Path(cfg["paths"]["raw_weather_dir"])
    out_parquet = Path(cfg["paths"]["processed_weather_parquet"])

    hub_15min: dict[str, pd.DataFrame] = {}
    for hub, meta in HUBS.items():
        raw_hourly = fetch_hub_weather(
            hub=hub,
            lat=meta["lat"],
            lon=meta["lon"],
            start_date=start_date,
            end_date=end_date,
            cache_dir=cache_dir,
            tz=tz,
        )
        hub_15min[hub] = align_hourly_to_15min(raw_hourly, tz=tz)

    weather_df = build_grid_weather_features(hub_15min, tz=tz)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_parquet(out_parquet, index=False)
    print(f"Saved {len(weather_df):,} weather rows x {weather_df.shape[1]} cols to {out_parquet}")
    return weather_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & align Open-Meteo forecast weather.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    args = parser.parse_args()
    run_weather_ingestion(config_path=args.config)


if __name__ == "__main__":
    main()