import numpy as np
import pandas as pd

from gridpulse.ingest.weather import (
    HUBS,
    align_hourly_to_15min,
    build_grid_weather_features,
)


def _make_mock_hourly(temp_c: float, solar_wm2: float = 400.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": ["2025-05-15T12:00", "2025-05-15T13:00"],
            "temperature_2m": [temp_c, temp_c + 1.0],
            "relative_humidity_2m": [50.0, 48.0],
            "cloud_cover": [20.0, 25.0],
            "wind_speed_10m": [10.0, 12.0],
            "shortwave_radiation": [solar_wm2, solar_wm2 + 50.0],
        }
    )


def test_weather_alignment_and_grid_features() -> None:
    hub_15min = {
        hub: align_hourly_to_15min(_make_mock_hourly(temp_c=34.0, solar_wm2=850.0))
        for hub in HUBS
    }
    weather_df = build_grid_weather_features(hub_15min)

    # Full day (96 blocks) x 12 columns, zero NaNs
    assert weather_df.shape == (96, 12)
    assert weather_df.isna().sum().sum() == 0

    # Point-in-time rule: available_at (06:00 IST on D-1) must precede delivery
    assert (weather_df["available_at"] < weather_df["timestamp_ist"]).all()

    # Load weights sum to 1.0 -> weighted temp at 12:00 equals 34.0 C, CDH = 10.0, HDH = 0.0
    row_1200 = weather_df[weather_df["block_id"] == 48].iloc[0]
    assert np.isclose(row_1200["temp_national_c"], 34.0)
    assert np.isclose(row_1200["cdh_24"], 10.0)
    assert np.isclose(row_1200["hdh_18"], 0.0)
    assert np.isclose(row_1200["solar_jodhpur_wm2"], 850.0)