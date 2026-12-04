import numpy as np
import pandas as pd

from gridpulse.features.build import assemble_feature_table


def _make_20day_fixture() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    timestamps = pd.date_range("2024-12-20 00:00", periods=20 * 96, freq="15min", tz="Asia/Kolkata")
    delivery_date = timestamps.tz_localize(None).normalize()
    block_id = timestamps.hour * 4 + timestamps.minute // 15

    iex_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "mcp_rs_mwh": 3500.0 + (block_id * 25.0) + np.arange(len(timestamps)) * 0.5,
            "purchase_bid_mw": 8000.0,
            "sell_bid_mw": 7500.0,
            "mcv_mw": 6500.0,
            "final_scheduled_volume_mw": 6490.0,
            "available_at": timestamps.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=15),
        }
    )

    weather_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "temp_national_c": 26.0,
            "humidity_national_pct": 55.0,
            "cloud_national_pct": 20.0,
            "wind_south_west_ms": 9.0,
            "solar_jodhpur_wm2": 500.0,
            "temp_delhi_c": 16.0,
            "cdh_24": 2.0,
            "hdh_18": 2.0,
            "available_at": timestamps.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=6),
        }
    )

    splits_cfg = {
        "train_end": "2024-12-31",
        "dev_start": "2025-01-01",
        "dev_end": "2026-06-30",
    }
    return iex_df, weather_df, splits_cfg


def test_feature_store_excludes_t2_volume_and_future_prices() -> None:
    iex_df, weather_df, splits_cfg = _make_20day_fixture()
    orig_feats = assemble_feature_table(iex_df, weather_df, splits_cfg)

    # 14 warmup days dropped -> 6 days (576 blocks) x 49 columns remain
    assert orig_feats.shape == (576, 49)
    assert "final_scheduled_volume_mw" not in orig_feats.columns

    # Perturb the final day's clearing price (day 20 -> rows 1824..1919)
    perturbed_iex = iex_df.copy()
    perturbed_iex.loc[19 * 96 :, "mcp_rs_mwh"] = 99999.0
    pert_feats = assemble_feature_table(perturbed_iex, weather_df, splits_cfg)

    # All 5 earlier surviving days (480 blocks) must have identical feature columns
    feature_cols = [c for c in orig_feats.columns if c != "mcp_rs_mwh"]
    pd.testing.assert_frame_equal(
        orig_feats.iloc[:480][feature_cols],
        pert_feats.iloc[:480][feature_cols],
    )


def test_late_weather_after_10am_cutoff_is_blocked() -> None:
    iex_df, weather_df, splits_cfg = _make_20day_fixture()

    # Simulate day 20 weather arriving at 11:00 AM IST on day 19 (1 hr after 10:00 AM cutoff)
    late_weather = weather_df.copy()
    late_weather.loc[19 * 96 :, "available_at"] = (
        late_weather.loc[19 * 96 :, "timestamp_ist"].dt.normalize()
        - pd.Timedelta(days=1)
        + pd.Timedelta(hours=11)
    )

    filtered_feats = assemble_feature_table(iex_df, late_weather, splits_cfg)
    assert len(filtered_feats) == 480