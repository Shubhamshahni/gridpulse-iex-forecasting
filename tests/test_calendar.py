from pathlib import Path

import numpy as np
import pandas as pd

from gridpulse.features.calendar_feats import build_calendar_features
from gridpulse.ingest.iex import clean_iex_dam, load_raw_csvs

SAMPLE_PATH = Path("data/sample/iex_sample.csv")


def test_calendar_shape_and_no_nans() -> None:
    clean_df = clean_iex_dam(load_raw_csvs(SAMPLE_PATH))
    cal_df = build_calendar_features(clean_df)

    assert cal_df.shape == (1344, 21)
    assert cal_df.isna().sum().sum() == 0
    assert (cal_df["coupling_regime"] == 0).all()


def test_cyclical_and_solar_hours() -> None:
    clean_df = clean_iex_dam(load_raw_csvs(SAMPLE_PATH))
    cal_df = build_calendar_features(clean_df)

    # sin^2 + cos^2 must equal 1.0 for every cyclical pair
    radius_sq = cal_df["block_sin"] ** 2 + cal_df["block_cos"] ** 2
    assert np.allclose(radius_sq, 1.0)

# Solar hours (blocks 40..59 = 10:00..14:45 IST) should be 20 blocks per day
    first_day = cal_df["delivery_date"].iloc[0]
    assert cal_df[cal_df["delivery_date"] == first_day]["is_solar_hour"].sum() == 20


def test_indian_holidays_and_year_boundary() -> None:
    dates = pd.to_datetime(["2024-12-31", "2025-01-25", "2025-01-26", "2025-08-15"])
    df = pd.DataFrame(
        {
            "timestamp_ist": dates.tz_localize("Asia/Kolkata"),
            "delivery_date": dates,
            "block_id": [0, 0, 0, 0],
        }
    )
    cal_df = build_calendar_features(df).set_index("delivery_date")

    # Republic Day (Jan 26) and Independence Day (Aug 15) must be flagged as holidays
    assert cal_df.loc["2025-01-26", "is_holiday"] == 1
    assert cal_df.loc["2025-08-15", "is_holiday"] == 1

    # TODO 1: Assert that Jan 25 (1 day before Republic Day) has is_festival_window == 1

    # TODO 2: Assert that Dec 31, 2024 finds a holiday in Jan 2025 (0 < days_to_next_holiday <= 31)