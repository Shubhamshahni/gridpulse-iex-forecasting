from pathlib import Path

import holidays
import numpy as np
import pandas as pd


def build_calendar_features(df: pd.DataFrame, coupling_live: bool = False) -> pd.DataFrame:
    out = df[["timestamp_ist", "delivery_date", "block_id"]].copy()

    # 1. Discrete time: day_of_week, is_weekend, month, is_solar_hour
    out["day_of_week"] = out["delivery_date"].dt.day_of_week
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = out["delivery_date"].dt.month
    out["is_solar_hour"] = out["block_id"].between(40, 59).astype(int)

    # 2. Cyclical sin/cos encodings: block (P=96), dow (P=7), doy (P=365.25)
    doy = out["delivery_date"].dt.day_of_year
    out["block_sin"] = np.sin(2 * np.pi * out["block_id"] / 96)
    out["block_cos"] = np.cos(2 * np.pi * out["block_id"] / 96)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # 3. Indian holidays: is_holiday, days_to_next_holiday, is_festival_window
    min_y = int(out["delivery_date"].dt.year.min())
    max_y = int(out["delivery_date"].dt.year.max())
    in_holidays = holidays.country_holidays("IN", years=range(min_y, max_y + 2))
    holiday_dates = np.sort(pd.to_datetime(list(in_holidays.keys())).normalize().to_numpy())
    holiday_set = set(pd.to_datetime(holiday_dates))

    unique_dates = pd.Index(out["delivery_date"].unique())
    out["is_holiday"] = out["delivery_date"].isin(holiday_set).astype(int)

    idx = np.searchsorted(holiday_dates, unique_dates.to_numpy(), side="left")
    days_to_next = (holiday_dates[idx] - unique_dates.to_numpy()) / np.timedelta64(1, "D")
    out["days_to_next_holiday"] = out["delivery_date"].map(
        dict(zip(unique_dates, days_to_next.astype(int)))
    )

    fest_map = {
        d: int(
            d in holiday_set
            or (d - pd.Timedelta(days=1)) in holiday_set
            or (d + pd.Timedelta(days=1)) in holiday_set
        )
        for d in unique_dates
    }
    out["is_festival_window"] = out["delivery_date"].map(fest_map)

    # 4. Season one-hot flags (summer, monsoon, post_monsoon, winter) & coupling_regime
    out["season_summer"] = out["month"].isin([3, 4, 5, 6]).astype(int)
    out["season_monsoon"] = out["month"].isin([7, 8, 9]).astype(int)
    out["season_post_monsoon"] = out["month"].isin([10, 11]).astype(int)
    out["season_winter"] = out["month"].isin([12, 1, 2]).astype(int)
    out["coupling_regime"] = int(coupling_live)

    return out


if __name__ == "__main__":
    df = pd.read_parquet(Path("data/processed/iex_dam.parquet"))
    cal_df = build_calendar_features(df)
    print("Output shape:", cal_df.shape)
    print(cal_df.head(3))