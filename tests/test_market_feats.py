from pathlib import Path

import numpy as np
import pandas as pd

from gridpulse.features.market_feats import build_market_features
from gridpulse.ingest.iex import clean_iex_dam, load_raw_csvs

SAMPLE_PATH = Path("data/sample/iex_sample.csv")


def test_market_features_shape_and_lags() -> None:
    clean_df = clean_iex_dam(load_raw_csvs(SAMPLE_PATH))
    mkt_df = build_market_features(clean_df)

    assert mkt_df.shape == (1344, 19)

    # Exact 1-day lag: row 96 must equal row 0's MCP
    assert np.isclose(mkt_df.loc[96, "mcp_lag_96"], clean_df.loc[0, "mcp_rs_mwh"])

    # After 7 full days (row 672 onward), all features except 14-day lag have 0 NaNs
    non_14d_cols = [c for c in mkt_df.columns if c != "mcp_lag_1344"]
    assert mkt_df.loc[672:, non_14d_cols].isna().sum().sum() == 0


def test_market_features_have_no_future_leakage() -> None:
    clean_df = clean_iex_dam(load_raw_csvs(SAMPLE_PATH))
    perturbed_df = clean_df.copy()

    # Overwrite the final day (rows 1248..1343) with an extreme price spike
    perturbed_df.loc[1248:, "mcp_rs_mwh"] = 99999.0

    orig_feats = build_market_features(clean_df)
    pert_feats = build_market_features(perturbed_df)

    # All 13 prior days (rows 0..1247) must be completely identical
    pd.testing.assert_frame_equal(orig_feats.iloc[:1248], pert_feats.iloc[:1248])