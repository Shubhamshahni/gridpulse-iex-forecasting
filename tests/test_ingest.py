from pathlib import Path

from gridpulse.ingest.iex import clean_iex_dam, load_raw_csvs

SAMPLE_PATH = Path("data/sample/iex_sample.csv")


def test_sample_ingestion_validates_cleanly() -> None:
    raw_df = load_raw_csvs(SAMPLE_PATH)
    clean_df = clean_iex_dam(raw_df)

    assert len(clean_df) == 1344
    assert int(clean_df["is_missing"].sum()) == 0
    assert str(clean_df["timestamp_ist"].dt.tz) == "Asia/Kolkata"
    assert (clean_df["available_at"] < clean_df["timestamp_ist"]).all()


def test_missing_block_is_flagged_not_dropped() -> None:
    raw_df = load_raw_csvs(SAMPLE_PATH).drop(index=10).reset_index(drop=True)
    clean_df = clean_iex_dam(raw_df)

    assert len(clean_df) == 1344
    assert int(clean_df["is_missing"].sum()) == 1


def test_price_cap_is_preserved() -> None:
    raw_df = load_raw_csvs(SAMPLE_PATH)
    raw_df.loc[0, "MCP (Rs/MWh)"] = 10000.0
    clean_df = clean_iex_dam(raw_df)

    assert clean_df.loc[0, "mcp_rs_mwh"] == 10000.0