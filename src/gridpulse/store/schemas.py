import pandas as pd
import pandera.pandas as pa

IEX_DAM_SCHEMA = pa.DataFrameSchema(
    columns={
        "timestamp_ist": pa.Column(
            pd.DatetimeTZDtype(tz="Asia/Kolkata"),
            nullable=False,
            unique=True,
        ),
        "delivery_date": pa.Column("datetime64[ns]", nullable=False),
        "block_id": pa.Column(int, checks=pa.Check.in_range(0, 95), nullable=False),
        "purchase_bid_mw": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False),
        "sell_bid_mw": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False),
        "mcv_mw": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False),
        "final_scheduled_vol_mw": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False),
        "mcp_rs_mwh": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False),
        "is_missing": pa.Column(bool, nullable=False),
        "available_at": pa.Column(
            pd.DatetimeTZDtype(tz="Asia/Kolkata"),
            nullable=False,
        ),
    },
    checks=[
        pa.Check(
            lambda df: (df["available_at"] < df["timestamp_ist"]).all(),
            error="available_at must precede delivery timestamp_ist",
        )
    ],
    strict=True,
    coerce=True,
)