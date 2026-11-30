from pathlib import Path

import numpy as np

from gridpulse.evaluation.metrics import compute_point_metrics
from gridpulse.ingest.iex import clean_iex_dam, load_raw_csvs
from gridpulse.models.naive import generate_naive_predictions

SAMPLE_PATH = Path("data/sample/iex_sample.csv")


def test_point_metrics_values_and_mase() -> None:
    y_true = np.array([3000.0, 8000.0, 5000.0])
    y_pred = np.array([3100.0, 7500.0, 5050.0])
    y_ref = np.array([2500.0, 8200.0, 5000.0])

    res = compute_point_metrics(y_true, y_pred, y_ref, naive_mae=216.6667)

    assert res["mae"] == 216.67
    assert res["mase"] == 1.0
    assert res["dir_acc"] == 100.0
    assert res["dir_coverage"] == 33.33


def test_naive_predictions_have_no_future_leakage() -> None:
    raw_df = load_raw_csvs(SAMPLE_PATH)
    clean_df = clean_iex_dam(raw_df)
    preds_before = generate_naive_predictions(clean_df)

    # Perturb the final delivery day and verify earlier predictions are unchanged
    modified_df = clean_df.copy()
    modified_df.iloc[-96:, modified_df.columns.get_loc("mcp_rs_mwh")] = 9999.0
    preds_after = generate_naive_predictions(modified_df)

    cutoff = len(clean_df) - 96
    for col in ["naive_yesterday", "naive_last_week", "naive_4w_median"]:
        s1 = preds_before[col].iloc[:cutoff]
        s2 = preds_after[col].iloc[:cutoff]
        assert s1.equals(s2), f"Leakage detected in {col}"