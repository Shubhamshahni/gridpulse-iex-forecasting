import numpy as np
import pandas as pd


def compute_point_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_ref: np.ndarray | pd.Series,
    naive_mae: float | None = None,
    deadband_rs: float = 300.0,
    deadband_pct: float = 0.03,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yr = np.asarray(y_ref, dtype=float)

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mase = float(mae / naive_mae) if naive_mae and naive_mae > 0 else np.nan

    # Safe MAPE (skip exact zeros) and symmetric SMAPE
    nonzero = np.abs(yt) > 1e-6
    mape = float(np.mean(np.abs(err[nonzero] / yt[nonzero])) * 100.0)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    valid_smape = denom > 1e-6
    smape = float(np.mean(np.abs(err[valid_smape]) / denom[valid_smape]) * 100.0)

    # Directional accuracy with dead-band relative to day-D same-block reference
    actual_move = yt - yr
    pred_move = yp - yr
    threshold = np.maximum(deadband_rs, deadband_pct * np.abs(yr))

    active_mask = np.abs(actual_move) >= threshold
    dir_coverage = float(np.mean(active_mask) * 100.0)
    if np.any(active_mask):
        hits = np.sign(pred_move[active_mask]) == np.sign(actual_move[active_mask])
        dir_acc = float(np.mean(hits) * 100.0)
    else:
        dir_acc = np.nan

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mase": round(mase, 4) if not np.isnan(mase) else np.nan,
        "smape": round(smape, 2),
        "mape": round(mape, 2),
        "dir_acc": round(dir_acc, 2) if not np.isnan(dir_acc) else np.nan,
        "dir_coverage": round(dir_coverage, 2),
    }