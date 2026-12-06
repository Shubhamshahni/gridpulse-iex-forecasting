from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gridpulse.models.tsfm import evaluate_tsfm


class _MockBatchForecaster:
    """Deterministic mock forecaster that tests clipping and quantile sorting."""

    def predict_batch(
        self, windows: list[np.ndarray], horizon: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = np.array([float(np.mean(w[-horizon:])) for w in windows], dtype=np.float32)
        # Intentionally include out-of-bounds (<0, >10000) and swapped quantiles
        q10 = np.tile((means + 500.0)[:, None], (1, horizon))
        q50 = np.tile(means[:, None], (1, horizon))
        q90 = np.tile((means - 500.0)[:, None], (1, horizon))
        q90[0, 0] = 12500.0
        q10[0, 1] = -250.0
        return q10, q50, q90


def test_evaluate_tsfm_end_to_end(tmp_path: Path) -> None:
    timestamps = pd.date_range(
        "2024-12-23 00:00", periods=12 * 96, freq="15min", tz="Asia/Kolkata"
    )
    delivery_date = timestamps.tz_localize(None).normalize()
    block_id = timestamps.hour * 4 + timestamps.minute // 15

    iex_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "mcp_rs_mwh": 3500.0 + block_id * 30.0 + np.arange(len(timestamps)) * 0.25,
        }
    )
    iex_path = tmp_path / "iex_dam.parquet"
    iex_df.to_parquet(iex_path, index=False)

    data_cfg = {
        "splits": {
            "train_end": "2024-12-31",
            "dev_start": "2025-01-01",
            "dev_end": "2025-01-03",
        }
    }
    data_cfg_path = tmp_path / "data.yaml"
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")

    models_cfg = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
    models_cfg["tsfm"]["batch_size"] = 2
    models_cfg_path = tmp_path / "models.yaml"
    models_cfg_path.write_text(yaml.safe_dump(models_cfg), encoding="utf-8")

    out_path = tmp_path / "chronos_dev.parquet"
    metrics = evaluate_tsfm(
        iex_parquet_path=iex_path,
        data_cfg_path=data_cfg_path,
        models_cfg_path=models_cfg_path,
        preds_out_path=out_path,
        forecaster=_MockBatchForecaster(),
    )

    preds = pd.read_parquet(out_path)
    assert len(preds) == 3 * 96
    assert preds["tsfm_pred"].between(0.0, 10000.0).all()
    assert preds["tsfm_q10"].between(0.0, 10000.0).all()
    assert preds["tsfm_q90"].between(0.0, 10000.0).all()
    assert (preds["tsfm_q10"] <= preds["tsfm_q50"]).all()
    assert (preds["tsfm_q50"] <= preds["tsfm_q90"]).all()
    assert metrics["mae"] >= 0.0