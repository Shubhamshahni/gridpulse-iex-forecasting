# GridPulse Engineering Log

## Week 1: Setup, Data & Baseline

### Project Guardrails & Verified Checks (Nov 2026)
- **Forecast origin locked at 10:00 AM IST:** IEX DAM bidding runs 10:00–12:00 IST for next-day delivery; zero data published after 10:00 IST on Day D can enter features.
- **Market coupling status:** Verified as not yet live in India (CERC draft regulations still under process; IEX confirmed no 2026 go-live). Set `coupling_regime = 0` across historical data while keeping the flag ready in code.
- **Data & model licensing:** IEX terms prohibit automated scraping and redistribution of raw exports—kept `data/raw/` and `data/processed/` strictly git-ignored, committing only a 14-day sample (`data/sample/iex_sample.csv`) for CI/tests. TimesFM 3.0 weights are non-commercial only, so public serving will use TimesFM 2.5 (Apache-2.0), LightGBM (MIT), and Kronos (MIT).

### IEX DAM Dataset Ingestion
- Collected 15-minute DAM market snapshot data from **2022-04-01 to 2026-11-30**.
- Verified **163,680 rows × 8 columns** (1,705 complete days × 96 blocks) with **zero NaN values** and zero missing blocks.
- Marked `final_scheduled_vol_mw` as excluded from predictive features due to T+2 curtailment revisions; unconstrained `mcv_mw` will be used instead.

### Week 1 EDA & Seasonal-Naive Baseline (Dev: 2025-01-01 to 2026-06-30)
- **Cap-hit frequency:** 31,255 of 163,680 total blocks (~19.1%) cleared at or above Rs 9,500/MWh, heavily concentrated during evening peak hours (18:00–22:00 IST) alongside a deep midday solar trough (10:00–15:00 IST).
- **Dev baseline results (52,416 blocks):**
  - `naive_yesterday` (lag 96): **MAE 639.43 Rs/MWh**, RMSE 1,308.04, MASE 1.0000, SMAPE 18.94%, MAPE 27.65%.
  - `naive_4w_median`: **MAE 976.31 Rs/MWh**, MASE 1.5268, **Directional Accuracy 71.66%** (on 44.64% active move blocks)—showing strong mean reversion after price spikes.
  - `naive_last_week` (lag 672): **MAE 1,007.80 Rs/MWh**, MASE 1.5761, Directional Accuracy 68.67%.