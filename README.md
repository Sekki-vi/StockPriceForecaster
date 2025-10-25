# Stock Price Forecaster (LSTM/GRU) — Price vs Return Targets

This project trains an RNN (LSTM or GRU) to forecast stock prices from historical OHLCV data via yfinance. It supports **two target modes**:

- **price**  : Predict the next absolute closing prices.
- **return** : Predict log-returns and map them back to price (recommended to avoid mean-reverting to historic levels when the current price regime is different).

## Why "return" mode?
Prices are non-stationary and can drift far from historic means. Predicting returns anchors forecasts to the latest level:

- The model learns small, stationary changes.
- We reconstruct price with: `P_{t+1} = P_t * exp(r_hat)`.
- This avoids predictions collapsing toward old price ranges when today’s price is much higher/lower.

## Setup
```bash
python -m venv .venv
# Windows: .venv/Scripts/activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Train & Evaluate
> ⚠️ **yfinance `end` is exclusive** — include the next calendar day to cover the latest trading day.
```bash
python stock_price_forecaster.py --ticker AAPL --start 2022-10-01 --end 2025-10-25
```
Artifacts are saved to `./artifacts/`:
- `<TICKER>_model.keras` — trained model
- `<TICKER>_scaler.pkl` — feature scaler for inputs
- `<TICKER>_plots.png` — loss curves and test-set predictions vs naive baseline

The console prints metrics vs a **naive baseline** (next price = last observed close): MAE, RMSE, and MAPE.

## Common Tips
- If predictions look too low/high, prefer `--target_mode return` and shorten history to the last 2–3 years.
- Increase `--lookback` (e.g., 90–120) and training `--epochs` for stability.
- Try `--model gru` for a strong baseline.
- Use `--features ohlcv` to add Open/High/Low if you want more context.

## Walk-Forward Forecast
After training, the script prints a small walk-forward prediction for the next `horizon` steps. In return mode it produces a **price path** using cumulative predicted returns.

## Disclaimer
This code is for **educational purposes** and is **not financial advice**. Past performance does not guarantee future results.
"""