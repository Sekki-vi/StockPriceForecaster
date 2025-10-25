"""
Stock Price Forecaster (LSTM/GRU) — Price or Return Targets
-----------------------------------------------------------
Forecasts the next 5 days of stock prices.

Quick start:
  python -m venv .venv && source .venv/bin/activate    # Windows: .venv/Scripts/activate
  pip install -r requirements.txt
  python stock_price_forecaster.py --ticker AAPL --start 2022-10-01 --end 2025-10-25 --lookback 90 --horizon 5 --epochs 35 --model gru --target_mode return
"""
from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)

def _ensure_dirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)

@dataclass
class Config:
    ticker: str
    start: str
    end: str
    lookback: int = 60
    horizon: int = 5
    features: str = "default"
    batch_size: int = 64
    epochs: int = 25
    lr: float = 1e-3
    model: str = "lstm"
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    artifacts_dir: str = "artifacts"
    target_mode: str = "price"

def download_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}.")
    df = df.dropna().copy()
    return df

def add_features(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if mode == "ohlcv":
        out["Open"] = df["Open"]
        out["High"] = df["High"]
        out["Low"] = df["Low"]
        out["Close"] = df["Close"]
        out["Volume"] = df["Volume"].replace(0, np.nan).ffill()
    else:
        out["Close"] = df["Close"]
        out["Volume"] = df["Volume"].replace(0, np.nan).ffill()
        out["Returns"] = df["Close"].pct_change().fillna(0.0)
    return out.dropna()

def windowize(X: np.ndarray, y: np.ndarray, lookback: int, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for i in range(lookback, len(X) - horizon + 1):
        Xs.append(X[i - lookback:i])
        ys.append(y[i:i + horizon])
    return np.asarray(Xs), np.asarray(ys)

def split_ts(X, y, val_ratio=0.1, test_ratio=0.1):
    n = len(X)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    return (X[:n_train], y[:n_train], X[n_train:n_train + n_val], y[n_train:n_train + n_val], X[n_train + n_val:], y[n_train + n_val:])

def build_model(input_steps: int, input_dim: int, horizon: int, kind: str = "lstm", lr: float = 1e-3) -> keras.Model:
    model = keras.Sequential()
    rnn_layer = layers.LSTM if kind.lower() == "lstm" else layers.GRU
    model.add(rnn_layer(128, return_sequences=True, input_shape=(input_steps, input_dim)))
    model.add(layers.Dropout(0.2))
    model.add(rnn_layer(64))
    model.add(layers.Dropout(0.1))
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(horizon))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model

def metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100)
    return mae, rmse, mape

def run(cfg: Config):
    _ensure_dirs(cfg.artifacts_dir)
    print(f"Downloading {cfg.ticker} from {cfg.start} to {cfg.end}...")
    raw = download_prices(cfg.ticker, cfg.start, cfg.end)
    feats = add_features(raw, cfg.features)

    close = feats["Close"].values.reshape(-1, 1)
    if cfg.target_mode == "return":
        log_close = np.log(close)
        log_ret = np.diff(log_close, axis=0, prepend=log_close[:1])
        target = log_ret
    else:
        target = close

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feats.values)
    joblib.dump(scaler, os.path.join(cfg.artifacts_dir, f"{cfg.ticker}_scaler.pkl"))

    X_seq, y_seq = windowize(X_scaled, target, cfg.lookback, cfg.horizon)
    last_close_aligned = feats["Close"].values[cfg.lookback - 1: cfg.lookback - 1 + len(X_seq)]
    X_tr, y_tr, X_va, y_va, X_te, y_te = split_ts(X_seq, y_seq, cfg.val_ratio, cfg.test_ratio)
    lc_te = last_close_aligned[len(X_tr)+len(X_va):]

    model = build_model(cfg.lookback, X_tr.shape[-1], cfg.horizon, cfg.model, cfg.lr)
    model._cfg_target_mode = cfg.target_mode
    history = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=cfg.epochs, batch_size=cfg.batch_size, verbose=1)

    y_pred = model.predict(X_te)
    if cfg.target_mode == "return":
        y_pred_price = lc_te.reshape(-1, 1) * np.exp(np.cumsum(y_pred, axis=1))
        y_true_price = lc_te.reshape(-1, 1) * np.exp(np.cumsum(y_te.squeeze(), axis=1))
    else:
        y_pred_price = y_pred
        y_true_price = y_te.squeeze()

    mae, rmse, mape = metrics(y_true_price[:, -1], y_pred_price[:, -1])
    print(f"\nTest metrics -> MAE={mae:.2f} RMSE={rmse:.2f} MAPE={mape:.2f}%")

    future = walk_forward_forecast(model, feats, scaler, cfg.lookback, cfg.horizon)
    print("\nNext 5-day forecast:")
    for i, val in enumerate(future, 1):
        print(f"  Day +{i}: ${val:.2f}")

def walk_forward_forecast(model: keras.Model, feats: pd.DataFrame, scaler: StandardScaler, lookback: int, horizon: int):
    X_all = scaler.transform(feats.values)
    window = X_all[-lookback:].copy()
    yhat = model.predict(window[None, ...])[0]
    if getattr(model, "_cfg_target_mode", "price") == "return":
        last_price = float(feats["Close"].values[-1])
        price_path = last_price * np.exp(np.cumsum(yhat))
        return price_path.tolist()
    return yhat.tolist()

def parse_args() -> Config:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--lookback", type=int, default=90)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--model", default="gru")
    ap.add_argument("--target_mode", default="return")
    return Config(**vars(ap.parse_args()))

if __name__ == "__main__":
    cfg = parse_args()
    run(cfg)
