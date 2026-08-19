"""
02-nse-baseline.py
==================
YOUR FIRST REAL EXPERIMENT: vanilla supervised baselines on actual NSE data.

This is "Choice 5 (baselines)" from the design framework. It downloads real
Indian market data via yfinance, builds the same features/labels as the
starter pipeline, trains 3 vanilla models + a voting ensemble, and evaluates
honestly (chronological split, backtest with fees).

Run:
    python 02-nse-baseline.py

Outputs (saved to PhD/data/ and PhD/results/):
    data/<TICKER>.csv          -> raw OHLCV you downloaded (your dataset!)
    results/nse_baseline_report.csv  -> the numbers for your baseline chapter

NOTE ON EXPECTED RESULTS: direction-prediction AUC on real markets is usually
0.50-0.55 (the market is hard). That is NORMAL and is the honest baseline your
"design" must beat. Anyone reporting 90% accuracy on stock direction either
leaked data or is fooling themselves.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Config (Choice 2 - data design)
# ----------------------------------------------------------------------------
TICKERS = ["^NSEI", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"]
START, END = "2010-01-01", "2024-12-31"
HORIZON = 5          # predict direction 5 trading days ahead
TRAIN_FRAC = 0.8     # first 80% train, last 20% test (chronological)

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "sma_ratio", "rsi", "vol20", "macd",
    "ret_lag1", "ret_lag3", "ret_lag5",
]


# ----------------------------------------------------------------------------
# Data + features + labels (Choices 2, 3, 4)
# ----------------------------------------------------------------------------
def download_ticker(ticker: str) -> pd.DataFrame:
    """Download one ticker and save the raw OHLCV to data/ as your dataset."""
    df = yf.download(
        ticker, start=START, end=END, auto_adjust=True, progress=False
    )
    if isinstance(df.columns, pd.MultiIndex):          # multi-ticker safety
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    df.to_csv(DATA_DIR / f"{ticker.replace('^', '')}.csv")
    print(f"  downloaded {ticker}: {len(df)} trading days "
          f"({df.index[0].date()} -> {df.index[-1].date()})")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    df["sma10"] = close.rolling(10).mean()
    df["sma30"] = close.rolling(30).mean()
    df["sma_ratio"] = df["sma10"] / df["sma30"]

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi"] = 100 - 100 / (1 + rs)

    df["ret"] = close.pct_change()
    df["vol20"] = df["ret"].rolling(20).std()

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    df["macd"] = ema12 - ema26

    for lag in (1, 3, 5):
        df[f"ret_lag{lag}"] = df["ret"].shift(lag)

    # Label (Choice 3): up if price HORIZON days later is higher
    df["fwd_return"] = df["Close"].shift(-HORIZON) / df["Close"] - 1
    df["label"] = (df["fwd_return"] > 0).astype(int)

    df.dropna(inplace=True)
    return df


# ----------------------------------------------------------------------------
# Evaluation (Choice 6 - honest protocol)
# ----------------------------------------------------------------------------
def evaluate_models(df: pd.DataFrame, ticker: str) -> dict:
    X = df[FEATURE_COLS].values
    y = df["label"].values

    # Chronological split: TRAIN on past, TEST on future. NEVER shuffle.
    split = int(len(X) * TRAIN_FRAC)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    row = {"ticker": ticker, "n_train": len(X_train), "n_test": len(X_test),
           "label_balance_train": round(float(y_train.mean()), 3)}
    probas = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        probas[name] = proba
        preds = (proba >= 0.5).astype(int)
        row[f"{name}_acc"] = round(accuracy_score(y_test, preds), 4)
        row[f"{name}_f1"] = round(f1_score(y_test, preds), 4)
        row[f"{name}_auc"] = round(roc_auc_score(y_test, proba), 4)

    # Designed model: soft-voting ensemble (simple version - a real thesis
    # design would be regime-aware, but this is the "first improvement" step).
    proba_ens = np.mean(list(probas.values()), axis=0)
    preds_ens = (proba_ens >= 0.5).astype(int)
    row["Ensemble_acc"] = round(accuracy_score(y_test, preds_ens), 4)
    row["Ensemble_f1"] = round(f1_score(y_test, preds_ens), 4)
    row["Ensemble_auc"] = round(roc_auc_score(y_test, proba_ens), 4)
    row["best_single_auc"] = max(row[f"{n}_auc"] for n in models)
    row["ensemble_beats_best"] = row["Ensemble_auc"] > row["best_single_auc"]

    # Rough backtest (financial evaluation)
    test_df = df.iloc[split:].copy()
    test_df["signal"] = np.where(preds_ens == 1, 1.0, 0.0)
    test_df["sig_change"] = test_df["signal"].diff().abs().fillna(0)
    fee = 0.001
    test_df["strat_ret"] = (test_df["ret"] * test_df["signal"].shift(1)
                            - fee * test_df["sig_change"])
    row["buy_hold_growth"] = round(float((1 + test_df["ret"]).prod()), 3)
    row["strategy_growth"] = round(float((1 + test_df["strat_ret"]).prod()), 3)
    row["strategy_sharpe"] = round(
        float(test_df["strat_ret"].mean() / (test_df["strat_ret"].std() + 1e-9)
              * np.sqrt(252)), 2)
    return row


def main() -> None:
    all_rows = []
    for ticker in TICKERS:
        print(f"\n=== {ticker} ===")
        try:
            df = download_ticker(ticker)
            df = add_features(df)
            row = evaluate_models(df, ticker)
            all_rows.append(row)
            print(f"  best single AUC: {row['best_single_auc']} | "
                  f"ensemble AUC: {row['Ensemble_auc']} | "
                  f"ensemble beats best: {row['ensemble_beats_best']}")
        except Exception as e:                      # keep going if one fails
            print(f"  FAILED for {ticker}: {e}")

    report = pd.DataFrame(all_rows).set_index("ticker")
    report.to_csv(RESULTS_DIR / "nse_baseline_report.csv")
    print("\n=== BASELINE REPORT (test period = future data, never trained on) ===")
    print(report[["best_single_auc", "Ensemble_auc", "ensemble_beats_best",
                  "buy_hold_growth", "strategy_growth", "strategy_sharpe"]]
          .round(3).to_string())
    print(f"\nSaved raw data to   : {DATA_DIR}")
    print(f"Saved report to     : {RESULTS_DIR / 'nse_baseline_report.csv'}")


if __name__ == "__main__":
    main()
