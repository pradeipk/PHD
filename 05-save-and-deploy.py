"""
05-save-and-deploy.py
=====================
DEMO: How a trained model becomes a reusable "executable" (a file).

Answers the question:
    "Once I create a model from Algorithm + data, how do I use it later?
     Do I need to retrain every time I start my machine?"

ANSWER: No. You train ONCE, SAVE the model to disk (a .joblib file), and
LOAD it any time you want to predict. Loading is instant; retraining is not
repeated.

This script shows the full lifecycle on real NIFTY data:
    TRAIN  : algorithm + NIFTY data (2010-2023)  ->  model  ->  SAVED to models/
    DEPLOY : LOAD the saved model  ->  predict on the most recent NIFTY day
             (no retraining - the loaded model IS the same learned model)

Run:
    python 05-save-and-deploy.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
TICKER = "^NSEI"                      # the index you already downloaded
TRAIN_END = "2023-12-31"              # training data: 2010 -> end of 2023
HORIZON = 5

DATA_DIR = Path(__file__).parent / "data"
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODELS_DIR / "nifty_direction.joblib"

FEATURE_COLS = ["sma_ratio", "rsi", "vol20", "macd",
                "ret_lag1", "ret_lag3", "ret_lag5"]


# ----------------------------------------------------------------------------
# Same feature function as the earlier scripts (must match exactly!)
# ----------------------------------------------------------------------------
def load_nifty() -> pd.DataFrame:
    fname = DATA_DIR / "NSEI.csv"
    if fname.exists():
        df = pd.read_csv(fname, index_col=0, parse_dates=True)
    else:
        df = yf.download(TICKER, start="2010-01-01", end="2024-12-31",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.dropna(inplace=True)
        df.to_csv(fname)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    df["sma10"] = close.rolling(10).mean()
    df["sma30"] = close.rolling(30).mean()
    df["sma_ratio"] = df["sma10"] / df["sma30"]

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - 100 / (1 + gain / (loss + 1e-9))

    df["ret"] = close.pct_change()
    df["vol20"] = df["ret"].rolling(20).std()

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    df["macd"] = ema12 - ema26

    for lag in (1, 3, 5):
        df[f"ret_lag{lag}"] = df["ret"].shift(lag)

    df["fwd_return"] = df["Close"].shift(-HORIZON) / df["Close"] - 1
    df["label"] = (df["fwd_return"] > 0).astype(int)
    df.dropna(inplace=True)
    return df


# ----------------------------------------------------------------------------
# PART 1 - TRAIN + SAVE (done ONCE)
# ----------------------------------------------------------------------------
def train_and_save(df: pd.DataFrame) -> None:
    train = df[df.index <= TRAIN_END]
    X = train[FEATURE_COLS].values
    y = train["label"].values

    # Algorithm -> model (a pipeline = scaler + classifier as ONE unit)
    model = make_pipeline(
        StandardScaler(),
        GradientBoostingClassifier(random_state=42),
    )
    model.fit(X, y)

    # SAVE the trained model to disk. This is the "executable" you reuse.
    joblib.dump(model, MODEL_PATH)
    print(f"TRAINED on {len(X)} days (until {TRAIN_END})")
    print(f"SAVED model to -> {MODEL_PATH}  (size: {MODEL_PATH.stat().st_size/1024:.1f} KB)")
    print("Retraining is NEVER repeated from here on.")


# ----------------------------------------------------------------------------
# PART 2 - LOAD + PREDICT (done ANY time, no retraining)
# ----------------------------------------------------------------------------
def load_and_predict(df: pd.DataFrame) -> None:
    # Load the model from disk (instant - no learning happens here)
    model = joblib.load(MODEL_PATH)
    print(f"\nLOADED model from -> {MODEL_PATH}")

    # The "new data" = NIFTY days AFTER training ended (simulating the future)
    new = df[df.index > TRAIN_END].copy()
    X_new = new[FEATURE_COLS].values

    # Make predictions - the model never saw these days, and we did NOT retrain
    proba = model.predict_proba(X_new)[:, 1]
    preds = (proba >= 0.5).astype(int)

    # Report on the last 10 days to keep output short
    last10 = new.tail(10).copy()
    last10["P(up)"] = proba[-10:]
    last10["prediction"] = np.where(preds[-10:] == 1, "UP", "DOWN")
    print("\nPredictions for the last 10 available NIFTY days (no retraining):")
    print(last10[["Close", "P(up)", "prediction"]].round(4).to_string())

    # Honest check: how accurate was it on the entire "future" (2024)?
    if "label" in new.columns:
        auc = roc_auc_score(new["label"].values, proba)
        acc = float((preds == new["label"].values).mean())
        print(f"\nOn all unseen 2024 data: AUC = {auc:.3f}, Accuracy = {acc:.3f}")
        print("(Modest, as expected - this is the same honest baseline level.)")

    # THE KEY POINT, printed explicitly
    print("\n" + "=" * 62)
    print("KEY POINT: training happened ONCE. Every prediction above used")
    print("the SAVED model loaded from disk. No retraining was performed.")
    print("=" * 62)


def main() -> None:
    print("Loading NIFTY data...")
    df = load_nifty()
    df = add_features(df)

    train_and_save(df)     # PART 1: algorithm + data -> model -> file
    load_and_predict(df)   # PART 2: file -> predictions (no retraining)


if __name__ == "__main__":
    main()
