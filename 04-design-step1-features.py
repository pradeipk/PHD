"""
04-design-step1-features.py
===========================
DESIGN STEP 1: Feature expansion + ablation study.

Research question this experiment answers:
    "Do richer features (volume, volatility, momentum, calendar effects)
     improve stock-direction prediction over the 7 price-only baseline
     features?"

Design idea (your thesis will state it like this):
    "Price-derived features alone capture limited signal on NSE data
     (Chapter: Baselines). We hypothesise that augmenting the feature space
     with volume information, volatility structure (ATR, Bollinger),
     momentum, and calendar seasonality will raise predictive AUC."

Method (ablation protocol):
    - Same data, same labels, same models, same no-leakage split.
    - ONLY the feature set changes: BASE (7 feats) vs EXPANDED (BASE + 9).
    - If EXPANDED wins on average -> design choice justified.
    - If not -> that is ALSO a publishable finding (and motivates model-level
      design instead of feature-level design).

Run:
    python 04-design-step1-features.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
TICKERS = ["^NSEI", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"]
HORIZON = 5
TRAIN_FRAC = 0.8
START, END = "2010-01-01", "2024-12-31"

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

BASE_FEATURES = [
    "sma_ratio", "rsi", "vol20", "macd", "ret_lag1", "ret_lag3", "ret_lag5",
]

EXTRA_FEATURES = [
    "vol_ratio",        # volume vs its 20-day average
    "atr_pct",          # Average True Range as % of price
    "bb_position",      # where close sits inside Bollinger band (0..1)
    "roc10",            # 10-day rate of change
    "mom20",            # 20-day momentum
    "sma50_ratio",      # price vs 50-day average
    "vol5",             # 5-day realised vol (short horizon)
    "vol60",            # 60-day realised vol (long horizon)
    "dow_sin", "dow_cos",  # day-of-week seasonality (cyclic encoding)
]
EXPANDED_FEATURES = BASE_FEATURES + EXTRA_FEATURES


# ----------------------------------------------------------------------------
# Data loading (reuse saved CSVs; re-download only if missing)
# ----------------------------------------------------------------------------
def get_data(ticker: str) -> pd.DataFrame:
    fname = DATA_DIR / f"{ticker.replace('^', '')}.csv"
    if fname.exists():
        df = pd.read_csv(fname, index_col=0, parse_dates=True)
    else:
        df = yf.download(ticker, start=START, end=END,
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.dropna(inplace=True)
        df.to_csv(fname)
    return df


# ----------------------------------------------------------------------------
# Feature engineering (both feature sets in ONE function)
# ----------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]

    # ---- BASE features (from baseline chapter) -----------------------------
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

    # ---- EXTRA features (Design Step 1) -------------------------------------
    # Volume: ratio of today's volume to its 20-day average
    df["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-9)

    # ATR (Average True Range) as a percentage of price
    prev_close = close.shift(1)
    tr = pd.concat([high - low,
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr_pct"] = tr.rolling(14).mean() / close

    # Bollinger band position (0 = at lower band, 1 = at upper band)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["bb_position"] = (close - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)

    # Momentum / rate of change
    df["roc10"] = close.pct_change(10)
    df["mom20"] = close / close.shift(20) - 1

    # Longer trend
    df["sma50_ratio"] = close / close.rolling(50).mean()

    # Multi-horizon volatility
    df["vol5"] = df["ret"].rolling(5).std()
    df["vol60"] = df["ret"].rolling(60).std()

    # Calendar seasonality (cyclic day-of-week encoding)
    dow = df.index.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    # Label
    df["fwd_return"] = df["Close"].shift(-HORIZON) / df["Close"] - 1
    df["label"] = (df["fwd_return"] > 0).astype(int)

    df.dropna(inplace=True)
    return df


# ----------------------------------------------------------------------------
# Ablation experiment
# ----------------------------------------------------------------------------
def run_ablation(df: pd.DataFrame, ticker: str) -> dict:
    y = df["label"].values
    split = int(len(y) * TRAIN_FRAC)
    y_train, y_test = y[:split], y[split:]

    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=200,
                                               random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    row = {"ticker": ticker, "n": len(y), "n_test": len(y_test)}
    for fset_name, fcols in [("base", BASE_FEATURES),
                             ("expanded", EXPANDED_FEATURES)]:
        X = df[fcols].values
        X_train, X_test = X[:split], X[split:]
        aucs = {}
        for mname, model in models.items():
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)[:, 1]
            aucs[mname] = roc_auc_score(y_test, proba)
            row[f"{fset_name}_{mname}_auc"] = round(aucs[mname], 4)
        row[f"{fset_name}_mean_auc"] = round(float(np.mean(list(aucs.values()))), 4)
        row[f"{fset_name}_best_auc"] = round(float(max(aucs.values())), 4)

    # Difference (expanded - base), per model and overall
    for mname in models:
        row[f"diff_{mname}"] = round(row[f"expanded_{mname}_auc"]
                                     - row[f"base_{mname}_auc"], 4)
    row["diff_mean"] = round(row["expanded_mean_auc"] - row["base_mean_auc"], 4)
    row["expanded_wins"] = row["diff_mean"] > 0
    return row


def main() -> None:
    rows = []
    for ticker in TICKERS:
        print(f"\n=== {ticker} ===")
        df = get_data(ticker)
        df = add_features(df)
        rows.append(run_ablation(df, ticker))

    report = pd.DataFrame(rows).set_index("ticker")

    # Pretty summary: only the headline numbers
    summary = report[[
        "base_mean_auc", "expanded_mean_auc", "diff_mean",
        "diff_LogisticRegression", "diff_RandomForest", "diff_GradientBoosting",
        "expanded_wins",
    ]].round(4)
    print("\n=== ABLATION: BASE (7 feats) vs EXPANDED (16 feats) ===")
    print(summary.to_string())

    wins = int(summary["expanded_wins"].sum())
    mean_diff = float(summary["diff_mean"].mean())
    print(f"\nExpanded features helped on {wins}/{len(TICKERS)} instruments.")
    print(f"Mean AUC change: {mean_diff:+.4f}")

    if mean_diff > 0.005:
        print(">>> INTERPRETATION: richer features improve prediction ->")
        print("    feature design choice is justified. Keep EXPANDED set.")
    elif mean_diff > -0.005:
        print(">>> INTERPRETATION: features alone give ~no change ->")
        print("    the ceiling is structural (market noise), not feature-")
        print("    starvation. This motivates MODEL-level design next.")
    else:
        print(">>> INTERPRETATION: expanded features HURT slightly ->")
        print("    likely overfitting to noise; consider feature selection.")

    # Save both the full report and a machine-readable version
    report.to_csv(RESULTS_DIR / "design_step1_ablation.csv")
    print(f"\nSaved full ablation report -> {RESULTS_DIR / 'design_step1_ablation.csv'}")

    # Bonus: which features matter most? (RandomForest importance on expanded set)
    print("\n=== FEATURE IMPORTANCE (RandomForest, mean across instruments) ===")
    imp = np.zeros(len(EXPANDED_FEATURES))
    for ticker in TICKERS:
        df = get_data(ticker)
        df = add_features(df)
        X = df[EXPANDED_FEATURES].values
        y = df["label"].values
        rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        imp += rf.feature_importances_
    imp /= len(TICKERS)
    fi = pd.DataFrame({"feature": EXPANDED_FEATURES,
                       "importance": imp}).sort_values("importance",
                                                      ascending=False)
    print(fi.round(4).to_string(index=False))
    fi.to_csv(RESULTS_DIR / "design_step1_feature_importance.csv", index=False)


if __name__ == "__main__":
    main()
