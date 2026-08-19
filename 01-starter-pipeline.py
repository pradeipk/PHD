"""
01-starter-pipeline.py
======================
A COMPLETE, RUNNABLE supervised ML pipeline for stock direction prediction.

This is meant for LEARNING — it shows all 6 "design choices" from
00-WHAT-DOES-DESIGNING-A-MODEL-MEAN.md in working code:

    Choice 1  Problem framing    -> binary classification (up/down)
    Choice 2  Data               -> synthetic OHLCV (swap in real data later)
    Choice 3  Label design       -> did price go up over next 5 days?
    Choice 4  Feature design     -> RSI, MACD, moving averages, volatility
    Choice 5  Model design       -> 3 baselines + a simple "designed" ensemble
    Choice 6  Evaluation design  -> chronological (walk-forward-ish) split

No internet needed. Run:
    python 01-starter-pipeline.py

Only requires: numpy, pandas, scikit-learn   (pip install numpy pandas scikit-learn)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# CHOICE 2 + 3 : DATA & LABEL DESIGN
# ----------------------------------------------------------------------------
# We generate a synthetic random-walk price series so the script runs anywhere.
# The "answers" (labels) are always created from the FUTURE, then shifted back,
# so the model never sees the future at prediction time. This is the #1 place
# where leakage happens in real research papers — learn it here.
def make_synthetic_data(n_days: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0003, scale=0.015, size=n_days)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0, 0.002, n_days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n_days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n_days)))
    volume = rng.integers(1_000_000, 10_000_000, n_days)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}
    )
    df.index = pd.date_range("2010-01-01", periods=n_days, freq="B")

    # ---- LABEL DESIGN (Choice 3) -------------------------------------------
    # "up" if the price 5 days from now is higher than today
    horizon = 5
    df["fwd_return"] = df["Close"].shift(-horizon) / df["Close"] - 1
    df["label"] = (df["fwd_return"] > 0).astype(int)
    return df


# ----------------------------------------------------------------------------
# CHOICE 4 : FEATURE DESIGN
# ----------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]

    # Moving averages
    df["sma10"] = close.rolling(10).mean()
    df["sma30"] = close.rolling(30).mean()
    df["sma_ratio"] = df["sma10"] / df["sma30"]  # trend strength

    # RSI (simplified, no external lib needed)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi"] = 100 - 100 / (1 + rs)

    # Volatility
    df["ret"] = close.pct_change()
    df["vol20"] = df["ret"].rolling(20).std()

    # MACD-style signal
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    df["macd"] = ema12 - ema26

    # Lagged returns (past behavior as features)
    for lag in (1, 3, 5):
        df[f"ret_lag{lag}"] = df["ret"].shift(lag)

    df.dropna(inplace=True)
    return df


# ----------------------------------------------------------------------------
# CHOICE 5 + 6 : MODEL DESIGN & EVALUATION DESIGN
# ----------------------------------------------------------------------------
def main() -> None:
    # Build data, features, labels
    df = make_synthetic_data()
    df = add_features(df)

    feature_cols = [
        "sma_ratio", "rsi", "vol20", "macd",
        "ret_lag1", "ret_lag3", "ret_lag5",
    ]
    X = df[feature_cols].values
    y = df["label"].values

    # EVALUATION DESIGN: chronological split (never shuffle time series!)
    # Train on the past, test on the future. This mimics walk-forward CV.
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Label balance (train): up={y_train.mean():.3f}")

    # MODEL DESIGN: 3 baselines
    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        results[name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "F1": f1_score(y_test, preds),
            "AUC": roc_auc_score(y_test, proba),
        }

    # A SIMPLE "DESIGNED" MODEL: the soft-voting ensemble.
    # This is the same spirit as a thesis design — combine diverse models.
    # (In your PhD this becomes your novel architecture, e.g. regime-aware ensemble.)
    proba_ensemble = np.mean(
        [models[m].predict_proba(X_test)[:, 1] for m in models], axis=0
    )
    preds_ensemble = (proba_ensemble >= 0.5).astype(int)
    results["VotingEnsemble (designed)"] = {
        "Accuracy": accuracy_score(y_test, preds_ensemble),
        "F1": f1_score(y_test, preds_ensemble),
        "AUC": roc_auc_score(y_test, proba_ensemble),
    }

    # Report
    print("\n=== RESULTS (test set, chronological split) ===")
    report = pd.DataFrame(results).T.round(4)
    print(report)

    # Check: does the ensemble beat the best single model?
    best_single = report.iloc[:-1]["AUC"].max()
    ensemble_auc = report.iloc[-1]["AUC"]
    print(f"\nBest single-model AUC : {best_single:.4f}")
    print(f"Ensemble AUC          : {ensemble_auc:.4f}")
    print("-> The ensemble helps!" if ensemble_auc > best_single
          else "-> The ensemble does NOT help here - try a different design.")

    # ------------------------------------------------------------------------
    # Bonus: rough backtest (Choice 6 - financial evaluation)
    # Long only: 1 unit when model says "up", 0 otherwise, minus trading fee.
    # ------------------------------------------------------------------------
    test_df = df.iloc[split:].copy()
    test_df["signal"] = np.where(preds_ensemble == 1, 1.0, 0.0)
    test_df["signal_change"] = test_df["signal"].diff().abs().fillna(0)
    fee = 0.001  # 0.1% per trade
    test_df["strategy_ret"] = test_df["ret"] * test_df["signal"].shift(1) \
                              - fee * test_df["signal_change"]
    test_df["buy_hold_ret"] = test_df["ret"]

    strategy_cum = (1 + test_df["strategy_ret"]).prod()
    buy_hold_cum = (1 + test_df["buy_hold_ret"]).prod()
    # Annualized Sharpe (rough)
    sharpe = test_df["strategy_ret"].mean() / (test_df["strategy_ret"].std() + 1e-9) \
             * np.sqrt(252)

    print("\n=== ROUGH BACKTEST (test period) ===")
    print(f"Buy & hold growth      : {buy_hold_cum:.3f}")
    print(f"Strategy growth        : {strategy_cum:.3f}")
    print(f"Strategy Sharpe (ann.) : {sharpe:.2f}")


if __name__ == "__main__":
    main()
