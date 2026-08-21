"""
06-paper1-experiments.py
========================
PAPER 1 FRAMEWORK: Leakage-Aware Empirical Evaluation.

This script implements the robust methodology required for Paper 1:
1. Expanding-Window Walk-Forward Validation (instead of a single split).
2. Purged Train/Test Boundaries (embargoing 5 days to prevent target leakage).
3. Comprehensive Classification & Probabilistic Metrics (Precision, Recall, F1, AUC, Brier).
4. Economic Evaluation (Sharpe Ratio, Max Drawdown) with Transaction Costs.

Run:
    python 06-paper1-experiments.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, brier_score_loss)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
TICKERS = ["^NSEI", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"]
START, END = "2010-01-01", "2024-12-31"
HORIZON = 5
N_SPLITS = 5        # Number of walk-forward validation folds
FEE = 0.001         # 0.1% transaction cost

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Data & Feature Engineering (Strictly Causal)
# ----------------------------------------------------------------------------
def get_data(ticker: str) -> pd.DataFrame:
    fname = DATA_DIR / f"{ticker.replace('^', '')}.csv"
    if fname.exists():
        df = pd.read_csv(fname, index_col=0, parse_dates=True)
    else:
        df = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.dropna(inplace=True)
        df.to_csv(fname)
    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]

    # Base Features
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

    # Expanded Features (Paper 1 robust feature set)
    df["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-9)
    
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr_pct"] = tr.rolling(14).mean() / close
    
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["bb_position"] = (close - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)
    
    df["roc10"] = close.pct_change(10)
    df["mom20"] = close / close.shift(20) - 1

    # Labels
    df["fwd_return"] = df["Close"].shift(-HORIZON) / df["Close"] - 1
    df["label"] = (df["fwd_return"] > 0).astype(int)

    df.dropna(inplace=True)
    return df

# ----------------------------------------------------------------------------
# 2. Leakage-Aware Validation Splitting (Purged Walk-Forward)
# ----------------------------------------------------------------------------
def get_purged_splits(n_samples: int, n_splits: int, horizon: int):
    """
    Yields (train_idx, test_idx) for Expanding Window Walk-Forward Validation.
    CRITICAL: Applies an 'embargo' of `horizon` days between train and test.
    """
    test_size = n_samples // (n_splits + 1)
    indices = np.arange(n_samples)
    
    for i in range(1, n_splits + 1):
        train_end = i * test_size
        # The Purge: Leave 'horizon' gap so train labels don't peek into test features
        test_start = train_end + horizon 
        
        if i == n_splits:
            test_end = n_samples
        else:
            test_end = (i + 1) * test_size
            
        train_idx = indices[:train_end]
        test_idx = indices[test_start:test_end]
        
        yield train_idx, test_idx

# ----------------------------------------------------------------------------
# 3. Model Training & Evaluation
# ----------------------------------------------------------------------------
def calculate_drawdown(returns: pd.Series) -> float:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return float(drawdown.min())

def run_experiment(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    features = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume", "fwd_return", "label", "ret"]]
    X = df[features].values
    y = df["label"].values
    returns = df["ret"].values
    
    models = {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RF": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, min_samples_leaf=5),
        "GB": GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    fold_results = []
    
    # Run the Walk-Forward Folds
    for fold, (train_idx, test_idx) in enumerate(get_purged_splits(len(df), N_SPLITS, HORIZON), 1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        ret_test = returns[test_idx]
        
        probas = {}
        # Train and Predict Base Models
        for name, model in models.items():
            model.fit(X_train, y_train)
            probas[name] = model.predict_proba(X_test)[:, 1]
            
        # Ensemble Prediction
        probas["Ensemble"] = np.mean(list(probas.values()), axis=0)
        
        # Evaluate All Models
        for name, proba in probas.items():
            preds = (proba >= 0.5).astype(int)
            
            # Classification Metrics
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            auc = roc_auc_score(y_test, proba)
            brier = brier_score_loss(y_test, proba)
            
            # Economic Backtest (with transaction costs)
            signals = np.where(preds == 1, 1.0, 0.0)
            sig_changes = np.abs(np.diff(signals, prepend=0))
            strat_returns = (ret_test * pd.Series(signals).shift(1).fillna(0).values) - (FEE * sig_changes)
            
            strat_growth = (1 + strat_returns).prod() - 1
            bnh_growth = (1 + ret_test).prod() - 1
            sharpe = (np.mean(strat_returns) / (np.std(strat_returns) + 1e-9)) * np.sqrt(252)
            max_dd = calculate_drawdown(pd.Series(strat_returns))
            
            fold_results.append({
                "Ticker": ticker, "Fold": fold, "Model": name,
                "Train_Size": len(train_idx), "Test_Size": len(test_idx),
                "Accuracy": acc, "Precision": prec, "Recall": rec,
                "F1": f1, "AUC": auc, "Brier": brier,
                "B&H_Ret": bnh_growth, "Strat_Ret": strat_growth,
                "Sharpe": sharpe, "Max_DD": max_dd
            })
            
    return pd.DataFrame(fold_results)

def main():
    print(f"=== PAPER 1 EXPERIMENT: Leakage-Aware Evaluation ===")
    print(f"Folds: {N_SPLITS} | Horizon Embargo: {HORIZON} days | Fee: {FEE*100}%")
    print("-" * 60)
    
    all_results = []
    
    for ticker in TICKERS:
        print(f"Processing {ticker}...")
        df = get_data(ticker)
        df = add_features(df)
        res_df = run_experiment(df, ticker)
        all_results.append(res_df)
        
    final_df = pd.concat(all_results, ignore_index=True)
    
    # Summarize across all folds
    summary = final_df.groupby(["Ticker", "Model"])[
        ["AUC", "F1", "Brier", "Strat_Ret", "Sharpe", "Max_DD"]
    ].mean().reset_index()
    
    # Save results
    final_df.to_csv(RESULTS_DIR / "paper1_detailed_folds.csv", index=False)
    summary.to_csv(RESULTS_DIR / "paper1_summary.csv", index=False)
    
    print("\n=== SUMMARY RESULTS (Mean across all Folds) ===")
    print(summary.round(4).to_string(index=False))
    
    print(f"\nSaved detailed fold results to : {RESULTS_DIR / 'paper1_detailed_folds.csv'}")
    print(f"Saved summary results to       : {RESULTS_DIR / 'paper1_summary.csv'}")

if __name__ == "__main__":
    main()
