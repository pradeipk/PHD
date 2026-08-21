# Paper 1: Literature Matrix & Research Gap

## 1. Literature Matrix (2022–2026)

This matrix synthesizes recent literature (including the systematic reviews and Indian-market-specific studies we identified) to explicitly justify our methodological choices.

| Ref | Focus / Market | Horizon | Features | Models Tested | Validation Method | Economic Eval? | Key Limitation / Gap Identified |
|---|---|---|---|---|---|---|---|
| **[1] (2022)** | Global Systematic Review (138 papers) | Various | Tech. Indicators | SVM, ANN, RF, LR | Random CV / Split | Rare | Highlights over-reliance on basic accuracy metrics and inappropriate random cross-validation. |
| **[2] (2024)** | Meta-Review (379+ studies) | Various | Price, Tech, Macro | LSTM, SVM, RF | Conventional Split | No | Identifies weak validation practices and lack of standardized cross-method comparisons as critical flaws. |
| **[3] (2024)** | Tech Analysis (Indian/Global) | Daily/Weekly | Tech. Indicators | LR, RF, GBM | Chronological | Sometimes | Concludes that transaction costs and data-snooping biases are frequently ignored in academic literature. |
| **[4] (2022)** | Indian Market (NIFTY 50) | 1-Day | Technicals | RF, SVM, NB | 80:20 Split | No | Did not evaluate multi-day horizons or use leakage-controlled boundaries. |
| **[5] (2022)** | Indian Banks / NIFTY | 1-Day | Technicals | RF, Ada, XGB | 5-Fold Random CV | No | Uses random 5-fold CV, causing severe future-data leakage in time-series prediction. |
| **[6] (2026)** | Leakage-Controlled Equity Forecasting | Multi-Day | Tech + Price | RF, GBM, LR | Purged Walk-Forward | Yes (Sharpe) | Methodologically strong but lacks ensemble evaluations and focuses primarily on US/Global equities. |
| **[7] (2026)** | NIFTY 50 (Empirical Working Paper) | Short-term | 17 Tech Indicators | Random Forest | Chronological | Yes | Finds severe out-of-sample deterioration due to transaction costs and market noise, proving accuracy isn't enough. |

---

## 2. The Formal Research Gap

Based on the matrix above, here is the exact text we will use to establish the Research Gap in the Introduction and Related Work sections:

> **Research Gap:**
> Although supervised machine-learning methods and technical indicators have been extensively applied to stock-market prediction, existing studies frequently differ in prediction horizon, feature construction, model configuration, and validation methodology, making direct comparison difficult. 
> 
> In particular, conventional random train/test splits or standard cross-validation are inappropriate for multi-day financial prediction because of temporal dependence and overlapping label horizons. Furthermore, many studies emphasize classification accuracy without simultaneously evaluating probability quality, statistical robustness, and economic performance after transaction costs. 
> 
> Currently, there is a lack of leakage-controlled empirical studies applying heterogeneous supervised ML models and ensembles to the Indian Equity Market (NIFTY 50) over multi-day horizons, evaluated across progressive market regimes.

---

## 3. Formal Research Questions (RQs)

To directly address this gap, Paper 1 is structured around the following explicitly stated Research Questions:

* **RQ1:** How do heterogeneous supervised machine-learning models compare in predicting five-trading-day stock-market direction when evaluated using a strictly leakage-controlled, expanding-window temporal validation framework?
* **RQ2:** Does adding progressively richer technical-indicator feature groups improve out-of-sample predictive performance?
* **RQ3:** Does a soft-voting ensemble provide more robust predictions and economic utility across different market periods than individual constituent models?
* **RQ4:** Does predictive superiority translate into economically meaningful trading performance after accounting for transaction costs?

---

## 4. Formal Hypotheses

These translate the RQs into testable statements based on the empirical results we just generated:

* **H1:** Supervised ML models achieve statistically better directional prediction than a naïve random benchmark when evaluated out-of-sample.
* **H2:** Expanded technical-indicator feature sets significantly improve out-of-sample prediction compared to price-only baseline features.
* **H3:** The soft-voting ensemble provides lower variance in performance across chronological folds than individual classifiers.
* **H4:** Higher classification accuracy does not perfectly correlate with superior economic performance (Sharpe ratio) after transaction costs.
