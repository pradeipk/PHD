# How to Write Your "Baselines" Chapter
### (draft guide using YOUR real NSE results from `02-nse-baseline.py`)

> Purpose of this document: give you a ready-to-adapt draft of the Baselines
> chapter, with YOUR real numbers, so you can see what a chapter looks like
> and then rewrite it in your own voice.

---

## 1. What this chapter is FOR (one paragraph you should believe)

The Baselines chapter has **three jobs**:

1. **Establish the honest starting line** — "here is what plain supervised
   models achieve on NSE data, evaluated without leakage."
2. **Justify the need for your design** — the gap between baseline (~0.52 AUC)
   and "useful for trading" is exactly the gap your thesis fills.
3. **Provide the comparison yardstick** — every later "designed model" chapter
   will be measured *against this chapter's table*.

In most theses this lives either as Chapter 4 (after Literature Review &
Methodology) or as the first section of the Results chapter. Check your
university's format; LNCT UTD guidelines will tell you the chapter numbering.

---

## 2. Chapter skeleton (with what goes in each section)

```
Chapter: Baseline Supervised Models for Stock Direction Prediction

4.1  Introduction & Objectives
4.2  Experimental Setup
     4.2.1 Dataset and Preprocessing
     4.2.2 Feature Set
     4.2.3 Label Construction
     4.2.4 Prediction Task and Horizon
     4.2.5 Evaluation Protocol (no-leakage chronological split)
     4.2.6 Models Used (the 3 vanilla baselines)
4.3  Results
     Table 4.1: Performance of baseline models across NSE instruments
     Figure 4.1: ROC curves
     Figure 4.2: Backtest equity curves vs buy-and-hold
4.4  Discussion
     - The market is hard (efficiency / noise)
     - Blind ensembling does NOT help -> motivates regime-aware design
     - Limitations of price-only features -> motivates richer features
4.5  Summary
```

---

## 3. DRAFT TEXT — section by section (adapt to your voice)

### 4.1 Introduction & Objectives (draft)

> "This chapter establishes the performance of standard supervised machine
> learning models when applied to the task of predicting the short-term
> direction of Indian equity prices. The objective is not to propose a new
> method, but to quantify a reliable baseline against which the proposed
> designs in subsequent chapters are evaluated. In doing so, the chapter also
> exposes the intrinsic difficulty of financial prediction and identifies
> specific failure modes that motivate the model designs proposed in this
> thesis."

### 4.2.1 Dataset and Preprocessing (draft)

> "Daily OHLCV data for the NIFTY 50 index (^NSEI) and four large-cap NSE
> stocks — Reliance Industries (RELIANCE.NS), Tata Consultancy Services
> (TCS.NS), HDFC Bank (HDFCBANK.NS), and Infosys (INFY.NS) — were obtained
> from Yahoo Finance for the period 4 January 2010 to 30 December 2024,
> yielding 3,679–3,699 trading observations per instrument. Prices are
> split-adjusted (auto-adjusted) to remove the effect of dividends and
> corporate actions. The first 80% of each series (chronologically) was used
> for training and the final 20% for testing; no test observation was ever
> seen during training."

💡 *Insert a small table here: one row per instrument with n_train / n_test /
label balance. You have these numbers in your report CSV.*

### 4.2.2 Feature Set (draft)

> "Seven price-derived features were constructed for each instrument:
> (i) the 10/30-day moving-average ratio (sma_ratio), (ii) the 14-day Relative
> Strength Index (rsi), (iii) the 20-day realised volatility (vol20),
> (iv) the MACD signal line (macd), and (v–vii) 1-, 3-, and 5-day lagged
> returns (ret_lag1, ret_lag3, ret_lag5). All features use only information
> available at time t; no future information is embedded."

💡 *This paragraph is also a place to cite a survey or two on technical
indicator features (e.g., classic works). Your literature review chapter will
feed into this.*

### 4.2.3 Label Construction (draft)

> "The prediction task is binary direction classification: the label y_t = 1
> if the closing price five trading days after t (t+5) exceeds the closing
> price at t, and y_t = 0 otherwise. The five-day horizon was chosen to
> balance signal-to-noise ratio against practical investment relevance;
> shorter horizons are dominated by noise while longer horizons dilute the
> relevance of short-horizon features."

### 4.2.5 Evaluation Protocol (draft — this is where reviewers check you)

> "All models were evaluated under a chronological split: the first 80% of
> observations formed the training set and the final 20% formed the test set.
> Random shuffling or k-fold cross-validation over shuffled data — common in
> non-temporal machine learning — was deliberately avoided, since it permits
> information from the future to leak into training and inflates accuracy.
> Performance was measured with accuracy, F1-score, and Area Under the ROC
> Curve (AUC). Financial utility was additionally assessed via a long-only
> backtest with a 0.1% transaction cost per trade, reported as total strategy
> growth relative to buy-and-hold and an annualised Sharpe ratio."

### 4.3 Results — Table 4.1 (use YOUR numbers)

Here is the table with your actual results. Keep it in your thesis (recomputed,
reproduced from `nse_baseline_report.csv`):

| Instrument | Best single model (AUC) | Ensemble AUC | Buy & Hold growth | Strategy growth | Sharpe |
|---|---|---|---|---|---|
| ^NSEI (NIFTY 50) | 0.509 | 0.507 | 1.329 | 1.045 | 0.18 |
| RELIANCE.NS | 0.506 | 0.461 | 1.114 | 0.736 | −0.43 |
| TCS.NS | 0.520 | 0.512 | 1.194 | 1.052 | 0.19 |
| HDFCBANK.NS | 0.502 | 0.491 | 1.242 | 1.042 | 0.17 |
| INFY.NS | 0.522 | 0.514 | 1.102 | 1.130 | 0.30 |

> Add a full-table version too (with accuracy, F1 per model), and note:
> *"The best single model was Gradient Boosting for three of five instruments,
> with AUC ranging from 0.502 (HDFCBANK.NS) to 0.522 (INFY.NS)."*

### 4.4 Discussion (draft — the analytical core of the chapter)

> **Market efficiency and noise.** Across all instruments, baseline AUC values
> cluster near 0.50–0.52, only marginally better than random guessing. This is
> consistent with the semi-strong form of the Efficient Market Hypothesis and
> reflects the high signal-to-noise ratio of daily equity returns. The result
> is not a failure of the models; it is an honest quantification of how much
> predictable signal is accessible to a plain supervised model using
> price-derived features alone.
>
> **Blind ensembling does not help.** The soft-voting ensemble failed to
> outperform the best single model on four of five instruments. This finding is
> important: it demonstrates that naively combining models — without a principled
> mechanism to select among them based on market conditions — does not add value.
> It directly motivates the regime-aware ensemble design proposed in
> Chapter [N], where specialist models are routed by a volatility/regime
> detector rather than averaged blindly.
>
> **Feature insufficiency.** The observed ceiling suggests that price-derived
> features alone capture limited predictive information for Indian equities.
> This motivates the expansion of the feature space in Chapter [M] (volume,
> volatility measures, macroeconomic indicators, and news sentiment).

### 4.5 Summary (draft)

> "This chapter established that vanilla supervised models achieve AUC values
> of 0.50–0.52 for five-day direction prediction on NSE large-caps, evaluated
> without data leakage and including transaction costs. Two concrete gaps were
> identified: (i) naive ensembling is insufficient, and (ii) price-only
> features are limiting. These gaps frame the design objectives of the
> remaining chapters."

---

## 4. Figures to generate for this chapter

1. **ROC curves** — one plot per instrument (all models overlaid). Easy to
   make with `sklearn.metrics.roc_curve` + `matplotlib`.
2. **Backtest equity curves** — strategy vs buy-and-hold vs the index. You
   have all the pieces in the pipeline already.
3. **Label balance bar chart** — shows your labels are not pathological.

💡 These three figures + Table 4.1 are a complete, self-contained chapter
section. In a thesis, figures make you look 10× more rigorous.

---

## 5. Examiner questions you MUST preempt (and your answers)

| Examiner asks | Your answer (from your report) |
|---|---|
| "Why is accuracy so low?" | "Because evaluation is leakage-free on a near-efficient market; 0.50–0.52 AUC is the honest ceiling for vanilla price-only models. Higher published accuracies usually come from shuffled splits or future leakage." |
| "Why no shuffling / why chronological split?" | "Time-series data has autocorrelation; shuffled splits leak future information into training and inflate results. Our protocol is the standard walk-forward-compatible design." |
| "Why these three baseline models?" | "They represent the three families used in the literature: linear (Logistic Regression), bagging (Random Forest), and boosting (Gradient Boosting)." |
| "Why not ARIMA/GARCH baselines?" | "They are univariate time-series models; our task is supervised *feature-based* classification. ARIMA/GARCH appear in the volatility-prediction extension (Chapter [X]) — say this if true, or add them as regressors for completeness." |
| "Is the Sharpe of −0.43 a disaster?" | "It is a baseline. Negative Sharpe after costs on Reliance confirms the difficulty and motivates the designed models. Baselines are supposed to be beatable." |

---

## 6. What to add BEFORE you submit (checklist)

- [ ] Re-run the pipeline on **more instruments** (10–20 NSE large caps) for a stronger table.
- [ ] Add a **walk-forward** evaluation (expanding window) to complement the single split.
- [ ] Add **ARIMA and GARCH baselines** (regression + volatility) so reviewers see you covered classical methods.
- [ ] Add a **statistical significance** test (e.g., DeLong test comparing AUCs).
- [ ] Generate the 3 figures above.
- [ ] Save all raw data + code + seeds so the chapter is fully reproducible.

---

## 7. One-page summary for your supervisor

> "I established honest baselines on 5 NSE instruments (2010–2024) for 5-day
> direction prediction. Vanilla LR/RF/GBM achieve AUC 0.50–0.52 under a
> no-leakage chronological split. Blind ensembling does not improve results.
> Two gaps motivate my thesis design: (1) need for regime-aware (not blind)
> ensembling, (2) need for richer features than price-only. Next step: Design
> Step 1 — feature expansion + ablation vs. these baselines."
