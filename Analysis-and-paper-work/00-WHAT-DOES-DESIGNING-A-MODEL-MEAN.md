# What Does "Designing a Supervised ML Model" Actually Mean?

> Written for a PhD student who has *used* LLMs (ChatGPT, Grok, Claude)
> but has never *built* a machine learning model. You can do this — LLMs
> are 10,000x more complex than what you need to build.

---

## 1. The big reassurance first

**You do NOT need to invent a brand-new neural network from scratch.**

Even at top universities, almost nobody "invents a new model from scratch."
A PhD thesis titled *"Design of Supervised ML Models for Stock Prediction"*
does **not** mean:

- ❌ Deriving new math from first principles
- ❌ Writing a neural network by hand
- ❌ Something only possible at Google/OpenAI

It means:

> **You make a series of deliberate, justified choices — about data, features,
> labels, model structure, and training — that together form a *system*
> designed to solve the stock-prediction problem better than what exists.
> And you prove it works.**

"Design" = the *architecture of your whole solution*, not the creation of one
brand-new algorithm.

---

## 2. What an LLM is vs. what you'll build

| | An LLM (ChatGPT) | Your supervised model |
|---|---|---|
| Data | Trillions of words | A CSV of stock prices + features |
| Model | 100B+ parameter Transformer | A few thousand parameters at most |
| Training | Weeks, thousands of GPUs | Minutes on your laptop |
| Where it came from | Built by OpenAI/Google/Anthropic | **Built by you, from a library** |
| Your role | User | **Designer** |

When you "used" an LLM, you were the *end user*. When you design a supervised
model, you are the *engineer/architect*. That's a completely different (and
much easier) job.

---

## 3. The design recipe (the 6 choices you make)

Every supervised ML project is a set of choices. "Designing a model" means
making these choices *deliberately* and *justifying them*:

```
┌─────────────────────────────────────────────────────────────┐
│ 1. PROBLEM FRAMING   → regression or classification?         │
│ 2. DATA CHOICE       → which stocks, which years, what freq? │
│ 3. LABEL DESIGN      → what is the "answer" the model learns?│
│ 4. FEATURE DESIGN    → what inputs does the model see?        │
│ 5. MODEL DESIGN      → which algorithm + what architecture?  │
│ 6. EVALUATION DESIGN → how do you prove it works?            │
└─────────────────────────────────────────────────────────────┘
        All 6 together = your "designed model"
```

Each one is a decision you write down in your thesis with a *reason*.

---

## 4. The six choices, explained with stock-prediction examples

### Choice 1 — Problem framing
- **Regression:** predict the exact return `r = close(t+1)/close(t) − 1`.
- **Classification:** predict only the direction — up (1) or down (0).
- **Quantile regression (advanced):** predict a range (10th–90th percentile).

*PhD note: your thesis title says "supervised ML models" (plural). A common
PhD design is: classify direction AND regress magnitude AND predict risk —
three heads on one design.*

### Choice 2 — Data choice
- Daily data (5,000 rows over 20 years) is plenty for a PhD.
- Choose 2–3 markets: e.g., NIFTY 50 large caps + S&P 500 + one more.
- **Critical rule:** never let future data leak into training (see Choice 6).

### Choice 3 — Label design (this is more subtle than people think)
The label is the *ground truth the model is trained on*. Example:

```python
# Label for "did the price go up over the next 5 days?"
df["label"] = (df["Close"].shift(-5) > df["Close"]).astype(int)
```

Your thesis can contribute *here* — e.g., thresholded labels (ignore tiny
moves), or regime-aware labels (only count "up" in certain volatility regimes).

### Choice 4 — Feature design
The inputs. Stock-prediction features are usually:
- Technical indicators: RSI, MACD, moving averages, Bollinger Bands, ATR
- Lagged returns, volatility (rolling std, GARCH)
- Macro (interest rates, inflation) and sentiment (news) — optional add-ons

A "novel feature pipeline" can be a genuine thesis contribution.

### Choice 5 — Model design (the heart of it)
This is what people imagine when they hear "design a model." It means:

- **Start with baselines:** Logistic Regression, Random Forest, XGBoost.
  (These come ready-made from `scikit-learn` — you just configure them.)
- **Then design YOUR model.** The design can be:

  | Type of design | What it means | Example for your thesis |
  |---|---|---|
  | **Architecture design** | Choosing/combining layers & modules | LSTM that reads features → outputs direction |
  | **Ensemble design** | Combining several models | XGBoost + LSTM, combined by a meta-model |
  | **Framework design** | Designing the whole system | "Regime-Aware" model: detect market regime → choose specialist model |
  | **Objective design** | Designing the loss function | Train on quantile loss instead of plain accuracy |
  | **Hybrid design** | Mixing model types | Transformer for time + GBM for tabular features |

**This is the part where your novelty lives — and where your plan document's
"RASE" (Regime-Aware Supervised Ensemble) idea comes from.**

### Choice 6 — Evaluation design
- **Walk-forward validation** (train on past, test on future — never shuffle!).
- Metrics: Accuracy/F1 (direction), RMSE/MAE (returns), **Sharpe ratio,
  max drawdown** (financial value).
- Backtesting with fees + slippage.

*This is where most papers fail, so a rigorous evaluation design is itself a
contribution.*

---

## 5. So — do you "design" a model? Yes. Here's the honest truth about levels:

| Level | What you do | Is it enough for a PhD? |
|---|---|---|
| **Level 1** | Use an off-the-shelf model | ❌ No (that's a coursework project) |
| **Level 2** | **Design the whole system**: features + labels + architecture + training + evaluation, and justify every choice | ✅ **Yes — this is your PhD** |
| **Level 3** | Invent a genuinely new architecture from scratch | ❌ Rare, not required |

**Your thesis is Level 2.** That's what the word "Design" in your title means.
You design the *model system* for the specific problem of stock prediction.

---

## 6. The practical workflow (what "designing" looks like day-to-day)

```
Week 1-2:   Load data, build features + labels        (Choice 1-4)
Week 3-4:   Train 3 baselines (LR, RF, XGBoost)        (Choice 5 - baselines)
Week 5-8:   Design YOUR model on top of baselines      (Choice 5 - novelty)
Week 9-12:  Walk-forward evaluation + backtest          (Choice 6)
Ongoing:    Log experiments, write the "design chapter"
```

The honest loop is:
1. Run a baseline.
2. See where it fails (bad in volatile periods? wrong on big moves?).
3. Change ONE design choice to fix it.
4. Re-run. Record the improvement.
5. Write it up as: *"Our design includes X because baselines failed at Y."*

**A PhD design is a story of choices + evidence.** You never need to say
"I invented a new neuron." You say: "I designed a regime-aware ensemble where
each specialist is chosen by volatility — this is my design, and here is
evidence it beats 5 baselines across 3 markets."

---

## 7. How this maps to your thesis chapters

| Thesis chapter | What you write |
|---|---|
| Literature review | What designs already exist, and the gaps |
| Methodology | **Your design**: all 6 choices above, with a diagram |
| Experiments | Evidence your design works (vs. baselines) |
| Discussion | Why the design behaves as it does |

---

## 8. "But I've never coded a model" — the encouraging truth

Building a supervised model with modern libraries is **10–50 lines of code**.
The hard part is never the coding — it's the *thinking* (the 6 choices).
See the companion file `01-starter-pipeline.py` for a complete, runnable
example you can study and run today.
