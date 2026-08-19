# QnA.md — PhD Learning Journal
### "Design of Supervised Machine Learning Models for Stock Market Prediction"

> Maintained by the **Professor** skill. Each entry logs a question the student
> asked and the answer given, so the student builds a permanent study record.
> New entries are appended; old entries are never deleted.

---

## Q1: Is what I'm doing RAG, and is "train + supervise a plain vanilla model on NSE data" the correct approach?

**Date:** 2025-06-01 (approx.)

**Question:** "Is this RAG? And is it correct to say I will train and supervise a plain vanilla model on NSE data?"

**Answer:**
- **No, this is not RAG.** RAG (Retrieval-Augmented Generation) is an LLM technique for answering text questions with retrieved documents. This thesis uses **supervised machine learning**: predict a number/direction from a table of features.
- **Mechanics are correct:** train vanilla models (Logistic Regression, Random Forest, XGBoost) on NSE data with features + labels, test on future data. These vanilla models are called **baselines**.
- **But vanilla-only is not a PhD** — it's a coursework project. The "Design" in the title is the contribution: better features, smarter labels, a regime-aware ensemble, or rigorous evaluation. Design = the choices around the vanilla model.
- Mental model: *Vanilla model = foundation; "Design" = the contribution that beats it.*
- **Wording fix:** you don't "supervise" the model — the data is *labeled* (that's why it's supervised learning). Say "I train a supervised model on labeled NSE data."

**Key takeaway:** RAG ≠ supervised ML; vanilla baselines are the foundation, and your "design" is what makes it a PhD.

**Related artifacts:** PhD/01-starter-pipeline.py

---

## Q2: Is Python necessary, or can I use Scala?

**Date:** 2025-06-01 (approx.)

**Question:** "Is it necessary to code in Python for these ML models, can't we use Scala?"

**Answer:**
- **Technically you can use Scala:** Spark MLlib, Smile, DL4J, Breeze all exist for JVM ML.
- **But for a PhD, use Python.** Reasons: ~90% of published papers share Python code (needed to reproduce baselines), finance libraries (yfinance, TA-Lib, statsmodels) are Python-first, latest models arrive in Python first, and supervisors/reviewers expect it.
- **When Scala would be right:** if the thesis is about *big/distributed/streaming* processing (tick data for thousands of stocks). Otherwise prototype in Python.
- Recommended: **Python for the ML core**, Scala optionally for data-engineering chores.
- The ML skills matter more than the language.

**Key takeaway:** Scala can do ML, but a PhD in ML is far smoother in Python — reproduce others' baselines, get help, and use finance libraries.

**Related artifacts:** PhD/01-starter-pipeline.py, PhD/02-nse-baseline.py

---

## Q3: Real NSE baselines — what do the results mean?

**Date:** 2025-06-01 (approx.)

**Question:** "We ran the baselines on real NSE data — the results look weak. What do they mean?"

**Answer:**
- Ran vanilla LR/RF/GBM on 5 NSE instruments (NIFTY, Reliance, TCS, HDFCBANK, INFY; 2010–2024) with a no-leakage chronological split (80/20) and a backtest with fees.
- Results: AUC 0.50–0.52 for all — essentially coin-flip level. **This is NORMAL and honest** for stock-direction prediction; even top papers report 0.52–0.55 as good.
- Low AUC under leakage-free evaluation is *trustworthy* — inflated results usually come from shuffling time-series data (leakage).
- The ensemble (blind soft-voting) did NOT beat the best single model — a real finding that motivates a **regime-aware** design instead of blind averaging.
- These numbers ARE the Baselines chapter, and they write the motivation for the thesis.

**Key takeaway:** AUC ~0.50–0.52 on leakage-free stock prediction is the honest starting line; the research gap (and the reason a "designed" model is needed) is visible right there.

**Related artifacts:** PhD/02-nse-baseline.py, PhD/data/, PhD/results/nse_baseline_report.csv, PhD/03-baselines-chapter-guide.md

---

## Q4: What should I write in the Baselines chapter?

**Date:** 2025-06-01 (approx.)

**Question:** "Help me write the Baselines chapter of my thesis."

**Answer:**
- Created `PhD/03-baselines-chapter-guide.md` with a full draft: section skeleton (4.1–4.5), draft text for every section using the real results, a results table, examiner-question preempts, and a submission checklist.
- Chapter's three jobs: establish the honest starting line, justify the need for design, provide the comparison yardstick for later chapters.
- Central message: *"Vanilla models reach AUC 0.50–0.52 on NSE — proving the market is hard and naive approaches (even ensembling) don't work — which is why a designed model is needed."*
- Discussion section should report two gaps: (1) blind ensembling insufficient → motivates regime-aware design; (2) price-only features limiting → motivates richer features.
- Add before submission: more instruments, walk-forward CV, ARIMA/GARCH baselines, ROC + equity-curve figures, DeLong significance test.

**Key takeaway:** Low honest baselines become the *motivation* for your design — turn "weak results" into "the research gap."

**Related artifacts:** PhD/03-baselines-chapter-guide.md

---

## Q5: Design Step 1 — do richer features help?

**Date:** 2025-06-01 (approx.)

**Question:** "Let's do Design Step 1 — expanding features and comparing against the baseline."

**Answer:**
- Created `PhD/04-design-step1-features.py`: expands 7 price-only features to 16 by adding volume ratio, ATR%, Bollinger position, ROC10, momentum20, SMA50 ratio, multi-horizon volatility (5d/60d), and day-of-week encoding. Same data, labels, models, split — only the feature set changes (proper ablation).
- Results: expanded features improved AUC on 3/5 instruments (TCS +0.032, HDFCBANK +0.023, INFY +0.024) but hurt the index and were flat on Reliance. Mean change +0.009.
- Feature importance: volatility features dominate (vol60, vol20, ATR, vol5 in top 6); day-of-week is essentially useless.
- Two publishable findings: (1) feature expansion is justified but heterogeneous; (2) heterogeneity itself motivates an **adaptive / regime-aware** design — one static feature set cannot serve all instruments.

**Key takeaway:** The mixed result is not failure — heterogeneous improvement is itself a finding that motivates the next design step.

**Related artifacts:** PhD/04-design-step1-features.py, PhD/results/design_step1_ablation.csv

---

## Q6: What is the difference between a model and an algorithm?

**Date:** 2025-06-01 (approx.)

**Question:** "What is the difference between model and algorithm here? Are SVM, Random Forest, and XGBoost models or algorithms?"

**Answer:**
- **Algorithm = the recipe (general method). Model = the dish you cooked (the trained result).**
- SVM, Random Forest, XGBoost are **algorithms** (model families). After `.fit()` on your data they produce a specific **trained model**.
- In code: `RandomForestClassifier()` is the algorithm instance; after `.fit(X_train, y_train)` it becomes a model.
- Same algorithm + different data → different models. Same algorithm + different hyperparameters → different models.
- In a thesis, be precise: "The Gradient Boosting **algorithm** produced the best **model**."

**Key takeaway:** An algorithm is a general method; a model is the specific learned artifact produced by training it on data.

**Related artifacts:** PhD/01-starter-pipeline.py

---

## Q7: Training → model → prediction lifecycle — is my understanding correct?

**Date:** 2025-06-01 (approx.)

**Question:** "We use an algorithm, feed data to train it which creates a model, then pass the model real-time data and it predicts the most probable outcome. Is this correct?"

**Answer:**
- **Yes, correct.** Phase 1 = TRAINING (`fit`): algorithm + labeled historical data → model. Phase 2 = INFERENCE (`predict_proba`): model + new unseen data → probability → classification.
- Three pro-level caveats:
  1. New data must have the **same features**, computed the same way (model knows RSI/MACD, not raw prices).
  2. Preprocessing (e.g., StandardScaler) is **frozen from training** and applied identically — refitting on new data is leakage.
  3. The model outputs a **probability**, not certainty — you choose the threshold.
- In a thesis, "real-time" is simulated: train on the past, then feed the test set one day at a time as if it were live (what the backtest does).

**Key takeaway:** Training is done once on labeled past data; inference feeds the model new feature vectors and reads a probability.

**Related artifacts:** PhD/02-nse-baseline.py, PhD/05-save-and-deploy.py

---

## Q8: How does a trained model become a usable executable? Do I retrain every time?

**Date:** 2025-06-01 (approx.)

**Question:** "Where does this materialize? Once I create a model from Algorithm + data, how do I create executables out of it? Do I need to run the training every time I start my machine?"

**Answer:**
- **A trained model is just a file.** After training, `joblib.dump(model, "models/model.joblib")` saves all learned parameters to disk (~KB to MB). `joblib.load(...)` brings it back in milliseconds — **no retraining**.
- Demonstrated with `PhD/05-save-and-deploy.py`: trained GradientBoosting on NIFTY 2010–2023, saved a 138.7 KB file, then loaded it and predicted on 2024 NIFTY days without retraining (AUC 0.504 — the honest baseline level).
- You retrain only when you want to **refresh** the model with new data (daily/monthly schedule) — never per prediction.
- Deployment options: thesis scripts (load + predict), scheduled jobs (cron/Task Scheduler), an API (FastAPI wrapping the loaded model), or a trading bot.
- One caveat: the file holds learned numbers, but the algorithm's library (scikit-learn) must be present to interpret them — no learning is re-done though.

**Key takeaway:** Training happens once and is saved as a file; every later prediction just loads that file — you never retrain to predict.

**Related artifacts:** PhD/05-save-and-deploy.py, PhD/models/nifty_direction.joblib

---

## Q9: What are the steps, semesters, assignments, evaluation, publications and paperwork of a 3-year PhD in Indian universities?

**Date:** 2026-08-19

**Question:** "Professor, can you explain the steps, process, semesters, assignments, evaluation, publications, survey and whatever that is part of 3 year PhD program in Indian Universities. Analyse and explain thoroughly, list the assignments and document or paper work I need to submit to claim the PhD award."

**Answer:**
- Follows UGC PhD Regulations 2022 + university ordinance; 3 years = 6 semesters, max extension 6 years.
- **Admission:** eligibility (Master's 55% / 50% reserved, or 4-yr UG 75%), entrance test (PET) or NET/GATE exemption, interview, registration.
- **Sem 1–2 Coursework (min 16 credits):** Research Methodology (4), Research & Publication Ethics (2, mandatory), Review of Literature (4), advanced subject courses (4–6). Minimum CGPA typically 6.5/10 + comprehensive exam. Assignments: RM term papers, RPE plagiarism module, literature survey report, subject term papers.
- **End of Sem 2:** submit & defend **synopsis/proposal** (title, objectives, methodology, expected outcomes), form **Research Advisory Committee** (supervisor + 2).
- **Sem 3–4 Research execution:** 6-monthly **progress reports** + RAC meeting minutes, annual reviews. Publish ≥1 **conference paper** + ≥1–2 **journal papers** (university typically wants ≥2, at least one Scopus/WoS/UGC-CARE indexed — avoid predatory journals).
- **Sem 5–6 Thesis:** draft thesis, **plagiarism check (<10–15%)**, **pre-submission seminar**, submit 5–6 copies + soft copy with supervisor certificate & declaration, external examiners evaluate, **viva-voce (open defense)**, final corrected thesis → degree.
- **Master paperwork checklist (~27 items):** entrance scorecard, offer letter, course marksheets, synopsis approval, RAC minutes, progress reports, seminar certificates, publication proofs, plagiarism certificate, thesis + copies, examiner reports, viva report, degree form.
- **Your roadmap:** Sem1 finish pipeline/baselines; Sem2 synopsis; Sem3 conference/survey paper + design regime-aware model; Sem4 journal paper 1; Sem5 journal paper 2; Sem6 thesis + defense.
- Action: get your university's **PhD Ordinance handbook** from the Research Cell and save every document in a `PhD/records/` folder.

**Key takeaway:** The 3-year PhD is a documented pipeline — coursework gates, 6-monthly RAC reviews, 2 indexed papers, plagiarism check, thesis + viva — and your ongoing ML experiments map 1:1 onto it.

**Related artifacts:** PhD/02-nse-baseline.py, PhD/04-design-step1-features.py, PhD/QnA.md
