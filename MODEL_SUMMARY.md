# Steam Review Sentiment Model — Summary

*Last updated: 2026-06-12 · pipeline: `sentiment_pipeline.py` · report: `report.html`*

## 1. What the model does

It predicts the **sentiment of a Steam review** — whether the user recommends the
game (`is_recommended` in `recommendations.csv`). This dataset version carries no
review text, so the recommendation flag *is* the sentiment label, and the model
predicts it from behavioral and metadata signals: how long the player played, the
review's community engagement, the game's price/platform/tags, and the reviewer's
profile. The practical emphasis is **detecting negative reviews**, the rare class.

- **Task**: binary classification (recommended vs. not recommended)
- **Algorithm**: `sklearn.ensemble.HistGradientBoostingClassifier`
  (gradient-boosted trees; histogram-based, so it handles ~2M rows and NaNs natively)
- **Hyperparameters**: 400 boosting iterations (ran to the cap), learning rate 0.1,
  max 63 leaf nodes, early stopping on a 10% internal validation fraction
- **Saved artifact**: `model_sentiment.joblib` — a dict with `model`, `features`
  (the 47-column order the model expects), and `threshold` (the tuned 0.33 cutoff)

## 2. The class-imbalance problem and how we solved it

86% of Steam reviews are positive. A naive model gets 86% accuracy by always
saying "recommended" and never finds a single unhappy player. We iterated three times:

| Iteration | Strategy | ROC-AUC | neg F1 | neg recall | neg precision |
|---|---|---|---|---|---|
| 1 | uniform 5% sample + class weights, default 0.5 cutoff | 0.830 | 0.47 | 73% | 35% |
| 2 | + threshold tuning; tried 50/50 undersampling of the sample (lost to class weights) | 0.829 | 0.50 | 55% | 46% |
| **3 (current)** | **stratified balanced sampling of the full file + threshold tuning** | **0.833** | **0.51** | **56%** | **47%** |

**The current balancing strategy** (step 1 of the pipeline): instead of sampling the
41M reviews uniformly and fighting the imbalance afterwards, one streaming pass draws
the two classes at different rates — **18% of all ~5.8M negative reviews** vs **2.9% of
the ~35M positives** — and trims to an exact 50/50. The result is a ~1.97M-row training
set where every row is a unique real review: no SMOTE-style synthetic points, no
duplicated negatives, and ~6× more distinct negative examples than a uniform sample
would contain (~987K vs ~165K).

**Evaluation stays honest**: validation (412K rows) and test (411K rows) are drawn
*uniformly*, keeping the true 86/14 mix, so every reported number reflects real-world
conditions. Balanced training shifts the model's probability outputs toward the middle,
so the decision threshold is re-tuned on the validation set (best negative-class F1 at
**0.33**); the test set is never used for tuning.

**Threshold = operating knob.** At the default 0.5 cutoff the model catches 73% of
negative reviews but only 1 in 3 flags is right; at the tuned 0.33 it catches 56% with
nearly half the flags right and 85% overall accuracy. The sweep chart in the report
(step 6) shows the full trade-off curve — pick the point that matches the use case.

## 3. Features (47 total)

| Group | Features | Notes |
|---|---|---|
| Review behaviour | `log_hours`, `log_helpful`, `log_funny` | log1p-scaled — raw counts are extremely skewed |
| Pricing | `price_final`, `discount`, `price_paid_ratio`, `is_free` | |
| Game | `win`, `mac`, `linux`, `steam_deck`, `log_game_reviews`, `n_tags`, 30 tag one-hots | tags from `games_metadata.json` (JSON Lines) |
| Timing | `days_since_release`, `review_year` | review date vs. game release date |
| User profile | `log_user_products`, `log_user_reviews` | library size and review count from `users.csv` |

**Deliberately excluded — target leakage**: `rating` and `positive_ratio` from
`games.csv`. They are *aggregates of the very labels we predict* (a game's positive
ratio is the mean of its `is_recommended` values), so including them would inflate
the metrics while teaching the model nothing usable.

## 4. What we learned about Steam sentiment

- **Playtime is the dominant signal** (permutation importance ~2× the runner-up), but
  it's non-linear: recommend rate climbs with hours, peaks around 20–100h, then dips for
  the 400+h bins — the "played 400 hours, not recommended" phenomenon is real but a
  minority pattern (even 400+h players recommend ~80% of the time).
- **Helpful votes lean negative** — the community upvotes warnings, so high `helpful`
  counts are a negativity signal.
- **Price matters**: free and cheap games get gentler reviews; recommend rate falls as
  price rises.
- **Some tags are systematically harsher** (see the step-3 chart — e.g., multiplayer-
  oriented tags carry higher negative shares).
- **The ceiling is the data, not the model.** Many negative reviews are behaviorally
  identical to positive ones — without review text, ~0.83 ROC-AUC is about the limit.
  The single biggest possible improvement is the dataset variant that includes review
  text plus an NLP model.

## 5. How the code works (`sentiment_pipeline.py`)

Eight steps; each one logs progress to stdout, saves its charts to `figures/`, and
appends a section to the self-contained `report.html` (images embedded as base64 —
the file works standalone in any browser).

1. **Load + stratified sample** — `games.csv` and `users.csv` load whole (small);
   `games_metadata.json` is parsed line-by-line (JSON Lines) and the 30 most common
   tags become one-hot columns; `recommendations.csv` (1.9 GB) streams in 2M-row
   chunks. Per chunk, two random draws split rows into the uniform eval pool (2%) and
   the class-stratified balanced training pool (disjoint by construction).
2. **Balance before/after** — bar charts of the raw 86/14 distribution vs. the
   50/50 training set.
3. **EDA** — playtime/price/tag/hours-curve charts, computed on the *uniform* pool so
   the rates reflect reality rather than the artificial balance.
4. **Feature engineering** — `build_features()` joins the three tables and derives the
   47 features (applied identically to train and eval); eval pool split 50/50 into
   validation and test.
5. **Training** — gradient boosting on the balanced set (no class weights needed);
   plots the train/validation loss curve.
6. **Threshold tuning** — sweeps 181 cutoffs on the validation set for negative-class
   F1; plots score distributions, the sweep, and the negative-class precision–recall curve.
7. **Evaluation** — test-set metrics table at default vs. tuned threshold, normalized
   confusion matrices, ROC curve, classification report.
8. **Permutation importance** — ROC-AUC drop per shuffled feature on a 20K test
   subsample; top-15 chart.

Run it with `python3 sentiment_pipeline.py` (~2 min, peak RAM ~4 GB). Only needs
pandas, numpy, scikit-learn, matplotlib, joblib. Reproducible via fixed seeds (42).

## 6. Using the trained model

```python
import joblib
bundle = joblib.load("model_sentiment.joblib")
model, features, threshold = bundle["model"], bundle["features"], bundle["threshold"]

proba_recommended = model.predict_proba(X[features])[:, 1]   # X: same 47 columns
is_negative = proba_recommended < threshold                  # tuned operating point
```

## 7. Files

| File | What it is |
|---|---|
| `sentiment_pipeline.py` | the full pipeline (current, balanced version) |
| `sentiment_model.py` | iteration 1, kept for reference |
| `report.html` | step-by-step visual report, self-contained |
| `figures/*.png` | every chart as a standalone image |
| `model_sentiment.joblib` | trained model + feature list + tuned threshold |
| `MODEL_SUMMARY.md` | this document |
