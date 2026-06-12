"""
Steam review sentiment pipeline — v3: balanced training data.

Predicts is_recommended (sentiment proxy; no review text in this dataset
version) with the emphasis on detecting the rare NEGATIVE reviews.

Balancing strategy (v3): instead of uniformly sampling 5% of the 41M reviews
and fighting the 86/14 imbalance afterwards, we sample DURING the chunked
read at class-specific rates — ~18% of all negative reviews vs ~2.9% of
positives — yielding a ~2M-row 50/50 training set made of unique, real
reviews (no SMOTE duplicates, no discarded data). Validation and test sets
are drawn uniformly so they keep the TRUE class distribution; all reported
metrics reflect real-world conditions.

Leakage guard: `rating` and `positive_ratio` (aggregates of the target)
are excluded from features.

Outputs: report.html (step-by-step, all charts embedded), figures/*.png,
model_sentiment.joblib (model + features + tuned threshold).
"""

import base64
import io
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

RNG = np.random.default_rng(42)
N_TOP_TAGS = 30
TEST_FRAC = 0.02        # uniform draw -> real-distribution val+test pool (~820K)
TRAIN_NEG_RATE = 0.18   # of ~5.8M negatives  -> ~1.05M
TRAIN_POS_RATE = 0.0285 # of ~35M positives   -> ~1.0M
NEG, POS = "not recommended", "recommended"
COL_NEG, COL_POS = "#d1495b", "#3a7ca5"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

os.makedirs("figures", exist_ok=True)
t0 = time.time()
html_sections = []


def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def fig_to_html(fig, name, caption=""):
    """Save fig as PNG in figures/ and return an <img> tag with embedded data."""
    fig.savefig(f"figures/{name}.png", dpi=120, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    cap = f'<p class="caption">{caption}</p>' if caption else ""
    return f'<img src="data:image/png;base64,{b64}" alt="{name}">{cap}'


def section(step_no, title, body_html):
    html_sections.append(
        f'<section><h2><span class="step">Step {step_no}</span> {title}</h2>{body_html}</section>'
    )
    log(f"step {step_no} done — {title}")


# ════════════════════════════════════════════ STEP 1: load + stratified sample
log("STEP 1: loading data (stratified sampling for balance)")
games = pd.read_csv(
    "games.csv",
    usecols=["app_id", "date_release", "win", "mac", "linux",
             "user_reviews", "price_final", "price_original", "discount", "steam_deck"],
)
for c in ("win", "mac", "linux", "steam_deck"):
    games[c] = (games[c] == True) | (games[c] == "true")  # noqa: E712
games["date_release"] = pd.to_datetime(games["date_release"], errors="coerce")

tag_rows = []
with open("games_metadata.json") as f:
    for line in f:
        obj = json.loads(line)
        tag_rows.append((obj["app_id"], obj.get("tags") or []))
meta = pd.DataFrame(tag_rows, columns=["app_id", "tags"])
meta["n_tags"] = meta["tags"].str.len()
top_tags = pd.Series([t for ts in meta["tags"] for t in ts]).value_counts().head(N_TOP_TAGS)
for tag in top_tags.index:
    col = "tag_" + tag.lower().replace(" ", "_").replace("-", "_")
    meta[col] = meta["tags"].apply(lambda ts, tag=tag: tag in ts).astype("int8")
meta = meta.drop(columns="tags")

users = pd.read_csv(
    "users.csv", dtype={"user_id": "int64", "products": "int32", "reviews": "int32"}
).rename(columns={"products": "user_products", "reviews": "user_reviews_count"})

train_chunks, eval_chunks = [], []
total_rows, total_neg = 0, 0
for chunk in pd.read_csv(
    "recommendations.csv",
    usecols=["app_id", "helpful", "funny", "date", "is_recommended", "hours", "user_id"],
    dtype={"app_id": "int64", "helpful": "int32", "funny": "int32",
           "hours": "float32", "user_id": "int64"},
    chunksize=2_000_000,
):
    chunk["is_recommended"] = chunk["is_recommended"].astype(str).str.lower() == "true"
    total_rows += len(chunk)
    total_neg += (~chunk["is_recommended"]).sum()
    u = RNG.random(len(chunk))
    v = RNG.random(len(chunk))
    is_neg = ~chunk["is_recommended"].to_numpy()
    eval_mask = u < TEST_FRAC                       # real distribution, untouched
    train_mask = ~eval_mask & np.where(is_neg, v < TRAIN_NEG_RATE, v < TRAIN_POS_RATE)
    eval_chunks.append(chunk[eval_mask])
    train_chunks.append(chunk[train_mask])

train = pd.concat(train_chunks, ignore_index=True)
evalp = pd.concat(eval_chunks, ignore_index=True)
del train_chunks, eval_chunks

# trim the larger class so the training set is exactly 50/50
n_min = train["is_recommended"].value_counts().min()
train = (
    train.groupby("is_recommended", group_keys=False)[train.columns]
    .apply(lambda g: g.sample(n=n_min, random_state=42))
    .reset_index(drop=True)
)

for d in (train, evalp):
    d["date"] = pd.to_datetime(d["date"], errors="coerce")

full_neg_share = total_neg / total_rows
overview = f"""
<p>One streaming pass over <code>recommendations.csv</code> (41M rows) draws two
disjoint samples: a <b>uniform 2%</b> pool that keeps the true class mix (used for
validation + test), and a <b>class-stratified</b> training pool — {TRAIN_NEG_RATE:.0%} of all
negative reviews vs {TRAIN_POS_RATE:.1%} of positives — then trimmed to an exact 50/50 split.
Every training row is a unique real review: nothing duplicated, nothing synthetic.</p>
<table>
<tr><th>Sample</th><th>Rows</th><th>Negative share</th><th>Purpose</th></tr>
<tr><td>Full dataset</td><td>{total_rows:,}</td><td>{full_neg_share:.1%}</td><td>—</td></tr>
<tr><td>Training set (balanced)</td><td>{len(train):,}</td><td>{1 - train["is_recommended"].mean():.1%}</td><td>model fitting</td></tr>
<tr><td>Val + test pool (uniform)</td><td>{len(evalp):,}</td><td>{1 - evalp["is_recommended"].mean():.1%}</td><td>honest real-world evaluation</td></tr>
</table>
"""
section(1, "Data loading & stratified balanced sampling", overview)

# ════════════════════════════════════════════ STEP 2: balance before/after
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (title, neg_share, n) in zip(axes, [
    (f"BEFORE — full dataset ({total_rows / 1e6:.0f}M reviews)", full_neg_share, total_rows),
    (f"AFTER — training set ({len(train) / 1e6:.1f}M reviews)", 1 - train["is_recommended"].mean(), len(train)),
]):
    vals = [neg_share * n, (1 - neg_share) * n]
    bars = ax.bar([NEG, POS], vals, color=[COL_NEG, COL_POS])
    ax.set_title(title)
    ax.set_ylabel("reviews")
    for b, share in zip(bars, [neg_share, 1 - neg_share]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{share:.1%}",
                ha="center", va="bottom", fontweight="bold")
body = fig_to_html(fig, "01_balance_before_after",
                   "Left: the raw 86/14 imbalance. Right: the stratified training sample — perfectly "
                   "balanced, built from unique real reviews. Evaluation data keeps the left-hand distribution.")
section(2, "Balancing the dataset — before vs. after", body)

# ════════════════════════════════════════════ STEP 3: EDA (real distribution)
eda = evalp  # descriptive charts must reflect reality, so use the uniform pool
y_eda = eda["is_recommended"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

bins = np.logspace(-1, np.log10(eda["hours"].max() + 1), 60)
for val, lbl, col in [(True, POS, COL_POS), (False, NEG, COL_NEG)]:
    axes[0, 0].hist(eda.loc[y_eda == val, "hours"].clip(lower=0.1), bins=bins,
                    alpha=0.6, density=True, label=lbl, color=col)
axes[0, 0].set_xscale("log")
axes[0, 0].set_title("Playtime distribution by sentiment")
axes[0, 0].set_xlabel("hours (log scale)")
axes[0, 0].legend()

hour_bins = [0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 1e9]
labels = ["<1", "1–2", "2–5", "5–10", "10–20", "20–50", "50–100", "100–200", "200–400", "400+"]
binned = eda.groupby(pd.cut(eda["hours"], hour_bins, labels=labels), observed=True)["is_recommended"].mean()
axes[0, 1].bar(binned.index.astype(str), binned.values, color=COL_POS)
axes[0, 1].set_title('Recommend rate vs. hours played\n(the "400 hours, not recommended" curve)')
axes[0, 1].set_xlabel("hours played")
axes[0, 1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0, 1].tick_params(axis="x", rotation=45)

eda_g = eda.merge(games[["app_id", "price_final"]], on="app_id", how="left")
price_bins = [-0.01, 0, 5, 10, 20, 30, 60, 1e9]
price_labels = ["free", "$0–5", "$5–10", "$10–20", "$20–30", "$30–60", "$60+"]
pb = eda_g.groupby(pd.cut(eda_g["price_final"], price_bins, labels=price_labels), observed=True)["is_recommended"].mean()
axes[1, 0].bar(pb.index.astype(str), pb.values, color="#6a8e7f")
axes[1, 0].set_title("Recommend rate vs. game price")
axes[1, 0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")

tag_cols = [c for c in meta.columns if c.startswith("tag_")]
eda_t = eda[["app_id", "is_recommended"]].merge(meta[["app_id"] + tag_cols], on="app_id", how="left")
neg_rate = {c.replace("tag_", "").replace("_", " "): 1 - eda_t.loc[eda_t[c] == 1, "is_recommended"].mean()
            for c in tag_cols}
neg_rate = pd.Series(neg_rate).sort_values().tail(12)
axes[1, 1].barh(neg_rate.index, neg_rate.values, color=COL_NEG)
axes[1, 1].set_title("Tags with highest negative-review share")
axes[1, 1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
del eda_g, eda_t

fig.tight_layout()
body = fig_to_html(fig, "02_eda",
                   "Computed on the uniform (real-distribution) pool so the rates reflect reality, "
                   "not the balanced training set.")
section(3, "Exploratory analysis (real-world distribution)", body)

# ════════════════════════════════════════════ STEP 4: feature engineering
log("STEP 4: feature engineering")


def build_features(d):
    d = d.merge(games, on="app_id", how="left") \
         .merge(meta, on="app_id", how="left") \
         .merge(users, on="user_id", how="left")
    d["log_hours"] = np.log1p(d["hours"])
    d["log_helpful"] = np.log1p(d["helpful"])
    d["log_funny"] = np.log1p(d["funny"])
    d["log_game_reviews"] = np.log1p(d["user_reviews"])
    d["log_user_products"] = np.log1p(d["user_products"])
    d["log_user_reviews"] = np.log1p(d["user_reviews_count"])
    d["days_since_release"] = (d["date"] - d["date_release"]).dt.days.clip(lower=0)
    d["review_year"] = d["date"].dt.year
    d["price_paid_ratio"] = np.where(d["price_original"] > 0,
                                     d["price_final"] / d["price_original"], 1.0)
    d["is_free"] = (d["price_final"] == 0).astype("int8")
    return d


FEATURES = ["log_hours", "log_helpful", "log_funny",
            "price_final", "discount", "price_paid_ratio", "is_free",
            "win", "mac", "linux", "steam_deck",
            "log_game_reviews", "n_tags", "days_since_release", "review_year",
            "log_user_products", "log_user_reviews"] + tag_cols

train = build_features(train)
evalp = build_features(evalp)
X_train = train[FEATURES].astype("float32")
y_train = train["is_recommended"].astype("int8")

# split the uniform pool into validation (threshold tuning) and test (reporting)
val_mask = RNG.random(len(evalp)) < 0.5
X_val = evalp.loc[val_mask, FEATURES].astype("float32")
y_val = evalp.loc[val_mask, "is_recommended"].astype("int8")
X_test = evalp.loc[~val_mask, FEATURES].astype("float32")
y_test = evalp.loc[~val_mask, "is_recommended"].astype("int8")

feat_groups = f"""
<ul>
<li><b>Review behaviour</b>: log hours played, log helpful votes, log funny votes</li>
<li><b>Pricing</b>: final price, discount, price-paid ratio, is-free flag</li>
<li><b>Game</b>: platforms, Steam Deck support, log review count, tag count, top-{N_TOP_TAGS} tag one-hots</li>
<li><b>Timing</b>: days between release and review, review year</li>
<li><b>User profile</b>: log library size, log total reviews written</li>
</ul>
<p><b>{len(FEATURES)} features.</b> Train (balanced): {len(X_train):,} rows ·
validation: {len(X_val):,} · test: {len(X_test):,} (both at the real ~{1 - y_test.mean():.0%} negative share).
Excluded as leakage: <code>rating</code>, <code>positive_ratio</code> (aggregates of the target).</p>
"""
section(4, "Feature engineering", feat_groups)

# ════════════════════════════════════════════ STEP 5: training
log("STEP 5: training on balanced data")
model = HistGradientBoostingClassifier(
    max_iter=400, learning_rate=0.1, max_leaf_nodes=63,
    early_stopping=True, validation_fraction=0.1, random_state=42,
)
model.fit(X_train, y_train)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(-np.asarray(model.train_score_), label="train loss", color=COL_POS)
ax.plot(-np.asarray(model.validation_score_), label="validation loss", color=COL_NEG)
ax.set_xlabel("boosting iteration")
ax.set_ylabel("log loss")
ax.set_title(f"Training curve — stopped at {model.n_iter_} iterations (early stopping)")
ax.legend()
body = fig_to_html(fig, "03_training_curve",
                   "Trained on the 50/50 balanced set, so no class weighting is needed — "
                   "the model sees as many negative as positive examples.")
section(5, "Model training on the balanced set", body)

# ════════════════════════════════════════════ STEP 6: threshold tuning
log("STEP 6: threshold tuning on real-distribution validation set")
proba_val = model.predict_proba(X_val)[:, 1]
proba_test = model.predict_proba(X_test)[:, 1]
ths = np.linspace(0.05, 0.95, 181)
f1s = [f1_score(y_val, (proba_val >= t).astype(int), pos_label=0) for t in ths]
best_t = float(ths[int(np.argmax(f1s))])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].hist(proba_test[y_test == 1], bins=50, alpha=0.6, density=True, color=COL_POS, label=POS)
axes[0].hist(proba_test[y_test == 0], bins=50, alpha=0.6, density=True, color=COL_NEG, label=NEG)
axes[0].axvline(best_t, color="black", ls="--", label=f"tuned threshold {best_t:.2f}")
axes[0].set_xlabel("predicted P(recommended)")
axes[0].set_title("Score distributions by true class")
axes[0].legend()

axes[1].plot(ths, f1s, color=COL_NEG)
axes[1].axvline(best_t, color="black", ls="--", label=f"best {best_t:.2f}")
axes[1].axvline(0.5, color="gray", ls=":", label="default 0.5")
axes[1].set_xlabel("decision threshold")
axes[1].set_ylabel("negative-class F1 (validation)")
axes[1].set_title("Threshold sweep")
axes[1].legend()

prec, rec, _ = precision_recall_curve(1 - y_test, 1 - proba_test)
ap = average_precision_score(1 - y_test, 1 - proba_test)
axes[2].plot(rec, prec, color=COL_NEG, label=f"AP = {ap:.3f}")
axes[2].axhline((1 - y_test).mean(), color="gray", ls=":", label="chance level")
axes[2].set_xlabel("recall (negatives found)")
axes[2].set_ylabel("precision (flags truly negative)")
axes[2].set_title("Precision–recall, NEGATIVE class (test)")
axes[2].legend()
fig.tight_layout()
body = fig_to_html(fig, "04_threshold_tuning",
                   "Balanced training shifts scores toward the middle (left), so the operating point is "
                   "re-tuned on a real-distribution validation set; the test set is never touched for tuning.")
section(6, "Decision-threshold tuning", body)

# ════════════════════════════════════════════ STEP 7: evaluation
log("STEP 7: final test-set evaluation")
rows, cms = [], {}
for t_used, t_lbl in [(0.5, "default 0.5"), (best_t, f"tuned {best_t:.2f}")]:
    pred = (proba_test >= t_used).astype(int)
    rows.append({
        "threshold": t_lbl,
        "ROC-AUC": roc_auc_score(y_test, proba_test),
        "neg F1": f1_score(y_test, pred, pos_label=0),
        "neg recall": ((pred == 0) & (y_test == 0)).sum() / (y_test == 0).sum(),
        "neg precision": (((pred == 0) & (y_test == 0)).sum() / max((pred == 0).sum(), 1)),
        "accuracy": (pred == y_test).mean(),
    })
    cms[t_lbl] = confusion_matrix(y_test, pred, normalize="true")
res_df = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, (lbl, cm) in zip(axes[:2], cms.items()):
    ax.imshow(cm, cmap="RdBu", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center",
                    color="white" if abs(cm[i, j] - 0.5) > 0.25 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["pred neg", "pred pos"])
    ax.set_yticks([0, 1], ["true neg", "true pos"])
    ax.set_title(f"Confusion matrix — {lbl}")
    ax.grid(False)

fpr, tpr, _ = roc_curve(y_test, proba_test)
axes[2].plot(fpr, tpr, color=COL_POS, label=f"AUC = {roc_auc_score(y_test, proba_test):.3f}")
axes[2].plot([0, 1], [0, 1], "k:", label="chance")
axes[2].set_xlabel("false positive rate")
axes[2].set_ylabel("true positive rate")
axes[2].set_title("ROC curve (test)")
axes[2].legend()
fig.tight_layout()
body_fig = fig_to_html(fig, "05_evaluation",
                       "Row-normalized matrices: top-left = share of truly negative reviews caught.")

styled = res_df.copy()
for c in ("ROC-AUC", "neg F1", "neg recall", "neg precision", "accuracy"):
    styled[c] = styled[c].map("{:.3f}".format)
pred_final = (proba_test >= best_t).astype(int)
clf_report = classification_report(y_test, pred_final, target_names=[NEG, POS])
body = (styled.to_html(index=False, border=0) + body_fig
        + f"<p>Classification report at the tuned threshold {best_t:.2f}:</p><pre>{clf_report}</pre>")
section(7, "Evaluation on the real-distribution test set", body)

# ════════════════════════════════════════════ STEP 8: importance
log("STEP 8: permutation importance")
idx = RNG.choice(len(X_test), size=min(20_000, len(X_test)), replace=False)
imp = permutation_importance(model, X_test.iloc[idx], y_test.iloc[idx],
                             n_repeats=5, random_state=42, scoring="roc_auc")
imp_series = pd.Series(imp.importances_mean, index=FEATURES).sort_values().tail(15)
fig, ax = plt.subplots(figsize=(8, 6))
imp_series.plot.barh(ax=ax, color=COL_POS)
ax.set_xlabel("ROC-AUC drop when feature is shuffled")
ax.set_title("Top 15 features")
body = fig_to_html(fig, "06_feature_importance",
                   "Playtime dominates; community engagement (helpful votes) and price follow.")
section(8, "What drives the predictions", body)

# ════════════════════════════════════════════ save artifacts
joblib.dump({"model": model, "features": FEATURES,
             "threshold": best_t, "strategy": "stratified balanced sampling"},
            "model_sentiment.joblib")

html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Steam review sentiment — model report (balanced)</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", Roboto, sans-serif; max-width: 1000px;
         margin: 2rem auto; padding: 0 1rem; color: #222; line-height: 1.5; }}
  h1 {{ border-bottom: 3px solid {COL_POS}; padding-bottom: .4rem; }}
  section {{ margin: 2.5rem 0; }}
  .step {{ background: {COL_POS}; color: white; border-radius: 6px;
           padding: 2px 10px; font-size: .8em; margin-right: .5rem; }}
  img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; margin: .5rem 0; }}
  .caption {{ color: #666; font-size: .9em; margin-top: 0; }}
  table {{ border-collapse: collapse; margin: 1rem 0; }}
  th, td {{ padding: 6px 14px; border-bottom: 1px solid #ddd; text-align: left; }}
  th {{ background: #f5f5f5; }}
  pre {{ background: #f5f5f5; padding: 1rem; border-radius: 6px; overflow-x: auto; }}
  code {{ background: #f0f0f0; padding: 1px 5px; border-radius: 4px; }}
</style></head><body>
<h1>Steam review sentiment — balanced-data model report</h1>
<p>Predicting <code>is_recommended</code> for ~41M Steam reviews. The training set is
balanced 50/50 via class-stratified sampling of the full file; evaluation uses the
true class distribution. Generated by <code>sentiment_pipeline.py</code>
on {pd.Timestamp.now():%Y-%m-%d %H:%M}.</p>
{"".join(html_sections)}
<section><h2>Artifacts</h2><ul>
<li><code>model_sentiment.joblib</code> — model + feature list + tuned threshold ({best_t:.2f})</li>
<li><code>figures/*.png</code> — every chart above as a standalone image</li>
<li><code>MODEL_SUMMARY.md</code> — written summary of the model and code</li>
</ul></section>
</body></html>"""

with open("report.html", "w") as f:
    f.write(html)
log("done — wrote report.html, model_sentiment.joblib, figures/")
print(res_df.to_string(index=False))
print(f"tuned_threshold={best_t:.2f} n_iter={model.n_iter_} "
      f"train={len(X_train)} val={len(X_val)} test={len(X_test)}")
