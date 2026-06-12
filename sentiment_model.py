"""
Sentiment prediction on the Steam Game Recommendations dataset.

Predicts whether a user recommends a game (is_recommended — the sentiment
label; this dataset version carries no review text) from playtime, review
engagement, pricing, platform, game tags, and user profile stats.

Deliberately EXCLUDED features: `rating` and `positive_ratio` from games.csv.
They are aggregated from the very is_recommended labels we predict, so using
them would be target leakage.

Outputs:
  model_sentiment.joblib   trained pipeline (best model)
  metrics_report.txt       evaluation of baseline + gradient boosting
  feature_importance.png   permutation importance of top features
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(42)
SAMPLE_FRAC = 0.05  # ~2M of 41M reviews — plenty for a tree model, fits in RAM
N_TOP_TAGS = 30

t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- games
log("loading games.csv")
games = pd.read_csv(
    "games.csv",
    usecols=[
        "app_id", "date_release", "win", "mac", "linux",
        "user_reviews", "price_final", "price_original", "discount", "steam_deck",
    ],
)
for c in ("win", "mac", "linux", "steam_deck"):
    games[c] = (games[c] == True) | (games[c] == "true")  # noqa: E712
games["date_release"] = pd.to_datetime(games["date_release"], errors="coerce")

# ---------------------------------------------------------------- tags
log("loading games_metadata.json (JSON Lines)")
tag_rows = []
with open("games_metadata.json") as f:
    for line in f:
        obj = json.loads(line)
        tag_rows.append((obj["app_id"], obj.get("tags") or []))
meta = pd.DataFrame(tag_rows, columns=["app_id", "tags"])
meta["n_tags"] = meta["tags"].str.len()

tag_counts = pd.Series(
    [t for tags in meta["tags"] for t in tags]
).value_counts()
top_tags = tag_counts.head(N_TOP_TAGS).index.tolist()
log(f"top tags: {top_tags[:10]} ...")

for tag in top_tags:
    meta[f"tag_{tag.lower().replace(' ', '_').replace('-', '_')}"] = meta[
        "tags"
    ].apply(lambda ts, tag=tag: tag in ts).astype("int8")
meta = meta.drop(columns="tags")

games = games.merge(meta, on="app_id", how="left")

# ---------------------------------------------------------------- users
log("loading users.csv")
users = pd.read_csv(
    "users.csv",
    dtype={"user_id": "int64", "products": "int32", "reviews": "int32"},
).rename(columns={"products": "user_products", "reviews": "user_reviews_count"})

# ---------------------------------------------------------- recommendations
log(f"sampling {SAMPLE_FRAC:.0%} of recommendations.csv in chunks")
chunks = []
reader = pd.read_csv(
    "recommendations.csv",
    usecols=["app_id", "helpful", "funny", "date", "is_recommended", "hours", "user_id"],
    dtype={
        "app_id": "int64", "helpful": "int32", "funny": "int32",
        "hours": "float32", "user_id": "int64",
    },
    chunksize=2_000_000,
)
for chunk in reader:
    mask = RNG.random(len(chunk)) < SAMPLE_FRAC
    chunks.append(chunk[mask])
recs = pd.concat(chunks, ignore_index=True)
del chunks
log(f"sampled {len(recs):,} reviews")

recs["is_recommended"] = recs["is_recommended"].astype(str).str.lower() == "true"
recs["date"] = pd.to_datetime(recs["date"], errors="coerce")

# ---------------------------------------------------------------- join + features
log("joining and engineering features")
df = recs.merge(games, on="app_id", how="left").merge(users, on="user_id", how="left")
del recs

df["log_hours"] = np.log1p(df["hours"])
df["log_helpful"] = np.log1p(df["helpful"])
df["log_funny"] = np.log1p(df["funny"])
df["log_game_reviews"] = np.log1p(df["user_reviews"])
df["log_user_products"] = np.log1p(df["user_products"])
df["log_user_reviews"] = np.log1p(df["user_reviews_count"])
df["days_since_release"] = (df["date"] - df["date_release"]).dt.days.clip(lower=0)
df["review_year"] = df["date"].dt.year
df["price_paid_ratio"] = np.where(
    df["price_original"] > 0, df["price_final"] / df["price_original"], 1.0
)
df["is_free"] = (df["price_final"] == 0).astype("int8")

tag_cols = [c for c in df.columns if c.startswith("tag_")]
FEATURES = [
    "log_hours", "log_helpful", "log_funny",
    "price_final", "discount", "price_paid_ratio", "is_free",
    "win", "mac", "linux", "steam_deck",
    "log_game_reviews", "n_tags",
    "days_since_release", "review_year",
    "log_user_products", "log_user_reviews",
] + tag_cols

X = df[FEATURES].astype("float32")
y = df["is_recommended"].astype("int8")
log(f"features: {len(FEATURES)}, positive rate: {y.mean():.3f}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

report_lines = [
    f"Rows sampled: {len(df):,} ({SAMPLE_FRAC:.0%} of recommendations.csv)",
    f"Features: {len(FEATURES)}",
    f"Positive (recommended) rate: {y.mean():.3f}",
    "",
]

# ---------------------------------------------------------------- baseline
log("training logistic regression baseline")
baseline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
baseline.fit(X_train.fillna(0), y_train)
proba_b = baseline.predict_proba(X_test.fillna(0))[:, 1]
report_lines += [
    "=== Baseline: Logistic Regression (class_weight=balanced) ===",
    f"ROC-AUC: {roc_auc_score(y_test, proba_b):.4f}",
    f"PR-AUC:  {average_precision_score(y_test, proba_b):.4f}",
    "",
]

# ---------------------------------------------------------------- main model
log("training HistGradientBoostingClassifier")
model = HistGradientBoostingClassifier(
    max_iter=400,
    learning_rate=0.1,
    max_leaf_nodes=63,
    class_weight="balanced",
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42,
)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = model.predict(X_test)

report_lines += [
    "=== HistGradientBoostingClassifier (class_weight=balanced) ===",
    f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}",
    f"PR-AUC:  {average_precision_score(y_test, proba):.4f}",
    "",
    classification_report(y_test, pred, target_names=["not recommended", "recommended"]),
    "Confusion matrix [rows=true, cols=pred] (not_rec, rec):",
    str(confusion_matrix(y_test, pred)),
    "",
]

# ------------------------------------------------------- permutation importance
log("computing permutation importance (20k-row subsample)")
idx = RNG.choice(len(X_test), size=min(20_000, len(X_test)), replace=False)
imp = permutation_importance(
    model, X_test.iloc[idx], y_test.iloc[idx],
    n_repeats=5, random_state=42, scoring="roc_auc",
)
imp_series = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
top = imp_series.tail(15)

fig, ax = plt.subplots(figsize=(8, 6))
top.plot.barh(ax=ax, color="#4c72b0")
ax.set_xlabel("Permutation importance (ROC-AUC drop)")
ax.set_title("Top 15 features — Steam recommendation sentiment model")
fig.tight_layout()
fig.savefig("feature_importance.png", dpi=120)

report_lines += [
    "=== Top 15 features by permutation importance (ROC-AUC drop) ===",
    top.iloc[::-1].to_string(float_format="%.4f"),
    "",
]

# ---------------------------------------------------------------- save
joblib.dump({"model": model, "features": FEATURES}, "model_sentiment.joblib")
with open("metrics_report.txt", "w") as f:
    f.write("\n".join(report_lines))

log("done — wrote model_sentiment.joblib, metrics_report.txt, feature_importance.png")
print("\n".join(report_lines))
