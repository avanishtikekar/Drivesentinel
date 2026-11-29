import json
import numpy as np
import pandas as pd
import xgboost as xgb
from config import BASE_DIR
from dataset import FEATURE_COLUMNS, HORIZON, TRAIN_END, TEST_START, load_summary, load_data, get_test_data
from metrics import drive_level_metrics

MODEL_VERSION = "detector_v1"
FIT_END = "2025-08-31"
VALID_START = "2025-10-01"
NEGATIVE_FRACTION = 0.05
SCORE_CHUNK = 500000
ALERT_RATES = [0.001, 0.002, 0.003, 0.005, 0.01]
DEFAULT_RATE = 0.003

models_dir = BASE_DIR / "models"
results_dir = BASE_DIR / "results"
models_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)


def sample_rows(df, fraction, seed):
    positives = df[df["label"] == 1]
    negatives = df[df["label"] == 0].sample(frac=fraction, random_state=seed)
    return pd.concat([positives, negatives])


def score_rows(model, df):
    scores = np.zeros(len(df), dtype="float32")
    for start in range(0, len(df), SCORE_CHUNK):
        part = df[FEATURE_COLUMNS].iloc[start:start + SCORE_CHUNK]
        scores[start:start + SCORE_CHUNK] = model.predict_proba(part)[:, 1]
    return scores


def healthy_scores(df, scores):
    failed_ids = df.loc[df["label"] == 1, "drive_id"].unique()
    mask = ~df["drive_id"].isin(failed_ids).values
    return scores[mask]


def threshold_curve(df, scores):
    grid = np.unique(np.quantile(scores, np.linspace(0.80, 0.9999, 80)))
    rows = []
    for threshold in grid:
        result = drive_level_metrics(df, scores >= threshold)
        result["threshold"] = float(threshold)
        rows.append(result)
    return pd.DataFrame(rows)


def best_at(curve, target):
    ok = curve[curve["fdr"] >= target]
    if len(ok) == 0:
        return None
    return ok.sort_values("unnecessary_per_caught").iloc[0]


summary = load_summary()
valid_cutoff = pd.Timestamp(VALID_START) + pd.DateOffset(days=HORIZON)
early_failures = summary[(summary["failed"] == 1) & (summary["last_seen"] < valid_cutoff)]["drive_id"]

fit_sample = load_data(end_date=FIT_END, negative_fraction=NEGATIVE_FRACTION, seed=1)
fit_sample = fit_sample[fit_sample["label_known"]].reset_index(drop=True)

val_rows = load_data(start_date=VALID_START, end_date=TRAIN_END)
val_rows = val_rows[val_rows["label_known"] & ~val_rows["drive_id"].isin(early_failures)].reset_index(drop=True)

print("Fit period: up to", FIT_END)
print("Failed drives in fit period:", fit_sample.loc[fit_sample["label"] == 1, "drive_id"].nunique())
print("Rows used to fit:", len(fit_sample), "positives:", int(fit_sample["label"].sum()))
print("Validation period: from", VALID_START, "rows:", len(val_rows))
print("Failed drives in validation period:", val_rows.loc[val_rows["label"] == 1, "drive_id"].nunique())

val_sample = sample_rows(val_rows, NEGATIVE_FRACTION, 2)

model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    eval_metric="aucpr",
    early_stopping_rounds=30,
    random_state=42,
)

model.fit(
    fit_sample[FEATURE_COLUMNS],
    fit_sample["label"],
    eval_set=[(val_sample[FEATURE_COLUMNS], val_sample["label"])],
    verbose=False,
)
print("Trees used:", model.best_iteration + 1)

val_scores = score_rows(model, val_rows)
val_healthy = healthy_scores(val_rows, val_scores)
print("Healthy validation rows:", len(val_healthy))

test = get_test_data()
test_scores = score_rows(model, test)
test_healthy = healthy_scores(test, test_scores)
print("Test rows:", len(test))

honest_rows = []
for rate in ALERT_RATES:
    threshold = float(np.quantile(val_healthy, 1 - rate))
    result = drive_level_metrics(test, test_scores >= threshold)
    honest_rows.append({
        "val_alert_rate": rate,
        "threshold": round(threshold, 6),
        "test_alert_rate": round(float((test_healthy >= threshold).mean()), 5),
        "fdr": result["fdr"],
        "far": result["far"],
        "unnecessary_per_caught": result["unnecessary_per_caught"],
    })

honest = pd.DataFrame(honest_rows)
print("Honest results: thresholds set on validation, then applied to test")
print("val_alert_rate = share of healthy validation rows that raise an alert")
print("test_alert_rate = the same share measured on the test period")
print(honest.to_string(index=False))

chosen_threshold = float(np.quantile(val_healthy, 1 - DEFAULT_RATE))
chosen_result = drive_level_metrics(test, test_scores >= chosen_threshold)

test_curve = threshold_curve(test, test_scores)

comparison = []
baseline_file = results_dir / "baseline_threshold_results.csv"
baseline = pd.read_csv(baseline_file) if baseline_file.exists() else None

for target in [0.60, 0.70, 0.80, 0.90]:
    row = best_at(test_curve, target)
    if row is not None:
        comparison.append({
            "method": "XGBoost (best on test)",
            "target_fdr": target,
            "fdr": row["fdr"],
            "far": row["far"],
            "unnecessary_per_caught": row["unnecessary_per_caught"],
        })
    if baseline is not None:
        row = best_at(baseline, target)
        if row is not None:
            comparison.append({
                "method": "Static threshold: " + row["rule"],
                "target_fdr": target,
                "fdr": row["fdr"],
                "far": row["far"],
                "unnecessary_per_caught": row["unnecessary_per_caught"],
            })

comparison = pd.DataFrame(comparison)
print("Best case comparison with the fixed rules (each at its best setting on test)")
print(comparison.sort_values(["target_fdr", "method"]).to_string(index=False))

importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
print("Top 10 features:")
print(importance.head(10).round(4).to_string())

model.save_model(str(models_dir / (MODEL_VERSION + ".json")))

meta = {
    "model_version": MODEL_VERSION,
    "horizon_days": HORIZON,
    "fit_end": FIT_END,
    "valid_start": VALID_START,
    "train_end": TRAIN_END,
    "test_start": TEST_START,
    "alert_rate": DEFAULT_RATE,
    "threshold": chosen_threshold,
    "features": FEATURE_COLUMNS,
    "test_result": {key: float(value) for key, value in chosen_result.items()},
}
with open(models_dir / (MODEL_VERSION + "_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

honest.to_csv(results_dir / "detector_honest.csv", index=False)
test_curve.to_csv(results_dir / "detector_test_curve.csv", index=False)
comparison.to_csv(results_dir / "detector_comparison.csv", index=False)
print("Saved model to models/" + MODEL_VERSION + ".json")
print("Saved results to the results folder")
