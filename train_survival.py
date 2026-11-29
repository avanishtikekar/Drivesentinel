import json
import numpy as np
import pandas as pd
import xgboost as xgb
from config import BASE_DIR
from dataset import FEATURE_COLUMNS, DATA_START, get_snapshots, load_summary
from survival_utils import (
    MAX_DAYS,
    make_survival_labels,
    truncate,
    breslow_baseline,
    failure_probability,
    concordance_index,
)

MODEL_VERSION = "survival_v1"
TRAIN_CUTOFF = "2025-11-30"
TRAIN_LANDMARKS = pd.date_range(DATA_START, "2025-10-31", freq="7D")
TEST_LANDMARKS = pd.to_datetime([
    "2026-01-01",
    "2026-02-01",
    "2026-03-01",
    "2026-04-01",
    "2026-05-01",
    "2026-06-01",
])
NUM_ROUNDS = 200

models_dir = BASE_DIR / "models"
results_dir = BASE_DIR / "results"
models_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)

summary = load_summary()
data_end = summary["last_seen"].max()

train = get_snapshots(TRAIN_LANDMARKS)
time, event = make_survival_labels(train, TRAIN_CUTOFF)
train_time, train_event = truncate(time, event)

print("Training snapshots:", len(train))
print("Training landmarks:", len(TRAIN_LANDMARKS))
print("Training events (failures before the cutoff):", int(train_event.sum()))

signed_time = np.where(train_event == 1, train_time, -train_time)
dtrain = xgb.DMatrix(train[FEATURE_COLUMNS], label=signed_time)

params = {
    "objective": "survival:cox",
    "max_depth": 3,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "seed": 42,
}

booster = xgb.train(params, dtrain, num_boost_round=NUM_ROUNDS)

train_margin = booster.predict(dtrain, output_margin=True)
baseline = breslow_baseline(train_time, train_event, train_margin)

print("Training c-index (in-sample):", round(concordance_index(train_time, train_event, train_margin), 4))
print("Baseline cumulative hazard at day 7, 30, 90:", [round(float(baseline[d - 1]), 5) for d in [7, 30, 90]])

test = get_snapshots(TEST_LANDMARKS)
test_margin = booster.predict(xgb.DMatrix(test[FEATURE_COLUMNS]), output_margin=True)

test_time, test_event = make_survival_labels(test, data_end)
test_time, test_event = truncate(test_time, test_event)

p_fail = failure_probability(test_margin, baseline, [7, 30, 90])

rule_score = test[["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]].fillna(0).sum(axis=1).to_numpy()

rows = []
for landmark in TEST_LANDMARKS:
    mask = (test["date"] == landmark).to_numpy()
    rows.append({
        "landmark": str(landmark.date()),
        "drives": int(mask.sum()),
        "events": int(test_event[mask].sum()),
        "c_index_model": round(concordance_index(test_time[mask], test_event[mask], test_margin[mask]), 4),
        "c_index_rule": round(concordance_index(test_time[mask], test_event[mask], rule_score[mask]), 4),
    })

cindex_table = pd.DataFrame(rows)
print("Concordance index on the test landmarks (higher is better, 0.5 is random)")
print(cindex_table.to_string(index=False))
print("Mean c-index model:", round(cindex_table["c_index_model"].mean(), 4))
print("Mean c-index fixed rule:", round(cindex_table["c_index_rule"].mean(), 4))

p30 = p_fail[:, 1]
observed = (test_event == 1) & (test_time <= 30)
eligible = ((test["date"] + pd.to_timedelta(29, unit="D")) <= data_end).to_numpy()
groups = pd.cut(p30, bins=[0, 0.001, 0.01, 0.05, 0.2, 1.0001], right=False)

calibration = pd.DataFrame({
    "group": groups[eligible],
    "predicted": p30[eligible],
    "actual": observed[eligible].astype(int),
})
calibration = calibration.groupby("group", observed=False).agg(
    n=("actual", "size"),
    mean_predicted=("predicted", "mean"),
    actual_rate=("actual", "mean"),
).round(4).reset_index()

print("Calibration of the 30-day failure probability")
print(calibration.to_string(index=False))

booster.save_model(str(models_dir / (MODEL_VERSION + ".json")))
with open(models_dir / (MODEL_VERSION + "_baseline.json"), "w") as f:
    json.dump({
        "model_version": MODEL_VERSION,
        "max_days": MAX_DAYS,
        "train_cutoff": TRAIN_CUTOFF,
        "features": FEATURE_COLUMNS,
        "baseline_cumulative_hazard": [float(x) for x in baseline],
    }, f)

cindex_table.to_csv(results_dir / "survival_cindex.csv", index=False)
calibration.to_csv(results_dir / "survival_calibration.csv", index=False)
print("Saved model and results")
