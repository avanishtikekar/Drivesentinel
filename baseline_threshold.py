import pandas as pd
from config import BASE_DIR
from dataset import get_test_data
from metrics import drive_level_metrics

test = get_test_data()
print("Test rows:", len(test))
print("Test drives:", test["drive_id"].nunique())
print("Positive rows:", int(test["label"].sum()))

counters = test[["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]].fillna(0)
total = counters.sum(axis=1)

rules = {
    "SMART 5 > 0": test["smart_5_raw"].fillna(0) > 0,
    "SMART 187 > 0": test["smart_187_raw"].fillna(0) > 0,
    "SMART 197 > 0": test["smart_197_raw"].fillna(0) > 0,
    "SMART 198 > 0": test["smart_198_raw"].fillna(0) > 0,
}

for k in [1, 2, 5, 10, 20, 50, 100, 200, 500]:
    rules["Sum of 5+187+197+198 >= " + str(k)] = total >= k

rows = []
for name, alert in rules.items():
    result = drive_level_metrics(test, alert)
    result["rule"] = name
    rows.append(result)

results = pd.DataFrame(rows)
results = results[["rule", "failed_drives", "caught", "fdr", "good_drives", "false_alarm_drives", "far", "unnecessary_per_caught"]]

print(results.to_string(index=False))

results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)
results.to_csv(results_dir / "baseline_threshold_results.csv", index=False)
print("Saved to results/baseline_threshold_results.csv")
