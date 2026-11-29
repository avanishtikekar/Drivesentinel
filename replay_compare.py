import json
import numpy as np
import pandas as pd
import xgboost as xgb
from config import BASE_DIR
from dataset import HORIZON, TEST_START, get_snapshots, load_summary
from survival_utils import failure_probability
from priority_utils import assign_priority, ACTION_PRIORITIES

MODEL_VERSION = "survival_v1"
FAILURE_COST = 10.0
REPLACEMENT_COST = 1.0
P30_THRESHOLDS = [0.02, 0.05, 0.2]
SUM_RULES = [1, 2, 5, 10, 20, 50, 100, 200, 500]

models_dir = BASE_DIR / "models"
results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)

booster = xgb.Booster()
booster.load_model(str(models_dir / (MODEL_VERSION + ".json")))
with open(models_dir / (MODEL_VERSION + "_baseline.json")) as f:
    info = json.load(f)
baseline = np.array(info["baseline_cumulative_hazard"])
features = info["features"]

summary = load_summary()
data_end = summary["last_seen"].max()
test_start = pd.Timestamp(TEST_START)
fail_dates = {int(r.drive_id): r.last_seen for r in summary[summary["failed"] == 1].itertuples()}
failing_in_test = [d for d, t in fail_dates.items() if t >= test_start]

days = pd.date_range(test_start, data_end)
print("Replay from", days[0].date(), "to", days[-1].date(), "(", len(days), "days )")
print("Drives that fail during the replay:", len(failing_in_test))

# policy name -> {drive_id: first alert date}. A drive is replaced on its first alert.
alerts = {}


def raise_alerts(name, ids, mask, day):
    book = alerts.setdefault(name, {})
    for d in ids[mask]:
        book.setdefault(int(d), day)


for n, day in enumerate(days, start=1):
    snap = get_snapshots([day])
    if len(snap) == 0:
        continue

    ids = snap["drive_id"].to_numpy()
    margin = booster.predict(xgb.DMatrix(snap[features]), output_margin=True)
    p = failure_probability(margin, baseline, [7, 30, 90])

    priority = assign_priority(p[:, 0], p[:, 1], p[:, 2])
    raise_alerts("Survival tiers (PULL_NOW/SCHEDULE)", ids, np.isin(priority, ACTION_PRIORITIES), day)
    for t in P30_THRESHOLDS:
        raise_alerts("Survival p30 >= " + str(t), ids, p[:, 1] >= t, day)

    counters = snap[["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]].fillna(0)
    for attr in [5, 187, 197, 198]:
        raise_alerts("Rule: SMART " + str(attr) + " > 0", ids, (counters["smart_" + str(attr) + "_raw"] > 0).to_numpy(), day)
    total = counters.sum(axis=1).to_numpy()
    for k in SUM_RULES:
        raise_alerts("Rule: sum(5,187,197,198) >= " + str(k), ids, total >= k, day)

    if n % 20 == 0:
        print("Day", day.date(), "done")

rows = []
for name, book in alerts.items():
    confirmed = early = false_alarm = pending = 0
    leads = []
    for drive_id, alert_date in book.items():
        fail_date = fail_dates.get(drive_id)
        if fail_date is not None:
            lead = (fail_date - alert_date).days
            leads.append(lead)
            if lead <= HORIZON:
                confirmed += 1
            else:
                early += 1
        elif alert_date + pd.Timedelta(days=HORIZON) <= data_end:
            false_alarm += 1
        else:
            pending += 1

    caught = sum(1 for d in failing_in_test if d in book)
    missed = len(failing_in_test) - caught
    replacements = len(book)
    cost = replacements * REPLACEMENT_COST + missed * FAILURE_COST
    rows.append({
        "policy": name,
        "alerts": replacements,
        "failing_drives": len(failing_in_test),
        "caught": caught,
        "caught_within_30d": confirmed,
        "caught_early_over_30d": early,
        "missed": missed,
        "recall": round(caught / len(failing_in_test), 3) if failing_in_test else float("nan"),
        "false_alarms": false_alarm,
        "pending": pending,
        "healthy_per_caught": round((false_alarm + pending) / caught, 2) if caught else float("nan"),
        "median_lead_days": float(np.median(leads)) if leads else float("nan"),
        "total_cost": cost,
    })

result = pd.DataFrame(rows).sort_values("total_cost").reset_index(drop=True)
print("Replay results (cost = replacements x", REPLACEMENT_COST, "+ missed failures x", FAILURE_COST, ")")
print(result.to_string(index=False))
result.to_csv(results_dir / "replay_comparison.csv", index=False)
print("Saved results/replay_comparison.csv")
