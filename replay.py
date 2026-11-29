"""Day-by-day replay of the survival model over the test period.

Each day the fleet is scored, drives in PULL_NOW or SCHEDULE raise one alert (a drive is
replaced on its first alert), and each alert is resolved against what really happened:
confirmed if the drive failed within HORIZON days, false_alarm if the window passed
without a failure, pending if follow-up is not complete. Results go to MySQL for the
dashboard. For the model-vs-rules cost comparison, run replay_compare.py.
"""
import pandas as pd
from sqlalchemy import create_engine, text
from config import DB_URL, TARGET_MODELS
from dataset import get_snapshots, load_summary, HORIZON, TEST_START
from assess import load_survival, load_detector, assess_snapshot, stored_mask
from priority_utils import ACTION_PRIORITIES

engine = create_engine(DB_URL)
model_name = TARGET_MODELS[0]

summary = load_summary()
data_end = summary["last_seen"].max()
serials = dict(zip(summary["drive_id"], summary["serial_number"]))
fail_dates = {int(r.drive_id): r.last_seen for r in summary[summary["failed"] == 1].itertuples()}

with engine.begin() as conn:
    for table in ["assessment", "review_queue"]:
        conn.execute(text("DELETE FROM " + table))

survival = load_survival("survival_v1")
detector = load_detector()

open_alerts = {}
flagged = set()
alerts = []
stored_parts = []

days = pd.date_range(TEST_START, data_end)
print("Replay from", days[0].date(), "to", days[-1].date(), "(", len(days), "days )")

for number, day in enumerate(days, start=1):
    snapshot = get_snapshots([day])
    if len(snapshot) == 0:
        continue

    out = assess_snapshot(snapshot, survival, detector)
    out["serial_number"] = out["drive_id"].map(serials)
    out["model"] = model_name

    still_open = {}
    for drive_id, alert in open_alerts.items():
        fail_date = fail_dates.get(drive_id)
        window_end = alert["alert_date"] + pd.to_timedelta(HORIZON, unit="D")

        if fail_date is not None and fail_date <= day and fail_date <= window_end:
            alert["review_status"] = "confirmed"
            alert["resolved_date"] = day
        elif day >= window_end:
            alert["review_status"] = "false_alarm"
            alert["resolved_date"] = day
        else:
            still_open[drive_id] = alert
    open_alerts = still_open

    new_alerts = out[out["priority"].isin(ACTION_PRIORITIES) & ~out["drive_id"].isin(flagged)]
    for row in new_alerts.itertuples():
        alert = {
            "drive_id": int(row.drive_id),
            "serial_number": row.serial_number,
            "model": model_name,
            "alert_date": day,
            "priority": row.priority,
            "p_fail_30": row.p_fail_30,
            "top_attribute": row.top_attribute,
            "top_cause": row.top_cause,
            "review_status": "pending",
            "resolved_date": None,
            "human_status": None,
            "model_version": survival["version"],
        }
        open_alerts[int(row.drive_id)] = alert
        alerts.append(alert)
        flagged.add(int(row.drive_id))

    stored_parts.append(out[stored_mask(out)].copy())

    if number % 10 == 0:
        print("Day", day.date(), "| alerts so far:", len(alerts), "| still open:", len(open_alerts))

if len(stored_parts) == 0:
    raise SystemExit("No snapshots were scored. Check that drive_features is built.")

status_by_key = {(a["drive_id"], a["alert_date"]): a["review_status"] for a in alerts}

assessment = pd.concat(stored_parts, ignore_index=True)
assessment["review_status"] = [
    status_by_key.get((int(d), pd.Timestamp(t)), "none")
    for d, t in zip(assessment["drive_id"], assessment["date"])
]

assessment_columns = [
    "serial_number", "model", "date", "anomaly_score",
    "p_fail_7", "p_fail_30", "p_fail_90",
    "top_attribute", "top_cause", "cause_detail", "priority", "review_status",
    "model_version",
]

queue_columns = [
    "serial_number", "model", "alert_date", "priority", "p_fail_30",
    "top_attribute", "top_cause", "review_status", "resolved_date", "human_status", "model_version",
]

assessment[assessment_columns].to_sql("assessment", engine, if_exists="append", index=False, chunksize=5000)

queue = pd.DataFrame(alerts)
if len(queue) > 0:
    queue[queue_columns].to_sql("review_queue", engine, if_exists="append", index=False, chunksize=5000)

print("Replay finished")
print("Assessment rows stored:", len(assessment))
print("Alerts raised:", len(queue))
if len(queue) > 0:
    print(queue["review_status"].value_counts().to_string())
print("Priority of stored rows:")
print(assessment["priority"].value_counts().to_string())
