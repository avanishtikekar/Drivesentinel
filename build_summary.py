import time
import pandas as pd
from sqlalchemy import create_engine, text
from config import DB_URL

engine = create_engine(DB_URL)
start = time.time()


def say(message):
    print(message, "(", round(time.time() - start), "seconds )", flush=True)


with engine.begin() as conn:
    conn.execute(text("DELETE FROM drive_summary"))
    say("Cleared the old labels")

    conn.execute(text("""
        INSERT INTO drive_summary
            (model, serial_number, first_seen, last_seen, days_observed, failed, censored)
        SELECT
            model,
            serial_number,
            MIN(date),
            MAX(date),
            DATEDIFF(MAX(date), MIN(date)) + 1,
            0,
            1
        FROM drive_day
        GROUP BY model, serial_number
    """))
    say("First and last day of every drive done")

    conn.execute(text("""
        UPDATE drive_summary s
        JOIN (
            SELECT DISTINCT model, serial_number
            FROM drive_day
            WHERE failure = 1
        ) f
        ON s.model = f.model AND s.serial_number = f.serial_number
        SET s.failed = 1, s.censored = 0
    """))
    say("Failure flags done")

summary = pd.read_sql("SELECT * FROM drive_summary", engine)

total = len(summary)
failed = int(summary["failed"].sum())
censored = int(summary["censored"].sum())

print("Total drives:", total)
print("Failed drives:", failed)
print("Censored drives:", censored)
print("Failure rate:", round(failed / total * 100, 2), "percent")
print("Data starts:", summary["first_seen"].min())
print("Data ends:", summary["last_seen"].max())

if failed >= 30:
    print("Check passed: at least 30 failures")
else:
    print("Check failed: fewer than 30 failures")

print(summary.groupby("model")[["failed", "censored"]].sum())
print(summary[summary["failed"] == 1]["days_observed"].describe())
