import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from config import DB_URL

HORIZON = 30
DATA_START = "2024-01-01"
CAP_DAYS_SINCE_FIRST = 90
TRAIN_END = "2025-11-30"
TEST_START = "2026-01-01"
CHUNK_DAYS = 30

FEATURE_COLUMNS = [
    "smart_5_raw",
    "smart_187_raw",
    "smart_188_raw",
    "smart_192_raw",
    "smart_193_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_241_raw",
    "smart_242_raw",
    "smart_5_d7",
    "smart_5_d30",
    "smart_187_d7",
    "smart_187_d30",
    "smart_197_d7",
    "smart_197_d30",
    "smart_198_d7",
    "smart_198_d30",
    "smart_199_d7",
    "smart_199_d30",
    "smart_5_d14",
    "smart_5_accel",
    "smart_5_days_since_first",
    "smart_5_days_since_increase",
    "smart_5_increases14",
    "smart_187_d14",
    "smart_187_accel",
    "smart_187_days_since_first",
    "smart_187_days_since_increase",
    "smart_187_increases14",
    "smart_197_d14",
    "smart_197_accel",
    "smart_197_days_since_first",
    "smart_197_days_since_increase",
    "smart_197_increases14",
    "smart_198_d14",
    "smart_198_accel",
    "smart_198_days_since_first",
    "smart_198_days_since_increase",
    "smart_198_increases14",
    "temp",
    "temp_mean7",
    "temp_max30",
    "power_on_days",
]

CAPPED_COLUMNS = [c for c in FEATURE_COLUMNS if c.endswith("_days_since_first")]


def apply_caps(df):
    if CAP_DAYS_SINCE_FIRST is not None:
        df[CAPPED_COLUMNS] = df[CAPPED_COLUMNS].clip(upper=CAP_DAYS_SINCE_FIRST)
    return df


engine = create_engine(DB_URL)


def load_summary():
    summary = pd.read_sql(
        "SELECT serial_number, last_seen, failed FROM drive_summary ORDER BY serial_number",
        engine,
    )
    summary["drive_id"] = range(len(summary))
    summary["last_seen"] = pd.to_datetime(summary["last_seen"])
    return summary


def load_data(start_date=None, end_date=None, negative_fraction=None, seed=0):
    rng = np.random.RandomState(seed)
    summary = load_summary()
    ids = dict(zip(summary["serial_number"], summary["drive_id"]))
    last_seen = summary.set_index("drive_id")["last_seen"]
    failed = summary.set_index("drive_id")["failed"]
    data_end = summary["last_seen"].max()

    with engine.connect() as conn:
        bounds = conn.execute(text("SELECT MIN(date), MAX(date) FROM drive_features")).fetchone()

    start = pd.Timestamp(start_date) if start_date else pd.Timestamp(bounds[0])
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp(bounds[1])

    columns = "serial_number, date, failure, " + ", ".join(FEATURE_COLUMNS)
    query = text(f"SELECT {columns} FROM drive_features WHERE date >= :a AND date < :b")

    parts = []
    current = start

    while current <= end:
        next_day = min(current + pd.Timedelta(days=CHUNK_DAYS), end + pd.Timedelta(days=1))
        chunk = pd.read_sql(query, engine, params={"a": current.date(), "b": next_day.date()})

        chunk["drive_id"] = chunk["serial_number"].map(ids).astype("int32")
        chunk = chunk.drop(columns=["serial_number"])
        chunk["date"] = pd.to_datetime(chunk["date"])
        chunk[FEATURE_COLUMNS] = chunk[FEATURE_COLUMNS].astype("float32")
        chunk = apply_caps(chunk)

        is_failed = chunk["drive_id"].map(failed) == 1
        drive_last_seen = chunk["drive_id"].map(last_seen)
        days_left = (drive_last_seen - chunk["date"]).dt.days

        chunk["days_to_failure"] = days_left.where(is_failed).astype("float32")
        chunk["label"] = (is_failed & (days_left <= HORIZON)).astype("int8")

        still_running = (~is_failed) & (drive_last_seen == data_end)
        near_end = chunk["date"] > data_end - pd.Timedelta(days=HORIZON)
        chunk["label_known"] = ~(still_running & near_end)

        if negative_fraction is not None:
            keep = (chunk["label"] == 1) | (rng.random_sample(len(chunk)) < negative_fraction)
            chunk = chunk[keep]

        parts.append(chunk)
        print("Loaded", current.date(), "to", (next_day - pd.Timedelta(days=1)).date(), len(chunk), "rows")
        current = next_day

    return pd.concat(parts, ignore_index=True)


def get_train_data():
    df = load_data(end_date=TRAIN_END)
    return df[df["label_known"]].reset_index(drop=True)


def get_test_data():
    summary = load_summary()
    cutoff = pd.Timestamp(TEST_START) + pd.Timedelta(days=HORIZON)
    early_failures = summary[(summary["failed"] == 1) & (summary["last_seen"] < cutoff)]["drive_id"]

    df = load_data(start_date=TEST_START)
    df = df[df["label_known"] & ~df["drive_id"].isin(early_failures)]
    return df.reset_index(drop=True)


def get_snapshots(dates):
    summary = load_summary()
    ids = dict(zip(summary["serial_number"], summary["drive_id"]))
    info = summary.set_index("drive_id")

    date_list = [pd.Timestamp(d) for d in dates]
    columns = "serial_number, date, " + ", ".join(FEATURE_COLUMNS)

    parts = []
    for start in range(0, len(date_list), 8):
        batch = date_list[start:start + 8]
        date_text = ", ".join("'" + d.strftime("%Y-%m-%d") + "'" for d in batch)
        query = text(f"SELECT {columns} FROM drive_features WHERE date IN ({date_text})")
        parts.append(pd.read_sql(query, engine))

    if len(parts) == 0:
        return pd.DataFrame(columns=["drive_id", "date", "last_seen", "failed"] + FEATURE_COLUMNS)

    df = pd.concat(parts, ignore_index=True)
    df["drive_id"] = df["serial_number"].map(ids).astype("int32")
    df = df.drop(columns=["serial_number"])
    df["date"] = pd.to_datetime(df["date"])
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].astype("float32")
    df = apply_caps(df)
    df["last_seen"] = df["drive_id"].map(info["last_seen"])
    df["failed"] = df["drive_id"].map(info["failed"]).astype("int8")
    return df.reset_index(drop=True)
