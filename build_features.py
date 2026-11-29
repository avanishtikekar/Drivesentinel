import pandas as pd
from sqlalchemy import create_engine, text, bindparam
from sqlalchemy.types import String
from config import DB_URL, SMART_COLUMNS, TARGET_MODELS

DRIVES_PER_CHUNK = 1000

ERROR_COLUMNS = [
    "smart_5_raw",
    "smart_187_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
]

KEY_COLUMNS = [
    "smart_5_raw",
    "smart_187_raw",
    "smart_197_raw",
    "smart_198_raw",
]

RAW_KEEP_COLUMNS = [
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
]


def build_features(df):
    df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df["day_number"] = (df["date"] - df["date"].min()).dt.days

    new_columns = []

    for col in ERROR_COLUMNS:
        name = col.replace("_raw", "")
        df[name + "_d7"] = df.groupby("serial_number")[col].diff(7)
        df[name + "_d30"] = df.groupby("serial_number")[col].diff(30)
        new_columns.append(name + "_d7")
        new_columns.append(name + "_d30")

    for col in KEY_COLUMNS:
        name = col.replace("_raw", "")

        df[name + "_d14"] = df.groupby("serial_number")[col].diff(14)
        df[name + "_accel"] = df[name + "_d7"] - df[name + "_d30"] * (7 / 30)
        new_columns.append(name + "_d14")
        new_columns.append(name + "_accel")

        is_nonzero = (df[col] > 0).astype(int)
        ever_nonzero = is_nonzero.groupby(df["serial_number"]).cummax().astype(bool)
        first_day = df["day_number"].where(is_nonzero == 1)
        first_day = first_day.groupby(df["serial_number"]).transform("min")
        days_since = df["day_number"] - first_day
        df[name + "_days_since_first"] = days_since.where(ever_nonzero, -1)
        new_columns.append(name + "_days_since_first")

        step = df.groupby("serial_number")[col].diff(1)
        increased = (step > 0).astype(int)
        last_increase = df["day_number"].where(increased == 1)
        last_increase = last_increase.groupby(df["serial_number"]).ffill()
        df[name + "_days_since_increase"] = (df["day_number"] - last_increase).fillna(-1)
        df[name + "_increases14"] = increased.groupby(df["serial_number"]).transform(
            lambda s: s.rolling(14, min_periods=1).sum()
        )
        new_columns.append(name + "_days_since_increase")
        new_columns.append(name + "_increases14")

    df["temp"] = df["smart_194_raw"] % 256
    df["temp_mean7"] = df.groupby("serial_number")["temp"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    df["temp_max30"] = df.groupby("serial_number")["temp"].transform(
        lambda s: s.rolling(30, min_periods=1).max()
    )
    df["power_on_days"] = df["smart_9_raw"] / 24
    new_columns += ["temp", "temp_mean7", "temp_max30", "power_on_days"]

    feature_columns = RAW_KEEP_COLUMNS + new_columns
    df[feature_columns] = df[feature_columns].astype("float64")

    change_columns = [
        c for c in new_columns
        if c.endswith("_d7") or c.endswith("_d14") or c.endswith("_d30") or c.endswith("_accel")
    ]
    df[change_columns] = df[change_columns].fillna(0)

    df[feature_columns] = df[feature_columns].astype("float32")

    keep = ["serial_number", "model", "date", "failure"] + feature_columns
    return df[keep]


engine = create_engine(DB_URL)

select_columns = ", ".join(["date", "serial_number", "model", "failure"] + SMART_COLUMNS)
query = text(
    f"SELECT {select_columns} FROM drive_day "
    "WHERE model = :model AND serial_number IN :serials"
).bindparams(bindparam("serials", expanding=True))

first_write = True
total_rows = 0

for model in TARGET_MODELS:
    serials = pd.read_sql(
        text("SELECT serial_number FROM drive_summary WHERE model = :model ORDER BY serial_number"),
        engine,
        params={"model": model},
    )["serial_number"].tolist()

    print("Model:", model, "Drives:", len(serials))

    for start in range(0, len(serials), DRIVES_PER_CHUNK):
        chunk = serials[start:start + DRIVES_PER_CHUNK]
        raw = pd.read_sql(query, engine, params={"model": model, "serials": chunk})
        features = build_features(raw)

        features.to_sql(
            "drive_features",
            engine,
            if_exists="replace" if first_write else "append",
            index=False,
            chunksize=5000,
            dtype={"serial_number": String(64), "model": String(64)},
        )
        first_write = False

        total_rows += len(features)
        print("Drives", start + len(chunk), "of", len(serials), "done. Rows so far:", total_rows)

with engine.begin() as conn:
    conn.execute(text("CREATE INDEX idx_features_serial_date ON drive_features (serial_number, date)"))
    conn.execute(text("CREATE INDEX idx_features_date ON drive_features (date)"))

print("Feature table ready: drive_features")
print("Total rows:", total_rows)
if total_rows > 0:
    print("Columns:", len(features.columns))
    print(list(features.columns))
