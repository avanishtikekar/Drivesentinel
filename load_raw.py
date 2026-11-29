import pandas as pd
from sqlalchemy import create_engine, text
from config import RAW_DIR, DB_URL, BASE_COLUMNS, SMART_COLUMNS, TARGET_MODELS

if len(TARGET_MODELS) == 0:
    raise SystemExit("TARGET_MODELS is empty. Set it in config.py first.")

engine = create_engine(DB_URL)
columns = BASE_COLUMNS + SMART_COLUMNS
files = sorted(RAW_DIR.glob("*.csv"))

with engine.connect() as conn:
    rows = conn.execute(text("SELECT DISTINCT date FROM drive_day")).fetchall()
loaded_days = {str(row[0]) for row in rows}

print("CSV files:", len(files))
print("Days already in database:", len(loaded_days))

total_rows = 0
number = 0

for file in files:
    number += 1
    day = file.stem

    if day in loaded_days:
        print(number, "of", len(files), day, "skipped (already loaded)")
        continue

    df = pd.read_csv(file, usecols=columns)
    df = df[df["model"].isin(TARGET_MODELS)]

    if df.empty:
        print(number, "of", len(files), day, "no rows for target model")
        continue

    df["failure"] = df["failure"].astype(int)

    with engine.begin() as conn:
        df.to_sql("drive_day", conn, if_exists="append", index=False, chunksize=5000)

    total_rows += len(df)
    print(number, "of", len(files), day, len(df), "rows loaded")

print("Rows loaded in this run:", total_rows)
